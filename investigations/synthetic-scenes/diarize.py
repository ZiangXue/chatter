"""Real diarization of the clip mixtures with pyannote (runs locally; telemetry disabled), and its evaluation.

Pipeline (pyannote/speaker-diarization-community-1): (1) segmentation model on 10 s windows, step 1 s, at most
3 local speakers per window and 2 at once; (2) one speaker embedding per window and local speaker; (3) VBx
clustering of the embeddings into global speakers; (4) reconstruction with the per-frame speaker count from (1).

Variants of step (1); steps (2)-(4) are always pyannote's:
  pyannote         the pretrained segmentation model
  oracle_seg_3x2   segmentation built from the true activity, limited like the model (<= 3 local speakers per
                   window, <= 2 at once): a perfectly trained model with the current output classes
  oracle_seg_full  segmentation built from the true activity, no limit: a perfectly trained model with
                   enough output classes
Speaker-count settings, sharing one pass of (1)-(2):
  free     no count given
  max_n    max_speakers = N, the number of tracked people (available from positions)
  oracle_k num_speakers = number of people who actually speak (oracle; reference only)
Output: data/diar_cache/<variant>/<setting>/<split>/<clip>.json, overlap-aware and exclusive diarization as
lists of [start, end, label].
Usage: python diarize.py <variant> [split ...]
"""
import os
os.environ["PYANNOTE_METRICS_ENABLED"] = "0"     # no usage telemetry to pyannote servers
import json
import sys
import time

import numpy as np
import soundfile as sf
from scipy.optimize import linear_sum_assignment

import synthlib as S

PIPELINE = "pyannote/speaker-diarization-community-1"
OUT = S.DATA / "diar_cache"
CLIPS = S.DATA / "synth_clips"
VARIANTS = ("pyannote", "oracle_seg_3x2", "oracle_seg_full")
SETTINGS = ("free", "max_n", "oracle_k")
HZ = S.LABEL_HZ


def true_activity(split, name):
    """(N, K) boolean activity at 10 Hz (word coverage >= 0.5), all tracked people."""
    return np.load(CLIPS / split / f"{name}.npz")["activity"] >= 0.5


def turns(ann):
    return [[round(s.start, 3), round(s.end, 3), lab] for s, _, lab in ann.itertracks(yield_label=True)]


def load(variant, setting, split, name):
    return json.load(open(OUT / variant / setting / split / f"{name}.json"))


# ------------------------------------------------------------------ oracle segmentation

def oracle_segmentation(seg, frames, A, max_local=None, max_simul=None):
    """Replace the model's segmentation by the truth, on the model's own window and frame grid.

    seg: SlidingWindowFeature (chunks, frames, 3) from the model, used only for its geometry.
    frames: the model's frame grid within a chunk (receptive field), times relative to the chunk start.
    A: (N, K) true activity at 10 Hz. Local speakers of a chunk: people active in it, ordered by speaking time;
    with max_local, only the first max_local are kept; with max_simul, at most max_simul are active in a frame
    (the ones with most speaking time in the chunk)."""
    from pyannote.core import SlidingWindowFeature
    C, F, _ = seg.data.shape
    rel = np.array([frames[f].middle for f in range(F)])
    per_chunk, L = [], 0
    for c in range(C):
        idx = np.clip(((seg.sliding_window[c].start + rel) * HZ).astype(int), 0, A.shape[1] - 1)
        W = A[:, idx]                                            # (N, F)
        talk = W.sum(1); order = [i for i in np.argsort(-talk, kind="stable") if talk[i] > 0]
        if max_local is not None:
            order = order[:max_local]
        M = W[order].T.astype(np.float32)                        # (F, local), columns by speaking time
        if max_simul is not None and M.shape[1] > max_simul:
            keep = np.cumsum(M, axis=1) <= max_simul            # first max_simul active ones in column order
            M = M * keep
        per_chunk.append(M); L = max(L, M.shape[1])
    data = np.zeros((C, F, max(L, 1)), np.float32)
    for c, M in enumerate(per_chunk):
        data[c, :, :M.shape[1]] = M
    return SlidingWindowFeature(data, seg.sliding_window)


# ------------------------------------------------------------------ running

def run(variant, splits, device="mps"):
    import torch
    from pyannote.audio import Pipeline
    p = Pipeline.from_pretrained(PIPELINE); p.to(torch.device(device))
    p.training = True            # caches (1) and (2) in the file dict; also lets us inject an oracle segmentation
    limits = {"oracle_seg_3x2": (3, 2), "oracle_seg_full": (None, None)}
    for split in splits:
        names = sorted(f.stem for f in (CLIPS / split).glob("*.wav"))
        t0 = time.time()
        for i, name in enumerate(names):
            if all((OUT / variant / s / split / f"{name}.json").exists() for s in SETTINGS):
                continue
            x, fs = sf.read(CLIPS / split / f"{name}.wav", dtype="float32")
            n = json.load(open(CLIPS / split / f"{name}.json"))["n"]
            A = true_activity(split, name); k = int(A.any(1).sum())
            f = {"waveform": torch.from_numpy(x)[None], "sample_rate": fs}
            if variant != "pyannote":
                seg = p._segmentation(f)
                f[p.CACHED_SEGMENTATION] = oracle_segmentation(seg, p._segmentation.model.receptive_field, A, *limits[variant])
            for setting, kw in zip(SETTINGS, ({}, {"max_speakers": n}, {"num_speakers": k})):
                t = time.time(); out = p(f, **kw); dt = time.time() - t
                rec = dict(clip=name, variant=variant, n_people=n, n_speaking=k, setting=setting, kwargs=kw,
                           seconds=round(dt, 2), diarization=turns(out.speaker_diarization),
                           exclusive=turns(out.exclusive_speaker_diarization))
                d = OUT / variant / setting / split; d.mkdir(parents=True, exist_ok=True)
                json.dump(rec, open(d / f"{name}.json", "w"))
            print(f"{variant} {split} {i + 1}/{len(names)} {name} ({time.time() - t0:.0f}s)", flush=True)


# ------------------------------------------------------------------ evaluation

def hyp_matrix(turns_, K):
    """(M, K) boolean activity of the hypothesis speakers at 10 Hz."""
    labs = sorted({t[2] for t in turns_}); H = np.zeros((len(labs), K), bool)
    for s, e, l in turns_:
        H[labs.index(l), int(round(s * HZ)):int(round(e * HZ))] = True
    return H


def frame_errors(R, H):
    """Frame-level DER terms, no collar, overlap included. Hypothesis speakers are mapped one-to-one to people
    (Hungarian, maximum co-active frames). Returns per-frame true count, miss, false alarm, confusion, and the
    (N, M) co-activity matrix."""
    ov = R.astype(int) @ H.T.astype(int)
    r, c = linear_sum_assignment(-ov)
    nr, nh = R.sum(0), H.sum(0)
    correct = np.zeros(R.shape[1], int)
    for i, j in zip(r, c):
        correct += R[i] & H[j]
    return nr, np.maximum(nr - nh, 0), np.maximum(nh - nr, 0), np.minimum(nr, nh) - correct, ov


def evaluate(variant, setting, split, key="diarization"):
    """DER overall and by number of true simultaneous speakers; speakers found; purity of hypothesis speakers
    (share of a hypothesis speaker's true-speech overlap that comes from its main person)."""
    tot = {lvl: np.zeros(4) for lvl in ("all", 1, 2, "3+")}
    found, speaking, purity = [], [], []
    for f in sorted((OUT / variant / setting / split).glob("*.json")):
        rec = json.load(open(f)); R = true_activity(split, rec["clip"]); R = R[R.any(1)]
        H = hyp_matrix(rec[key], R.shape[1]); nr, mi, fa, co, ov = frame_errors(R, H)
        for lvl in tot:
            m = np.ones_like(nr, bool) if lvl == "all" else (nr >= 3 if lvl == "3+" else nr == lvl)
            tot[lvl] += [nr[m].sum(), mi[m].sum(), fa[m].sum(), co[m].sum()]
        found.append(len(H)); speaking.append(len(R))
        purity += [ov[:, j].max() / ov[:, j].sum() for j in range(len(H)) if ov[:, j].sum() > 0]
    out = dict(clips=len(found), found=float(np.mean(found)), speaking=float(np.mean(speaking)),
               purity_median=float(np.median(purity)), purity_ge_08=float(np.mean(np.array(purity) >= 0.8)))
    for lvl, (sp, mi, fa, co) in tot.items():
        sfx = "" if lvl == "all" else f"_{lvl}"
        out |= {f"DER{sfx}": (mi + fa + co) / sp, f"miss{sfx}": mi / sp, f"FA{sfx}": fa / sp, f"conf{sfx}": co / sp}
    return out


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2:] or ["val", "test"])
