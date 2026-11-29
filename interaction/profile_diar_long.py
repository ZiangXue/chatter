"""Profile diarization over the 5 min recordings (notebook 08).

For T = 1..5 min, profiles are built only from the seeds heard in the first T minutes (batch clustering of that
past, student embedder, threshold chosen on the val long recordings); these profiles then label the pyannote
local speakers of the WHOLE recording, so output identities are consistent over the recording. Scoring uses one
matching of output speakers to people per recording (global DER). Off-the-shelf pyannote on the whole recording is
the reference. Output: data/diar_cache/long/<variant>/<split>/<name>.json.
Usage: python profile_diar_long.py [split]
"""
import os
os.environ["PYANNOTE_METRICS_ENABLED"] = "0"
import json
import sys
import time

import numpy as np

import diarize as D
import embedders as M
import online as LG

EMB = "student"
MIN_S = 0.2
OUT = D.OUT / "long"


def profiles_until(x, runs, E, own, T, thr, em):
    """Profiles from seeds ending by T s: cluster, join audio, keep >= 1 s. Returns (P, owners, purity)."""
    from solo import ahc
    idx = [i for i, (a, b) in enumerate(runs) if b / LG.HZ <= T + 1e-9]
    if len(idx) < 2:
        return None
    lab = ahc(E[idx], thr=thr); P, ow, pu = [], [], []
    for g in np.unique(lab):
        rr = [runs[i] for i, l in zip(idx, lab) if l == g]; n = sum(b - a for a, b in rr)
        if n < 10:
            continue
        sl = np.concatenate([own[a:b] for a, b in rr]); c = np.bincount(sl)
        P.append(em.one(np.concatenate([x[a * LG.N:b * LG.N] for a, b in rr]))); ow.append(int(c.argmax())); pu.append(c.max() / c.sum())
    return (np.stack(P), np.array(ow), np.array(pu)) if P else None


def run(split="test"):
    import torch
    from pyannote.audio import Pipeline
    p = Pipeline.from_pretrained(D.PIPELINE); p.to(torch.device("mps")); p.training = True
    em = M.Embed(EMB); thr = LG.tune(EMB, MIN_S, "batch"); print(f"seed threshold {thr:.2f}", flush=True)
    for v in ("pyannote", "profiles"):
        (OUT / v / split).mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for name in LG.names(split):
        if (OUT / "profiles" / split / f"{name}.json").exists():
            continue
        x, z = LG.load(split, name); fs = LG.O.FS; dur = len(x) / fs
        f = {"waveform": torch.from_numpy(x)[None], "sample_rate": fs}
        if not (OUT / "pyannote" / split / f"{name}.json").exists():
            out = p(f); json.dump(dict(diarization=D.turns(out.speaker_diarization)), open(OUT / "pyannote" / split / f"{name}.json", "w"))
        seg = p._segmentation(f); frames = p._segmentation.model.receptive_field
        count = p.speaker_count(seg, frames, warm_up=(0.0, 0.0)); C, F, Lc = seg.data.shape
        rel = np.array([frames[k].middle for k in range(F)]); hop = int(fs * 10 / F)
        emb_local = {}                                         # (chunk, local speaker) -> student embedding
        for c in range(C):
            a = int(seg.sliding_window[c].start * fs); win = x[a:a + int(10 * fs)]
            win = np.pad(win, (0, max(0, int(10 * fs) - len(win))))
            act = np.nan_to_num(seg.data[c]) > 0.5; alone = act & (act.sum(1, keepdims=True) == 1)
            for j in range(Lc):
                m = alone[:, j] if alone[:, j].sum() * (10 / F) >= 0.5 else act[:, j]
                if m.sum() * (10 / F) < 0.2:
                    continue
                idx = np.clip((rel[m] * fs).astype(int), hop // 2, len(win) - hop // 2)
                emb_local[(c, j)] = em.one(np.concatenate([win[i - hop // 2:i + hop // 2] for i in idx]))
        runs = LG.seeds(split, name, MIN_S); E = LG.seed_embeddings(split, name, MIN_S, EMB, em); own = LG.owners(z)
        minutes = []
        for mnt in range(1, int(np.ceil(dur / 60)) + 1):
            pr = profiles_until(x, runs, E, own, 60 * mnt, thr, em); hard = np.full((C, Lc), -2, int)
            if pr is not None:
                for (c, j), e in emb_local.items():
                    hard[c, j] = int(np.argmax(pr[0] @ e))
            if hard.max() < 0:
                minutes.append(dict(minute=mnt, profiles=0, diarization=[])); continue
            cnt = count.copy() if hasattr(count, "copy") else count
            from pyannote.core import SlidingWindowFeature
            cnt = SlidingWindowFeature(np.minimum(count.data, hard.max() + 1).astype(np.int8), count.sliding_window)
            ann = p.to_annotation(p.reconstruct(seg, hard, cnt), min_duration_on=0.0, min_duration_off=p.segmentation.min_duration_off)
            minutes.append(dict(minute=mnt, profiles=int(len(pr[0])), usable=int(((pr[2] >= 0.8)).sum()),
                                diarization=D.turns(ann)))
        json.dump(dict(name=name, minutes=minutes), open(OUT / "profiles" / split / f"{name}.json", "w"))
        print(f"{name} ({time.time() - t0:.0f}s)", flush=True)


def evaluate(split="test"):
    """Global DER per recording (one matching per recording), summed over recordings: pyannote, and profiles built
    from the first T minutes for each T. Returns {label: dict(DER, miss, FA, conf, found, speaking)}."""
    tot = {}
    def add(key, R, turns):
        H = D.hyp_matrix(turns, R.shape[1]); H = H[H.any(1)] if len(H) else np.zeros((0, R.shape[1]), bool)
        if len(H):
            nr, mi, fa, co, _ = D.frame_errors(R, H); v = [nr.sum(), mi.sum(), fa.sum(), co.sum(), len(H), len(R)]
        else:
            v = [R.sum(), R.sum(), 0, 0, 0, len(R)]
        tot.setdefault(key, np.zeros(6)); tot[key] += v
    for name in LG.names(split):
        _, z = LG.load(split, name); R = z["activity"].astype(np.float32) >= 0.5; R = R[R.any(1)]
        add("pyannote", R, json.load(open(OUT / "pyannote" / split / f"{name}.json"))["diarization"])
        for mrec in json.load(open(OUT / "profiles" / split / f"{name}.json"))["minutes"]:
            add(f"profiles from first {mrec['minute']} min", R, mrec["diarization"])
    n = len(LG.names(split))
    return {k: dict(DER=(t[1] + t[2] + t[3]) / t[0], miss=t[1] / t[0], FA=t[2] / t[0], conf=t[3] / t[0], found=t[4] / n, speaking=t[5] / n)
            for k, t in tot.items()}


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "test")


def evaluate_merged(split="test"):
    """Diagnostic upper bound for profile merging: every output speaker is merged into the person it overlaps most
    (an oracle merge of split profiles), then scored as in evaluate()."""
    tot = {}
    def add(key, R, turns):
        H = D.hyp_matrix(turns, R.shape[1]); H = H[H.any(1)] if len(H) else np.zeros((0, R.shape[1]), bool)
        if len(H):
            ov = R.astype(int) @ H.T.astype(int); best = ov.argmax(0)
            Hm = np.stack([H[best == i].any(0) for i in np.unique(best)])
            nr, mi, fa, co, _ = D.frame_errors(R, Hm); v = [nr.sum(), mi.sum(), fa.sum(), co.sum()]
        else:
            v = [R.sum(), R.sum(), 0, 0]
        tot.setdefault(key, np.zeros(4)); tot[key] += v
    for name in LG.names(split):
        _, z = LG.load(split, name); R = z["activity"].astype(np.float32) >= 0.5; R = R[R.any(1)]
        add("pyannote", R, json.load(open(OUT / "pyannote" / split / f"{name}.json"))["diarization"])
        for mrec in json.load(open(OUT / "profiles" / split / f"{name}.json"))["minutes"]:
            add(f"profiles from first {mrec['minute']} min", R, mrec["diarization"])
    return {k: dict(DER=(t[1] + t[2] + t[3]) / t[0], miss=t[1] / t[0], FA=t[2] / t[0], conf=t[3] / t[0]) for k, t in tot.items()}
