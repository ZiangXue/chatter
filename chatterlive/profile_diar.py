"""Diarization with self-built voice profiles (notebook 08): zero-shot enrollment from the recording itself.

Profiles (no enrollment, no truth): seeds = runs of >= 0.2 s of classifier-selected 100 ms slices; seeds embedded
with the trained student (notebook 06) and clustered per clip (threshold chosen on val by ARI); each cluster's
audio joined and embedded = one profile; profiles with < 1 s of seed speech are dropped.

Diarization: pyannote's pipeline (community-1) with its clustering replaced. Step 1 (segmentation: local speakers
per 10 s window) is pyannote's model, or the truth (oracle segmentation, notebook 03); for every window and local
speaker, the student embeds the audio where that speaker is active (alone if at least 0.5 s, else all), and the local
speaker is assigned to its most similar profile; step 4 (reconstruction with the per-frame speaker count) is
pyannote's. Output in diarize.py format: data/diar_cache/<variant>/free/<split>/<clip>.json.
Variants: profiles_pyseg (pyannote segmentation), profiles_oracleseg (true segmentation).
Usage: python profile_diar.py <variant> [split]
"""
import os
os.environ["PYANNOTE_METRICS_ENABLED"] = "0"
import json
import sys
import time

import numpy as np
import soundfile as sf

import diarize as D
import embedders as M
import solo as O

EMB = "student"
KEY = "p90_0.2s"
MIN_SLICES = 10


def seed_threshold():
    """Seed clustering threshold chosen on val by ARI (as in notebook 06)."""
    Ev = M.embed_runs(EMB, "val", KEY); cv, rv, ov = M.seed_meta("val", KEY)
    va = [M.cluster_clips(Ev, cv, rv, ov, thr=g)["ARI"] for g in M.GRID]
    return float(M.GRID[int(np.nanargmax(va))])


def clip_profiles(split, em, thr):
    """{clip index: (profile embeddings (P, d), owners (P,), purity (P,))} for profiles with >= 1 s of seed speech.
    Owners and purity are kept only for scoring."""
    E = M.embed_runs(EMB, split, KEY); clip, runs, own = M.seed_meta(split, KEY)
    labels = {int(c): O.ahc(E[clip == c], thr=thr) for c in np.unique(clip)}
    prof = M.profiles(split, KEY, labels, em); out = {}
    for c, (P, ids, ow, pu, sz) in prof.items():
        keep = sz >= MIN_SLICES
        if keep.any():
            out[c] = (P[keep], ow[keep], pu[keep])
    return out


def run(variant, split="test", limit=None):
    import torch
    from pyannote.audio import Pipeline
    p = Pipeline.from_pretrained(D.PIPELINE); p.to(torch.device("mps")); p.training = True
    em = M.Embed(EMB); thr = seed_threshold(); profs = clip_profiles(split, em, thr)
    print(f"seed threshold {thr:.2f}; clips with profiles {len(profs)} of {len(O.names(split))}", flush=True)
    out = D.OUT / variant / "free" / split; out.mkdir(parents=True, exist_ok=True); t0 = time.time()
    for ci, name in enumerate(O.names(split)[:limit]):
        if (out / f"{name}.json").exists():
            continue
        x, fs = sf.read(D.CLIPS / split / f"{name}.wav", dtype="float32")
        f = {"waveform": torch.from_numpy(x)[None], "sample_rate": fs}
        seg = p._segmentation(f)
        if variant == "profiles_oracleseg":
            seg = D.oracle_segmentation(seg, p._segmentation.model.receptive_field, D.true_activity(split, name))
        frames = p._segmentation.model.receptive_field
        binar = seg; count = p.speaker_count(binar, frames, warm_up=(0.0, 0.0))
        C, F, Lc = binar.data.shape; hard = np.full((C, Lc), -2, int)
        if ci in profs:
            P = profs[ci][0]; rel = np.array([frames[k].middle for k in range(F)])
            for c in range(C):
                start = binar.sliding_window[c].start; a = int(start * fs); win = x[a:a + int(10 * fs)]
                if len(win) < int(10 * fs):
                    win = np.pad(win, (0, int(10 * fs) - len(win)))
                act = np.nan_to_num(binar.data[c]) > 0.5; alone = act & (act.sum(1, keepdims=True) == 1)
                for j in range(Lc):
                    m = alone[:, j] if alone[:, j].sum() * (10 / F) >= 0.5 else act[:, j]
                    if m.sum() * (10 / F) < 0.2:
                        continue
                    idx = np.clip((rel[m] * fs).astype(int), 0, len(win) - 1)
                    hop = int(fs * 10 / F); audio = np.concatenate([win[i - hop // 2:i + hop // 2] for i in idx if i >= hop // 2])
                    e = em.one(audio); hard[c, j] = int(np.argmax(P @ e))
        if hard.max() < 0:                                   # no profile in this clip: empty output
            from pyannote.core import Annotation
            ann = Annotation()
        else:
            count.data = np.minimum(count.data, hard.max() + 1).astype(np.int8)
            disc = p.reconstruct(seg, hard, count)
            ann = p.to_annotation(disc, min_duration_on=0.0, min_duration_off=p.segmentation.min_duration_off)
        rec = dict(clip=name, variant=variant, setting="free", diarization=D.turns(ann), exclusive=[],
                   profiles=int(len(profs[ci][0])) if ci in profs else 0)
        json.dump(rec, open(out / f"{name}.json", "w"))
        if (ci + 1) % 10 == 0:
            print(f"{variant} {split}: {ci + 1} clips ({time.time() - t0:.0f}s)", flush=True)
    print(f"{variant} {split}: done ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "test")
