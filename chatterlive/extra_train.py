"""Extra training data for the short-unit student (notebook 07): more voices, same scenes and mixing.

Clips are generated exactly like the train split of 01_synthesize_dataset.ipynb (same SALSA training span, rules
and mixing), with a new random seed and another voice source:
  ami     all 90 speakers of the AMI training pool (the original train clips happen to use 59 of them)
  libri   LibriSpeech dev-clean + test-clean (80 read-speech speakers; no overlap with any AMI voice)
Nothing of a clip is kept except what training needs: the 200 ms mixture slices above -50 dBFS with SIR >= 5 dB,
their owner, and the teacher embedding (WeSpeaker on clean speech) of every person.
Output: data/student_extra/<source>/<clip>.npz (X float16 (n, 3200), owner, teacher (N, 256), voices).
Usage: python extra_train.py ami libri
"""
import os
os.environ["PYANNOTE_METRICS_ENABLED"] = "0"
import json
import sys
import time

import numpy as np

import amivoices as A
import stems as ST
import synthlib as S

OUT = S.DATA / "student_extra"
SEEDS = {"ami": 5000, "libri": 6000}
N = 3200


class MultiSource:
    """Voice source drawing from several LibriSpeech splits."""
    def __init__(self, splits):
        self.parts = [S.LibriSource(s) for s in splits]; self.name = "librispeech/" + "+".join(splits)
        self.pool = [v for p in self.parts for v in p.pool]

    def pick(self, n, rng):
        vs = [self.pool[i] for i in rng.choice(len(self.pool), size=n, replace=False)]
        return [S.VoiceReader(v, rng) for v in vs], [v.speaker for v in vs], [v.sex for v in vs]


def slices(mix, tracks):
    K = len(mix) // N; P = (tracks[:, :K * N].reshape(len(tracks), K, N) ** 2).sum(2)
    own = P.argmax(0); top = P.max(0); sir = 10 * np.log10(top / (P.sum(0) - top + 1e-12) + 1e-12)
    seg = mix[:K * N].reshape(K, N); db = 10 * np.log10((seg ** 2).mean(1) + 1e-12)
    keep = np.where((db >= -50.0) & (sir >= 5.0))[0]
    return seg[keep].astype(np.float16), own[keep]


def generate(source_name, model):
    cfg = dict(span=(0.0, 0.65), per_start=2); rng = np.random.default_rng(SEEDS[source_name])
    if source_name == "ami":
        pool = json.load(open(A.AMI / "pool.json"))["split"]; src = A.AmiSource(pool["train"], "ami/train")
    else:
        src = MultiSource(["dev-clean", "test-clean"])
    st = S.fit_ami(); scenes = {n: S.load_scene(n) for n in S.SCENES}; pos10 = {n: S.positions_10hz(sc) for n, sc in scenes.items()}
    rules = S.ClipRules(); d = OUT / source_name; d.mkdir(parents=True, exist_ok=True)
    orig = S.render; S.render = ST.render_keep; count, t0 = 0, time.time(); voices = set()
    try:
        for n, sc in scenes.items():
            lo, hi = cfg["span"][0] * sc.duration, cfg["span"][1] * sc.duration
            for k0 in range(0, len(sc.t), ST.HOP_STEPS):
                if not (sc.t[k0] >= lo and sc.t[k0] + rules.duration <= hi):
                    continue
                for r in range(cfg["per_start"]):
                    c = S.make_clip(sc, pos10[n], k0, rng, st, src, rules)
                    if c is None:
                        continue
                    tracks, noise, mix = ST.render_keep.last
                    X, own = slices(np.clip(mix, -1, 1), tracks)
                    T = ST.teacher_embeddings(tracks, model); ok = np.abs(T[own]).sum(1) > 0
                    np.savez(d / f"{n}_{k0:03d}_{r}.npz", X=X[ok], owner=own[ok], teacher=T, voices=np.array(c["meta"]["voices"]))
                    voices.update(c["meta"]["voices"]); count += 1
                    if count % 50 == 0:
                        print(f"{source_name}: {count} clips, {len(voices)} voices ({time.time() - t0:.0f}s)", flush=True)
    finally:
        S.render = orig
    print(f"{source_name}: {count} clips, {len(voices)} distinct voices ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    import torch
    from pyannote.audio import Model
    model = Model.from_pretrained("pyannote/wespeaker-voxceleb-resnet34-LM").eval().to(torch.device("mps"))
    for s in sys.argv[1:]:
        generate(s, model)
