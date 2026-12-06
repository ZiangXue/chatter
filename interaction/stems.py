"""Per-person energy of the existing clips, by replaying the dataset generation of 01_synthesize_dataset.ipynb.

The generation is deterministic: one random generator per split, clips made in a fixed order. Replaying it with
a render() that also keeps every person's track gives each person's own signal inside the mixture. Only a 10 ms
energy envelope per person (and of the background noise) is saved; the replay is checked sample by sample
against the saved mixture, so the clips themselves are unchanged.

Output: data/stems/<split>/<clip>.npz with `power` (N, 12000) mean power per 10 ms of each person's track as it
appears in the mixture, `noise` (12000,), optionally `teacher` (N, 256) WeSpeaker embeddings of each person's
clean speech (with --teacher; zero rows for people with under 0.5 s of speech), and `max_err` (largest absolute difference between the replayed and
the saved mixture, in full-scale units; PCM_16 quantisation alone gives up to 1.5e-5).
Usage: python stems.py [--teacher] <split> [<split> ...]
"""
import json
import sys
import time

import numpy as np
import soundfile as sf

import synthlib as S
import amivoices as A

OUT = S.DATA / "stems"
SPLITS = {"train": dict(voices="train", span=(0.0, 0.65), per_start=2, seed=1000),
          "val": dict(voices="val", span=(0.65, 0.8), per_start=3, seed=3000),
          "test": dict(voices="test", span=(0.8, 1.0), per_start=3, seed=2000)}
HOP_STEPS = 5
SUB = S.FS // 100                       # 10 ms


def render_keep(duration, n_people, segs, readers, rng, cfg=S.RenderConfig()):
    """synthlib.render, unchanged in what it returns and in its use of rng, but also keeping each track."""
    n = int(duration * S.FS)
    mix = np.zeros(n, np.float32); tracks = np.zeros((n_people, n), np.float32)
    act = np.zeros((n_people, int(duration * S.LABEL_HZ)), np.float32)
    kept = []
    for p, s, e, kind, tid in segs:
        a, b = int(s * S.FS), min(int(e * S.FS), n)
        if b - a < S.FS // 20:
            continue
        x, fr = readers[p].take(b - a, kind)
        mix[a:b] += x; tracks[p, a:b] += x
        if fr is None:
            fr = S.activity_frames(x, S.LABEL_HZ, cfg.level_dbfs)
        k0 = int(round(s * S.LABEL_HZ)); k1 = min(k0 + len(fr), act.shape[1])
        act[p, k0:k1] = np.maximum(act[p, k0:k1], fr[: k1 - k0])
        kept.append((p, s, e, kind, tid))
    noise = S.pink_noise(n, rng) * 10 ** ((cfg.level_dbfs - cfg.snr_db) / 20)
    mix += noise
    peak = np.abs(mix).max(); g = 0.99 / peak if peak > 0.99 else 1.0
    mix *= g
    render_keep.last = (tracks * g, noise * g, mix)
    return mix, act, kept, [r.uses for r in readers]


def power10(x):
    m = x.shape[-1] // SUB
    return (x[..., :m * SUB].reshape(*x.shape[:-1], m, SUB) ** 2).mean(-1)


def teacher_embeddings(tracks, model, gate_db=-55.0):
    """Teacher target per person: WeSpeaker embedding of the person's own clean track, keeping only the 10 ms
    frames where the track is above gate_db dBFS (their speech, without the long silences between turns)."""
    import torch
    out = np.zeros((len(tracks), 256), np.float32)
    for p, x in enumerate(tracks):
        m = len(x) // SUB; fr = x[:m * SUB].reshape(m, SUB)
        on = 10 * np.log10((fr ** 2).mean(1) + 1e-12) > gate_db
        if on.sum() < 50:                                   # under 0.5 s of speech: no target
            continue
        with torch.no_grad():
            e = model(torch.from_numpy(fr[on].reshape(-1))[None, None].to(next(model.parameters()).device)).cpu().numpy()[0]
        out[p] = e / (np.linalg.norm(e) + 1e-9)
    return out


def replay(split, keep_audio=(), teacher=None):
    """Replay one split; save energy envelopes (and teacher embeddings if a model is given); return the largest
    mismatch with the saved mixtures."""
    cfg = SPLITS[split]; st = S.fit_ami(); scenes = {n: S.load_scene(n) for n in S.SCENES}
    pos10 = {n: S.positions_10hz(sc) for n, sc in scenes.items()}
    pool = json.load(open(A.AMI / "pool.json"))["split"]
    src = A.AmiSource(pool[cfg["voices"]], f"ami/{cfg['voices']}"); rng = np.random.default_rng(cfg["seed"])
    rules = S.ClipRules(); d = OUT / split; d.mkdir(parents=True, exist_ok=True)
    orig = S.render; S.render = render_keep
    worst, count, t0 = 0.0, 0, time.time()
    try:
        for n, sc in scenes.items():
            lo, hi = cfg["span"][0] * sc.duration, cfg["span"][1] * sc.duration
            for k0 in range(0, len(sc.t), HOP_STEPS):
                if not (sc.t[k0] >= lo and sc.t[k0] + rules.duration <= hi):
                    continue
                seen = set()
                for r in range(cfg["per_start"]):
                    c = S.make_clip(sc, pos10[n], k0, rng, st, src, rules)
                    if c is None or tuple(sorted(c["meta"]["people"])) in seen:
                        continue
                    seen.add(tuple(sorted(c["meta"]["people"])))
                    name = f"{n}_{k0:03d}_{r}"
                    tracks, noise, mix = render_keep.last
                    saved, _ = sf.read(S.OUT / split / f"{name}.wav", dtype="float32")
                    err = float(np.abs(saved - np.clip(mix, -1, 1)).max()); worst = max(worst, err); count += 1
                    extra = {} if teacher is None else {"teacher": teacher_embeddings(tracks, teacher)}
                    np.savez_compressed(d / f"{name}.npz", power=power10(tracks).astype(np.float32),
                                        noise=power10(noise).astype(np.float32), max_err=err, **extra)
                    if name in keep_audio:
                        sf.write(d / f"{name}_tracks.wav", tracks.T, S.FS, subtype="FLOAT")
                    if count % 20 == 0:
                        print(f"{split}: {count} clips, worst mismatch so far {worst:.2e} ({time.time() - t0:.0f}s)", flush=True)
    finally:
        S.render = orig
    print(f"{split}: {count} clips replayed, worst mismatch {worst:.2e} ({time.time() - t0:.0f}s)", flush=True)
    return worst


if __name__ == "__main__":
    model = None
    if "--teacher" in sys.argv:
        import os, torch
        os.environ["PYANNOTE_METRICS_ENABLED"] = "0"
        from pyannote.audio import Model
        model = Model.from_pretrained("pyannote/wespeaker-voxceleb-resnet34-LM").eval().to(torch.device("mps"))
    for sp in [a for a in sys.argv[1:] if not a.startswith("--")]:
        replay(sp, teacher=model)
