"""Long continuous recordings for online voice profiles (notebook 07).

Same scenes, turn-taking and mixing as the dataset of 01_synthesize_dataset.ipynb, but one recording spans the
whole held-out SALSA time span instead of 2 min, with the same people and the same voice per person throughout:
  test  voices of the AMI test pool, starting at the beginning of the test span (80% of each session), 300 s
  val   voices of the AMI val pool, starting at the beginning of the val span (65%), 210 s
Up to PER_SCENE recordings per scene with different sets of people; a person's conversation may change over time.
Output per recording in data/long_clips/<split>/: <name>.wav, <name>.npz (activity, positions, segments,
track_steps, power = per-person 10 ms power from their own track), <name>.json (metadata).
Usage: python longclips.py val test
"""
import json
import sys
import time

import numpy as np
import soundfile as sf

import amivoices as A
import stems as ST
import synthlib as S

OUT = S.DATA / "long_clips"
CFG = {"test": dict(voices="test", start=0.8, duration=300.0, seed=7000),
       "val": dict(voices="val", start=0.65, duration=210.0, seed=7100)}
PER_SCENE = 8


def generate(split):
    cfg = CFG[split]; rng = np.random.default_rng(cfg["seed"])
    pool = json.load(open(A.AMI / "pool.json"))["split"]; src = A.AmiSource(pool[cfg["voices"]], f"ami/{cfg['voices']}")
    st = S.fit_ami(); scenes = {n: S.load_scene(n) for n in S.SCENES}; pos10 = {n: S.positions_10hz(sc) for n, sc in scenes.items()}
    rules = S.ClipRules(duration=cfg["duration"], min_conv_frac=0.5, tries=80)
    d = OUT / split; d.mkdir(parents=True, exist_ok=True); orig = S.render; S.render = ST.render_keep; t0 = time.time(); count = 0
    try:
        for n, sc in scenes.items():
            k0 = int(np.searchsorted(sc.t, cfg["start"] * sc.duration)); seen = set()
            for r in range(PER_SCENE * 3):
                if len(seen) >= PER_SCENE:
                    break
                c = S.make_clip(sc, pos10[n], k0, rng, st, src, rules)
                if c is None or tuple(sorted(c["meta"]["people"])) in seen:
                    continue
                seen.add(tuple(sorted(c["meta"]["people"]))); name = f"{n}_long_{len(seen) - 1}"
                tracks, noise, mix = ST.render_keep.last
                sf.write(d / f"{name}.wav", c["audio"], S.FS, subtype="PCM_16")
                np.savez_compressed(d / f"{name}.npz", activity=c["activity"], positions=c["positions"], segments=c["segments"],
                                    track_steps=c["track_steps"], power=ST.power10(tracks).astype(np.float32))
                json.dump(c["meta"], open(d / f"{name}.json", "w")); count += 1
                print(f"{split}: {name} ({c['meta']['n']} people, groups {c['meta']['groups_at_start']}) ({time.time() - t0:.0f}s)", flush=True)
    finally:
        S.render = orig
    print(f"{split}: {count} recordings of {cfg['duration']:.0f} s", flush=True)


if __name__ == "__main__":
    for sp in sys.argv[1:]:
        generate(sp)
