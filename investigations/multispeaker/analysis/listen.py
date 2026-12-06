"""Blind listening check for the voice groups (notebook 07).

    python listen.py --make     # (Claude/notebook side) cut the clips listed in listen_key.csv into WAV files
    python listen.py            # (you) play each clip and type who is talking; answers go to listen_answers.csv

Keys while listening: a = speaker A (black T-shirt, darker trousers), b = speaker B (navy hoodie),
2 = both talking, n = nobody / noise, ? = can't tell, r = replay, q = quit (progress is saved; rerun to continue).
Clips and answers live in ../data/analysis_cache/listen/ (not in git: they are voice recordings).
"""
import csv, subprocess, sys
import numpy as np
from scipy.io import wavfile
import common as C

DIR = C.CACHE / "listen"
KEY = DIR / "listen_key.csv"        # clip, t_start_s, t_end_s, device, (hidden) group, score
ANS = DIR / "listen_answers.csv"    # clip, answer
PAD = 0.25


def make():
    a = C.load_audio16()
    rows = list(csv.DictReader(open(KEY)))
    for r in rows:
        t0, t1 = float(r["t_start_s"]) - PAD, float(r["t_end_s"]) + PAD
        x = np.asarray(a[int(r["device"]), int(t0 * C.SR):int(t1 * C.SR)])
        x = x / (np.abs(x).max() + 1e-9) * 0.7
        ramp = np.linspace(0, 1, int(0.02 * C.SR))
        x[:len(ramp)] *= ramp; x[-len(ramp):] *= ramp[::-1]
        wavfile.write(DIR / f"{r['clip']}.wav", C.SR, (x * 32767).astype(np.int16))
    print(f"wrote {len(rows)} clips to {DIR}")


def play():
    clips = [r["clip"] for r in csv.DictReader(open(KEY))]
    done = {r["clip"]: r["answer"] for r in csv.DictReader(open(ANS))} if ANS.exists() else {}
    todo = [c for c in clips if c not in done]
    print(__doc__.split("Keys")[1].split("Clips")[0].strip().replace("while listening: ", "Keys: "))
    print(f"\n{len(done)} done, {len(todo)} to go.\n")
    for i, c in enumerate(todo):
        while True:
            subprocess.run(["afplay", str(DIR / f"{c}.wav")])
            k = input(f"[{len(done) + i + 1}/{len(clips)}] {c}: ").strip().lower()
            if k == "q":
                return
            if k in ("a", "b", "2", "n", "?"):
                break
        new = not ANS.exists()
        with open(ANS, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["clip", "answer"])
            w.writerow([c, k])
    print("All done. Thanks!")


if __name__ == "__main__":
    make() if "--make" in sys.argv else play()
