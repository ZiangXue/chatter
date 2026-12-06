"""Reference for checks/engine/main.swift: run live/engine.py (defaults, 5 s enrollment, hop 1 s) on one 5 min test
recording and write the audio, the enrollment embeddings and the outputs to checks/ref/engine_*."""
import json, os, sys
from pathlib import Path
os.environ["PYANNOTE_METRICS_ENABLED"] = "0"
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parents[3] / "investigations" / "synthetic-scenes"), str(HERE.parents[2] / "live")]
import numpy as np, soundfile as sf
import app as AP, engine as E, synthlib as S
name = sys.argv[1] if len(sys.argv) > 1 else "cpp_long_0"
base = S.DATA / "long_clips" / "test" / name; ref = HERE.parent / "ref"
x, _ = sf.read(f"{base}.wav", dtype="float32"); A, tracks, meta = AP.truth(base)
AP.MODELS = models = E.Models(); st = E.Stream(models, x)
Emb = AP.enrollment(meta["voices"]); st.set_enrollment([chr(65 + i) for i in range(len(Emb))], Emb)
segs, psegs = [], []
for i in range(1, int(len(x) / E.FS) + 1):
    r = st.step_to(float(i)); segs += [list(s) for s in r["segs"]]; psegs += [list(s) for s in r["psegs"]]
x.astype("<f4").tofile(ref / f"engine_{name}.f32")
json.dump(dict(enroll=np.asarray(Emb).tolist(), segs=segs, psegs=psegs, out_end=st.out_done), open(ref / f"engine_{name}_py.json", "w"))
print("python done", len(segs), len(psegs), st.out_done)
