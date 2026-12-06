"""Random cases for checks/cluster/main.swift: AHC (cosine, average, cut), Hungarian, positional G. Writes
checks/ref/cluster_cases.json with scipy / live.groups answers; compare.py checks the Swift output against them."""
import json, sys
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parents[3] / "investigations" / "synthetic-scenes"), str(HERE.parents[2] / "live")]
import solo as O, groups as GR, synthlib as S
rng = np.random.default_rng(1); cases = dict(ahc=[], hung=[], g=[])
for _ in range(30):
    k = rng.integers(2, 6); C = rng.normal(size=(k, 16)); X = np.concatenate([C[rng.integers(0, k)] + 0.6 * rng.normal(size=16)[None] for _ in range(rng.integers(3, 40))])
    cases["ahc"].append(dict(X=X.tolist(), cut=0.75, lab=O.ahc(X, thr=0.75).tolist()))
for _ in range(30):
    Sm = rng.normal(size=(rng.integers(1, 5), rng.integers(1, 7))); r, c = linear_sum_assignment(-Sm)
    cases["hung"].append(dict(S=Sm.tolist(), total=float(Sm[r, c].sum())))
pg = GR.model()
for _ in range(30):
    pos = rng.uniform(0, 5, (rng.integers(2, 8), 2)); P, lab = GR.groups(pg, pos)
    cases["g"].append(dict(D=GR.distances(pos[:, None]).tolist(), P=P.tolist(), lab=lab.tolist()))
out = HERE.parent / "ref" / "cluster_cases.json"; json.dump(cases, open(out, "w")); print("wrote", out)
