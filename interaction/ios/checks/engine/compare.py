"""Frame-level (100 ms) agreement of the Swift and Python engines: enrolled-person labels directly; voice lanes up to
relabelling (best one-to-one lane mapping)."""
import json, sys
import numpy as np
from scipy.optimize import linear_sum_assignment
ref, name = sys.argv[1], sys.argv[2]
p = json.load(open(f"{ref}/engine_{name}_py.json")); s = json.load(open(f"{ref}/engine_{name}_swift.json"))
T = int(min(p["out_end"], s["out_end"]) * 10)
def grid(segs, n):
    G = np.zeros((n, T), bool)
    for w, a, b in segs:
        if w >= 0: G[int(w), int(round(a * 10)):int(round(b * 10))] = True
    return G
ne = len(p["enroll"]); P, Q = grid(p["psegs"], ne), grid(s["psegs"], ne)
print(f"enrolled people: frames with identical person sets {np.mean((P == Q).all(0)):.4f}; per person-frame {np.mean(P == Q):.4f}; lit py {P.sum()} swift {Q.sum()}")
nl = int(max([w for w, *_ in p["segs"] + s["segs"]] + [0])) + 1
P, Q = grid(p["segs"], nl), grid(s["segs"], nl)
C = (P[:, None] & Q[None]).sum(-1); r, c = linear_sum_assignment(-C)
Qm = np.zeros_like(P); Qm[r] = Q[c]
print(f"voices: py {len(set(int(w) for w, *_ in p['segs'] if w >= 0))} swift {len(set(int(w) for w, *_ in s['segs'] if w >= 0))}; frames identical after lane mapping {np.mean((P == Qm).all(0)):.4f}")
