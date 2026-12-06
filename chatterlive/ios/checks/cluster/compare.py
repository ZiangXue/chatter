"""Compare checks/cluster/main.swift output with the scipy answers (partitions compared up to relabelling)."""
import json, sys
import numpy as np
from sklearn.metrics import adjusted_rand_score as ari
c = json.load(open(sys.argv[1])); s = json.load(open(sys.argv[2]))
same = lambda a, b: ari(a, b) == 1.0 or (len(set(a)) == len(a) and len(set(b)) == len(b))
print("ahc partitions identical:", sum(same(a["lab"], b) for a, b in zip(c["ahc"], s["ahc"])), "/", len(c["ahc"]))
print("hungarian totals equal:", sum(abs(a["total"] - b) < 1e-9 for a, b in zip(c["hung"], s["hung"])), "/", len(c["hung"]))
print("G max |P diff|:", max(np.abs(np.array(a["P"]) - np.array(b)).max() for a, b in zip(c["g"], s["gP"])),
      "; partitions identical:", sum(same(a["lab"], b) for a, b in zip(c["g"], s["glab"])), "/", len(c["g"]))
