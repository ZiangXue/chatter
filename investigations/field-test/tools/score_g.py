"""Score the hub's live G output (step events, relabelled to person ids) against labels_g.json, pair by pair.

A pair counts at a step when the label scores it and both persons appear in that step's groups; a person missing from
the output (no position) is reported as coverage, not as an error.
usage: score_g.py <field folder> <sessions folder with relabelled events> <labels_g.json>
"""
import json, sys, collections
from pathlib import Path

field, root, labels = Path(sys.argv[1]), Path(sys.argv[2]), json.loads(Path(sys.argv[3]).read_text())
al = json.loads((field / "iphone8/alignment.json").read_text())["sessions"]
SESS = {"C": "20261206_163707", "D": "20261206_164355", "E": "20261206_164946"}
res = collections.defaultdict(lambda: [0, 0, 0])     # key -> [correct, scored, missing]
for take, sid in SESS.items():
    d = root / f"session_{sid}"
    start = json.loads((field / f"raw/ipad/session_{sid}/audio_hub.wav.json").read_text())["start_host"]
    lag = al[f"session_{sid}"]["lag_s"]
    segs = [s for s in labels["segments"] if s["take"] == take]
    for l in open(d / "events.jsonl"):
        e = json.loads(l)
        if e.get("kind") != "step": continue
        tm = e["host"] - start - 1.0 + lag            # step output covers the second before host; memo time
        g = {int(a): b for a, b in e.get("groups") or []}
        for s in segs:
            if not s["t0"] <= tm < s["t1"]: continue
            for kind in ("together", "apart"):
                for a, b in s[kind]:
                    key = (take, kind, f"{a}-{b}")
                    if a in g and b in g:
                        res[key][1] += 1; res[key][0] += (g[a] == g[b]) == (kind == "together")
                    else:
                        res[key][2] += 1
tot = collections.defaultdict(lambda: [0, 0, 0])
for (take, kind, pair), (c, n, m) in sorted(res.items()):
    print(f"{take} {kind:8s} {pair}: correct {c:3d}/{n:3d} ({100*c/max(n,1):5.1f}%)  missing {m}")
    for k in (kind, "all"): tot[k][0] += c; tot[k][1] += n; tot[k][2] += m
for k, (c, n, m) in tot.items(): print(f"TOTAL {k:8s}: {c}/{n} = {100*c/max(n,1):.1f}%   (pair-steps without a position: {m})")
