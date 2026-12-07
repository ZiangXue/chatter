"""Map the old iPhone tracker's ids to the roster ids, tick by tick, for the afternoon iPhone sessions.

roster/afternoon_all.jsonl is RosterTracker replayed over the four afternoon iPhone sessions in time order (one run, so ids
are consistent across takes). For each tracker tick, every visible old track is matched to the nearest detection
(< 0.4 m) and takes that detection's roster id; a held (not visible) old track keeps its last roster id.
Writes roster/old_to_new.json: {iphone session: [[t, {old id: roster id}], ...]}.
"""
import json
from pathlib import Path

SESS = ["162642", "163707", "164355", "164946"]
R = [json.loads(l) for l in open("roster/afternoon_all.jsonl")]
k = 0; out = {}
for s in SESS:
    T = [json.loads(l) for l in open(f"raw/iphone/session_20261206_{s}/tracks.jsonl")]
    last = {}; rows = []
    for t in T:
        r = R[k]; k += 1
        assert abs(r["t"] - t["t"]) < 1e-6
        cur = {}
        for p in t["people"]:
            if p["vis"]:
                best, bd = None, 0.4
                for d, i in zip(t["dets"], r["ids"]):
                    if d.get("x") is None or i < 0: continue
                    dd = ((d["x"] - p["x"]) ** 2 + (d["z"] - p["z"]) ** 2) ** 0.5
                    if dd < bd: bd, best = dd, i
                if best is not None: cur[p["id"]] = best
        used = set(cur.values())
        for p in t["people"]:
            if p["id"] not in cur and p["id"] in last and last[p["id"]] not in used:
                cur[p["id"]] = last[p["id"]]; used.add(cur[p["id"]])
        last.update(cur)
        rows.append([t["t"], cur])
    out[s] = rows
Path("roster/old_to_new.json").write_text(json.dumps(out))
print("ticks", {s: len(v) for s, v in out.items()})
