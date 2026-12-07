"""One-off (2026-12-06): give the afternoon hub sessions the roster identities (Person k = id k).

Inputs: the rebuilt hub sessions (build_ipad_sessions.py output), roster/old_to_new.json (old tracker id -> roster id
per tick, roster_map.py) and the roster -> person map decided from the enrollment-time crops (local only): CANON below
maps each roster id to the person id k = enrollment index + 1.

Rewrites in each session's events.jsonl (previous version kept as events_before_relabel.jsonl):
  pos_rx people ids (old ids without a roster id at that tick are dropped), enroll track (= index + 1),
  step positions and groups (ids mapped with the latest pos_rx mapping).
Also writes iphone/identities.jsonl: per tracker tick, the person id of every detection (-1 = unassigned).

usage: relabel_sessions.py <field folder> <rebuilt sessions folder>
"""
import bisect, json, shutil, sys
from pathlib import Path

field, root = Path(sys.argv[1]), Path(sys.argv[2])
CANON = {2: 1, 3: 2, 4: 3, 1: 4}               # roster id -> person id (Person k = k)
TAKES = {"20261206_162706": "162642", "20261206_163707": "163707", "20261206_164355": "164355", "20261206_164946": "164946"}
maps = json.loads((field / "roster/old_to_new.json").read_text())
R = [json.loads(l) for l in open(field / "roster/afternoon_all.jsonl")]
offsets = {}; k = 0
for s in ["162642", "163707", "164355", "164946"]:
    offsets[s] = k; k += len(maps[s])

for ipad, iph in TAKES.items():
    d = root / f"session_{ipad}"
    ev_path = d / "events.jsonl"
    before = d / "events_before_relabel.jsonl"
    if not before.exists(): shutil.copyfile(ev_path, before)
    rows = maps[iph]; ts = [r[0] for r in rows]
    def mapping(t_sensor):
        i = bisect.bisect_right(ts, t_sensor + 1e-6) - 1
        if i < 0: return {}
        return {int(o): CANON[n] for o, n in rows[i][1].items() if n in CANON}
    out = []; cur = {}; stats = {"pos_rx": 0, "dropped": 0, "enroll": 0, "step": 0}
    for line in open(before):
        if not line.strip(): continue
        e = json.loads(line)
        kd = e.get("kind")
        if kd == "pos_rx":
            cur = mapping(e["t_sensor"]); seen = {}
            for p in e["people"]:
                n = cur.get(int(p[0]))
                if n is None: stats["dropped"] += 1; continue
                if n in seen and seen[n][5] and not p[5]: continue     # keep the visible one on a clash
                seen[n] = [n] + p[1:]
            e["people"] = sorted(seen.values(), key=lambda q: q[0]); stats["pos_rx"] += 1
        elif kd == "enroll":
            e["track_before_relabel"] = e.get("track"); e["track"] = e["index"] + 1; stats["enroll"] += 1
        elif kd == "step":
            if e.get("positions"): e["positions"] = [[cur[int(p[0])]] + p[1:] for p in e["positions"] if int(p[0]) in cur]
            if e.get("groups"): e["groups"] = [[cur[int(g[0])], g[1]] for g in e["groups"] if int(g[0]) in cur]
            stats["step"] += 1
        out.append(json.dumps(e))
    out.insert(0, json.dumps({"kind": "relabel", "host": json.loads(out[0]).get("host", 0),
                              "note": "track ids replaced by roster identities: Person k = id k (RosterTracker replay, 2026-12-06)"}))
    ev_path.write_text("\n".join(out) + "\n")
    # per-detection identities for analysis
    T = [json.loads(l) for l in open(field / f"raw/iphone/session_20261206_{iph}/tracks.jsonl")]
    with open(d / "iphone/identities.jsonl", "w") as f:
        for j, t in enumerate(T):
            r = R[offsets[iph] + j]
            f.write(json.dumps({"t": t["t"], "ids": [CANON.get(i, -1) if i > 0 else -1 for i in r["ids"]]}) + "\n")
    with open(d / "REPAIRED.txt", "a") as f:
        f.write("Identities: position ids replaced by fixed person ids (enrollment index k -> id k + 1) "
                "from the roster tracker replayed on the iPhone video; enrollments bound to those ids. "
                "Previous events: events_before_relabel.jsonl. Per-detection ids: iphone/identities.jsonl.\n")
    print(ipad, stats)
