"""Score a live session against its key annotations, or replay a saved microphone session offline.

  python analyze.py <log id>                      score the logged run
  python analyze.py <log id> --replay '{"chan_norm": 1, "join_sim": 0.5}'
                                                  re-run the pipeline on the saved audio (<log id>.wav) with other
                                                  parameters (merged into the parameters of the logged run) and score it
Scoring uses only stretches where exactly one source was marked as speaking: for every voice (lane), how its speech
there splits over the sources (purity), and for every source, which voices its speech went to.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "investigations" / "synthetic-scenes"))
import synthlib as S  # noqa: E402

LOGS = S.DATA / "live_logs"
HZ = 10


def load(log_id):
    ev = [json.loads(line) for line in open(LOGS / f"{log_id}.jsonl")]
    ready = next(e for e in ev if e["type"] == "ready")
    marks, names, open_ = [], {}, {}
    for e in ev:
        if e["type"] == "mark":
            names[e["source"]] = e["name"]
            if e["on"]:
                open_[e["source"]] = e["t"]
            elif e["source"] in open_:
                marks.append((e["source"], open_.pop(e["source"]), e["t"]))
    end = max([e["t"] for e in ev if e["type"] == "tick"] + [0])
    marks += [(s, t, end) for s, t in open_.items()]
    return ev, ready, marks, names, end


def lanes_from_events(ev):
    """Voice segments with merges applied: list of (lane, start, end)."""
    segs = []
    for e in ev:
        if e["type"] != "tick":
            continue
        for mg in e.get("merges", []):
            segs = [(mg["into"] if l == mg["gone"] else l, a, b) for l, a, b in segs]
        segs += [tuple(s) for s in e["segs"]]
    return segs


def score(segs, marks, names, end):
    K = int(np.ceil(end * HZ)) + 1
    src = sorted(names); M = np.zeros((len(src), K), bool)
    for s, a, b in marks:
        M[src.index(s), int(a * HZ):int(np.ceil(b * HZ))] = True
    single = M.sum(0) == 1; who = M.argmax(0)
    on = defaultdict(lambda: np.zeros(K, bool))              # per voice: speaking frames (a frame counts once)
    for l, a, b in segs:
        on[l][int(a * HZ):min(K, int(np.ceil(b * HZ)))] = True
    tab = {l: np.bincount(who[v & single], minlength=len(src)) / HZ for l, v in on.items()}
    print("marked time with exactly one source: " + ", ".join(f"{names[s]} {(M[i] & single).sum() / HZ:.0f} s" for i, s in enumerate(src)))
    print(f"\n{'voice':>8} | " + " ".join(f"{names[s][:10]:>10}" for s in src) + " | purity")
    for l in sorted(tab):
        v = tab[l]
        if v.sum() < 0.5:
            continue
        print(f"{'unknown' if l < 0 else 'voice ' + str(l + 1):>8} | " + " ".join(f"{x:>9.1f}s" for x in v) + f" | {v.max() / v.sum():.2f} ({names[src[int(v.argmax())]]})")
    print("\nwhere each source's speech went (share of its detected speech):")
    for i, s in enumerate(src):
        col = {l: tab[l][i] for l in tab}; tot = sum(col.values())
        if tot > 0:
            print(f"  {names[s]:>10}: " + ", ".join(f"{'unknown' if l < 0 else 'voice ' + str(l + 1)} {v / tot:.0%}" for l, v in sorted(col.items(), key=lambda kv: -kv[1]) if v / tot >= 0.05))


def replay(log_id, params, ready):
    import soundfile as sf
    import engine as E
    x, _ = sf.read(LOGS / f"{log_id}.wav", dtype="float32")
    st = E.Stream(E.Models(), x); st.params.update(ready["params"]); st.params.update(params)
    ev, hop = [], ready.get("hop", 0.25)
    for i in range(1, int(len(x) / E.FS / hop) + 1):
        ev.append(dict(type="tick", **st.step_to(i * hop)))
    print("replayed with", st.params)
    return ev


if __name__ == "__main__":
    log_id = sys.argv[1]
    ev, ready, marks, names, end = load(log_id)
    if "--replay" in sys.argv:
        ev = replay(log_id, json.loads(sys.argv[sys.argv.index("--replay") + 1]), ready)
    if not marks:
        sys.exit("no annotations in this session (keys 1-4)")
    score(lanes_from_events(ev), marks, names, end)
