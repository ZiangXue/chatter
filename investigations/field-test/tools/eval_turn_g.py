"""Offline check of turn-taking G on the field recording, before porting it to the iPad engine.

S: Engine.swift replay of each hub session with the four enrollments (checks/replay, outputs in <field>/replay/).
Positional G: the live positional model (PositionsG) on the relabelled positions of the last 10 s.
Turn-taking G: the study's voice-pair model (OracleMatch.audio) on causal windows of the S output, fused with the
positional probability by likelihood ratio (as in baselines.OracleMatch). Groups: average linkage cut at 0.5.
Scored pair by pair against investigations/field-test/labels_g.json.

usage: eval_turn_g.py <field folder> <sessions folder> <pg_om.pkl> [min talk s] [swift]
"""
import json, pickle, sys, collections
from pathlib import Path
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

field, root = Path(sys.argv[1]), Path(sys.argv[2])
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parent / "synthetic-scenes"))
import baselines as B  # noqa
pg, om = pickle.load(open(sys.argv[3], "rb"))
MIN_TALK = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
USE_SWIFT = len(sys.argv) > 5 and sys.argv[5] == "swift"   # take P(same | audio) and the ratio from TurnTaking.swift (replay "turn")
diff = []   # seconds each person must speak in the long window for audio to count
labels = json.loads((HERE / "labels_g.json").read_text())
al = json.loads((field / "iphone8/alignment.json").read_text())["sessions"]
SESS = {"C": "20261206_163707", "D": "20261206_164355", "E": "20261206_164946"}
HZ, N = 10, 4
prior = om.prior

def turns_of(psegs):
    """Merge each person's per-step pieces into turns (gap <= 0.3 s)."""
    out = []
    for p in range(N):
        s = sorted((a, b) for w, a, b in psegs if int(w) == p)
        cur = None
        for a, b in s:
            if cur and a - cur[1] <= 0.3: cur[1] = max(cur[1], b)
            else:
                if cur: out.append([p, cur[0], cur[1]])
                cur = [a, b]
        if cur: out.append([p, cur[0], cur[1]])
    return np.array(out) if out else np.zeros((0, 3))

def causal_feats(A, seg, t, ctx=(10.0, 120.0), win=10.0, handover=1.5):
    """pair_audio_features with each window ending at t (same total length win + 2 ctx)."""
    T = A.shape[1]; F = []
    for cx in ctx:
        s0 = t - win - cx                      # so that s0 + win + cx = t
        f = B.pair_audio_features(A[:, :min(T, int(t * HZ))], [s0], seg[seg[:, 2] <= t], ctx=(cx,), win=win, handover=handover)
        F.append(f[:, :, 0])
    return np.concatenate(F, -1)

def partition(P):
    D = 1 - P; np.fill_diagonal(D, 0)
    return fcluster(linkage(squareform(np.clip(D, 0, 1), checks=False), "average"), 0.5, "distance")

res = {k: collections.defaultdict(lambda: [0, 0]) for k in ("positions", "turn-taking only", "positions + turn-taking")}
for take, sid in SESS.items():
    rp = json.loads((field / f"replay/{sid.split('_')[1]}.json").read_text())
    sw = None
    if "turn" in rp:
        sw = collections.defaultdict(dict)
        for t_, p_, q_, y_, r_ in rp["turn"]: sw[int(t_)][(int(p_), int(q_))] = (y_, r_)
    ev = [json.loads(l) for l in open(root / f"session_{sid}/events.jsonl")]
    start = json.loads((field / f"raw/ipad/session_{sid}/audio_hub.wav.json").read_text())["start_host"]
    lag = al[f"session_{sid}"]["lag_s"]
    dur = max([b for _, _, b in rp["psegs"]] + [1])
    T = int(dur * HZ) + 1; A = np.zeros((N, T), bool)
    for w, a, b in rp["psegs"]: A[int(w), int(a * HZ):int(b * HZ)] = True
    seg = B.voice_turns(turns_of(rp["psegs"]), om.min_turn)
    print(take, "speaking s per person:", (A.sum(1) / HZ).round(0), "turns >= 1 s:", np.bincount(seg[:, 0].astype(int), minlength=N) if len(seg) else 0)
    pos = [(e["host"] - start, {p[0]: p[1:3] for p in e["people"] if p[5]}) for e in ev if e.get("kind") == "pos_rx"]
    for t in range(12, int(dur)):
        tm = t - 1.0 + lag
        segs = [s for s in labels["segments"] if s["take"] == take and s["t0"] <= tm < s["t1"]]
        if not segs: continue
        # positional probability over the last 10 s
        W = [(tt, P) for tt, P in pos if t - 10 <= tt <= t]
        X = np.full((N, len(W), 2), np.nan)
        for k, (_, P) in enumerate(W):
            for pid, xy in P.items():
                if 1 <= pid <= N: X[pid - 1, k] = xy
        D = B.window_distance(X, [0.0]) if False else None
        with np.errstate(invalid="ignore", divide="ignore"):
            d = np.nanmean(np.linalg.norm(X[:, None] - X[None], axis=-1), -1) if len(W) else np.full((N, N), np.nan)
        Gp = np.full((N, N), prior)
        F = B.g_features(d[:, :, None], pg.fill).reshape(-1, 4)
        Pm = pg.model.predict(F).reshape(N, N); Pm = (Pm + Pm.T) / 2
        ok = ~np.isnan(d); Gp[ok] = Pm[ok]; np.fill_diagonal(Gp, 1)
        # turn-taking likelihood ratio
        Y = om.audio.predict(causal_feats(A, seg, t).reshape(-1, 18)).reshape(N, N)
        Y = np.clip((Y + Y.T) / 2, 1e-3, 1 - 1e-3); R = (Y / (1 - Y)) / (prior / (1 - prior))
        talk = A[:, max(0, int((t - 250) * HZ)):int(t * HZ)].sum(1) / HZ        # speech in the long (10 + 2x120 s) window
        quiet = np.minimum(talk[:, None], talk[None]) < MIN_TALK
        R[quiet] = 1.0; Y[quiet] = prior                                           # a near-silent person: audio abstains
        if sw is not None:
            for (p_, q_), (y_, r_) in sw.get(t, {}).items():
                if not quiet[p_, q_]: diff.append(abs(y_ - Y[p_, q_]))
            if USE_SWIFT:
                Y = np.full((N, N), prior); R = np.ones((N, N))
                for (p_, q_), (y_, r_) in sw.get(t, {}).items():
                    Y[p_, q_] = Y[q_, p_] = y_; R[p_, q_] = R[q_, p_] = r_
        g = np.clip(Gp, 1e-3, 1 - 1e-3); fused = g * R / (g * R + 1 - g); np.fill_diagonal(fused, 1)
        audio = Y.copy(); np.fill_diagonal(audio, 1)
        for name, P in (("positions", Gp), ("turn-taking only", audio), ("positions + turn-taking", fused)):
            lab = partition(P)
            for s in segs:
                for kind in ("together", "apart"):
                    for a, b in s[kind]:
                        r = res[name][kind]; r[1] += 1; r[0] += (lab[a - 1] == lab[b - 1]) == (kind == "together")
if diff: print(f"Swift vs Python P(same | audio): median |diff| {np.median(diff):.4f}, 95th pct {np.percentile(diff, 95):.4f}, n={len(diff)}")
print("\nconfusion matrices (pair-seconds; rows = truth, columns = predicted)")
for name, r in res.items():
    tog, apa = r["together"], r["apart"]; tp, fn, tn, fp = tog[0], tog[1] - tog[0], apa[0], apa[1] - apa[0]
    print(f"  {name}\n                    pred same  pred diff\n    truth same      {tp:9d}  {fn:9d}\n    truth diff      {fp:9d}  {tn:9d}"
          f"\n    when it says 'same' it is right {100*tp/max(1,tp+fp):.1f}%, when it says 'different' {100*tn/max(1,tn+fn):.1f}%")
for name, r in res.items():
    tog, apa = r["together"], r["apart"]
    print(f"{name:26s} together {100*tog[0]/tog[1]:5.1f}% ({tog[1]})  apart {100*apa[0]/apa[1]:5.1f}% ({apa[1]})  "
          f"balanced {50*(tog[0]/tog[1]+apa[0]/apa[1]):5.1f}%")
