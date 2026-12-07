"""Figures for the final report and slides (docs/figures/). Reads the local field data (not shared); the confusion
counts are the output of eval_turn_g.py (min talk 10 s, Swift turn-taking).

usage: make_figures.py <field folder> <relabelled sessions folder> <out dir>
"""
import json, sys, datetime as dt
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

field, root, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, GREY, INK, MUTED = "#2a6fb0", "#d9822b", "#9aa3ad", "#222831", "#5f6b76"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
SESS = {"C": "20261206_163707", "D": "20261206_164355", "E": "20261206_164946"}

# 1. confusion matrices (pair-seconds)
CM = {"Positions only (previous app)": [[544, 1432], [19, 871]],
      "Positions + turn-taking (current app)": [[1241, 735], [265, 625]]}
fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.9))
for ax, (title, m) in zip(axs, CM.items()):
    m = np.array(m, float); rows = m / m.sum(1, keepdims=True)
    ax.imshow(rows, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{int(m[i, j])}\n{100 * rows[i, j]:.0f}%", ha="center", va="center",
                    color="white" if rows[i, j] > 0.55 else INK, fontsize=12)
    ax.set_xticks([0, 1], ["predicted\nsame", "predicted\ndifferent"]); ax.set_yticks([0, 1], ["truly same", "truly different"])
    ax.set_title(title, fontsize=11, color=INK)
    for s in ax.spines.values(): s.set_visible(False)
fig.suptitle("Who is with whom, 13 labelled minutes, scored every second per pair", fontsize=11, color=MUTED)
fig.tight_layout(); fig.savefig(out / "g_confusion.png"); plt.close(fig)

# 2. pair distance while together vs apart
labels = json.loads((Path(__file__).resolve().parents[1] / "labels_g.json").read_text())
al = json.loads((field / "iphone8/alignment.json").read_text())["sessions"]
D = {}
for take, sid in SESS.items():
    start = json.loads((field / f"raw/ipad/session_{sid}/audio_hub.wav.json").read_text())["start_host"]; lag = al[f"session_{sid}"]["lag_s"]
    for l in open(root / f"session_{sid}/events.jsonl"):
        e = json.loads(l)
        if e.get("kind") != "pos_rx": continue
        tm = e["host"] - start + lag; P = {p[0]: np.array(p[1:3]) for p in e["people"] if p[5]}
        for s in labels["segments"]:
            if s["take"] == take and s["t0"] <= tm < s["t1"]:
                for kind in ("together", "apart"):
                    for a, b in s[kind]:
                        if a in P and b in P: D.setdefault((f"P{a}-P{b}", kind), []).append(float(np.linalg.norm(P[a] - P[b])))
pairs = ["P1-P2", "P1-P3", "P1-P4", "P3-P4"]
fig, ax = plt.subplots(figsize=(7.2, 3.6))
for k, p in enumerate(pairs):
    for off, kind, c in ((-0.17, "together", BLUE), (0.17, "apart", ORANGE)):
        v = np.array(D.get((p, kind), []))
        if not len(v): continue
        lo, med, hi = np.percentile(v, [10, 50, 90])
        ax.plot([k + off, k + off], [lo, hi], color=c, lw=2, solid_capstyle="round")
        ax.plot(k + off, med, "o", color=c, ms=8, mec="white", mew=2)
ax.set_xticks(range(len(pairs)), pairs); ax.set_xlim(-0.6, len(pairs) - 0.4); ax.set_ylabel("distance between the two (m)"); ax.set_ylim(0, 3)
ax.plot([], [], "o-", color=BLUE, label="same conversation"); ax.plot([], [], "o-", color=ORANGE, label="different conversations")
ax.legend(frameon=False, loc="upper right"); ax.grid(axis="y", color="#e6e9ec", lw=0.8); ax.set_axisbelow(True)
ax.set_title("Median and 10-90% range of the distance; P3-P4 were never apart", fontsize=10, color=MUTED)
fig.tight_layout(); fig.savefig(out / "g_distance.png"); plt.close(fig)

# 3. on-device step time (iPad, live)
ms_all, emb_all, seg_all, trace = [], [], [], None
for sid in ["20261206_162706", "20261206_163707", "20261206_164355", "20261206_164946"]:
    st = [json.loads(l) for l in open(field / f"raw/ipad/session_{sid}/events.jsonl") if '"step"' in l]
    st = [e for e in st if e.get("kind") == "step" and e.get("ms_step", 0) > 0]
    ms_all += [e["ms_step"] for e in st]; emb_all += [e["ms_emb"] for e in st]; seg_all += [e["ms_seg"] for e in st]
    if sid.endswith("163707"): trace = (np.array([e["t"] for e in st]), np.array([e["ms_seg"] for e in st]), np.array([e["ms_emb"] for e in st]))
ms_all = np.array(ms_all)
fig, axs = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [1, 1.6]})
ax = axs[0]
ax.hist(ms_all, bins=np.arange(0, 2600, 100), color=BLUE, edgecolor="white", lw=0.8)
ax.axvline(1000, color=MUTED, ls="--", lw=1); ax.text(1020, ax.get_ylim()[1] * 0.9, "1 s budget", color=MUTED, fontsize=9)
ax.set_xlabel("time for one step (ms; one step = 1 s of audio)"); ax.set_ylabel("steps")
ax.set_title(f"{len(ms_all)} live steps: median {np.median(ms_all):.0f} ms, p90 {np.percentile(ms_all, 90):.0f} ms", fontsize=10, color=MUTED)
ax = axs[1]; t, sg, em = trace; t = t - t[0]; sel = t <= 120
ax.bar(t[sel], sg[sel], width=0.8, color=GREY, label="segmentation")
ax.bar(t[sel], em[sel], bottom=sg[sel], width=0.8, color=BLUE, label="speaker embeddings")
ax.axhline(1000, color=MUTED, ls="--", lw=1)
ax.set_xlabel("seconds into take C"); ax.set_ylabel("ms per step"); ax.legend(frameon=False, loc="upper left", ncol=2)
ax.set_title("First 2 minutes of one take: slow steps every 3-5 s are all embedding time", fontsize=10, color=MUTED)
fig.tight_layout(); fig.savefig(out / "latency.png"); plt.close(fig)

# 4. battery and thermal state over the afternoon
def clock(meta_wall, host0, host):
    w = dt.datetime.fromisoformat(meta_wall.replace("Z", "+00:00")) - dt.timedelta(hours=8)
    return (w.hour * 60 + w.minute + w.second / 60) + (host - host0) / 60
def series(kind, sids):
    xs, bat, th = [], [], []
    for sid in sids:
        d = field / f"raw/{kind}/session_20261206_{sid}"
        meta = json.loads((d / "meta.json").read_text())
        ev = [json.loads(l) for l in open(d / "events.jsonl")]
        h0 = meta.get("host_start") or next(e["host"] for e in ev if e.get("kind") == "session_start")
        for e in ev:
            if e.get("kind") == "power": xs.append(clock(meta["wall_start"], h0, e["host"])); bat.append(100 * e["battery"]); th.append(e["thermal"])
    return np.array(xs), np.array(bat), np.array(th)
ip = series("ipad", ["162706", "163707", "164355", "164946"]); ph = series("iphone", ["162642", "163707", "164355", "164946"])
fig, axs = plt.subplots(2, 1, figsize=(8.4, 4.6), sharex=True, gridspec_kw={"height_ratios": [1.4, 1]})
ax = axs[0]
ax.plot(ip[0], ip[1], ".", color=BLUE, ms=4, label="iPad (hub: microphone + inference)")
ax.plot(ph[0], ph[1], ".", color=ORANGE, ms=4, label="iPhone (sensor: video, LiDAR, tracking)")
ax.set_ylabel("battery (%)"); ax.set_ylim(80, 101); ax.legend(frameon=False, loc="lower left", fontsize=9)
ax.set_title("Unplugged, 16:26-16:53; the OS reports battery in 5% steps", fontsize=10, color=MUTED)
ax = axs[1]
ax.step(ph[0], ph[2], where="post", color=ORANGE, lw=1.6, label="iPhone"); ax.step(ip[0], ip[2], where="post", color=BLUE, lw=1.6, label="iPad")
ax.set_yticks([0, 1, 2, 3], ["nominal", "fair", "serious", "critical"]); ax.set_ylim(-0.3, 3.3); ax.set_ylabel("thermal state")
ax.legend(frameon=False, loc="upper left", fontsize=9)
ticks = np.arange(16 * 60 + 25, 16 * 60 + 56, 5); ax.set_xticks(ticks, [f"{int(t // 60)}:{int(t % 60):02d}" for t in ticks]); ax.set_xlabel("local time, 2026-12-06")
for a in axs: a.grid(axis="y", color="#e6e9ec", lw=0.8); a.set_axisbelow(True)
fig.tight_layout(); fig.savefig(out / "power_thermal.png"); plt.close(fig)

# 5. architecture
fig, ax = plt.subplots(figsize=(11, 4.6)); ax.set_xlim(0, 110); ax.set_ylim(0, 46); ax.axis("off")
def box(x, y, w, h, title, body, c):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=c, ec="none", alpha=0.13))
    ax.text(x + 1.2, y + h - 2.2, title, fontsize=10.5, weight="bold", color=INK, va="top")
    ax.text(x + 1.2, y + h - 6.0, body, fontsize=9, color=INK, va="top", linespacing=1.35)
def arrow(x0, y0, x1, y1, label=""):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.3))
    if label: ax.text((x0 + x1) / 2, (y0 + y1) / 2 + 1.2, label, fontsize=8.5, color=MUTED, ha="center")
ax.text(1, 44.5, "iPhone 15 Pro Max (position sensor)", fontsize=10, color=ORANGE, weight="bold")
box(1, 24, 24, 18, "Camera + LiDAR", "ARKit world frame\nVision upper bodies\nLiDAR depth -> floor (x, z)", ORANGE)
box(1, 2, 24, 19, "Roster tracker", "fixed number of people\nposition + appearance\n(feature print) re-ID\n5 Hz, ids 1..N", ORANGE)
arrow(13, 24, 13, 21.5)
ax.text(36, 44.5, "iPad Pro M1 (hub, all inference on device)", fontsize=10, color=BLUE, weight="bold")
box(36, 24, 22, 18, "Microphone", "16 kHz mono\nenrollment: 5-30 s\nper person, bound to\na tracked id", BLUE)
box(62, 24, 23, 18, "S: who speaks", "segmentation (pyannote)\n+ WeSpeaker, Core ML\nenrolled people, and\nself-built voices", BLUE)
box(36, 2, 22, 19, "Positions", "last 10 s per id\npairwise distances\n-> positional odds", BLUE)
box(62, 2, 23, 19, "G: who with whom", "positional odds\nx turn-taking ratio\n(enrolled pairs)\n-> groups", BLUE)
box(89, 13, 20, 21, "Live graph", "dots at positions\nlit while speaking\nlines within groups\n+ recording, export,\nplayback", GREY)
arrow(25.5, 11, 35.5, 11); ax.text(30.5, 7.6, "Multipeer-\nConnectivity", fontsize=8.5, color=MUTED, ha="center", va="top")
arrow(58.5, 33, 61.5, 33); arrow(58.5, 11, 61.5, 11); arrow(73, 24, 73, 21.5, ""); ax.text(74, 22.2, "S", fontsize=9, color=MUTED)
arrow(85.5, 33, 88.5, 28); arrow(85.5, 11, 88.5, 18)
fig.tight_layout(); fig.savefig(out / "architecture.png"); plt.close(fig)
print("figures in", out)
