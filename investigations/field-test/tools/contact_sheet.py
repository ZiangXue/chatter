"""Contact sheet of roster identities: for each id, crops of its detections sampled evenly over the session.
Local check only (faces): the output stays in the gitignored data folder.

usage: contact_sheet.py <iphone session dir> <video> <roster.jsonl> <out.jpg> [per_id]
"""
import json, sys, subprocess
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

sess, video, roster, out = map(Path, sys.argv[1:5]); K = int(sys.argv[5]) if len(sys.argv) > 5 else 10
T = [json.loads(l) for l in open(sess / "tracks.jsonl")]
R = [json.loads(l) for l in open(roster)]
t0 = json.loads(open(sess / "pose.jsonl").readline())["t"]
by = {}
for k, (t, r) in enumerate(zip(T, R)):
    for d, i in zip(t["dets"], r["ids"]):
        if i > 0: by.setdefault(i, []).append((t["t"] - t0, d["box"]))
W, H = 1920, 1440; cw, ch = 150, 190
sheet = Image.new("RGB", (60 + K * cw, len(by) * ch), "white"); dr = ImageDraw.Draw(sheet)
for row, i in enumerate(sorted(by)):
    L = by[i]; picks = [L[int(j)] for j in np.linspace(0, len(L) - 1, K)]
    dr.text((5, row * ch + ch // 2), f"id {i}", fill="black")
    for col, (ts, b) in enumerate(picks):
        raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{ts:.3f}", "-i", str(video), "-frames:v", "1", "-f", "rawvideo",
                              "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
        if len(raw) < W * H * 3: continue
        im = Image.frombytes("RGB", (W, H), raw[:W * H * 3])
        x, y, w, h = b[0] * W, b[1] * H, b[2] * W, b[3] * H
        crop = im.crop((int(x), int(y), int(x + w), int(y + h))); crop.thumbnail((cw - 6, ch - 22))
        sheet.paste(crop, (60 + col * cw, row * ch + 2)); dr.text((60 + col * cw, row * ch + ch - 18), f"{ts:.0f}s", fill="black")
sheet.save(out, quality=85); print("wrote", out)
