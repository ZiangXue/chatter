"""Grid of video frames at given times with each detection boxed and labelled by person id (identities.jsonl).
Local viewing only (faces). Times are seconds from the start of the iPhone video.

usage: frame_grid.py <iphone session dir> <video> <identities.jsonl> <out.jpg> <cols> t1 t2 ...
"""
import json, subprocess, sys, bisect
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

sess, video, ident, out = map(Path, sys.argv[1:5]); cols = int(sys.argv[5]); times = [float(x) for x in sys.argv[6:]]
T = [json.loads(l) for l in open(sess / "tracks.jsonl")]; I = [json.loads(l) for l in open(ident)]
t0 = json.loads(open(sess / "pose.jsonl").readline())["t"]; ts = [t["t"] - t0 for t in T]
W, H = 1920, 1440; w, h = 640, 480
COL = {1: (255, 140, 0), 2: (0, 200, 255), 3: (255, 80, 180), 4: (160, 90, 255), -1: (128, 128, 128)}
font = ImageFont.load_default(size=26)
rows = (len(times) + cols - 1) // cols
grid = Image.new("RGB", (cols * w, rows * h), "black")
for k, tt in enumerate(times):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{tt:.3f}", "-i", str(video), "-frames:v", "1", "-f", "rawvideo",
                          "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
    if len(raw) < W * H * 3: continue
    im = Image.frombytes("RGB", (W, H), raw[:W * H * 3]).resize((w, h)); dr = ImageDraw.Draw(im)
    j = max(0, min(len(ts) - 1, bisect.bisect_left(ts, tt)))
    for d, i in zip(T[j]["dets"], I[j]["ids"]):
        x, y, bw, bh = d["box"]; c = COL.get(i, COL[-1])
        dr.rectangle([x * w, y * h, (x + bw) * w, (y + bh) * h], outline=c, width=3)
        if i > 0: dr.text((x * w + 4, y * h + 2), str(i), fill=c, font=font, stroke_width=2, stroke_fill="black")
    dr.text((8, 6), f"{tt:.0f}s", fill="yellow", font=font, stroke_width=2, stroke_fill="black")
    grid.paste(im, ((k % cols) * w, (k // cols) * h))
grid.save(out, quality=80); print("wrote", out)
