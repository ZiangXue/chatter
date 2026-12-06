"""Generates the layered app icon (Icon Composer document ChatterLive/AppIcon.icon).
Layers, front to back: an asymmetric waveform overlay, five nodes on a slightly irregular pentagon (a group of 2 and a group of 3,
linked inside each group), purple background (a fill, not an image)."""
import json, math, pathlib
from PIL import Image, ImageDraw

OUT = pathlib.Path(__file__).parent / "ChatterLive" / "AppIcon.icon"
(OUT / "Assets").mkdir(parents=True, exist_ok=True)
S, K = 1024, 4                                   # canvas, supersampling


def canvas():
    im = Image.new("RGBA", (S * K, S * K), (0, 0, 0, 0))
    return im, ImageDraw.Draw(im)


def finish(im, name):
    im.resize((S, S), Image.LANCZOS).save(OUT / "Assets" / name)


# waveform: 11 rounded bars, speech-like envelope, solid white
im, d = canvas()
heights = [60, 170, 110, 280, 380, 220, 320, 130, 70]
bw, gap = 36, 22
x0 = (S - (len(heights) * bw + (len(heights) - 1) * gap)) / 2
for i, h in enumerate(heights):
    x = x0 + i * (bw + gap)
    d.rounded_rectangle([x * K, (S / 2 - h / 2) * K, (x + bw) * K, (S / 2 + h / 2) * K], radius=bw / 2 * K, fill=(255, 255, 255, 255))
finish(im, "wave.png")

# nodes: group A (2 people) above the wave, group B (3 people) below it; links inside each group
# five nodes on a regular pentagon (point up), each nudged a little off its ideal place
R, rot = 330, math.radians(3)
jit = [(8, -10), (-10, 12), (12, 10), (-8, -8), (10, 6)]
P = [(512 + R * math.cos(rot + math.radians(-90 + 72 * k)) + jit[k][0],
      512 + R * math.sin(rot + math.radians(-90 + 72 * k)) + jit[k][1]) for k in range(5)]
A = [P[0], P[1]]                 # group of 2: two neighbouring vertices
B = [P[2], P[3], P[4]]           # group of 3
im, d = canvas()
w = (255, 255, 255, 200)
def link(p, q): d.line([p[0] * K, p[1] * K, q[0] * K, q[1] * K], fill=w, width=22 * K)
link(*A)
link(B[0], B[1]); link(B[1], B[2])
for (x, y) in A + B:
    r = 54
    d.ellipse([(x - r) * K, (y - r) * K, (x + r) * K, (y + r) * K], fill=(255, 255, 255, 235))
finish(im, "nodes.png")

doc = {
    "fill": {"automatic-gradient": "srgb:0.43000,0.22000,0.86000,1.00000"},
    "groups": [
        {"layers": [{"image-name": "wave.png", "name": "wave", "glass": True}],
         "shadow": {"kind": "neutral", "opacity": 0.5}, "translucency": {"enabled": False, "value": 0.5}},
        {"layers": [{"image-name": "nodes.png", "name": "nodes", "glass": True}],
         "shadow": {"kind": "neutral", "opacity": 0.4}, "translucency": {"enabled": True, "value": 0.4}},
    ],
    "supported-platforms": {"squares": "shared"},
}
(OUT / "icon.json").write_text(json.dumps(doc, indent=2))
print("wrote", OUT)
