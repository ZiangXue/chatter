"""Rebuild an HEVC .mov that AVAssetWriter never finalized (no moov atom).

The broken file is ftyp + wide + mdat(size 0) followed by 4-byte length-prefixed NAL units.
The parameter sets (VPS/SPS/PPS) live in the moov, so they are taken from a finished
recording made by the same app with the same settings. Frames are written at a constant
frame rate (default 30 fps); the depth index keeps the real timestamps.

usage: recover_mov.py broken.mov reference.mov out.mp4 [fps]
"""
import subprocess, sys, tempfile
from pathlib import Path

broken, ref, out = map(Path, sys.argv[1:4])
fps = sys.argv[4] if len(sys.argv) > 4 else "30"

data = broken.read_bytes()
i = data.find(b"mdat") + 4
with tempfile.TemporaryDirectory() as td:
    ps = Path(td) / "ps.hevc"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(ref), "-c:v", "copy", "-bsf:v", "hevc_mp4toannexb",
                    "-frames:v", "1", "-f", "hevc", str(ps)], check=True)
    head = ps.read_bytes()
    # keep only the parameter-set NALs (types 32, 33, 34) of the reference's first frame
    keep, parts = [], head.split(b"\x00\x00\x00\x01")
    for p in parts:
        if p and ((p[0] >> 1) & 0x3F) in (32, 33, 34):
            keep.append(b"\x00\x00\x00\x01" + p.rstrip(b"\x00"))
    raw = Path(td) / "video.hevc"
    n = 0
    with open(raw, "wb") as f:
        f.write(b"".join(keep))
        while i + 4 <= len(data):
            ln = int.from_bytes(data[i:i + 4], "big")
            if ln == 0 or i + 4 + ln > len(data):
                break                                     # truncated tail
            f.write(b"\x00\x00\x00\x01" + data[i + 4:i + 4 + ln])
            i += 4 + ln
            n += 1
    print(f"{n} NAL units, stopped at byte {i} of {len(data)}")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-r", fps, "-i", str(raw), "-c:v", "copy", "-tag:v", "hvc1",
                    str(out)], check=True)
print("wrote", out)
