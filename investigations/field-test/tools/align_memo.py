"""Place an external long recording (the iPhone 8 voice memo) on the hub clock using the sync beacons.

1. Cross-correlate the whole memo with the beacon template and take the strongest peaks.
2. Match them to the hub's logged beacons (host_before_play) by their spacing: the offset that lines up the most beacons
   within 0.1 s wins. The memo's own start time stamp is not trusted (it was about 35 s off).
3. Fit memo_time = a * host + b on the matched beacons (gives drift).
4. For each session: lag such that memo_time = ipad_wav_time + lag, from the beacon found in the iPad WAV when possible.

usage: align_memo.py <field folder> <memo 16 kHz wav>   (writes <field>/iphone8/alignment.json)
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.signal import fftconvolve

field, memo_p = Path(sys.argv[1]), Path(sys.argv[2]); SR = 16000
def wav(p):
    b = Path(p).read_bytes(); return np.frombuffer(b[44:44 + (len(b) - 44) // 2 * 2], "<i2").astype(np.float32) / 32768
sessions = sorted((field / "raw/ipad").glob("session_20261206_16*"))
tpl = wav(sessions[0] / "beacon_template.wav")
memo = wav(memo_p)
c = np.abs(fftconvolve(memo, tpl[::-1], mode="valid")); med = np.median(c)
peaks = []
for i in np.argsort(c)[::-1]:
    if c[i] < 80 * med: break
    if all(abs(i - p) > 3 * SR for p in peaks): peaks.append(i)
pk = np.array(sorted(peaks)) / SR

beacons = []
for s in sessions:
    for l in open(s / "events.jsonl"):
        e = json.loads(l)
        if e.get("kind") == "beacon": beacons.append((s, e))
hosts = np.array([e["host_before_play"] for _, e in beacons])
best = (0, None)
for p in pk:
    for h in hosts:
        off = p - h
        n = sum(np.min(np.abs(pk - (hh + off))) < 0.1 for hh in hosts)
        if n > best[0]: best = (n, off)
off = best[1]
pairs = [(h, pk[np.argmin(np.abs(pk - (h + off)))]) for h in hosts if np.min(np.abs(pk - (h + off))) < 0.1]
H, P = np.array(pairs).T
a, b = np.polyfit(H, P, 1)
res = P - (a * H + b)
print(f"matched {len(pairs)}/{len(hosts)} beacons; drift {(a - 1) * 1e6:.1f} ppm; residual max {1000 * np.abs(res).max():.1f} ms")

out = {"memo": memo_p.name, "memo_time_from_hub_host": {"a": a, "b": b}, "sessions": {}}
for s in sessions:
    js = s / "audio_hub.wav.json"
    if not js.exists(): continue
    a_start = json.loads(js.read_text())["start_host"]
    x = wav(s / "audio_hub.wav"); lags = []
    for ss, e in beacons:
        if ss != s: continue
        t_pred = e["host_before_play"] - a_start
        lo, hi = int(max(0, t_pred - 1) * SR), int(min(len(x) / SR, t_pred + 3) * SR)
        if hi - lo < len(tpl): continue
        cc = np.abs(fftconvolve(x[lo:hi], tpl[::-1], mode="valid"))
        t_ipad = (lo + int(np.argmax(cc))) / SR
        lags.append(a * e["host_before_play"] + b - t_ipad)
    lag = float(np.median(lags)) if lags else float(a * a_start + b)   # fallback: clock only
    out["sessions"][s.name] = {"lag_s": round(lag, 4), "from": "beacon" if lags else "clock"}
    print(f"{s.name}: memo_time = ipad_wav_time + {lag:9.3f}  ({'beacon' if lags else 'clock'})")
(memo_p.parent / "alignment.json").write_text(json.dumps(out, indent=1))
