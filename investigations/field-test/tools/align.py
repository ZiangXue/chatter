"""Align iPad and iPhone recordings of one take.

Two independent estimates of the iPhone-clock minus iPad-clock offset:
  1. the clock-sync pings logged by the hub (sync events: t_send, t_recv on the iPad, t_sensor on the iPhone),
  2. the sync beacon the iPad plays, found by cross-correlation in the iPad and iPhone audio.
Prints both and where each beacon lands in each WAV.

usage: align.py <ipad session dir> <iphone session dir> <hub log .jsonl>
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.signal import fftconvolve

def wav(p):
    b = Path(p).read_bytes()
    return np.frombuffer(b[44:len(b) - (len(b) - 44) % 2], dtype="<i2").astype(np.float32) / 32768

def find(x, tpl, sr=16000):
    c = fftconvolve(x, tpl[::-1], mode="valid")
    env = np.abs(c)
    k = int(np.argmax(env))
    return k / sr, float(env[k] / (np.median(env) + 1e-9))

ipad, iph, hub = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
tpl = wav(ipad / "beacon_template.wav")
a_ipad = wav(ipad / "audio_hub.wav"); s_ipad = json.loads((ipad / "audio_hub.wav.json").read_text())["start_host"]
a_iph = wav(iph / "audio_sensor.wav"); s_iph = json.loads((iph / "audio_sensor.wav.json").read_text())["start_host"]

syncs = [json.loads(l) for l in open(hub) if '"sync"' in l]
syncs = [e for e in syncs if e.get("kind") == "sync" and "t_send" in e]
off = np.array([e["t_sensor"] - (e["t_send"] + e["t_recv"]) / 2 for e in syncs])
rtt = np.array([e["t_recv"] - e["t_send"] for e in syncs])
good = rtt <= np.percentile(rtt, 20)
print(f"pings: {len(syncs)}, offset (best 20% rtt) median {np.median(off[good]):.4f} s, spread {np.std(off[good])*1000:.1f} ms")
o_ping = float(np.median(off[good]))

beacons = [json.loads(l) for l in open(ipad / "events.jsonl") if '"beacon"' in l]
for b in beacons:
    t0 = b["host_before_play"]
    pred_ipad = t0 - s_ipad
    pred_iph = t0 + o_ping - s_iph
    w = 3.0
    def around(x, t):
        lo = max(0, int((t - w) * 16000)); hi = min(len(x), int((t + w + 1.2) * 16000))
        if hi - lo < len(tpl):
            return None
        k, snr = find(x[lo:hi], tpl)
        return lo / 16000 + k, snr
    fi, fp = around(a_ipad, pred_ipad), around(a_iph, pred_iph)
    print(f"beacon {b['tag']}: iPad wav predicted {pred_ipad:.3f} found {fi}; iPhone wav predicted {pred_iph:.3f} found {fp}")
    if fi and fp:
        o_beacon = (fp[0] + s_iph) - (fi[0] + s_ipad)
        print(f"   offset from beacon {o_beacon:.4f} s  (ping estimate {o_ping:.4f}, diff {1000*(o_beacon-o_ping):.1f} ms)")
