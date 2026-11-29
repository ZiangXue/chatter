"""Simulation of the multispeaker hallway with pyroomacoustics.

Pieces
  * Hall        geometry and acoustics of the hallway (shoebox), the four devices, talker directivity
  * RIRs        room impulse responses from a talker (position + facing) to the four devices, cached on a grid
  * voices      synthetic talkers (glottal pulses + formants + fricatives), no recorded speech needed
  * timelines   who talks when: turn-taking inside a conversation group
  * render      4-channel audio = talkers convolved with RIRs + real background noise from the hallway recording
  * features    exactly the features of multispeaker/analysis (mel frames, speech detector, speech-gated relative
                band levels), applied identically to real and simulated audio
  * models      ridge / kNN / MLP and time-block cross-validation (copied from multispeaker/analysis/common.py)

Coordinates: the floor frame of the real session (multispeaker/hallway/devices.json): X across the hall from the left
wall (0 .. 3.04 m), Y along the hall (the near devices at Y = 0, the far ones at Y = 5.41 m). The simulated corridor
extends `y_before` metres behind Y = 0 and ends at Y = length - y_before.

Real data are read from ../multispeaker (read-only). Caches go to ./cache (not in git).
"""
from dataclasses import dataclass, asdict
from pathlib import Path
import csv
import hashlib
import json

import numpy as np
import torch
import pyroomacoustics as pra
from pyroomacoustics.directivities import CardioidFamily, DirectionVector
from scipy.io import wavfile
from scipy.signal import butter, lfilter, oaconvolve, resample_poly, sosfilt, sosfiltfilt

ROOT = Path(__file__).resolve().parent
REAL = ROOT.parent / "multispeaker"
CACHE = ROOT / "cache"
CACHE.mkdir(exist_ok=True)

SR, NFFT, HOP = 16000, 512, 160
FPS = SR // HOP
N_MELS, FMIN, FMAX = 40, 80.0, 7600.0
DEVICES = ["iphone8", "ipad", "Macbook", "iphoneair"]
DEV_XY = np.array([json.load(open(REAL / "hallway/devices.json"))["positions_m"][c] for c in DEVICES])
HALL_W = 3.0353
DEV_SPAN = 5.41


# ================================================================ hall model
@dataclass(frozen=True)
class Hall:
    length: float = 10.0          # total corridor length, m
    y_before: float = 2.0         # how far the corridor extends behind the near devices (Y < 0), m
    height: float = 2.7           # ceiling, m
    rt60: float = 0.7             # target reverberation time, s (measured from the claps: 0.65-0.9 s above 1 kHz)
    dev_z: float = 0.3            # device height, m
    mouth_z: float = 1.5          # mouth height, m
    p_dir: float = 0.75           # talker directivity, cardioid family: gain p + (1-p) cos(angle); 1 = omni
    max_order: int = 40           # image-source order
    width: float = HALL_W
    open_ends: bool = False       # the two ends of the corridor open (modelled as fully absorbing end walls)

    def key(self):
        d = asdict(self)
        if not d["open_ends"]:
            d.pop("open_ends")                                   # keeps the cache keys of older configurations
        return hashlib.md5(json.dumps(d, sort_keys=True).encode()).hexdigest()[:10]

    def room(self, e):
        """A pyroomacoustics ShoeBox with absorption e on the walls (end walls fully absorbing if open_ends)."""
        if self.open_ends:
            m = pra.make_materials(east=e, west=e, floor=e, ceiling=e, north=0.99, south=0.99)
        else:
            m = pra.Material(e)
        return pra.ShoeBox([self.width, self.length, self.height], fs=SR, materials=m, max_order=self.max_order,
                           air_absorption=True)

    def mics(self):
        xy = DEV_XY.copy()
        xy[:, 0] = np.clip(xy[:, 0], 0.05, self.width - 0.05)
        return np.stack([xy[:, 0], xy[:, 1] + self.y_before, np.full(4, self.dev_z)])   # (3, 4) room coordinates

    def y_range(self):
        """Usable floor range in the floor frame (Y)."""
        return -self.y_before + 0.2, self.length - self.y_before - 0.2


_ABS = {}


def absorption(hall):
    """Uniform wall absorption so that the simulated RT60 (measured on the RIRs) equals hall.rt60. Bisection, cached."""
    k = (hall.width, hall.length, hall.height, hall.rt60, hall.max_order) + (("open",) if hall.open_ends else ())
    if k in _ABS:
        return _ABS[k]
    p = CACHE / "absorption.json"
    tab = json.load(open(p)) if p.exists() else {}
    if str(k) in tab:
        _ABS[k] = tab[str(k)]
        return _ABS[k]
    srcs = [(1.5, 0.5 * hall.length, hall.mouth_z), (0.8, 0.3 * hall.length, hall.mouth_z), (2.3, 0.7 * hall.length, hall.mouth_z)]
    lo, hi = 0.01, 0.95
    for _ in range(14):
        e = 0.5 * (lo + hi)
        room = hall.room(e)
        for s in srcs:
            room.add_source(list(s))
        room.add_microphone_array(hall.mics())
        room.compute_rir()
        rt = float(np.mean(room.measure_rt60()))
        lo, hi = (e, hi) if rt > hall.rt60 else (lo, e)
    _ABS[k] = 0.5 * (lo + hi)
    tab[str(k)] = _ABS[k]
    json.dump(tab, open(p, "w"), indent=1)
    return _ABS[k]


# ================================================================ room impulse responses
GRID_XY = 0.1        # m
GRID_FACE = 30       # degrees


class RIRBank:
    """RIRs from a talker at floor (x, y) facing `face` degrees (0 = +X, 90 = +Y) to the 4 devices.
    Positions are snapped to a 10 cm grid and facings to 30 degree steps, so moving talkers reuse RIRs.
    Cached on disk per hall (float16)."""

    def __init__(self, hall, tmax=None):
        self.hall = hall
        self.e = absorption(hall)
        self.n = int(SR * (tmax if tmax is not None else min(1.2 * hall.rt60, 1.2)))
        self.path = CACHE / f"rirs_{hall.key()}.npz"
        self.d = {}
        if self.path.exists():
            z = np.load(self.path)
            self.d = {tuple(k): v for k, v in zip(z["keys"], z["vals"])}
        self.dirty = False

    def snap(self, x, y, face):
        lo, hi = self.hall.y_range()
        x = np.clip(x, 0.2, self.hall.width - 0.2)
        y = np.clip(y, lo, hi)
        fk = 0 if self.hall.p_dir >= 1 else int(np.round(face / GRID_FACE)) % (360 // GRID_FACE)
        return int(np.round(x / GRID_XY)), int(np.round(y / GRID_XY)), fk

    def compute(self, keys):
        """Compute missing RIRs for a list of snapped keys, 20 sources per room build."""
        todo = [k for k in dict.fromkeys(keys) if k not in self.d]
        h = self.hall
        for s in range(0, len(todo), 20):
            room = h.room(self.e)
            for (ix, iy, fk) in todo[s:s + 20]:
                d = None
                if h.p_dir < 1:
                    d = CardioidFamily(orientation=DirectionVector(azimuth=fk * GRID_FACE, colatitude=90, degrees=True),
                                       p=h.p_dir)
                room.add_source([ix * GRID_XY, iy * GRID_XY + h.y_before, h.mouth_z], directivity=d)
            room.add_microphone_array(h.mics())
            room.compute_rir()
            for j, k in enumerate(todo[s:s + 20]):
                r = np.zeros((4, self.n), np.float32)
                for m in range(4):
                    v = room.rir[m][j][:self.n]
                    r[m, :len(v)] = v
                self.d[k] = r
        if todo:
            self.dirty = True

    def get(self, x, y, face):
        k = self.snap(x, y, face)
        if k not in self.d:
            self.compute([k])
        return self.d[k].astype(np.float32)

    def save(self):
        if self.dirty:
            ks = list(self.d)
            np.savez(self.path, keys=np.array(ks), vals=np.stack([self.d[k].astype(np.float16) for k in ks]))
            self.dirty = False


def facing(xy_from, xy_to):
    d = np.asarray(xy_to) - np.asarray(xy_from)
    return float(np.degrees(np.arctan2(d[1], d[0])) % 360)


# ================================================================ synthetic voices
VOWELS = np.array([(730, 1090, 2440), (270, 2290, 3010), (300, 870, 2240), (530, 1840, 2480), (570, 840, 2410),
                   (660, 1720, 2410), (490, 1350, 1690), (440, 1020, 2240)], float)   # adult male formants (Hz)
_FRIC = butter(4, [2500, 7000], "bandpass", fs=SR, output="sos")
_GLOT_A = np.poly([0.96, 0.96])          # glottal pulse low-pass (-12 dB/oct above ~100 Hz)


def make_voice(rng, sex=None):
    """A random talker: pitch, vocal-tract scale, speaking rate, loudness."""
    sex = sex or rng.choice(["m", "f"])
    return dict(sex=sex,
                f0=float(rng.uniform(95, 135) if sex == "m" else rng.uniform(175, 235)),
                fscale=float(rng.uniform(0.95, 1.05) if sex == "m" else rng.uniform(1.1, 1.2)),
                rate=float(rng.uniform(4.0, 5.5)),                # syllables per second
                level_db=float(rng.normal(0, 2)),
                breath=float(rng.uniform(0.02, 0.06)))


def _resonate(x, f, bw):
    r = np.exp(-np.pi * bw / SR)
    return lfilter([1 - r], [1, -2 * r * np.cos(2 * np.pi * f / SR), r * r], x)


def _syllable(v, n, f0_start, f0_end, rng):
    """One syllable: optional fricative onset + voiced vowel with formants."""
    f0 = np.linspace(f0_start, f0_end, n) * (1 + 0.01 * rng.standard_normal(n).cumsum() / np.sqrt(np.arange(1, n + 1)))
    ph = np.cumsum(f0 / SR)
    src = np.diff(np.floor(ph), prepend=0.0)                     # one impulse per glottal period
    src = lfilter([1.0], _GLOT_A, src)                           # glottal pulse shape
    src = np.diff(src, prepend=0.0)                              # lip radiation (+6 dB/oct)
    src += v["breath"] * rng.standard_normal(n) * np.abs(src).max()
    F = VOWELS[rng.integers(len(VOWELS))] * v["fscale"] * rng.uniform(0.93, 1.07, 3)
    y = np.zeros(n)
    for f, bw in zip(list(F) + [3500 * v["fscale"], 4500 * v["fscale"]], (80, 90, 120, 200, 300)):
        y += _resonate(src, f, bw) * (1.0 if f < 3000 else 0.4)  # parallel formant bank
    env = np.ones(n)
    a, d = min(n // 4, int(0.02 * SR)), min(n // 3, int(0.05 * SR))
    env[:a] = np.linspace(0, 1, a); env[n - d:] = np.linspace(1, 0, d)
    y *= env / (np.sqrt(np.mean(y ** 2)) + 1e-9)
    if rng.random() < 0.5:                                       # fricative / burst onset
        m = int(rng.uniform(0.03, 0.09) * SR)
        fr = sosfilt(_FRIC, rng.standard_normal(m))
        fr *= np.hanning(m) / (np.sqrt(np.mean(fr ** 2)) + 1e-9) * 10 ** (rng.uniform(-14, -6) / 20)
        y = np.concatenate([fr, y])[:n] if m < n else y
    return y * 10 ** (rng.normal(0, 3) / 20)


def eq_fir(freqs, gains_db):
    """Linear-phase FIR with the given gains (dB) at the given frequencies (Hz)."""
    from scipy.signal import firwin2
    f = np.concatenate([[0], freqs, [SR / 2]])
    g = np.concatenate([[gains_db[0]], gains_db, [gains_db[-1]]])
    return firwin2(257, f / (SR / 2), 10 ** (np.asarray(g) / 20)).astype(np.float32)


def load_eq():
    """The FIR that matches the synthetic voices' long-term spectrum to the real speech (fitted by fit_eq, saved to
    cache/eq.json); None if not fitted yet."""
    p = CACHE / "eq.json"
    if not p.exists():
        return None
    d = json.load(open(p))
    return eq_fir(d["freqs"], d["gains_db"])


def synth(v, mask, rng, eq="auto"):
    """Speech for a talker wherever mask (frames at 100 fps) is True. Returns float32 at 16 kHz, unit RMS while
    talking times 10^(level_db/20). eq: FIR from load_eq() ("auto"), or None for the raw synthesiser."""
    eq = load_eq() if isinstance(eq, str) else eq
    out = np.zeros(len(mask) * HOP, np.float32)
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
        s, e = a * HOP, b * HOP
        t, pieces = 0, []
        n_tot = e - s
        f0_hi, f0_lo = v["f0"] * rng.uniform(1.05, 1.2), v["f0"] * rng.uniform(0.8, 0.95)   # declination
        while t < n_tot:
            if rng.random() < 0.08:                              # short pause inside the phrase
                g = int(rng.uniform(0.04, 0.12) * SR); pieces.append(np.zeros(g)); t += g; continue
            n = int(rng.uniform(0.6, 1.4) / v["rate"] * SR)
            fa = f0_hi + (f0_lo - f0_hi) * t / n_tot
            fb = f0_hi + (f0_lo - f0_hi) * min(1, (t + n) / n_tot)
            pieces.append(_syllable(v, n, fa * rng.uniform(0.95, 1.05), fb * rng.uniform(0.95, 1.05), rng)); t += n
        out[s:e] = np.concatenate(pieces)[:n_tot]
    if eq is not None:
        out = oaconvolve(out, eq, mode="same").astype(np.float32)
    act = np.repeat(mask, HOP)
    rms = np.sqrt(np.mean(out[act] ** 2)) if act.any() else 1.0
    return (out / (rms + 1e-9) * 10 ** (v["level_db"] / 20)).astype(np.float32)


# ================================================================ who talks when
def conversation(n, T, rng, on=None, turn_median=1.8, gap=0.25, p_overlap=0.12):
    """(n, T) talking masks for a group of n people over T frames. `on` (T,) bool: when the group is talking at all
    (default always). n = 1: a monologue with phrase pauses. n >= 2: turn-taking; the next talker is another member;
    gaps around 0.25 s, sometimes a short overlap."""
    M = np.zeros((n, T), bool)
    on = np.ones(T, bool) if on is None else on
    d = np.diff(np.concatenate([[0], on.astype(np.int8), [0]]))
    for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
        t, cur = a, int(rng.integers(n))
        while t < b:
            dur = int(np.exp(rng.normal(np.log(turn_median), 0.6)) * FPS)
            # a turn = phrases separated by short pauses
            u = t
            while u < min(t + dur, b):
                ph = int(rng.uniform(0.8, 2.5) * FPS)
                M[cur, u:min(u + ph, t + dur, b)] = True
                u += ph + int(rng.uniform(0.15, 0.5) * FPS)
            t += dur
            if n == 1:
                t += int(rng.uniform(0.3, 1.0) * FPS)
                continue
            cur = int(rng.choice([k for k in range(n) if k != cur]))
            t += -int(rng.uniform(0.2, 0.6) * FPS) if rng.random() < p_overlap else max(0, int(rng.normal(gap, 0.15) * FPS))
    return M


# ================================================================ real data (read-only)
def real_audio16():
    """(4, n) float32, 16 kHz, high-passed at 60 Hz; from ../multispeaker/data. Reuses the analysis cache if there."""
    p = REAL / "data/analysis_cache/audio16k.npy"
    if p.exists():
        return np.load(p, mmap_mode="r")
    q = CACHE / "real16k.npy"
    if not q.exists():
        sr, x = wavfile.read(REAL / "data/audio_4ch.wav", mmap=True)
        hp = butter(4, 60, "highpass", fs=SR, output="sos")
        y = np.stack([sosfiltfilt(hp, resample_poly(x[:, c].astype(np.float32) / 32768.0, 1, 3)) for c in range(4)])
        np.save(q, y.astype(np.float32))
    return np.load(q, mmap_mode="r")


def real_positions():
    """t (n,), P (n, 2, 2) smoothed camera positions of A and B (NaN when lost), 10 fps, WAV time."""
    rows = list(csv.reader(open(REAL / "hallway/positions.csv")))[1:]
    f = lambda i: np.array([float(r[i]) if r[i] else np.nan for r in rows])
    return f(0), np.stack([np.stack([f(3), f(4)], 1), np.stack([f(9), f(10)], 1)], 1)


def positions_at(t, P, tq, max_gap=0.15):
    out = np.full((len(tq),) + P.shape[1:], np.nan)
    j = np.clip(np.searchsorted(t, tq), 1, len(t) - 1)
    w = np.clip((tq - t[j - 1]) / (t[j] - t[j - 1]), 0, 1).reshape((-1,) + (1,) * (P.ndim - 1))
    out = P[j - 1] + (P[j] - P[j - 1]) * w
    near = np.minimum(np.abs(tq - t[j - 1]), np.abs(tq - t[j])) <= max_gap
    out[~near] = np.nan
    return out


def real_bad_frames(T):
    """Frames to exclude in the real session (clipping, claps), from the analysis cache or recomputed."""
    p = REAL / "data/analysis_cache/bad_frames.npy"
    if p.exists():
        b = np.load(p)
    else:
        sr, x = wavfile.read(REAL / "data/audio_4ch.wav", mmap=True)
        b = np.zeros(T, bool)
        for c in range(4):
            idx = np.flatnonzero(np.abs(x[:, c].astype(np.int32)) >= 32767)
            for t in np.unique((idx / sr * FPS).astype(int)):
                b[max(0, t - FPS // 2):t + FPS // 2] = True
        b[int(975.5 * FPS):int(981 * FPS)] = True
        b[:int(6 * FPS)] = True
    out = np.zeros(T, bool)
    out[:min(T, len(b))] = b[:T]
    return out


# ================================================================ features (identical for real and simulated audio)
def _mel_edges():
    mel = lambda f: 2595 * np.log10(1 + f / 700)
    imel = lambda m: 700 * (10 ** (m / 2595) - 1)
    return imel(np.linspace(mel(FMIN), mel(FMAX), N_MELS + 2))


MEL_EDGES = _mel_edges()
MEL_CENTRES = MEL_EDGES[1:-1]
_FB = None


def mel_frames(audio):
    """(4, n) -> (T, 4, 40) mel power, 32 ms frames every 10 ms (same framing as the analysis frame table)."""
    global _FB
    if _FB is None:
        fr = np.fft.rfftfreq(NFFT, 1 / SR)
        fb = np.zeros((N_MELS, len(fr)), np.float32)
        for m in range(N_MELS):
            lo, mid, hi = MEL_EDGES[m:m + 3]
            fb[m] = np.clip(np.minimum((fr - lo) / (mid - lo), (hi - fr) / (hi - mid)), 0, None)
        _FB = torch.tensor(fb)
    out = []
    for c in range(audio.shape[0]):
        s = torch.from_numpy(np.array(audio[c], dtype=np.float32))
        S = torch.stft(s, NFFT, HOP, window=torch.hann_window(NFFT), center=True, return_complex=True).abs() ** 2
        out.append((_FB @ S).T.numpy())
    T = min(len(o) for o in out)
    return np.stack([o[:T] for o in out], 1)


def band_idx(fmin, fmax):
    return np.flatnonzero((MEL_CENTRES >= fmin) & (MEL_CENTRES <= fmax))


def db(p):
    return 10 * np.log10(np.maximum(p, 1e-12))


def runs(mask):
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def speech_level(mel):
    return db(mel[:, :, band_idx(300, 3400)].sum(-1)).max(1)


def noise_floor(L, half_s=30, pct=10):
    n = len(L) // FPS
    per_s = np.percentile(L[:n * FPS].reshape(n, FPS), 20, axis=1)
    fl = np.array([np.percentile(per_s[max(0, i - half_s):i + half_s + 1], pct) for i in range(n)])
    return np.interp(np.arange(len(L)) / FPS, np.arange(n) + 0.5, fl)


def _gmm1d(x, iters=200):
    mu = np.percentile(x, [20, 80]); sd = np.full(2, x.std() / 2); w = np.full(2, 0.5)
    for _ in range(iters):
        ll = -0.5 * ((x[:, None] - mu) / sd) ** 2 - np.log(sd) + np.log(w)
        r = np.exp(ll - ll.max(1, keepdims=True)); r /= r.sum(1, keepdims=True)
        nk = r.sum(0) + 1e-9
        mu = (r * x[:, None]).sum(0) / nk
        sd = np.sqrt((r * (x[:, None] - mu) ** 2).sum(0) / nk) + 1e-3
        w = nk / nk.sum()
    o = np.argsort(mu)
    return mu[o], sd[o], w[o]


def _gmm_threshold(mu, sd, w):
    g = np.linspace(mu[0], mu[1], 2001)
    p = [w[i] / sd[i] * np.exp(-0.5 * ((g - mu[i]) / sd[i]) ** 2) for i in range(2)]
    return float(g[np.argmax(p[1] >= p[0])])


def smooth_mask(m, min_gap=0.2, min_on=0.1, pad=0.05):
    m = m.copy()
    for a, b in runs(~m):
        if a > 0 and b < len(m) and b - a < min_gap * FPS:
            m[a:b] = True
    for a, b in runs(m):
        if b - a < min_on * FPS:
            m[a:b] = False
    p = int(pad * FPS)
    out = m.copy()
    for a, b in runs(m):
        out[max(0, a - p):b + p] = True
    return out


def speech_mask(mel, thr_db=None):
    """The unsupervised speech detector of multispeaker/analysis (01): SNR above a running noise floor, threshold
    from a 2-component mixture, then smoothing. Returns mask, snr, threshold."""
    L = speech_level(mel)
    snr = L - noise_floor(L)
    if thr_db is None:
        thr_db = _gmm_threshold(*_gmm1d(np.clip(snr[::5], -10, 40)))
    return smooth_mask(snr > thr_db), snr, thr_db


class Windows:
    def __init__(self, T, length, step, t_start=6.0, t_end=None):
        n = int(round(length * FPS))
        t_end = T / FPS if t_end is None else t_end
        starts = np.arange(int(t_start * FPS), int(t_end * FPS) - n + 1, int(round(step * FPS)))
        self.s, self.e, self.n = starts, starts + n, n
        self.tc = (starts + n / 2) / FPS

    def sum(self, a):
        c = np.concatenate([np.zeros((1,) + a.shape[1:], np.float64), np.cumsum(a, 0, dtype=np.float64)])
        return c[self.e] - c[self.s]

    def mean(self, a, w=None):
        if w is None:
            return self.sum(a) / self.n
        ww = w.reshape((-1,) + (1,) * (a.ndim - 1)).astype(np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):
            return self.sum(a * ww) / self.sum(ww)


def group_bands(nb, fmin=300, fmax=4000):
    return [g for g in np.array_split(band_idx(fmin, fmax), nb) if len(g)]


def band_power(mel, groups):
    return np.stack([mel[:, :, g].sum(-1) for g in groups], -1)


def rel_levels(Pw):
    L = db(Pw)
    return L - L.mean(1, keepdims=True)


def window_features(mel, speech, bad=None, length=1.0, step=0.5, t_start=6.0):
    """Speech-gated window features (the policy of analysis/01 and 04).
    Returns W, sf (speech fraction), badf, feats {bb (4), rel8 (32), rel16 (64), shape16 (16)} for ALL windows."""
    T = len(mel)
    bad = np.zeros(T, bool) if bad is None else bad
    W = Windows(T, length, step, t_start=t_start)
    g = (speech & ~bad).astype(float)
    feats = {}
    relw = lambda groups: rel_levels(np.maximum(W.mean(band_power(mel, groups), g), 1e-12))
    feats["bb"] = relw([band_idx(300, 4000)])[..., 0]
    for nb in (8, 16):
        feats[f"rel{nb}"] = relw(group_bands(nb)).reshape(len(W.tc), -1)
    Lm = db(np.maximum(W.mean(band_power(mel, group_bands(16, 100, 7000)), g), 1e-12)).mean(1)
    feats["shape16"] = Lm - Lm.mean(1, keepdims=True)
    feats = {k: np.nan_to_num(v) for k, v in feats.items()}
    return W, W.mean(g), W.mean(bad.astype(float)), feats


# ================================================================ rendering
class NoiseBank:
    """4-channel background noise cut from the real recording where the speech detector says nobody talks (runs of
    at least 0.5 s, no clipping/claps). Keeps the real devices' noise spectra and level differences."""

    def __init__(self):
        p = CACHE / "noise_bank.npz"
        if p.exists():
            z = np.load(p)
            self.t, self.lens = z["t"], z["lens"]
            self.segs = np.split(z["flat"], np.cumsum(z["lens"])[:-1], axis=1)
            return
        a = real_audio16()
        mel = mel_frames(np.asarray(a))
        sp, _, _ = speech_mask(mel)
        bad = real_bad_frames(len(mel))
        quiet = ~sp & ~bad
        segs, ts = [], []
        for s, e in runs(quiet):
            if e - s >= FPS // 2:
                s2, e2 = s + 5, e - 5                           # keep away from speech edges
                segs.append(np.asarray(a[:, s2 * HOP:e2 * HOP], np.float32)); ts.append((s2 + e2) / 2 / FPS)
        self.segs, self.t = segs, np.array(ts)
        self.lens = np.array([s.shape[1] for s in segs])
        np.savez(p, flat=np.concatenate(segs, 1), lens=self.lens, t=self.t)

    def total_s(self):
        return self.lens.sum() / SR

    def track(self, n, rng, t_real=None):
        """(4, n) noise. With t_real (seconds per output sample block of 0.5 s), use segments recorded near that real
        time (keeps the slow changes of the real background); otherwise random segments. 20 ms crossfades."""
        out = np.zeros((4, n), np.float32)
        fade = int(0.02 * SR)
        pos = 0
        while pos < n:
            if t_real is not None:
                tq = t_real(pos / SR)
                near = np.argsort(np.abs(self.t - tq))[:5]
                i = int(rng.choice(near))
            else:
                i = int(rng.integers(len(self.segs)))
            s = self.segs[i]
            m = min(s.shape[1], n - pos)
            piece = s[:, :m].copy()
            if m > 2 * fade:
                piece[:, :fade] *= np.linspace(0, 1, fade); piece[:, m - fade:m] *= np.linspace(1, 0, fade)
            out[:, pos:pos + m] += piece
            pos += max(m - fade, 1)
        return out


BLOCK = 0.5   # s, talker position/facing is constant within a block


def render_talker(bank, sig, x, y, face):
    """Convolve one talker's signal with block-wise RIRs. x, y, face: per-block arrays (len = number of blocks).
    Returns (4, len(sig) + rir length)."""
    nb = int(BLOCK * SR)
    out = np.zeros((4, len(sig) + bank.n), np.float32)
    keys = []
    for b in range(len(x)):
        seg = sig[b * nb:(b + 1) * nb]
        if seg.size and np.any(seg) and not np.isnan(x[b]):
            keys.append(bank.snap(x[b], y[b], face[b]))
    bank.compute(keys)
    for b in range(len(x)):
        seg = sig[b * nb:(b + 1) * nb]
        if not seg.size or not np.any(seg) or np.isnan(x[b]):
            continue
        h = bank.d[bank.snap(x[b], y[b], face[b])].astype(np.float32)
        y_ = oaconvolve(seg[None, :], h, axes=1)
        out[:, b * nb:b * nb + y_.shape[1]] += y_
    return out


def real_speech_snr():
    """Median speech-frame SNR (dB) of the real session, for setting the simulated speech level. Cached."""
    p = CACHE / "real_snr.json"
    if p.exists():
        return json.load(open(p))["median_snr_db"]
    mel = mel_frames(np.asarray(real_audio16()))
    sp, snr, thr = speech_mask(mel)
    bad = real_bad_frames(len(mel))
    v = float(np.median(snr[sp & ~bad]))
    json.dump(dict(median_snr_db=v, threshold_db=thr), open(p, "w"))
    return v


def mix(speech4, noise4, target_snr_db=None, gains_db=None):
    """Scale the speech so that its median speech-frame SNR (loudest device, speech band, against the noise level)
    matches the real session, apply per-device gain offsets, add the noise."""
    target = real_speech_snr() if target_snr_db is None else target_snr_db
    n = min(speech4.shape[1], noise4.shape[1])
    s, z = speech4[:, :n], noise4[:, :n]
    Ls = speech_level(mel_frames(s)); Ln = speech_level(mel_frames(z))
    act = Ls > np.percentile(Ls, 99) - 30                       # frames where speech is present
    # SNR as the detector sees it: (speech+noise) level minus noise floor ~ speech level minus noise level
    cur = np.median(Ls[act]) - np.median(Ln)
    g = 10 ** ((target - cur) / 20)
    y = s * g
    if gains_db is not None:
        y = y * (10 ** (np.asarray(gains_db) / 20))[:, None]
    return (y + z).astype(np.float32), g


# ================================================================ models (copied from multispeaker/analysis/common.py)
def time_folds(tc, n_folds=5, gap=5.0):
    edges = np.linspace(tc.min(), tc.max() + 1e-6, n_folds + 1)
    out = []
    for k in range(n_folds):
        te = (tc >= edges[k]) & (tc < edges[k + 1])
        tr = (tc < edges[k] - gap) | (tc >= edges[k + 1] + gap)
        out.append((np.flatnonzero(tr), np.flatnonzero(te)))
    return out


def inner_split(tr_idx, tc, frac=0.2, gap=5.0):
    order = tr_idx[np.argsort(tc[tr_idx])]
    cut = tc[order[int(len(order) * (1 - frac))]]
    return order[tc[order] < cut - gap], order[tc[order] >= cut]


def standardise(Xa, *Xs):
    mu, sd = Xa.mean(0), Xa.std(0) + 1e-6
    return [(Xa - mu) / sd] + [(X - mu) / sd for X in Xs]


def ridge(Xa, Ya, Xb, alpha):
    Xa, Xb = standardise(Xa, Xb)
    ym = Ya.mean(0)
    W = np.linalg.solve(Xa.T @ Xa + alpha * np.eye(Xa.shape[1]), Xa.T @ (Ya - ym))
    return Xb @ W + ym


def knn(Xa, Ya, Xb, k, classify=False, n_classes=None):
    Xa, Xb = standardise(Xa, Xb)
    d = torch.cdist(torch.tensor(Xb, dtype=torch.float32), torch.tensor(Xa, dtype=torch.float32))
    k = min(k, len(Xa))
    dv, ix = d.topk(k, largest=False)
    w = 1 / (dv + 1e-3)
    w = (w / w.sum(1, keepdim=True)).numpy()
    if classify:
        return (np.eye(n_classes)[Ya][ix.numpy()] * w[..., None]).sum(1)
    return (Ya[ix.numpy()] * w[..., None]).sum(1)


def mlp(Xa, Ya, Xb, Xv=None, Yv=None, epochs=200, hidden=64, seed=0, classify=False, n_classes=None, lr=3e-3,
        wd=1e-3, drop=0.1, patience=25, balanced=False, multilabel=False):
    """Small MLP. classify: softmax over n_classes (balanced: class-weighted loss). multilabel: independent sigmoids
    (Ya is (n, k) 0/1). Otherwise regression. Early stopping on the validation set if given."""
    Xa, Xb, *rest = standardise(Xa, Xb, *([Xv] if Xv is not None else []))
    torch.manual_seed(seed)
    out = n_classes if classify else Ya.shape[1]
    net = torch.nn.Sequential(torch.nn.Linear(Xa.shape[1], hidden), torch.nn.ReLU(), torch.nn.Dropout(drop),
                              torch.nn.Linear(hidden, hidden), torch.nn.ReLU(), torch.nn.Dropout(drop),
                              torch.nn.Linear(hidden, out))
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
    xa = torch.tensor(Xa, dtype=torch.float32)
    ym = 0 if (classify or multilabel) else Ya.mean(0)
    if classify:
        cw = None
        if balanced:
            cnt = np.bincount(Ya, minlength=n_classes).astype(float)
            cw = torch.tensor(len(Ya) / (n_classes * np.maximum(cnt, 1)), dtype=torch.float32)
        lossf = lambda o, y: torch.nn.functional.cross_entropy(o, y, weight=cw)
        cast = lambda y: torch.tensor(y, dtype=torch.long)
    elif multilabel:
        pw = None
        if balanced:
            p = Ya.mean(0)
            pw = torch.tensor((1 - p) / np.maximum(p, 1e-3), dtype=torch.float32)
        lossf = lambda o, y: torch.nn.functional.binary_cross_entropy_with_logits(o, y, pos_weight=pw)
        cast = lambda y: torch.tensor(y, dtype=torch.float32)
    else:
        lossf = torch.nn.functional.mse_loss
        cast = lambda y: torch.tensor(y - ym, dtype=torch.float32)
    ya = cast(Ya)
    if Xv is not None:
        xv, yv = torch.tensor(rest[0], dtype=torch.float32), cast(Yv)
    best, state, bad = np.inf, None, 0
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(xa))
        for s in range(0, len(xa), 128):
            b = perm[s:s + 128]
            opt.zero_grad(); lossf(net(xa[b]), ya[b]).backward(); opt.step()
        if Xv is not None:
            net.eval()
            with torch.no_grad():
                vl = float(lossf(net(xv), yv))
            if vl < best:
                best, state, bad = vl, {k: v.clone() for k, v in net.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= patience:
                    break
    if state is not None:
        net.load_state_dict(state)
    net.eval()
    with torch.no_grad():
        o = net(torch.tensor(Xb, dtype=torch.float32))
    if classify:
        return torch.softmax(o, 1).numpy()
    if multilabel:
        return torch.sigmoid(o).numpy()
    return o.numpy() + ym


KNN_GRID = [5, 10, 20, 40, 80, 160]


def err_cm(pred, true):
    return np.linalg.norm(pred - true, axis=-1) * 100


def balanced_accuracy(y, p, n_classes):
    rec = [np.mean(p[y == c] == c) for c in range(n_classes) if (y == c).any()]
    return float(np.mean(rec))


DEPTH_CUTS = (2.0, 3.5)       # near / middle / far, as in analysis/06


def eval_position(X, Y, tc, n_folds=5, gap=5.0):
    """Midpoint regression with kNN (k chosen on an inner time split), time-block folds. Returns out-of-fold
    predictions and the mean-position baseline predictions."""
    pred, base = np.full(Y.shape, np.nan), np.full(Y.shape, np.nan)
    for tr, te in time_folds(tc, n_folds, gap):
        a, v = inner_split(tr, tc)
        k = min(KNN_GRID, key=lambda k: err_cm(knn(X[a], Y[a], X[v], k), Y[v]).mean())
        pred[te] = knn(X[tr], Y[tr], X[te], k)
        base[te] = Y[tr].mean(0)
    return pred, base


def eval_depth(X, y_cls, tc, n_classes=3, seeds=3, n_folds=5, gap=5.0):
    """Depth-zone classification with a class-balanced MLP (the best model of analysis/06). Out-of-fold labels."""
    pred = np.full(len(y_cls), -1)
    for tr, te in time_folds(tc, n_folds, gap):
        a, v = inner_split(tr, tc)
        P = np.mean([mlp(X[a], y_cls[a], X[te], X[v], y_cls[v], seed=s, classify=True, n_classes=n_classes,
                         balanced=True) for s in range(seeds)], 0)
        pred[te] = P.argmax(1)
    return pred


# ================================================================ the digital twin of the real session
def real_session_features():
    """Mel frames, speech mask, bad frames of the real recording (cached)."""
    p = CACHE / "real_session.npz"
    if p.exists():
        z = np.load(p)
        return z["mel"], z["speech"], z["bad"]
    mel = mel_frames(np.asarray(real_audio16()))
    sp, _, _ = speech_mask(mel)
    bad = real_bad_frames(len(mel))
    np.savez(p, mel=mel, speech=sp, bad=bad)
    return mel, sp, bad


def twin_talkers(speech, rng, turn_median=1.8, p_switch=0.6):
    """Split the real 'someone is talking' mask into A and B turns (who really talked is unknown): every speech run is
    cut into turns of about turn_median s that alternate; a new run keeps the previous talker with prob 1 - p_switch."""
    M = np.zeros((2, len(speech)), bool)
    cur = 0
    for a, b in runs(speech):
        if rng.random() < p_switch:
            cur = 1 - cur
        t = a
        while t < b:
            d = max(int(np.exp(rng.normal(np.log(turn_median), 0.6)) * FPS), 20)
            M[cur, t:min(t + d, b)] = True
            t += d
            if t < b:
                cur = 1 - cur
    return M


def render_twin(hall, seed=0, gains_db=None, noise=True, voices=None, face_jitter=0.0):
    """Simulated 4-channel recording of the real session: A and B walk the camera tracks, face each other, and talk
    whenever the real speech detector found speech (turns split between them at random). Real background noise from
    the same part of the session. face_jitter: s.d. (degrees) of a slowly varying head turn away from the partner.
    Returns audio (4, n), talker masks (2, T)."""
    rng = np.random.default_rng(seed)
    mel, sp, bad = real_session_features()
    T = len(mel)
    M = twin_talkers(sp & ~bad, rng)
    vs = voices or [make_voice(rng), make_voice(rng)]
    t, P = real_positions()
    nb = int(np.ceil(T / FPS / BLOCK))
    tb = (np.arange(nb) + 0.5) * BLOCK
    Pb = positions_at(t, P, tb, max_gap=0.6)                     # (nb, 2, 2)
    for s in range(2):                                           # hold the last known position through gaps
        for d in range(2):
            v = Pb[:, s, d]; ok = ~np.isnan(v)
            Pb[:, s, d] = np.interp(np.arange(nb), np.flatnonzero(ok), v[ok])
    bank = RIRBank(hall)
    out = np.zeros((4, T * HOP + bank.n), np.float32)
    for s in range(2):
        face = np.array([facing(Pb[i, s], Pb[i, 1 - s]) for i in range(nb)])
        if face_jitter > 0:                                      # head turns: AR(1) over blocks, ~3 s memory
            j = np.zeros(nb); a = np.exp(-BLOCK / 3.0)
            for i in range(1, nb):
                j[i] = a * j[i - 1] + np.sqrt(1 - a * a) * rng.normal(0, face_jitter)
            face = (face + j) % 360
        sig = synth(vs[s], M[s], rng)
        out += render_talker(bank, sig, Pb[:, s, 0], Pb[:, s, 1], face)
    bank.save()
    out = out[:, :T * HOP]
    if noise:
        z = NoiseBank().track(out.shape[1], rng, t_real=lambda ts: ts)
        y, _ = mix(out, z, gains_db=gains_db)
    else:
        y = out * (10 ** (np.asarray(gains_db) / 20))[:, None] if gains_db is not None else out
    return y, M


def evaluate_session(mel, speech, bad, length=1.0, step=0.5, feat="rel16", seeds=3):
    """The analysis/04 + 06 evaluation on a session with the real camera positions: midpoint regression (kNN) and
    near/mid/far classification (balanced MLP), 5 time-block folds. Returns a dict of metrics and predictions."""
    W, sf, badf, feats = window_features(mel, speech, bad, length, step)
    t, P = real_positions()
    Pw = positions_at(t, P, W.tc)
    keep = (sf >= 0.3) & ~np.isnan(Pw).any((1, 2)) & (badf == 0)
    X, Y, tc = feats[feat][keep], Pw[keep].mean(1), W.tc[keep]
    pred, base = eval_position(X, Y, tc)
    e, eb = err_cm(pred, Y), err_cm(base, Y)
    ycls = np.digitize(Y[:, 1], DEPTH_CUTS)
    pc = eval_depth(X, ycls, tc, seeds=seeds)
    r = lambda a, b: float(np.corrcoef(a, b)[0, 1])
    return dict(median_err=float(np.median(e)), base_err=float(np.median(eb)),
                err_x=float(np.median(np.abs(pred[:, 0] - Y[:, 0]) * 100)), err_y=float(np.median(np.abs(pred[:, 1] - Y[:, 1]) * 100)),
                base_x=float(np.median(np.abs(base[:, 0] - Y[:, 0]) * 100)), base_y=float(np.median(np.abs(base[:, 1] - Y[:, 1]) * 100)),
                corr_x=r(pred[:, 0], Y[:, 0]), corr_y=r(pred[:, 1], Y[:, 1]),
                depth_bacc=balanced_accuracy(ycls, pc, 3), n=int(keep.sum()),
                pred=pred, Y=Y, tc=tc, ycls=ycls, pcls=pc, X=X)


def twin_result(hall, seed=0, gains_db=None, noise=True, face_jitter=0.0, tag=""):
    """Render the twin, run evaluate_session. Cached by hall + options."""
    key = hashlib.md5(json.dumps([hall.key(), seed, gains_db, noise, tag] + ([face_jitter] if face_jitter else [])).encode()).hexdigest()[:10]
    p = CACHE / f"twin_{key}.npz"
    if p.exists():
        z = np.load(p, allow_pickle=True)
        return z["res"].item()
    y, M = render_twin(hall, seed=seed, gains_db=gains_db, noise=noise, face_jitter=face_jitter)
    mel = mel_frames(y)
    sp, _, _ = speech_mask(mel)
    bad = real_bad_frames(len(mel))
    res = evaluate_session(mel, sp, bad)
    res.update(talk_frac=M.mean(1), speech_frac=float(sp.mean()))
    np.savez(p, res=np.array(res, dtype=object))
    return res


def real_result():
    p = CACHE / "real_eval.npz"
    if p.exists():
        return np.load(p, allow_pickle=True)["res"].item()
    mel, sp, bad = real_session_features()
    res = evaluate_session(mel, sp, bad)
    np.savez(p, res=np.array(res, dtype=object))
    return res


def ltass(mel, mask):
    """Long-term speech spectrum (dB per mel band, device mean, speech frames), normalised over 300-4000 Hz."""
    L = db(mel[mask].mean(0)).mean(0)
    return L - L[band_idx(300, 4000)].mean()


def fit_eq(hall=Hall(), seconds=180, seed=123, iters=2):
    """Fit the source EQ so that simulated speech recorded in the simulated hall has the real long-term spectrum.
    Renders a two-person conversation at typical positions, compares with the real session, iterates. Saves
    cache/eq.json and returns (freqs, gains_db, history)."""
    mel_r, sp_r, bad_r = real_session_features()
    target = ltass(mel_r, sp_r & ~bad_r)
    gains = np.zeros(N_MELS)
    hist = []
    bank = RIRBank(hall)
    for it in range(iters + 1):
        rng = np.random.default_rng(seed)
        fir = eq_fir(MEL_CENTRES, gains) if it else None
        T = seconds * FPS
        M = conversation(2, T, rng)
        pos = [(0.9, 2.5), (2.4, 2.7)]
        nb = int(np.ceil(T / FPS / BLOCK))
        out = np.zeros((4, T * HOP + bank.n), np.float32)
        for k in range(2):
            sig = synth(make_voice(rng), M[k], rng, eq=fir)
            out += render_talker(bank, sig, np.full(nb, pos[k][0]), np.full(nb, pos[k][1]),
                                 np.full(nb, facing(pos[k], pos[1 - k])))
        y, _ = mix(out[:, :T * HOP], NoiseBank().track(T * HOP, rng))
        mel = mel_frames(y)
        sm, _, _ = speech_mask(mel)
        cur = ltass(mel, sm)
        hist.append(cur)
        if it == iters:
            break
        gains = gains + np.clip(target - cur, -15, 15)
    json.dump(dict(freqs=list(MEL_CENTRES), gains_db=list(gains)), open(CACHE / "eq.json", "w"))
    bank.save()
    return MEL_CENTRES, gains, hist, target


# ================================================================ random multi-group scenes
SCENE_Y = (0.3, 5.1)          # floor area used for scenes (between the near and far devices), Y range
ZONE_X_CUT = HALL_W / 2


def zone2x3(xy):
    """Zone index 0..5 = (near, mid, far) x (left, right), as in analysis/06."""
    return np.digitize(xy[..., 1], DEPTH_CUTS) * 2 + (xy[..., 0] >= ZONE_X_CUT)


ZONE_NAMES = ["near-L", "near-R", "mid-L", "mid-R", "far-L", "far-R"]


def random_scene(rng, n_people=None, n_groups=None, dur=60.0, block=5.0, p_active=0.6, min_sep=1.0, width=HALL_W,
                 face_jitter=0.0):
    """People in conversation groups. Groups stand at random places (centres at least min_sep apart), members on a
    small circle facing the group centre (a singleton faces a random way and, when active, talks alone, e.g. on the
    phone). Each group is talking or quiet in blocks of `block` s (independently, prob p_active). face_jitter: s.d.
    (degrees) of a random head turn per person away from the group centre.
    Returns dict(people: (n, 2) xy, face: (n,), group: (n,), centres: (G, 2), on: (G, T) bool, talk: (n, T) bool)."""
    G = int(n_groups or rng.integers(1, 4))
    n = int(n_people or rng.integers(G, 7))
    n = max(n, G)
    sizes = np.ones(G, int)
    for _ in range(n - G):
        sizes[rng.integers(G)] += 1
    for _ in range(1000):
        C = np.stack([rng.uniform(0.6, width - 0.6, G), rng.uniform(*SCENE_Y, G)], 1)
        if G == 1 or min(np.linalg.norm(C[i] - C[j]) for i in range(G) for j in range(i)) >= min_sep:
            break
    people, face, group = [], [], []
    for g in range(G):
        k = sizes[g]
        r = {1: 0.0, 2: 0.45, 3: 0.55}.get(k, 0.65)
        a0 = rng.uniform(0, 2 * np.pi)
        for j in range(k):
            a = a0 + 2 * np.pi * j / k
            p = C[g] + r * np.array([np.cos(a), np.sin(a)])
            p[0] = np.clip(p[0], 0.25, width - 0.25)
            people.append(p); group.append(g)
            face.append((facing(p, C[g]) + rng.normal(0, face_jitter)) % 360 if k > 1 else rng.uniform(0, 360))
    T = int(dur * FPS)
    nb = int(np.ceil(dur / block))
    on = np.repeat(rng.random((G, nb)) < p_active, int(block * FPS), axis=1)[:, :T]
    talk = np.zeros((n, T), bool)
    group = np.array(group)
    for g in range(G):
        idx = np.flatnonzero(group == g)
        talk[idx] = conversation(len(idx), T, rng, on=on[g])
    return dict(people=np.array(people), face=np.array(face), group=group, centres=C, on=on, talk=talk, dur=dur)


def render_scene(bank, sc, rng):
    """4-channel audio of a scene (talkers + random real background noise, real-session SNR)."""
    T = sc["talk"].shape[1]
    nb = int(np.ceil(T / FPS / BLOCK))
    out = np.zeros((4, T * HOP + bank.n), np.float32)
    for i in range(len(sc["people"])):
        if not sc["talk"][i].any():
            continue
        sig = synth(make_voice(rng), sc["talk"][i], rng)
        x, y = sc["people"][i]
        out += render_talker(bank, sig, np.full(nb, x), np.full(nb, y), np.full(nb, sc["face"][i]))
    out = out[:, :T * HOP]
    if not out.any():
        out[:] = 0
        return NoiseBank().track(out.shape[1], rng), 1.0
    return mix(out, NoiseBank().track(out.shape[1], rng))


def band_edges16():
    """Frequency edges (Hz) of the 16 band groups used by rel16."""
    gs = group_bands(16)
    return [(MEL_EDGES[g[0]], MEL_EDGES[g[-1] + 2]) for g in gs]


def rir_band_energy(h):
    """(4, n) RIR -> (4, 16) energy in the rel16 bands."""
    S_ = np.abs(np.fft.rfft(h, axis=1)) ** 2
    f = np.fft.rfftfreq(h.shape[1], 1 / SR)
    return np.stack([S_[:, (f >= lo) & (f < hi)].sum(1) for lo, hi in band_edges16()], 1)


def freefield_template(xy, hall=Hall(), slope=1.0):
    """(..., 4) relative power at the devices of an omni source at floor xy, power ~ distance^(-2*slope)."""
    m = hall.mics()
    d = np.sqrt(((np.asarray(xy)[..., None, :] - m[:2].T) ** 2).sum(-1) + (hall.mouth_z - hall.dev_z) ** 2)
    return d ** (-2 * slope)


def scene_windows(mel, sc, length=1.0, step=0.5, min_talk=0.3):
    """Windows over a scene with features, per-person / per-group / per-zone talking labels, and the observed band
    power above the noise floor (for the physics method)."""
    T = min(len(mel), sc["talk"].shape[1])
    mel = mel[:T]
    sp, snr, _ = speech_mask(mel)
    W, sf, _, feats = window_features(mel, sp, None, length, step, t_start=0.5)
    bp = band_power(mel, group_bands(16))                        # (T, 4, 16)
    noise = np.percentile(bp, 10, axis=0)                        # (4, 16) per-device/band noise power
    obs = np.maximum(W.mean(bp) - noise, 0)                      # (nw, 4, 16)
    lev = db(W.mean(bp.sum(-1))) - db(noise.sum(-1))             # (nw, 4) level above the noise floor, dB
    talk_p = W.mean(sc["talk"][:, :T].T.astype(float)) >= min_talk   # (nw, n) person talking in the window
    G = len(sc["centres"])
    act_g = np.stack([talk_p[:, sc["group"] == g].any(1) for g in range(G)], 1)
    zp = zone2x3(sc["people"])
    zone = np.stack([talk_p[:, zp == z].any(1) for z in range(6)], 1)
    occ = np.array([(zp == z).any() for z in range(6)])
    return dict(tc=W.tc, sf=sf, feats=feats, obs=obs, lev=lev, talk=talk_p, act=act_g, zone=zone, occ=occ, noise=noise)


def nnls_activity(obs, templates):
    """obs (nw, 4, 16) band power above noise; templates (G, 4, 16) or (G, 4) expected power at the devices for unit
    source power. Per window and band: obs = sum_g a_gb * template_g (a >= 0). Returns (nw, G) total activity."""
    from scipy.optimize import nnls
    nw = obs.shape[0]
    G = templates.shape[0]
    Tm = templates if templates.ndim == 3 else np.repeat(templates[:, :, None], obs.shape[2], 2)
    out = np.zeros((nw, G))
    for b in range(obs.shape[2]):
        A = Tm[:, :, b].T                                        # (4, G)
        A = A / A.sum(0, keepdims=True)                          # unit total power at the devices per source
        for w in range(nw):
            if obs[w, :, b].sum() > 0:
                out[w] += nnls(A, obs[w, :, b])[0]
    return out


def build_scene_set(n_scenes=240, seed=7, hall=Hall(), dur=60.0, lengths=(1.0, 3.0), step=0.5, face_jitter=0.0):
    """Render n_scenes random scenes and cut them into windows (cached). Returns the scenes and, per window length,
    a list of per-scene window dicts (with free-field and oracle NNLS activities)."""
    p = CACHE / f"scenes_{hall.key()}_{n_scenes}_{seed}_{int(dur)}_{int(face_jitter)}.npz"
    if p.exists():
        z = np.load(p, allow_pickle=True)
        return z["scenes"].tolist(), z["wins"].item()
    rng = np.random.default_rng(seed)
    bank = RIRBank(hall)
    scenes, wins = [], {L: [] for L in lengths}
    for s in range(n_scenes):
        sc = random_scene(rng, dur=dur, face_jitter=face_jitter)
        y, _ = render_scene(bank, sc, rng)
        mel = mel_frames(y)
        G = len(sc["centres"])
        ff = np.stack([freefield_template(sc["people"][sc["group"] == g]).mean(0) for g in range(G)])
        orc = np.stack([np.mean([rir_band_energy(bank.get(*sc["people"][i], sc["face"][i]))
                                 for i in np.flatnonzero(sc["group"] == g)], 0) for g in range(G)])
        for L in lengths:
            w = scene_windows(mel, sc, L, step)
            w["nnls_ff"] = nnls_activity(w["obs"], ff)
            w["nnls_oracle"] = nnls_activity(w["obs"], orc)
            w["scene"] = s
            wins[L].append(w)
        scenes.append(sc)
        if s % 20 == 0:
            bank.save()
    bank.save()
    np.savez(p, scenes=np.array(scenes, dtype=object), wins=np.array(wins, dtype=object))
    return scenes, wins


# ================================================================ the calibrated models (notebook 02)
AS_BUILT = Hall(dev_z=0.05, open_ends=True, max_order=80)    # devices on the floor, corridor open at both ends
MODELS = {"main": (AS_BUILT, 30.0),                           # (hall, head-turn s.d. in degrees)
          "pessimistic": (AS_BUILT, 60.0)}
