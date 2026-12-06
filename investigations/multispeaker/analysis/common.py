"""Shared code for the multispeaker analysis notebooks.

Everything starts from one **frame table**: the synced 4-channel WAV (data/audio_4ch.wav) resampled to 16 kHz and cut
into 32 ms frames every 10 ms. For each frame and channel we keep
  * mel  : power in 40 mel bands, 80-7600 Hz                    (T, 4, 40)
  * vstr : voicing strength, peak of the normalised autocorrelation for 70-400 Hz   (T, 4)
  * f0   : the pitch at that peak, Hz                            (T, 4)
Windows of any length and step are then built from cumulative sums over frames, so a sweep over window sizes is cheap.

Caches go to data/analysis_cache/ (not in git; rebuilt automatically, about 2 minutes).
"""
from pathlib import Path
import csv
import json

import numpy as np
import torch
from scipy.io import wavfile
from scipy.signal import butter, resample_poly, sosfiltfilt

MS = Path(__file__).resolve().parents[1]                   # multispeaker/
DATA, HALL = MS / "data", MS / "hallway"
CACHE = DATA / "analysis_cache"
SR, NFFT, HOP = 16000, 512, 160
FPS = SR // HOP                                             # 100 frames per second
N_MELS, FMIN, FMAX = 40, 80.0, 7600.0
CHANNELS = ["iphone8", "ipad", "Macbook", "iphoneair"]
DEV = json.load(open(HALL / "devices.json"))["positions_m"]
DEV_XY = np.array([DEV[c] for c in CHANNELS])
HALL_W = 3.0353


# ---------------------------------------------------------------- audio and frame table
def load_audio16():
    """(4, n) float32 at 16 kHz, high-passed at 60 Hz. Cached."""
    CACHE.mkdir(parents=True, exist_ok=True)
    p = CACHE / "audio16k.npy"
    if p.exists():
        return np.load(p, mmap_mode="r")
    sr, x = wavfile.read(DATA / "audio_4ch.wav", mmap=True)
    assert sr == 48000 and x.shape[1] == 4
    hp = butter(4, 60, "highpass", fs=SR, output="sos")
    y = np.stack([sosfiltfilt(hp, resample_poly(x[:, c].astype(np.float32) / 32768.0, 1, 3)) for c in range(4)])
    np.save(p, y.astype(np.float32))
    return np.load(p, mmap_mode="r")


def mel_edges():
    mel = lambda f: 2595 * np.log10(1 + f / 700)
    imel = lambda m: 700 * (10 ** (m / 2595) - 1)
    return imel(np.linspace(mel(FMIN), mel(FMAX), N_MELS + 2))


MEL_EDGES = mel_edges()
MEL_CENTRES = MEL_EDGES[1:-1]


def mel_fb():
    fr = np.fft.rfftfreq(NFFT, 1 / SR)
    fb = np.zeros((N_MELS, len(fr)), np.float32)
    for m in range(N_MELS):
        lo, mid, hi = MEL_EDGES[m:m + 3]
        fb[m] = np.clip(np.minimum((fr - lo) / (mid - lo), (hi - fr) / (hi - mid)), 0, None)
    return torch.tensor(fb)


def _pitch(frames):
    """frames (n, NFFT) -> voicing strength and f0 from the normalised autocorrelation (70-400 Hz) of the 250-3400 Hz part."""
    w = torch.hann_window(NFFT)
    f = (frames - frames.mean(1, keepdim=True)) * w
    F = torch.fft.rfft(f, 2 * NFFT)
    fr = torch.fft.rfftfreq(2 * NFFT, 1 / SR)
    F = F * ((fr >= 250) & (fr <= 3400))                   # ignore the hum (low harmonics) and hiss: speech band only
    ac = torch.fft.irfft(F.abs() ** 2, 2 * NFFT)[:, :NFFT]
    lo, hi = int(SR / 400), int(SR / 70)
    r = ac[:, lo:hi + 1] / (ac[:, :1] + 1e-12)
    v, i = r.max(1)
    return v.clamp(0, 1).numpy(), (SR / (i + lo).float()).numpy()


def frame_table():
    """dict(mel=(T,4,40) power, vstr=(T,4), f0=(T,4), t=(T,) frame centre in WAV seconds). Cached."""
    p = CACHE / "frames.npz"
    if p.exists():
        z = np.load(p)
        return {k: z[k] for k in z.files}
    x = load_audio16()
    fb, win = mel_fb(), torch.hann_window(NFFT)
    mel, vstr, f0 = [], [], []
    for c in range(4):
        s = torch.from_numpy(np.array(x[c]))
        S = torch.stft(s, NFFT, HOP, window=win, center=True, return_complex=True).abs() ** 2   # (257, T)
        mel.append((fb @ S).T.numpy())
        fr = torch.nn.functional.pad(s[None], (NFFT // 2, NFFT // 2), mode="reflect")[0].unfold(0, NFFT, HOP)  # same framing as stft
        vv, ff = [], []
        for a in range(0, len(fr), 20000):
            v_, f_ = _pitch(fr[a:a + 20000])
            vv.append(v_); ff.append(f_)
        vstr.append(np.concatenate(vv)); f0.append(np.concatenate(ff))
    T = min(len(m) for m in mel)
    out = dict(mel=np.stack([m[:T] for m in mel], 1).astype(np.float32),
               vstr=np.stack([v[:T] for v in vstr], 1).astype(np.float32),
               f0=np.stack([f[:T] for f in f0], 1).astype(np.float32),
               t=(np.arange(T) * HOP / SR).astype(np.float64))
    np.savez(p, **out)
    return out


def band_idx(fmin, fmax):
    """Mel bands whose centre lies in [fmin, fmax]."""
    return np.flatnonzero((MEL_CENTRES >= fmin) & (MEL_CENTRES <= fmax))


def db(p):
    return 10 * np.log10(np.maximum(p, 1e-12))


# ---------------------------------------------------------------- clipping and claps (frames to exclude)
def bad_frames(T):
    """Frames within 0.5 s of a clipped sample (any channel) or inside the mid-session clap stretch."""
    p = CACHE / "bad_frames.npy"
    if p.exists():
        return np.load(p)
    sr, x = wavfile.read(DATA / "audio_4ch.wav", mmap=True)
    bad = np.zeros(T, bool)
    for c in range(4):
        idx = np.flatnonzero(np.abs(x[:, c].astype(np.int32)) >= 32767)
        for t in np.unique((idx / sr * FPS).astype(int)):
            bad[max(0, t - FPS // 2):t + FPS // 2] = True
    bad[int(975.5 * FPS):int(981 * FPS)] = True               # the mid-session claps
    bad[:int(6 * FPS)] = True                                  # the start claps
    np.save(p, bad)
    return bad


# ---------------------------------------------------------------- positions (camera)
def load_positions():
    """t (n,), P (n, 2, 2) smoothed positions [speaker A/B, x/y] in m (NaN when lost)."""
    rows = list(csv.reader(open(HALL / "positions.csv")))[1:]
    f = lambda i: np.array([float(r[i]) if r[i] else np.nan for r in rows])
    t = f(0)
    P = np.stack([np.stack([f(3), f(4)], 1), np.stack([f(9), f(10)], 1)], 1)
    return t, P


def positions_at(tq, max_gap=0.15):
    """Positions of A and B at times tq: (len(tq), 2, 2); NaN if no camera row within max_gap or lost."""
    t, P = load_positions()
    out = np.full((len(tq), 2, 2), np.nan)
    j = np.clip(np.searchsorted(t, tq), 1, len(t) - 1)
    for s in range(2):
        for d in range(2):
            v = P[:, s, d]
            a, b = v[j - 1], v[j]
            w = (tq - t[j - 1]) / (t[j] - t[j - 1])
            out[:, s, d] = a + (b - a) * np.clip(w, 0, 1)
    near = np.minimum(np.abs(tq - t[j - 1]), np.abs(tq - t[j])) <= max_gap
    out[~near] = np.nan
    return out


# ---------------------------------------------------------------- windows
class Windows:
    """Windows of `length` s every `step` s over the frame table, with fast sums of any per-frame quantity.

    Window k covers frames [s_k, e_k), centre time tc_k (WAV seconds)."""

    def __init__(self, T, length, step, t_start=6.0, t_end=None):
        n = int(round(length * FPS))
        t_end = T / FPS if t_end is None else t_end
        starts = np.arange(int(t_start * FPS), int(t_end * FPS) - n + 1, int(round(step * FPS)))
        self.s, self.e, self.n = starts, starts + n, n
        self.tc = (starts + n / 2) / FPS
        self.length, self.step = length, step

    def sum(self, a):
        """a: (T, ...) -> (windows, ...) sum over each window's frames."""
        c = np.concatenate([np.zeros((1,) + a.shape[1:], np.float64), np.cumsum(a, 0, dtype=np.float64)])
        return c[self.e] - c[self.s]

    def mean(self, a, w=None):
        """Mean over frames, optionally weighted by w (T,) (e.g. the speech mask). NaN where the weight sum is 0."""
        if w is None:
            return self.sum(a) / self.n
        ww = w.reshape((-1,) + (1,) * (a.ndim - 1)).astype(np.float64)
        num, den = self.sum(a * ww), self.sum(ww)
        with np.errstate(invalid="ignore", divide="ignore"):
            return num / den


# ---------------------------------------------------------------- features
def group_bands(nb, fmin=300, fmax=4000):
    """Split the mel bands in [fmin, fmax] into nb contiguous groups -> list of index arrays."""
    idx = band_idx(fmin, fmax)
    return [g for g in np.array_split(idx, nb) if len(g)]


def band_power(mel, groups):
    """(T, 4, 40) -> (T, 4, len(groups)) power summed in each group."""
    return np.stack([mel[:, :, g].sum(-1) for g in groups], -1)


def rel_levels(Pw):
    """(windows, 4, nb) power -> dB relative to the mean over channels (removes how loudly the person speaks)."""
    L = db(Pw)
    return L - L.mean(1, keepdims=True)


def spectral_shape(Pw):
    """(windows, 4, nb) power -> channel-averaged spectrum in dB, minus its mean over bands: voice timbre, no
    information about where the voice is (identical for any mix of channel gains)."""
    L = db(Pw).mean(1)
    return L - L.mean(1, keepdims=True)


# ---------------------------------------------------------------- cross-validation by time blocks
def time_folds(tc, n_folds=5, gap=5.0, t0=None, t1=None):
    """Contiguous time blocks. Returns a list of (train_idx, test_idx); training windows whose centre is within
    `gap` s of the test block are dropped (windows overlap)."""
    t0 = tc.min() if t0 is None else t0
    t1 = tc.max() + 1e-6 if t1 is None else t1
    edges = np.linspace(t0, t1, n_folds + 1)
    out = []
    for k in range(n_folds):
        te = (tc >= edges[k]) & (tc < edges[k + 1])
        tr = (tc < edges[k] - gap) | (tc >= edges[k + 1] + gap)
        out.append((np.flatnonzero(tr), np.flatnonzero(te)))
    return out


def inner_split(tr_idx, tc, frac=0.2, gap=5.0):
    """Hold out the last `frac` of the training windows (in time) as validation, with a gap."""
    order = tr_idx[np.argsort(tc[tr_idx])]
    cut = tc[order[int(len(order) * (1 - frac))]]
    a = order[tc[order] < cut - gap]
    b = order[tc[order] >= cut]
    return a, b


# ---------------------------------------------------------------- models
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
        oh = np.eye(n_classes)[Ya]
        return (oh[ix.numpy()] * w[..., None]).sum(1)          # class probabilities
    return (Ya[ix.numpy()] * w[..., None]).sum(1)


def mlp(Xa, Ya, Xb, Xv=None, Yv=None, epochs=200, hidden=64, seed=0, classify=False, n_classes=None, lr=3e-3, wd=1e-3,
        drop=0.1, patience=25):
    """Small MLP (in -> h -> h -> out). With a validation set, keeps the epoch with the lowest validation loss.
    Regression: squared error, returns predictions. Classification: cross-entropy, returns probabilities."""
    Xa, Xb, *rest = standardise(Xa, Xb, *([Xv] if Xv is not None else []))
    torch.manual_seed(seed)
    out = n_classes if classify else Ya.shape[1]
    net = torch.nn.Sequential(torch.nn.Linear(Xa.shape[1], hidden), torch.nn.ReLU(), torch.nn.Dropout(drop),
                              torch.nn.Linear(hidden, hidden), torch.nn.ReLU(), torch.nn.Dropout(drop),
                              torch.nn.Linear(hidden, out))
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
    xa = torch.tensor(Xa, dtype=torch.float32)
    ym = 0 if classify else Ya.mean(0)
    ya = torch.tensor(Ya, dtype=torch.long) if classify else torch.tensor(Ya - ym, dtype=torch.float32)
    lossf = torch.nn.functional.cross_entropy if classify else torch.nn.functional.mse_loss
    if Xv is not None:
        xv = torch.tensor(rest[0], dtype=torch.float32)
        yv = torch.tensor(Yv, dtype=torch.long) if classify else torch.tensor(Yv - ym, dtype=torch.float32)
    best, best_state, bad = np.inf, None, 0
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(xa))
        for s in range(0, len(xa), 128):
            b = perm[s:s + 128]
            opt.zero_grad()
            lossf(net(xa[b]), ya[b]).backward()
            opt.step()
        if Xv is not None:
            net.eval()
            with torch.no_grad():
                vl = float(lossf(net(xv), yv))
            if vl < best:
                best, best_state, bad = vl, {k: v.clone() for k, v in net.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= patience:
                    break
    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        o = net(torch.tensor(Xb, dtype=torch.float32))
    return torch.softmax(o, 1).numpy() if classify else o.numpy() + ym


def err_cm(pred, true):
    return np.linalg.norm(pred - true, axis=-1) * 100


def summ(e):
    e = np.asarray(e)
    return f"median {np.median(e):5.1f}  mean {e.mean():5.1f}  p90 {np.percentile(e, 90):5.1f} cm  (n={len(e)})"


# ---------------------------------------------------------------- zones
ZONE_Y = (2.0, 3.5)                                          # along-hall cuts (m): near / middle / far


def zone_of(xy, x_cut=HALL_W / 2, y_cuts=ZONE_Y):
    """Zone index 0..5: (near, middle, far) x (left, right); -1 for NaN. 0 = near-left, 1 = near-right, ..."""
    x, y = xy[..., 0], xy[..., 1]
    row = np.digitize(y, y_cuts)
    z = row * 2 + (x >= x_cut)
    return np.where(np.isnan(x) | np.isnan(y), -1, z)


ZONE_NAMES = ["near-L", "near-R", "mid-L", "mid-R", "far-L", "far-R"]


# ---------------------------------------------------------------- speech activity (VAD), unsupervised
VAD_BAND = (300, 3400)


def speech_level(F):
    """(T,) dB power in the speech band on the loudest channel of each frame."""
    return db(F["mel"][:, :, band_idx(*VAD_BAND)].sum(-1)).max(1)


def noise_floor(L, half_s=30, pct=10):
    """Running noise floor (dB): the 20th percentile of each second, then the `pct` percentile of those over
    +-half_s seconds. Follows slow changes in the background (ventilation, other noise) but not speech."""
    n = len(L) // FPS
    per_s = np.percentile(L[:n * FPS].reshape(n, FPS), 20, axis=1)
    fl = np.array([np.percentile(per_s[max(0, i - half_s):i + half_s + 1], pct) for i in range(n)])
    return np.interp(np.arange(len(L)) / FPS, np.arange(n) + 0.5, fl)


def gmm1d(x, k=2, iters=200, seed=0):
    """1-D Gaussian mixture by EM -> (means, sds, weights), sorted by mean."""
    rng = np.random.default_rng(seed)
    mu = np.percentile(x, np.linspace(20, 80, k)); sd = np.full(k, x.std() / k); w = np.full(k, 1 / k)
    for _ in range(iters):
        ll = -0.5 * ((x[:, None] - mu) / sd) ** 2 - np.log(sd) + np.log(w)
        r = np.exp(ll - ll.max(1, keepdims=True)); r /= r.sum(1, keepdims=True)
        nk = r.sum(0) + 1e-9
        mu = (r * x[:, None]).sum(0) / nk
        sd = np.sqrt((r * (x[:, None] - mu) ** 2).sum(0) / nk) + 1e-3
        w = nk / nk.sum()
    o = np.argsort(mu)
    return mu[o], sd[o], w[o]


def gmm_threshold(mu, sd, w):
    """Where the posterior of the upper component crosses 0.5 (between the two means)."""
    g = np.linspace(mu[0], mu[1], 2001)
    p = [w[i] / sd[i] * np.exp(-0.5 * ((g - mu[i]) / sd[i]) ** 2) for i in range(2)]
    return float(g[np.argmax(p[1] >= p[0])])


def runs(mask):
    """(start, end) index pairs of the True runs of a boolean array."""
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def smooth_mask(m, min_gap=0.2, min_on=0.1, pad=0.05):
    """Close pauses shorter than min_gap, drop bursts shorter than min_on, widen every run by pad (s)."""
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


def speech_mask(F, thr_db=None):
    """Frame-level speech/non-speech without labels.
    SNR = speech-band level (loudest channel) minus the running noise floor. Threshold: from a 2-component
    Gaussian mixture on the SNR (noise peak vs speech) unless given. Then smoothed (smooth_mask).
    Returns mask (T,), snr (T,), thr (dB)."""
    L = speech_level(F)
    snr = L - noise_floor(L)
    if thr_db is None:
        sub = snr[::5]
        thr_db = gmm_threshold(*gmm1d(np.clip(sub, -10, 40)))
    return smooth_mask(snr > thr_db), snr, thr_db


def load_speech():
    """The frame-level speech mask saved by 01_activity.ipynb (recomputed with defaults if missing)."""
    p = CACHE / "speech.npy"
    if p.exists():
        return np.load(p)
    m, _, _ = speech_mask(frame_table())
    np.save(p, m)
    return m


# ---------------------------------------------------------------- speech chunks and who-is-talking helpers
def speech_chunks(F, speech, length=0.5):
    """Cut every speech run (bad frames removed) into pieces of `length` s (the last piece kept if >= half).
    Returns (n, 2) frame index pairs [start, end)."""
    n = int(round(length * FPS))
    good = speech & ~bad_frames(len(F["t"]))
    out = []
    for a, b in runs(good):
        for s in range(a, b - n // 2, n):
            out.append((s, min(b, s + n)))
    return np.array(out)


def chunk_mean(a, chunks):
    """Mean of a per-frame array over each chunk's frames."""
    c = np.concatenate([np.zeros((1,) + a.shape[1:]), np.cumsum(a, 0, dtype=np.float64)])
    return (c[chunks[:, 1]] - c[chunks[:, 0]]) / (chunks[:, 1] - chunks[:, 0]).reshape((-1,) + (1,) * (a.ndim - 1))


def kmeans(X, k=2, iters=50, restarts=10, seed=0, standardise_=True):
    """Plain k-means (several restarts, lowest inertia). Returns labels, centres (in standardised units), inertia."""
    if standardise_:
        X = (X - X.mean(0)) / (X.std(0) + 1e-9)
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(restarts):
        c = X[rng.choice(len(X), k, replace=False)]
        for _ in range(iters):
            l = np.argmin(((X[:, None] - c[None]) ** 2).sum(-1), 1)
            c = np.array([X[l == j].mean(0) if (l == j).any() else c[j] for j in range(k)])
        inert = ((X - c[l]) ** 2).sum()
        if best is None or inert < best[2]:
            best = (l, c, inert)
    return best


MOUTH_ABOVE_DEVICE_M = 1.0                                   # mouths about 1.5 m, devices about 0.5 m (floor/low)


def free_field_rel(P):
    """Predicted relative level (dB, mean over devices removed) of a source at P (..., 2) at the 4 devices."""
    d = np.sqrt(((P[..., None, :] - DEV_XY) ** 2).sum(-1) + MOUTH_ABOVE_DEVICE_M ** 2)
    r = -20 * np.log10(d)
    return r - r.mean(-1, keepdims=True)


def geometric_talker(rel_bb, P, ok, iters=5):
    """Weak 'who talks' label from camera + physics: which person's position explains the 4-device relative level
    (broadband, (n, 4)) better, with a fitted slope (level falls slower than free field indoors) and per-device
    gain offsets. Returns label (0 = A, 1 = B), margin (squared-error difference, dB^2), slope, offsets."""
    pred = free_field_rel(P)                                  # (n, 2, 4)
    b = np.median(rel_bb[ok], 0); b -= b.mean(); g = 1.0
    for _ in range(iters):
        e = ((rel_bb[:, None, :] - b - g * pred) ** 2).sum(-1)
        lab = np.argmin(e, 1); marg = np.abs(e[:, 0] - e[:, 1])
        sel = ok & (marg > np.nanpercentile(marg[ok], 50))
        pp = pred[np.arange(len(lab)), lab]
        A = np.concatenate([pp[sel].reshape(-1, 1), np.tile(np.eye(4), (sel.sum(), 1))], 1)
        coef = np.linalg.lstsq(A, rel_bb[sel].reshape(-1), rcond=None)[0]
        g, b = coef[0], coef[1:]
    e = ((rel_bb[:, None, :] - b - g * pred) ** 2).sum(-1)
    return np.argmin(e, 1), np.abs(e[:, 0] - e[:, 1]), g, b


_FB = None


def mel_of(audio):
    """audio (..., 4, n) float -> mel power (..., frames, 4, 40), same framing as the frame table."""
    global _FB
    if _FB is None:
        _FB = mel_fb()
    a = torch.as_tensor(np.ascontiguousarray(audio), dtype=torch.float32)
    sh = a.shape[:-1]
    S = torch.stft(a.reshape(-1, a.shape[-1]), NFFT, HOP, window=torch.hann_window(NFFT), center=True, return_complex=True).abs() ** 2
    m = torch.einsum("mf,bft->btm", _FB, S)                      # (B*4, frames, 40)
    m = m.reshape(*sh, m.shape[1], N_MELS)                        # (..., 4, frames, 40)
    return np.moveaxis(m.numpy(), -3, -2)                         # (..., frames, 4, 40)


# ---------------------------------------------------------------- window datasets for localisation
def window_data(length=1.0, step=0.5, gate=True, min_speech=0.3, max_bad=0.0, first_centre=None):
    """Windows with features and camera targets.

    gate: average levels over the speech frames of the window only (policy of notebook 01); else over all frames.
    Keeps windows with speech fraction >= min_speech, both positions known, and at most max_bad of excluded frames.
    first_centre: put the first window centre here (s), so that different lengths share the same centres.
    Returns dict: W, tc, sf (speech fraction), P (n, 2, 2), keep (bool over all windows), feats {name: (n, d)},
    move (n,) how far the pair midpoint moves inside the window (m, max minus min of each axis, combined).
    Features (all from the frame table, no camera):
      bb          broadband (300-4000 Hz) level per device, relative to the device mean           (4)
      rel4/8/16/32  the same in 4/8/16/32 bands, 300-4000 Hz                                    (4 x nb)
      rel8wide    8 bands over 100-7600 Hz                                                      (32)
      rel8+std    rel8 plus its frame-to-frame standard deviation inside the window             (64)
      abs8        absolute level per device and band (NOT relative: includes how loud the voice is)  (32)
      shape16     device-averaged spectral shape, 16 bands: timbre only, no inter-device information  (16)
    """
    F = frame_table(); T = len(F["t"])
    sp = load_speech(); bad = bad_frames(T)
    W = Windows(T, length, step, t_start=6.0 if first_centre is None else first_centre - length / 2)
    g = (sp & ~bad).astype(float)
    sf = W.mean(g)
    wgt = g if gate else (~bad).astype(float)
    P = positions_at(W.tc)
    badf = W.mean(bad.astype(float))
    keep = (sf >= min_speech) & ~np.isnan(P).any((1, 2)) & (badf <= max_bad)
    mel = F["mel"]
    feats = {}
    def relw(groups):
        return rel_levels(np.maximum(W.mean(band_power(mel, groups), wgt), 1e-12))
    feats["bb"] = relw([band_idx(300, 4000)])[..., 0]
    for nb in (4, 8, 16, 32):
        feats[f"rel{nb}"] = relw(group_bands(nb, 300, 4000)).reshape(len(W.tc), -1)
    feats["rel8wide"] = relw(group_bands(8, 100, 7600)).reshape(len(W.tc), -1)
    r8f = rel_levels(band_power(mel, group_bands(8, 300, 4000)))          # per frame (T, 4, 8)
    m1 = W.mean(r8f, wgt); m2 = W.mean(r8f ** 2, wgt)
    feats["rel8+std"] = np.concatenate([feats["rel8"], np.sqrt(np.maximum(m2 - m1 ** 2, 0)).reshape(len(W.tc), -1)], 1)
    feats["abs8"] = db(np.maximum(W.mean(band_power(mel, group_bands(8, 300, 4000)), wgt), 1e-12)).reshape(len(W.tc), -1)
    feats["shape16"] = spectral_shape(np.maximum(W.mean(band_power(mel, group_bands(16, 100, 7000)), wgt), 1e-12))
    feats = {k: np.nan_to_num(v[keep]) for k, v in feats.items()}
    tq = np.linspace(-length / 2, length / 2, 5)
    Pm = np.stack([positions_at(W.tc[keep] + d).mean(1) for d in tq], 1)          # (n, 5, 2)
    move = np.linalg.norm(np.nanmax(Pm, 1) - np.nanmin(Pm, 1), axis=1)
    return dict(W=W, tc=W.tc[keep], sf=sf[keep], P=P[keep], keep=keep, feats=feats, length=length, step=step, move=move)


def pair_err(pred, true):
    """Mean Euclidean error (cm) over consecutive column pairs (x, y), (x, y), ..."""
    k = pred.shape[1] // 2
    return np.mean([err_cm(pred[:, 2 * i:2 * i + 2], true[:, 2 * i:2 * i + 2]) for i in range(k)], 0)


def perm_err(pred4, true4):
    """Error for predicting both people when their order does not matter: the better of the two assignments."""
    e1 = pair_err(pred4, true4)
    e2 = pair_err(pred4, true4[:, [2, 3, 0, 1]])
    return np.minimum(e1, e2)


RIDGE_GRID = [0.1, 1, 10, 100, 1000, 10000]
KNN_GRID = [5, 10, 20, 40, 80, 160]


def oof_predict(X, Y, tc, model, folds, seeds=3, score=pair_err):
    """Out-of-fold predictions with per-fold hyperparameter choice on an inner time split.
    model: 'mean' | 'ridge' | 'knn' | 'mlp'. Returns predictions (n, d) and the chosen settings per fold."""
    pred = np.full(Y.shape, np.nan); chosen = []
    for tr, te in folds:
        a, v = inner_split(tr, tc)
        if model == "mean":
            pred[te] = Y[tr].mean(0); chosen.append(None); continue
        if model in ("ridge", "knn"):
            fn = ridge if model == "ridge" else knn
            grid = RIDGE_GRID if model == "ridge" else KNN_GRID
            best = min(grid, key=lambda g: score(fn(X[a], Y[a], X[v], g), Y[v]).mean())
            pred[te] = fn(X[tr], Y[tr], X[te], best); chosen.append(best)
        elif model == "mlp":
            pred[te] = np.mean([mlp(X[a], Y[a], X[te], X[v], Y[v], seed=s) for s in range(seeds)], 0); chosen.append("early stop")
    return pred, chosen
