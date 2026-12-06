"""Baselines and metrics for the interaction task (README sections 3-5).

Baseline 1, positions only: `G` from pairwise distance per window (logistic model), plus a hard partition.
Baseline 2, floor: constant speaking probability; turn exchange spread evenly over pairs in a conversation.
Baseline 2, oracle diarization (upper bound of a diarize-then-match pipeline): true speech of every voice
is given, but voices are anonymous. Voices are matched to tracked people by a posterior over all
voice-to-person assignments, scored by how well voice-pair turn-taking agrees with positional `G`.
"""
import csv, itertools, json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

import synthlib as S

FRAME = 0.5          # S frame length (s)
HZ = S.LABEL_HZ
EPS = 1e-6


# ----------------------------------------------------------------------------------------------- data
def load_split(split):
    """All clips of a split, without audio (labels and positions only)."""
    d = S.OUT / split
    names = [r["clip"] for r in csv.DictReader(open(d / "index.csv"))]
    out = []
    for n in names:
        z = dict(np.load(d / f"{n}.npz"))
        z["activity"] = z["activity"].astype(np.float32)
        z["meta"] = json.load(open(d / f"{n}.json"))
        z["name"] = n
        out.append(z)
    return out


def s_frames(activity, frame=FRAME):
    """(N, 1200) word coverage at 10 Hz -> (N, K) coverage per frame."""
    f = int(round(frame * HZ)); K = activity.shape[1] // f
    return activity[:, :K * f].reshape(activity.shape[0], K, f).mean(-1)


def frame_conv(track_steps, K, frame=FRAME):
    """Conversation ID per person per S frame, from the 3 s steps."""
    k = np.minimum((np.arange(K) * frame / S.STEP).astype(int), track_steps.shape[1] - 1)
    return track_steps[:, k]


def windows_to_frames(Xw, starts, K, win=10.0, frame=FRAME):
    """(..., W) window values -> (..., K) frame values: mean over the windows covering each frame centre."""
    tc = (np.arange(K) + 0.5) * frame
    cov = (tc[None, :] >= starts[:, None]) & (tc[None, :] < starts[:, None] + win)     # (W, K)
    cov = cov / np.maximum(cov.sum(0, keepdims=True), 1)
    return Xw @ cov


# ----------------------------------------------------------------------------------------------- metrics
def auc(y, s):
    y = np.asarray(y, bool); s = np.asarray(s, float)
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    from scipy.stats import rankdata
    r = rankdata(s)
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def ap(y, s):
    y = np.asarray(y, bool); o = np.argsort(-np.asarray(s, float), kind="stable")
    y = y[o]; tp = np.cumsum(y)
    return (tp[y] / (np.nonzero(y)[0] + 1)).mean() if y.any() else np.nan


def brier(y_soft, p):
    return float(np.mean((np.asarray(p) - np.asarray(y_soft)) ** 2))


def logloss(y_soft, p):
    p = np.clip(p, 1e-4, 1 - 1e-4); y = np.asarray(y_soft)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def f1(y, yhat):
    y = np.asarray(y, bool); yhat = np.asarray(yhat, bool)
    tp = (y & yhat).sum(); return 2 * tp / max(y.sum() + yhat.sum(), 1)


# ----------------------------------------------------------------------------------------------- logistic regression
@dataclass
class Logistic:
    w: np.ndarray
    mu: np.ndarray
    sd: np.ndarray

    def predict(self, X):
        Z = (X - self.mu) / self.sd
        return 1 / (1 + np.exp(-(Z @ self.w[1:] + self.w[0])))


def fit_logistic(X, y_soft, l2=1e-3):
    """L2-regularised logistic regression on soft labels (cross-entropy)."""
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = np.c_[np.ones(len(X)), (X - mu) / sd]; y = np.asarray(y_soft, float)

    def f(w):
        z = Z @ w; p = 1 / (1 + np.exp(-z))
        loss = np.mean(np.logaddexp(0, z) - y * z) + l2 * (w[1:] ** 2).sum()
        g = Z.T @ (p - y) / len(y); g[1:] += 2 * l2 * w[1:]
        return loss, g
    w = minimize(f, np.zeros(Z.shape[1]), jac=True, method="L-BFGS-B").x
    return Logistic(w, mu, sd)


# ----------------------------------------------------------------------------------------------- baseline 1: positions -> G
def window_distance(pos, starts, win=10.0):
    """(N, T, 2) positions -> (N, N, W) mean pairwise distance in each window (NaN-aware)."""
    N = pos.shape[0]; D = np.full((N, N, len(starts)), np.nan)
    d = np.linalg.norm(pos[:, None] - pos[None, :], axis=-1)       # (N, N, T)
    ok = ~np.isnan(d); d0 = np.where(ok, d, 0.0)
    for w, s in enumerate(starts):
        a, b = int(round(s * HZ)), int(round((s + win) * HZ))
        n = ok[:, :, a:b].sum(-1)
        D[:, :, w] = np.where(n > 0, d0[:, :, a:b].sum(-1) / np.maximum(n, 1), np.nan)
    return D


def g_features(D, fill):
    """Pair features from window distances: distance, log distance, distance relative to each person's nearest."""
    D = np.where(np.isnan(D), fill, D)
    N = D.shape[0]; Dm = D + np.eye(N)[:, :, None] * 1e3
    near = Dm.min(1)                                           # (N, W) nearest other person
    r1 = D / (near[:, None, :] + 0.05); r2 = D / (near[None, :, :] + 0.05)
    return np.stack([D, np.log(D + 0.1), np.minimum(r1, r2), np.maximum(r1, r2)], -1)   # (N, N, W, F)


def pairs(N):
    return np.triu_indices(N, 1)


class PositionsG:
    """Baseline 1."""

    def fit(self, clips):
        Ds = [window_distance(c["positions"], c["G_starts"]) for c in clips]
        self.fill = float(np.nanmedian(np.concatenate([D[pairs(len(D))].ravel() for D in Ds])))
        X, y = [], []
        for c, D in zip(clips, Ds):
            iu = pairs(len(D)); X.append(g_features(D, self.fill)[iu].reshape(-1, 4)); y.append(c["G"][iu].ravel())
        self.model = fit_logistic(np.concatenate(X), np.concatenate(y))
        self.prior = float(np.concatenate(y).mean())
        return self

    def predict(self, c):
        D = window_distance(c["positions"], c["G_starts"]); N = len(D)
        P = self.model.predict(g_features(D, self.fill).reshape(-1, 4)).reshape(N, N, -1)
        P = (P + P.transpose(1, 0, 2)) / 2; P[np.arange(N), np.arange(N)] = 1.0
        return P, D


def partition(P, thr):
    """Hard partition per window: average-linkage clustering on 1 - P, cut at distance 1 - thr."""
    N, _, W = P.shape; H = np.zeros_like(P)
    for w in range(W):
        Dm = 1 - P[:, :, w]; np.fill_diagonal(Dm, 0)
        lab = fcluster(linkage(squareform(Dm, checks=False), "average"), 1 - thr, "distance")
        H[:, :, w] = lab[:, None] == lab[None, :]
    return H


# ----------------------------------------------------------------------------------------------- G evaluation
def g_table(clips, preds, dists, near=1.5):
    """Pool all pairs and windows. preds: list of (N, N, W) probabilities."""
    y, p, d = [], [], []
    for c, P, D in zip(clips, preds, dists):
        iu = pairs(len(P)); y.append(c["G"][iu].ravel()); p.append(P[iu].ravel()); d.append(D[iu].ravel())
    return np.concatenate(y), np.concatenate(p), np.concatenate(d)


def g_metrics(y, p, d, hard=None, near=1.5):
    yb = y >= 0.5
    amb_diff = (~yb) & (d <= near); amb_same = yb & (d > near); amb = amb_diff | amb_same
    out = dict(AUC=auc(yb, p), AP=ap(yb, p), Brier=brier(y, p), logloss=logloss(y, p),
               acc=np.mean(yb == (p >= 0.5)),
               AUC_ambiguous=auc(yb[amb], p[amb]),
               err_diff_near=np.mean(p[amb_diff] >= 0.5), err_same_far=np.mean(p[amb_same] < 0.5))
    if hard is not None:
        out.update(F1_partition=f1(yb, hard >= 0.5), acc_partition=np.mean(yb == (hard >= 0.5)))
    return out


# ----------------------------------------------------------------------------------------------- S evaluation
def s_metrics(clips, preds, frame=FRAME):
    """preds: list of (N, K) speaking probabilities. Attribution scores use frames with exactly one speaker."""
    y, p, mass_person, mass_conv, time_err = [], [], [], [], []
    for c, Sh in zip(clips, preds):
        St = s_frames(c["activity"], frame); K = St.shape[1]; Sh = Sh[:, :K]
        y.append(St.ravel()); p.append(Sh.ravel())
        yb = St >= 0.5; one = yb.sum(0) == 1
        conv = frame_conv(c["track_steps"], K, frame)
        tot = Sh.sum(0) + EPS
        for k in np.nonzero(one)[0]:
            i = int(np.argmax(yb[:, k]))
            mass_person.append(Sh[i, k] / tot[k])
            same = (conv[:, k] == conv[i, k]) if conv[i, k] >= 0 else (np.arange(len(Sh)) == i)
            mass_conv.append(Sh[same, k].sum() / tot[k])
        time_err.append(np.abs(Sh.sum(1) - St.sum(1)) / K)
    y, p = np.concatenate(y), np.concatenate(p)
    return dict(AUC=auc(y >= 0.5, p), AP=ap(y >= 0.5, p), Brier=brier(y, p),
                mass_on_speaker=np.mean(mass_person), mass_on_speaker_conv=np.mean(mass_conv),
                speak_time_err=np.mean(np.concatenate(time_err)))


# ----------------------------------------------------------------------------------------------- turn exchange
def true_transfers(c):
    """Floor transfers (from, to): consecutive turns within one conversation by different people."""
    seg = c["segments"]; seg = seg[(seg[:, 3] == 0) & (seg[:, 4] >= 0)]
    out = []
    for tid in np.unique(seg[:, 4]):
        s = seg[seg[:, 4] == tid]; s = s[np.argsort(s[:, 1])]
        out += [(int(a[0]), int(b[0])) for a, b in zip(s[:-1], s[1:]) if a[0] != b[0]]
    return out


def exchange_matrix(transfers, N):
    E = np.zeros((N, N))
    for a, b in transfers:
        E[a, b] += 1
    return E


def exchange_score(E_true, E_hat):
    """Histogram intersection of the normalised directed exchange matrices (1 = identical)."""
    a = E_true / max(E_true.sum(), EPS); b = E_hat / max(E_hat.sum(), EPS)
    return float(np.minimum(a, b).sum())


# ----------------------------------------------------------------------------------------------- floors
def exchange_positions(Gp):
    """Turn exchange from positions only: every pair in a conversation exchanges equally often."""
    N = len(Gp); return Gp.sum(-1) * (1 - np.eye(N))


# ----------------------------------------------------------------------------------------------- baseline 2: oracle diarization
def voice_turns(seg, min_dur=1.0):
    """Diarization-style turns from a voice's segments: no backchannel or conversation labels, only duration."""
    return seg[(seg[:, 2] - seg[:, 1]) >= min_dur]


def pair_audio_features(A, starts, seg, ctx=(10.0, 120.0), win=10.0, handover=1.5):
    """Turn-taking features of every voice pair per window, from binary 10 Hz activity A (V, T) and
    diarization turns `seg` (voice, start, end, ...). Each feature set is computed over the window
    extended by +-ctx s; several context lengths are concatenated. Returns (V, V, W, 9 * len(ctx))."""
    V, T = A.shape; A = A.astype(np.float32); out = []
    for cx in ctx:
        Fw = []
        for s0 in starts:
            a, b = max(0, int((s0 - cx) * HZ)), min(T, int((s0 + win + cx) * HZ))
            X = A[:, a:b]; n = X.shape[1]
            act = X.mean(1); both = X @ X.T / n; ind = np.outer(act, act)
            one = ((X[:, None] + X[None]) == 1).mean(-1); none = ((X[:, None] + X[None]) == 0).mean(-1)
            t0, t1 = a / HZ, b / HZ
            st = seg[(seg[:, 1] >= t0) & (seg[:, 1] < t1)]; en = seg[(seg[:, 2] >= t0) & (seg[:, 2] < t1)]
            H = np.zeros((V, V))                         # handovers: u starts within +-1.5 s of v's turn end
            for v, _, ev, *_ in en:
                nxt = st[(st[:, 1] > ev - handover) & (st[:, 1] < ev + handover) & (st[:, 0] != v)]
                for u in np.unique(nxt[:, 0]):
                    H[int(v), int(u)] += 1
            nt = np.bincount(en[:, 0].astype(int), minlength=V) + 1
            Hs = H + H.T
            lo = np.minimum(act[:, None], act[None]); hi = np.maximum(act[:, None], act[None])
            lr = np.log((both + 1e-3) / (ind + 1e-3))
            Fw.append(np.stack([lr, both / (lo + 1e-3), one, none, Hs, Hs / np.sqrt(np.outer(nt, nt)), lo, hi, lr * lo], -1))
        out.append(np.stack(Fw, 2))
    return np.concatenate(out, -1)


class MLP:
    """Small binary classifier on soft labels (2 x 64 ReLU), fixed seed."""

    def fit(self, X, y, epochs=30, seed=0):
        import torch
        torch.manual_seed(seed)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        self.net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 64), torch.nn.ReLU(),
                                       torch.nn.Linear(64, 64), torch.nn.ReLU(), torch.nn.Linear(64, 1))
        opt = torch.optim.Adam(self.net.parameters(), 1e-3, weight_decay=1e-4)
        Xt = torch.tensor((X - self.mu) / self.sd, dtype=torch.float32); yt = torch.tensor(y, dtype=torch.float32)
        for _ in range(epochs):
            perm = torch.randperm(len(Xt))
            for i in range(0, len(perm), 512):
                j = perm[i:i + 512]
                loss = torch.nn.functional.binary_cross_entropy_with_logits(self.net(Xt[j]).squeeze(1), yt[j])
                opt.zero_grad(); loss.backward(); opt.step()
        return self

    def predict(self, X):
        import torch
        with torch.no_grad():
            return torch.sigmoid(self.net(torch.tensor((X - self.mu) / self.sd, dtype=torch.float32))).squeeze(1).numpy()


class OracleMatch:
    """Baseline 2 upper bound: true anonymous voice activity + positions -> S, G and turn exchange."""

    def __init__(self, posg: PositionsG, min_turn=1.0):
        self.posg = posg; self.min_turn = min_turn
        self._perms = {}

    # -- audio-only pair model: P(same conversation | voice-pair turn-taking)
    def _feats(self, c, A, seg):
        return pair_audio_features(A, c["G_starts"], voice_turns(seg, self.min_turn))

    def fit(self, clips):
        X, y = [], []
        for c in clips:
            A = c["activity"] >= 0.5; F = self._feats(c, A, c["segments"]); iu = pairs(len(A))
            X.append(F[iu].reshape(-1, F.shape[-1])); y.append(c["G"][iu].ravel())
        y = np.concatenate(y)
        self.audio = MLP().fit(np.concatenate(X), y); self.prior = float(y.mean())
        return self

    def perms(self, N):
        if N not in self._perms:
            self._perms[N] = np.array(list(itertools.permutations(range(N))), np.int8)
        return self._perms[N]

    def scores(self, c, rng, ceiling=False):
        """Shuffle voices, then score every voice -> person assignment. Returns a dict for `predict`.
        ceiling=True replaces both evidence sources by the truth: voice-pair evidence and positional G are the
        true G (clipped to 0.02-0.98). This is the identifiability limit of matching by conversation structure."""
        N = c["activity"].shape[0]; sigma = rng.permutation(N)          # voice v is person sigma[v]
        A = (c["activity"] >= 0.5)[sigma]
        seg = c["segments"].copy(); inv = np.argsort(sigma); seg[:, 0] = inv[seg[:, 0].astype(int)]
        Gp, D = self.posg.predict(c)
        if ceiling:
            Gp = np.clip(c["G"], 0.02, 0.98); Y = Gp[np.ix_(sigma, sigma)]
        else:
            F = self._feats(c, A, seg)
            Y = self.audio.predict(F.reshape(-1, F.shape[-1])).reshape(N, N, -1)
            Y = np.clip((Y + Y.transpose(1, 0, 2)) / 2, 1e-3, 1 - 1e-3)
        R = (Y / (1 - Y)) / (self.prior / (1 - self.prior))                # audio likelihood ratio (V, V, W)
        Gp = np.clip(Gp, 1e-3, 1 - 1e-3)
        P = self.perms(N); iv, iw = pairs(N)
        sc = np.zeros(len(P))
        for a in range(0, len(P), 8192):
            Pc = P[a:a + 8192]
            g = Gp[Pc[:, iv], Pc[:, iw]]                                    # (M, pairs, W)
            sc[a:a + 8192] = np.log(g * R[iv, iw][None] + 1 - g).sum((1, 2))
        return dict(N=N, sigma=sigma, A=A, seg=seg, Y=Y, R=R, Gp=Gp, D=D, score=sc)

    def true_assignment_loglik(self, sc, tau, extra=None):
        """Mean log posterior of each voice's true person (used to choose temperatures)."""
        M, _ = self.posterior(sc, tau, extra)
        return float(np.log(M[np.arange(sc["N"]), sc["sigma"]] + 1e-9).mean())

    def posterior(self, sc, tau, extra=None):
        """Marginal M[v, i] = P(voice v is person i) and pairwise marginals M2[v, u, i, j].
        tau=None drops the structure term; `extra` adds per-assignment log weights (e.g. enrollment)."""
        N = sc["N"]; P = self.perms(N)
        lw = np.zeros(len(P)) if tau is None else sc["score"] / tau
        if extra is not None:
            lw = lw + extra
        w = np.exp(lw - lw.max()); w /= w.sum()
        keep = w > 1e-7 * w.max(); P, w = P[keep], w[keep]
        O = np.eye(N, dtype=np.float64)[P]                                  # (M, V, N)
        M = np.einsum("m,mvi->vi", w, O)
        M2 = np.einsum("m,mvi,muj->vuij", w, O, O)
        return M, M2

    def assignment_score(self, C):
        """Per-assignment sum of voice-to-person scores C[v, i] (e.g. enrollment similarity)."""
        P = self.perms(len(C)); return C[np.arange(len(C))[None, :], P].sum(1)

    def predict(self, sc, tau, frame=FRAME, extra=None):
        M, M2 = self.posterior(sc, tau, extra)
        N, Gp, R = sc["N"], sc["Gp"], sc["R"]
        # S: each voice's frames spread over people by M
        Av = s_frames(sc["A"].astype(np.float32), frame)
        Sh = M.T @ Av
        # G: posterior same-conversation probability per person pair, averaged over assignments
        post = lambda g, r: g * r / (g * r + 1 - g)
        G = np.einsum("vuij,vuijw->ijw", M2, post(Gp[None, None], R[:, :, None, None]))
        G[np.arange(N), np.arange(N)] = 1.0
        # turn exchange: candidate previous speaker of every voice turn, weighted by timing and pair posterior
        E = np.zeros((N, N)); turns = voice_turns(sc["seg"], self.min_turn)
        starts = np.arange(len(Gp[0, 0])) * 5.0
        for u, s, e, *_ in turns:
            u = int(u); w = int(np.clip(np.floor((s - 5.0) / 5.0), 0, len(starts) - 1))
            cand = turns[(turns[:, 0] != u) & (turns[:, 1] < s)]
            fto = s - cand[:, 2]; ok = (fto > -1.5) & (fto < 1.5); cand, fto = cand[ok], fto[ok]
            if not len(cand):
                continue
            Wt = np.zeros((N, N))
            for (v, *_), f in zip(cand, fto):
                Wt += np.exp(-abs(f - 0.2) / 0.5) * M2[int(v), u] * post(Gp[:, :, w], R[int(v), u, w])
            if Wt.sum() > 0:
                E += Wt / Wt.sum()
        return dict(S=Sh, G=G, E=E, M=M, D=sc["D"], sigma=sc["sigma"])


# ----------------------------------------------------------------------------------------------- audio
def load_audio(split, name):
    import soundfile as sf
    x, _ = sf.read(S.OUT / split / f"{name}.wav", dtype="float32"); return x


def energy_features(x, frame=FRAME, sub=0.02):
    """Per S frame: mean, 90th percentile and max of 20 ms sub-frame levels (dB)."""
    n = int(sub * S.FS); m = int(round(frame / sub)); K = len(x) // (n * m)
    e = 10 * np.log10((x[:K * n * m].reshape(K, m, n) ** 2).mean(-1) + 1e-10)
    return np.stack([e.mean(1), np.percentile(e, 90, axis=1), e.max(1)], -1)


class EnergyVAD:
    """P(someone speaks in the frame) from frame energy; logistic regression trained on `train`."""

    def fit(self, clips, split):
        X = np.concatenate([energy_features(load_audio(split, c["name"])) for c in clips])
        y = np.concatenate([(s_frames(c["activity"]) >= 0.5).any(0) for c in clips])
        self.model = fit_logistic(X, y.astype(float)); return self

    def predict(self, audio):
        return self.model.predict(energy_features(audio))


# ----------------------------------------------------------------------------------------------- question 1: group level
def group_table(clips, preds, frame=FRAME):
    """Per frame and conversation present in it: truth = a member speaks, prediction = sum of members' S.
    Also the share of predicted mass on the active conversation, in frames with exactly one active conversation.
    People in no conversation are left out (they do not speak)."""
    y, p, mass = [], [], []
    for c, Sh in zip(clips, preds):
        St = s_frames(c["activity"], frame) >= 0.5; K = St.shape[1]; Sh = Sh[:, :K]
        conv = frame_conv(c["track_steps"], K, frame)
        for k in range(K):
            ids = np.unique(conv[:, k][conv[:, k] >= 0])
            act = np.array([St[conv[:, k] == g, k].any() for g in ids])
            sc = np.array([Sh[conv[:, k] == g, k].sum() for g in ids])
            y.append(act); p.append(sc)
            if act.sum() == 1:
                mass.append(sc[act].sum() / (Sh[:, k].sum() + EPS))
    y, p = np.concatenate(y), np.concatenate(p)
    return dict(AUC=auc(y, p), AP=ap(y, p), mass_on_active_group=float(np.mean(mass)), positive_rate=float(y.mean()))


# ----------------------------------------------------------------------------------------------- question 0: audio-only structure
def ari(a, b):
    """Adjusted Rand index between two labelings of the same items."""
    a = np.unique(a, return_inverse=True)[1]; b = np.unique(b, return_inverse=True)[1]
    n = len(a)
    if n < 2:
        return np.nan
    M = np.zeros((a.max() + 1, b.max() + 1)); np.add.at(M, (a, b), 1)
    c2 = lambda x: x * (x - 1) / 2
    s, sa, sb = c2(M).sum(), c2(M.sum(1)).sum(), c2(M.sum(0)).sum()
    exp = sa * sb / c2(n); mx = (sa + sb) / 2
    return 1.0 if mx == exp else (s - exp) / (mx - exp)


def window_units(c, sigma, A, starts, ctx=10.0, win=10.0):
    """For each window: the voices that speak within the window +-ctx s, and their true conversation at the
    window centre (a voice whose person is in no conversation is its own group)."""
    out = []
    for w, s0 in enumerate(starts):
        a, b = max(0, int((s0 - ctx) * HZ)), int((s0 + win + ctx) * HZ)
        voices = np.nonzero(A[:, a:b].any(1))[0]
        k = min(int((s0 + win / 2) / S.STEP), c["track_steps"].shape[1] - 1)
        lab = c["track_steps"][sigma[voices], k].astype(int)
        lab = np.where(lab >= 0, lab, 1000 + voices)
        out.append((w, voices, lab))
    return out


def cluster(Pw, thr):
    """Average-linkage partition of items from a same-group probability matrix, cut at 1 - thr."""
    n = len(Pw)
    if n == 1:
        return np.zeros(1, int)
    Dm = 1 - Pw; np.fill_diagonal(Dm, 0)
    return fcluster(linkage(squareform(Dm, checks=False), "average"), 1 - thr, "distance")


def sizes(lab):
    return tuple(sorted(np.unique(lab, return_counts=True)[1], reverse=True))


def structure_metrics(pairs_):
    """pairs_: list of (true labels, predicted labels) per window."""
    cnt = [len(set(t)) == len(set(p)) for t, p in pairs_]
    sz = [sizes(t) == sizes(p) for t, p in pairs_]
    r = [ari(t, p) for t, p in pairs_ if len(t) >= 2]
    return dict(count_exact=float(np.mean(cnt)), sizes_exact=float(np.mean(sz)), ARI=float(np.nanmean(r)), windows=len(pairs_))
