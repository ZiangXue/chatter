"""Short single-speaker slices (notebook 04): can we tell, from a 100-500 ms slice of the mixture, that only one
person speaks in it, and do the speaker embeddings of such slices, merged per person, identify people?

Slices: non-overlapping, aligned to the 0.1 s label grid, length L in {0.1, 0.2, 0.5} s.
Labels from the true word activity `act` (fraction of each 0.1 s frame covered by a person's aligned words):
  solo      exactly one person has any word coverage in the slice, and their mean coverage is >= 0.5
  dominant  the person with the largest coverage in the slice (the person a merge would attribute it to)
Energy gate: slices below GATE_DB dBFS are dropped before anything else (mostly silence).
Caches: data/solo_cache/.
Usage: python solo.py train            # train the three classifiers, score val and test
       python solo.py embed            # ECAPA embedding of every gated val/test slice that is solo or selected
"""
import json
import sys
import time

import numpy as np
import soundfile as sf

import synthlib as S

CLIPS = S.DATA / "synth_clips"
CACHE = S.DATA / "solo_cache"
FS = S.FS
HZ = S.LABEL_HZ
LENGTHS = (0.1, 0.2, 0.5)
GATE_DB = -50.0
N_MELS, HOP = 64, 160                 # 10 ms mel frames


def names(split):
    return sorted(f.stem for f in (CLIPS / split).glob("*.npz"))


def load(split, name):
    x, _ = sf.read(CLIPS / split / f"{name}.wav", dtype="float32")
    return x, np.load(CLIPS / split / f"{name}.npz")["activity"].astype(np.float32)


def slice_table(x, act, L):
    """Per slice: start frame (0.1 s units), dBFS, solo flag, dominant person, dominant coverage, number of people
    with any coverage."""
    n = int(round(L * HZ)); K = act.shape[1] // n
    cov = act[:, :K * n].reshape(act.shape[0], K, n)            # (N, K, n)
    any_ = (cov > 0).any(2); mean = cov.mean(2)
    who = any_.sum(0); dom = mean.argmax(0); dmean = mean.max(0)
    seg = x[:K * n * FS // HZ].reshape(K, -1)
    db = 10 * np.log10((seg ** 2).mean(1) + 1e-12)
    return dict(start=np.arange(K) * n, db=db, solo=(who == 1) & (dmean >= 0.5), dom=dom, dcov=dmean, who=who)


# ------------------------------------------------------------------ classifier

def logmel(x):
    import torch, torchaudio
    m = torchaudio.transforms.MelSpectrogram(FS, n_fft=400, win_length=400, hop_length=HOP, n_mels=N_MELS)
    return torch.log(m(torch.from_numpy(x)) + 1e-6).numpy()      # (N_MELS, frames)


def build(split, L):
    """Gated slices of a split: mel features (n, N_MELS, T) float16, labels and bookkeeping."""
    T = int(round(L * 100)); X, rows = [], []
    for ci, nm in enumerate(names(split)):
        x, act = load(split, nm); t = slice_table(x, act, L); M = logmel(x)
        keep = np.where(t["db"] >= GATE_DB)[0]
        for k in keep:
            f0 = t["start"][k] * 10
            seg = M[:, f0:f0 + T]
            if seg.shape[1] < T:
                continue
            X.append(seg.astype(np.float16))
            rows.append((ci, k, t["solo"][k], t["dom"][k], t["dcov"][k], t["who"][k], t["db"][k]))
    R = np.array(rows, dtype=np.float32)
    return np.stack(X), dict(clip=R[:, 0].astype(int), k=R[:, 1].astype(int), solo=R[:, 2] > 0, dom=R[:, 3].astype(int),
                            dcov=R[:, 4], who=R[:, 5].astype(int), db=R[:, 6])


def model(T):
    import torch.nn as nn

    class SoloNet(nn.Module):
        """Small CNN over a log-mel slice -> logit of 'exactly one speaker'."""
        def __init__(self):
            super().__init__()
            c = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU())
            self.f = nn.Sequential(c(1, 32), c(32, 32), nn.MaxPool2d((2, 1)), c(32, 64), c(64, 64), nn.MaxPool2d((2, 1)),
                                   c(64, 128), nn.AdaptiveAvgPool2d((4, 1)))
            self.h = nn.Sequential(nn.Flatten(), nn.Linear(512, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 1))

        def forward(self, x):                                       # x: (B, N_MELS, T)
            return self.h(self.f(x[:, None])).squeeze(1)
    return SoloNet()


def average_precision(y, s):
    o = np.argsort(-s); y = y[o]; tp = np.cumsum(y)
    return float((tp / np.arange(1, len(y) + 1))[y].mean())


def train(L, epochs=12, seed=0, device="mps"):
    import torch
    torch.manual_seed(seed); np.random.seed(seed)
    Xtr, mtr = build("train", L); Xva, mva = build("val", L)
    mu, sd = Xtr.astype(np.float32).mean((0, 2), keepdims=True), Xtr.astype(np.float32).std((0, 2), keepdims=True)
    norm = lambda X: torch.from_numpy(((X.astype(np.float32) - mu) / sd))
    net = model(Xtr.shape[2]).to(device); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    pos = mtr["solo"].mean(); lossf = torch.nn.BCEWithLogitsLoss()
    best, log = (-1, None), []

    def score(X):
        net.eval(); out = []
        with torch.no_grad():
            for i in range(0, len(X), 4096):
                out.append(torch.sigmoid(net(norm(X[i:i + 4096]).to(device))).cpu().numpy())
        return np.concatenate(out)
    for ep in range(epochs):
        net.train(); perm = np.random.permutation(len(Xtr)); t0 = time.time()
        for i in range(0, len(perm), 512):
            b = perm[i:i + 512]
            xb = norm(Xtr[b]).to(device); yb = torch.from_numpy(mtr["solo"][b].astype(np.float32)).to(device)
            opt.zero_grad(); loss = lossf(net(xb), yb); loss.backward(); opt.step()
        ap = average_precision(mva["solo"], score(Xva)); log.append(round(ap, 4))
        print(f"L={L} epoch {ep + 1}: val AP {ap:.3f} ({time.time() - t0:.0f}s)", flush=True)
        if ap > best[0]:
            best = (ap, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()})
    net.load_state_dict(best[1])
    CACHE.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state=best[1], mu=mu, sd=sd, val_ap=log, train_pos=float(pos)), CACHE / f"solonet_{int(L * 1000)}ms.pt")
    for split, (X, m) in (("val", (Xva, mva)), ("test", build("test", L))):
        np.savez(CACHE / f"scores_{split}_{int(L * 1000)}ms.npz", score=score(X), **m)


# ------------------------------------------------------------------ embeddings

EMBED_MIN_SCORE = 0.1     # slices embedded: truly solo, or classifier score >= this (covers every threshold used)


def embed_slices(split, L, emb):
    """ECAPA embedding of the gated slices that are solo or have classifier score >= EMBED_MIN_SCORE, cached.
    Rows follow the score file; rows not embedded are zero."""
    f = CACHE / f"emb_{split}_{int(L * 1000)}ms.npy"
    if f.exists():
        return np.load(f)
    sc = np.load(CACHE / f"scores_{split}_{int(L * 1000)}ms.npz"); nm = names(split)
    todo = sc["solo"] | (sc["score"] >= EMBED_MIN_SCORE)
    n = int(round(L * HZ)); E = np.zeros((len(sc["k"]), 192), np.float32); last = None
    for r in np.where(todo)[0]:
        ci, k = sc["clip"][r], sc["k"][r]
        if ci != last:
            x, _ = load(split, nm[ci]); last = ci
        a = k * n * FS // HZ; E[r] = emb(x[a:a + n * FS // HZ])
    np.save(f, E)
    return E


def embed_concat(x_parts, emb):
    return emb(np.concatenate(x_parts))


if __name__ == "__main__":
    if sys.argv[1] == "train":
        for L in LENGTHS:
            train(L)
    elif sys.argv[1] == "embed":
        import enroll as R
        e = R.Embedder()
        for split in ("val", "test"):
            for L in LENGTHS:
                t = time.time(); embed_slices(split, L, e); print(f"embedded {split} {L}s ({time.time() - t:.0f}s)", flush=True)


# ------------------------------------------------------------------ analysis helpers (notebook 04)

def unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


def voices(split, ci):
    return json.load(open(CLIPS / split / f"{names(split)[ci]}.json"))["voices"]


def threshold_for_precision(y, s, p):
    """Lowest score threshold whose precision on (y, s) is at least p."""
    o = np.argsort(-s); prec = np.cumsum(y[o]) / np.arange(1, len(y) + 1)
    ok = np.where(prec >= p)[0]
    return float(s[o][ok.max()]) if len(ok) else float("inf")


def pr_curve(y, s):
    o = np.argsort(-s); tp = np.cumsum(y[o])
    return tp / max(y.sum(), 1), tp / np.arange(1, len(y) + 1)


def pyannote_solo(split, L, sc):
    """Per scored slice: does cached off-the-shelf pyannote (no count given) have exactly one speaker active
    throughout the slice?"""
    import diarize as D
    n = int(round(L * HZ)); out = np.zeros(len(sc["k"]), bool); nm = names(split); cache = {}
    for r, (ci, k) in enumerate(zip(sc["clip"], sc["k"])):
        if ci not in cache:
            rec = D.load("pyannote", "free", split, nm[ci])
            cache[ci] = D.hyp_matrix(rec["diarization"], 1200).sum(0)
        out[r] = (cache[ci][k * n:(k + 1) * n] == 1).all()
    return out


def by_person(sc, rows):
    """{(clip, person): row indices} for the given rows, person = dominant person of the slice."""
    d = {}
    for r in rows:
        d.setdefault((int(sc["clip"][r]), int(sc["dom"][r])), []).append(r)
    return d


def identify(split, groups, E, enr, rng=None, m=None, concat=None):
    """Merge the slices of each (clip, person) group (mean of embeddings, or one embedding of the concatenated
    audio when concat=(L, Embedder)) and identify it among the clip's people by cosine similarity with their
    30 s enrollment embedding. With m, a random subset of m slices (groups with fewer are skipped).
    Returns the share identified correctly and the number of groups used."""
    hits = []; nm = names(split); audio = {}
    for (ci, p), rows in groups.items():
        rows = np.asarray(rows)
        if m is not None:
            if len(rows) < m:
                continue
            rows = rng.choice(rows, m, replace=False)
        if concat is None:
            v = unit(E[rows].mean(0))
        else:
            L, emb = concat; n = int(round(L * HZ)) * FS // HZ
            if ci not in audio:
                audio = {ci: load(split, nm[ci])[0]}
            x = audio[ci]; sc_k = groups.k_of
            v = emb(np.concatenate([x[sc_k[r] * n:sc_k[r] * n + n] for r in sorted(rows)]))
        P = np.stack([enr(s, 30) for s in voices(split, ci)])
        hits.append(int(np.argmax(P @ v)) == p)
    return (float(np.mean(hits)) if hits else float("nan")), len(hits)


class Groups(dict):
    """by_person() result that also carries the slice index of every row (for concatenating audio)."""
    def __init__(self, d, k):
        super().__init__(d); self.k_of = k


def halves_auc(groups, E, m, rng):
    """Within-clip separability of merged embeddings: for every (clip, person) with >= 2m slices, two disjoint
    random sets of m slices, each merged by mean. Same-person score: cosine between its two halves;
    different-person scores: cosine between halves of different people in the same clip. Returns AUC."""
    halves = {}
    for (ci, p), rows in groups.items():
        if len(rows) >= 2 * m:
            r = rng.permutation(rows)
            halves.setdefault(ci, []).append((p, unit(E[r[:m]].mean(0)), unit(E[r[m:2 * m]].mean(0))))
    pos, neg = [], []
    for ci, hs in halves.items():
        for i, (p, a, b) in enumerate(hs):
            pos.append(a @ b)
            for q, c, d in hs[i + 1:]:
                neg += [a @ c, b @ d]
    if not pos or not neg:
        return float("nan"), 0
    pos, neg = np.array(pos), np.array(neg)
    auc = (pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean()
    return float(auc), len(pos)


# ------------------------------------------------------------------ energy labels (per-person tracks from stems.py)

def slice_sir(split, L):
    """Per scored slice: signal-to-interference ratio in dB of the loudest person's own track over all other
    people's tracks together, summed over the slice, and that person (the slice's owner by energy). Cached."""
    f = CACHE / f"sir_{split}_{int(L * 1000)}ms.npz"
    if f.exists():
        z = np.load(f); return z["sir"], z["owner"]
    sc = np.load(CACHE / f"scores_{split}_{int(L * 1000)}ms.npz"); nm = names(split); n = int(round(L * 100))
    sir = np.zeros(len(sc["k"]), np.float32); owner = np.zeros(len(sc["k"]), int); P = {}
    for r, (ci, k) in enumerate(zip(sc["clip"], sc["k"])):
        if ci not in P:
            P = {ci: np.load(S.DATA / "stems" / split / f"{nm[ci]}.npz")["power"]}
        e = P[ci][:, k * n:(k + 1) * n].sum(1); d = int(e.argmax())
        sir[r] = 10 * np.log10(e[d] / (e.sum() - e[d] + 1e-12) + 1e-12); owner[r] = d
    np.savez(f, sir=sir, owner=owner)
    return sir, owner


def ensure_embeddings(split, L, rows, emb):
    """Embed the given rows of the slice table that have no embedding yet; update the cache."""
    f = CACHE / f"emb_{split}_{int(L * 1000)}ms.npy"; E = np.load(f)
    sc = np.load(CACHE / f"scores_{split}_{int(L * 1000)}ms.npz"); nm = names(split)
    todo = [r for r in rows if not E[r].any()]; n = int(round(L * HZ)); last = None
    for r in sorted(todo, key=lambda r: sc["clip"][r]):
        ci, k = sc["clip"][r], sc["k"][r]
        if ci != last:
            x, _ = load(split, nm[ci]); last = ci
        a = k * n * FS // HZ; E[r] = emb(x[a:a + n * FS // HZ])
    np.save(f, E)
    return E, len(todo)


def group(sc, rows, owner):
    """Groups of rows by (clip, owner), carrying slice indices for concatenation."""
    d = {}
    for r in rows:
        d.setdefault((int(sc["clip"][r]), int(owner[r])), []).append(int(r))
    return Groups(d, sc["k"])


def halves_auc_concat(split, groups, m, rng, L, emb):
    """halves_auc with each half embedded from its slices' audio joined together (one ECAPA pass per half)."""
    n = int(round(L * HZ)) * FS // HZ; nm = names(split); halves = {}; x, last = None, None
    for (ci, p), rows in groups.items():
        if len(rows) < 2 * m:
            continue
        if ci != last:
            x, _ = load(split, nm[ci]); last = ci
        r = rng.permutation(rows); ks = groups.k_of
        cat = lambda rr: emb(np.concatenate([x[ks[i] * n:ks[i] * n + n] for i in sorted(rr)]))
        halves.setdefault(ci, []).append((p, cat(r[:m]), cat(r[m:2 * m])))
    pos, neg = [], []
    for ci, hs in halves.items():
        for i, (p, a, b) in enumerate(hs):
            pos.append(a @ b)
            for q, c, d in hs[i + 1:]:
                neg += [a @ c, b @ d]
    if not pos or not neg:
        return float("nan"), 0
    pos, neg = np.array(pos), np.array(neg)
    return float((pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean()), len(pos)


# ------------------------------------------------------------------ grouping without the oracle (notebook 04, part C)

def select(L, target=0.9, sir_db=10.0):
    """Score threshold chosen on val so that the selected slices have SIR >= sir_db with precision `target`."""
    v = np.load(CACHE / f"scores_val_{int(L * 1000)}ms.npz"); s, _ = slice_sir("val", L)
    return threshold_for_precision(s >= sir_db, v["score"], target)


def runs_of(sc, rows):
    """Chains of selected slices that are adjacent in time within a clip: list of row-index lists."""
    rows = sorted(rows, key=lambda r: (sc["clip"][r], sc["k"][r])); out = []
    for r in rows:
        if out and sc["clip"][out[-1][-1]] == sc["clip"][r] and sc["k"][out[-1][-1]] + 1 == sc["k"][r]:
            out[-1].append(r)
        else:
            out.append([r])
    return out


def run_embeddings(split, L, runs, emb, tag):
    """ECAPA embedding of each run's joined audio (one pass per run). Cached under `tag`."""
    f = CACHE / f"runemb_{split}_{int(L * 1000)}ms_{tag}.npy"
    if f.exists():
        return np.load(f)
    sc = np.load(CACHE / f"scores_{split}_{int(L * 1000)}ms.npz"); nm = names(split)
    n = int(round(L * HZ)) * FS // HZ; out = np.zeros((len(runs), 192), np.float32); last = None
    for i, rr in enumerate(runs):
        ci = sc["clip"][rr[0]]
        if ci != last:
            x, _ = load(split, nm[ci]); last = ci
        k0, k1 = sc["k"][rr[0]], sc["k"][rr[-1]] + 1
        out[i] = emb(x[k0 * n:k1 * n])
    np.save(f, out)
    return out


def ahc(X, thr=None, k=None):
    """Average-linkage agglomerative clustering on cosine distance; cut at distance thr or into k clusters."""
    from scipy.cluster.hierarchy import linkage, fcluster
    if len(X) == 1:
        return np.zeros(1, int)
    Z = linkage(unit(X), method="average", metric="cosine")
    return fcluster(Z, t=k, criterion="maxclust") - 1 if k is not None else fcluster(Z, t=thr, criterion="distance") - 1


def cluster_scores(true, pred):
    """Slice-weighted purity (share of each cluster from its main person), inverse purity (share of each person in
    their main cluster), ARI, number of clusters and of true people."""
    import baselines as B
    t = np.asarray(true); p = np.asarray(pred); C = np.zeros((t.max() + 1, p.max() + 1))
    np.add.at(C, (t, p), 1); n = C.sum()
    return dict(purity=C.max(0).sum() / n, inv_purity=C.max(1).sum() / n, ARI=B.ari(t, p),
                clusters=int((C.sum(0) > 0).sum()), people=int((C.sum(1) > 0).sum()))
