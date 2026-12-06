"""Voice profiles over long recordings, batch and online (notebook 07).

Pipeline on a recording (no enrollment; truth only for scoring):
  1. score every 100 ms slice with the notebook 04 classifier; keep slices above the -50 dBFS gate and above the
     threshold chosen on 2 min val clips for 90% SIR >= 10 dB;
  2. chain adjacent kept slices into runs; runs of at least `min_s` seconds are seeds;
  3. embed each seed's audio with an embedder (embedders.Embed);
  4a. batch: cluster all seeds heard up to time T (agglomerative, cosine, average linkage);
  4b. online: take seeds in time order; join the most similar profile if its cosine is at least `thr`, else start a
      new profile; a profile is the normalised mean of its seed embeddings.
Truth: each slice's owner is the loudest person in it (per-person power from longclips.py).
"""
import json

import numpy as np
import soundfile as sf

import solo as O
import synthlib as S

LONG = S.DATA / "long_clips"
CACHE = O.CACHE / "long"
HZ = 10
N = O.FS // HZ


def names(split):
    return sorted(f.stem for f in (LONG / split).glob("*.npz"))


def load(split, name):
    x, _ = sf.read(LONG / split / f"{name}.wav", dtype="float32"); z = np.load(LONG / split / f"{name}.npz")
    return x, z


def slice_scores(split, name):
    """Classifier score and dBFS of every 100 ms slice (cached)."""
    f = CACHE / f"scores_{split}_{name}.npz"
    if f.exists():
        z = np.load(f); return z["score"], z["db"]
    import torch
    d = torch.load(O.CACHE / "solonet_100ms.pt", map_location="cpu", weights_only=False)
    net = O.model(10); net.load_state_dict(d["state"]); net.eval()
    x, _ = load(split, name); K = len(x) // N; M = O.logmel(x)
    X = np.stack([M[:, k * 10:k * 10 + 10] for k in range(K)]).astype(np.float32)
    X = (X - d["mu"]) / d["sd"]
    with torch.no_grad():
        s = torch.sigmoid(net(torch.from_numpy(X).float())).numpy()
    db = 10 * np.log10((x[:K * N].reshape(K, N) ** 2).mean(1) + 1e-12)
    CACHE.mkdir(parents=True, exist_ok=True); np.savez(f, score=s, db=db)
    return s, db


def owners(z):
    P = z["power"]; K = P.shape[1] // 10
    return P[:, :K * 10].reshape(len(P), K, 10).sum(2).argmax(0)


def seeds(split, name, min_s):
    """Seed runs: list of (first slice, last slice + 1)."""
    s, db = slice_scores(split, name); keep = (s >= O.select(0.1, 0.9)) & (db >= O.GATE_DB)
    runs, k = [], 0
    while k < len(keep):
        if keep[k]:
            j = k
            while j < len(keep) and keep[j]:
                j += 1
            if (j - k) / HZ >= min_s - 1e-9:
                runs.append((k, j))
            k = j
        else:
            k += 1
    return runs


def seed_embeddings(split, name, min_s, embedder, em=None):
    f = CACHE / f"seedemb_{embedder}_{min_s}_{split}_{name}.npy"
    if f.exists():
        return np.load(f)
    import embedders as M
    em = em or M.Embed(embedder); x, _ = load(split, name)
    E = np.stack([em.one(x[a * N:b * N]) for a, b in seeds(split, name, min_s)])
    np.save(f, E)
    return E


def online_profiles(E, thr):
    """Sequential assignment: returns the profile index of every seed, in order."""
    sums, lab = [], []
    for e in E:
        if sums:
            P = np.stack(sums); P = P / np.linalg.norm(P, axis=1, keepdims=True); sim = P @ e; j = int(sim.argmax())
            if sim[j] >= thr:
                sums[j] = sums[j] + e; lab.append(j); continue
        sums.append(e.copy()); lab.append(len(sums) - 1)
    return np.array(lab)


def score(split, name, runs, lab, T, own=None):
    """Scores of a seed labelling restricted to seeds that end by T seconds.
    Returns ARI over seed slices, people speaking by T, people with a usable profile (at least 1 s of seed speech,
    purity >= 0.8, they are its main person), and number of profiles with at least 1 s of seed speech."""
    import baselines as B
    _, z = load(split, name); own = owners(z) if own is None else own
    act = z["activity"].astype(np.float32) >= 0.5; speaking = set(np.where(act[:, :int(T * HZ)].any(1))[0])
    idx = [i for i, (a, b) in enumerate(runs) if b / HZ <= T + 1e-9]
    if not idx:
        return dict(ARI=np.nan, speaking=len(speaking), usable=0, profiles=0)
    tl = np.concatenate([own[runs[i][0]:runs[i][1]] for i in idx]); pl = np.concatenate([[lab[i]] * (runs[i][1] - runs[i][0]) for i in idx])
    usable, prof = set(), 0
    for g in np.unique(pl):
        c = np.bincount(tl[pl == g]); big = (pl == g).sum() >= MIN_PROFILE_SLICES; prof += big
        if big and c.max() / c.sum() >= 0.8:
            usable.add(int(c.argmax()))
    return dict(ARI=B.ari(tl, pl), speaking=len(speaking), usable=len(usable & speaking), profiles=prof)


MIN_PROFILE_SLICES = 10      # a usable profile holds at least 1 s of seed speech and is at least 80% one person

GRID = np.round(np.arange(0.3, 1.21, 0.05), 2)          # cosine distance (batch) or 1 - similarity (online)


def run(split, embedder, min_s, mode, thr, T, em=None):
    """Aggregate scores over the recordings of a split at horizon T (seconds) for one setting."""
    res = []
    for nm in names(split):
        runs = seeds(split, nm, min_s); E = seed_embeddings(split, nm, min_s, embedder, em)
        idx = [i for i, (a, b) in enumerate(runs) if b / HZ <= T + 1e-9]
        if mode == "batch":
            lab = np.full(len(runs), -1); lab[idx] = O.ahc(E[idx], thr=thr) if len(idx) > 1 else 0
        else:
            lab = online_profiles(E, 1 - thr)          # online labels never depend on the future
        res.append(score(split, nm, runs, lab, T))
    sp = sum(r["speaking"] for r in res)
    return dict(ARI=float(np.nanmean([r["ARI"] for r in res])), usable=sum(r["usable"] for r in res) / sp,
                profiles_per_person=sum(r["profiles"] for r in res) / sp)


def tune(embedder, min_s, mode, T=210.0, em=None):
    """Threshold maximising mean ARI on the val long recordings at horizon T."""
    vals = [run("val", embedder, min_s, mode, g, T, em)["ARI"] for g in GRID]
    return float(GRID[int(np.nanargmax(vals))])
