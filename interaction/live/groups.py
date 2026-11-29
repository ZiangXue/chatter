"""Conversation groups G from positions, for the live viewer (README 7.5): logistic regression on pairwise distance
features over the last 10 s (baselines.PositionsG, fitted on the 2 min train clips), then average-linkage clustering
cut at p(same group) = 0.5."""
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import baselines as B   # noqa: E402
import synthlib as S    # noqa: E402

CACHE = S.DATA / "diar_cache" / "live_positions_g.pkl"
WIN_S = 10.0


def model():
    if CACHE.exists():
        return pickle.load(open(CACHE, "rb"))
    pg = B.PositionsG().fit(B.load_split("train"))
    CACHE.parent.mkdir(parents=True, exist_ok=True); pickle.dump(pg, open(CACHE, "wb"))
    return pg


def distances(pos):
    """(N, T, 2) positions of the last window -> (N, N) mean pairwise distance (NaN-aware)."""
    d = np.linalg.norm(pos[:, None] - pos[None, :], axis=-1)
    with np.errstate(invalid="ignore"):
        return np.nanmean(d, axis=-1) if d.shape[-1] else np.full(d.shape[:2], np.nan)


def groups(pg, pos):
    """pos (N, T, 2) of the last WIN_S seconds (or (N, 2) for fixed positions). Returns (P (N, N), labels (N,))."""
    pos = np.asarray(pos, float)
    D = distances(pos[:, None] if pos.ndim == 2 else pos)
    N = len(D)
    if N < 2:
        return np.ones((N, N)), np.zeros(N, int)
    P = pg.model.predict(B.g_features(D[:, :, None], pg.fill).reshape(-1, 4)).reshape(N, N)
    P = (P + P.T) / 2; np.fill_diagonal(P, 1.0)
    Dm = 1 - P; np.fill_diagonal(Dm, 0)
    lab = fcluster(linkage(squareform(np.clip(Dm, 0, None), checks=False), "average"), 0.5, "distance") - 1
    return P, lab
