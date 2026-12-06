"""Profile building with tight clustering, purification and merging (notebook 09).

Notebook 08 diagnostics: with the val-tuned seed threshold, about half of the profiles with >= 1 s of speech mix
2-3 people, because the clustering chains seeds of different people; pure profiles of one person, however, are
easy to recognise as such (pair AUC 0.955). Hence, on the seeds heard up to time T (no enrollment, no truth):
  1. cluster:  agglomerative clustering of the seed embeddings (average linkage, cosine) at a TIGHT threshold t1;
  2. purify:   for each cluster, embed its joined audio; drop seeds whose cosine to it is below q;
  3. keep:     clusters with >= min_frag slices become fragments; embed each fragment's joined audio;
  4. merge:    agglomerative clustering of the fragment embeddings at threshold t2; optionally cap the number of
               profiles at the number of tracked people N (known from the positions);
  5. profile:  merged groups with >= 1 s of seed speech; embed the joined audio of each.
The truth (slice owners) is used only to score. Embeddings of joined audio are memoised per recording.
"""
import numpy as np

import online as LG
from solo import ahc

EMB, MIN_S, MIN_SLICES, MAX_AUDIO_S = "student", 0.2, 10, 60.0


class Recording:
    """Seeds, seed embeddings, audio and (for scoring only) slice owners of one long recording."""

    def __init__(self, split, name, em):
        self.x, z = LG.load(split, name)
        self.runs = LG.seeds(split, name, MIN_S)
        self.E = LG.seed_embeddings(split, name, MIN_S, EMB, em)
        self.own = LG.owners(z); self.act = z["activity"].astype(np.float32) >= .5
        self.people = len(self.act); self.em = em; self.memo = {}

    def embed(self, seeds):
        """Unit embedding of the joined audio of a set of seeds (at most MAX_AUDIO_S, longest seeds first)."""
        key = frozenset(seeds)
        if key not in self.memo:
            ss = sorted(seeds, key=lambda i: self.runs[i][0] - self.runs[i][1])
            parts, n = [], 0
            for i in ss:
                a, b = self.runs[i]; parts.append(self.x[a * LG.N:b * LG.N]); n += b - a
                if n >= MAX_AUDIO_S * LG.HZ:
                    break
            self.memo[key] = self.em.one(np.concatenate(parts))
        return self.memo[key]

    def size(self, seeds):
        return sum(self.runs[i][1] - self.runs[i][0] for i in seeds)

    def counts(self, seeds):
        return np.bincount(np.concatenate([self.own[a:b] for a, b in (self.runs[i] for i in seeds)]), minlength=self.people)


def build(r, T, t1, q=None, t2=None, cap=False, min_frag=MIN_SLICES):
    """Profiles from the seeds heard up to T s. Returns (embeddings (P, d), list of seed-index lists)."""
    idx = np.array([i for i, (a, b) in enumerate(r.runs) if b / LG.HZ <= T + 1e-9])
    if len(idx) < 2:
        return np.zeros((0, r.E.shape[1])), []
    lab = ahc(r.E[idx], thr=t1)
    groups = [list(idx[lab == g]) for g in np.unique(lab)]
    if q is not None:                                                     # 2. purify
        pure = []
        for g in groups:
            if r.size(g) >= MIN_SLICES and len(g) > 1:
                p = r.embed(g); g = [i for i in g if r.E[i] @ p >= q]
            pure.append(g)
        groups = [g for g in pure if g]
    frags = [g for g in groups if r.size(g) >= min_frag]                  # 3. fragments
    if not frags:
        return np.zeros((0, r.E.shape[1])), []
    F = np.stack([r.embed(g) for g in frags])
    if t2 is None and not cap:
        frags = [g for g in frags if r.size(g) >= MIN_SLICES]
        return (np.stack([r.embed(g) for g in frags]) if frags else np.zeros((0, r.E.shape[1]))), frags
    lab = ahc(F, thr=t2) if t2 is not None else np.zeros(len(F), int)   # 4. merge
    if t2 is None:
        lab = np.arange(len(F))
    if cap and lab.max() + 1 > r.people:
        lab = ahc(F, k=r.people)
    merged = [sum((frags[k] for k in np.where(lab == g)[0]), []) for g in np.unique(lab)]
    merged = [g for g in merged if r.size(g) >= MIN_SLICES]           # profiles hold >= 1 s
    if not merged:
        return np.zeros((0, r.E.shape[1])), []
    return np.stack([r.embed(g) for g in merged]), merged             # 5. profiles


def score(r, T, groups):
    """Profile metrics at T: speaking people, profiles, impure profiles, covered people (a pure profile, >= 80%),
    pure profiles. Truth used here only."""
    speaking = int(r.act[:, :int(T * LG.HZ)].any(1).sum())
    pure_owners, impure = [], 0
    for g in groups:
        c = r.counts(g)
        if c.max() / c.sum() >= .8:
            pure_owners.append(int(c.argmax()))
        else:
            impure += 1
    return np.array([speaking, len(groups), impure, len(set(pure_owners)), len(pure_owners)], float)


def summary(tot):
    """(profiles per speaking person, impure share, covered share, pure profiles per covered person)."""
    s, n, imp, cov, pure = tot
    return n / s, imp / max(1, n), cov / s, pure / max(1, cov)


# ---- diarization with the profiles (pyannote segmentation; local speakers assigned to the closest profile) ----

def local_cache(split, name, p, em):
    """pyannote segmentation, speaker count and student embedding of every (window, local speaker) of a recording,
    cached in data/diar_cache/long/local/<split>/<name>.pkl (the profile-independent part of profile diarization)."""
    import pickle
    import torch
    import diarize as D
    f = D.OUT / "long" / "local" / split / f"{name}.pkl"
    if f.exists():
        return pickle.load(open(f, "rb"))
    f.parent.mkdir(parents=True, exist_ok=True)
    x, _ = LG.load(split, name); fs = LG.O.FS
    w = {"waveform": torch.from_numpy(x)[None], "sample_rate": fs}
    seg = p._segmentation(w); frames = p._segmentation.model.receptive_field
    count = p.speaker_count(seg, frames, warm_up=(0.0, 0.0)); C, F, Lc = seg.data.shape
    rel = np.array([frames[k].middle for k in range(F)]); hop = int(fs * 10 / F); keys, embs = [], []
    for c in range(C):
        a = int(seg.sliding_window[c].start * fs); win = x[a:a + int(10 * fs)]
        win = np.pad(win, (0, max(0, int(10 * fs) - len(win))))
        act = np.nan_to_num(seg.data[c]) > 0.5; alone = act & (act.sum(1, keepdims=True) == 1)
        for j in range(Lc):
            m = alone[:, j] if alone[:, j].sum() * (10 / F) >= 0.5 else act[:, j]
            if m.sum() * (10 / F) < 0.2:
                continue
            idx = np.clip((rel[m] * fs).astype(int), hop // 2, len(win) - hop // 2)
            keys.append((c, j)); embs.append(em.one(np.concatenate([win[i - hop // 2:i + hop // 2] for i in idx])))
    out = dict(seg=seg, count=count, keys=keys, emb=np.stack(embs))
    pickle.dump(out, open(f, "wb"))
    return out


def diarize_with(p, loc, P):
    """Turns [(start, end, speaker)] from assigning every local speaker to its most similar profile in P."""
    import diarize as D
    from pyannote.core import SlidingWindowFeature
    seg, count = loc["seg"], loc["count"]; C, F, Lc = seg.data.shape; hard = np.full((C, Lc), -2, int)
    if len(P) == 0:
        return []
    lab = np.argmax(loc["emb"] @ P.T, 1)
    for (c, j), l in zip(loc["keys"], lab):
        hard[c, j] = int(l)
    cnt = SlidingWindowFeature(np.minimum(count.data, hard.max() + 1).astype(np.int8), count.sliding_window)
    ann = p.to_annotation(p.reconstruct(seg, hard, cnt), min_duration_on=0.0, min_duration_off=p.segmentation.min_duration_off)
    return D.turns(ann)


def errors(r, turns):
    """[true speech, missed, false alarm, confusion, output speakers, speaking people] with one one-to-one matching
    of output speakers to people over the whole recording."""
    import diarize as D
    R = r.act[r.act.any(1)]
    H = D.hyp_matrix(turns, R.shape[1]) if turns else np.zeros((0, R.shape[1]), bool)
    H = H[H.any(1)] if len(H) else H
    if not len(H):
        return np.array([R.sum(), R.sum(), 0, 0, 0, len(R)], float)
    nr, mi, fa, co, _ = D.frame_errors(R, H)
    return np.array([nr.sum(), mi.sum(), fa.sum(), co.sum(), len(H), len(R)], float)


def der(tot, n):
    t = tot
    return dict(DER=(t[1] + t[2] + t[3]) / t[0], miss=t[1] / t[0], FA=t[2] / t[0], conf=t[3] / t[0], found=t[4] / n, speaking=t[5] / n)


def build_oracle(r, T):
    """Oracle clustering (upper bound): seeds heard up to T grouped by their TRUE main person; groups >= 1 s."""
    idx = [i for i, (a, b) in enumerate(r.runs) if b / LG.HZ <= T + 1e-9]
    maj = {i: int(np.bincount(r.own[r.runs[i][0]:r.runs[i][1]]).argmax()) for i in idx}
    groups = [[i for i in idx if maj[i] == o] for o in sorted(set(maj.values()))]
    groups = [g for g in groups if r.size(g) >= MIN_SLICES]
    return (np.stack([r.embed(g) for g in groups]) if groups else np.zeros((0, r.E.shape[1]))), groups
