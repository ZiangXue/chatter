"""Off-the-shelf speaker embedders on short slices (notebook 05).

Embedders (all pretrained on VoxCeleb, none trained here):
  ecapa_pad    SpeechBrain ECAPA-TDNN, inputs shorter than 0.5 s zero-padded to 0.5 s (as in notebook 04)
  ecapa        the same model on the raw slice, no padding
  wespeaker    WeSpeaker ResNet34-LM as packaged by pyannote (the embedding of pyannote's diarization); needs
               at least ~0.2 s, returns NaN on 100 ms slices
  campplus     WeSpeaker CAM++-LM, ONNX export from Hugging Face (Wespeaker/wespeaker-voxceleb-campplus-LM),
               80-band Kaldi fbank with per-input mean normalisation
Units: the slices selected by the notebook 04 classifier (val threshold for 90% SIR >= 10 dB), and runs of
adjacent selected slices (audio joined). Cached in data/solo_cache/e5_<embedder>_<unit>_<split>_<L>ms.npy.
Usage: python embedders.py <embedder> [<embedder> ...]
"""
import os
os.environ["PYANNOTE_METRICS_ENABLED"] = "0"
import sys
import time

import numpy as np

import solo as O

EMBEDDERS = ("ecapa_pad", "ecapa", "wespeaker", "campplus")
TRAINED = ("student", "student_ami", "student_all")   # notebooks 06-07: WeSpeaker fine-tuned on 200 ms mixture slices


class Embed:
    def __init__(self, name):
        import torch
        self.name, self.torch = name, torch
        if name in ("ecapa", "ecapa_pad"):
            import enroll as R
            self.e = R.Embedder()
        elif name == "wespeaker":
            from pyannote.audio.pipelines.speaker_verification import PretrainedSpeakerEmbedding
            self.e = PretrainedSpeakerEmbedding("pyannote/wespeaker-voxceleb-resnet34-LM", device=torch.device("mps"))
        elif name in TRAINED:
            import student as ST
            self.ST = ST; self.e = ST.load_model("mps", state=ST.path(name))
        elif name == "campplus":
            import onnxruntime as ort
            from huggingface_hub import hf_hub_download
            p = hf_hub_download("Wespeaker/wespeaker-voxceleb-campplus-LM", "voxceleb_CAM++_LM.onnx")
            self.e = ort.InferenceSession(p, providers=["CPUExecutionProvider"])

    def fbank(self, w):
        import torchaudio
        f = torchaudio.compliance.kaldi.fbank(self.torch.from_numpy(w)[None] * 32768, num_mel_bins=80, frame_length=25,
                                              frame_shift=10, dither=0.0, sample_frequency=16000)
        return (f - f.mean(0)).numpy().astype(np.float32)

    def batch(self, waves):
        """Embeddings (unit norm) of a list of waveforms of equal length."""
        t = self.torch
        if self.name == "ecapa_pad":
            E = np.stack([self.e(w) for w in waves])
        elif self.name == "ecapa":
            with t.no_grad():
                E = self.e.model.encode_batch(t.from_numpy(np.stack(waves))).squeeze(1).numpy()
        elif self.name == "wespeaker":
            E = self.e(t.from_numpy(np.stack(waves))[:, None])
        elif self.name in TRAINED:
            E = self.ST.embed(self.e, waves)
        else:
            E = self.e.run(None, {"feats": np.stack([self.fbank(w) for w in waves])})[0]
        return E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)

    def one(self, w):
        return self.batch([w])[0]


def selected(split, L):
    sc = dict(np.load(O.CACHE / f"scores_{split}_{int(L * 1000)}ms.npz"))
    return sc, np.where(sc["score"] >= O.select(L))[0]


def embed_units(name, split, L, unit, em=None):
    """Embeddings of the selected slices (unit='slices', rows in `selected` order) or of their runs."""
    f = O.CACHE / f"e5_{name}_{unit}_{split}_{int(L * 1000)}ms.npy"
    if f.exists():
        return np.load(f)
    sc, rows = selected(split, L); nm = O.names(split); n = int(round(L * O.HZ)) * O.FS // O.HZ
    old = O.CACHE / (f"emb_{split}_{int(L * 1000)}ms.npy" if unit == "slices" else f"runemb_{split}_{int(L * 1000)}ms_p90.npy")
    if name == "ecapa_pad" and old.exists():                       # computed in notebook 04 with the same model
        E = np.load(old); E = E[rows] if unit == "slices" else E
        E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9); np.save(f, E)
        return E
    em = em or Embed(name)
    if unit == "slices":
        out = np.zeros((len(rows), 0)); chunks = []
        for ci in np.unique(sc["clip"][rows]):
            idx = np.where(sc["clip"][rows] == ci)[0]; x, _ = O.load(split, nm[ci])
            waves = [x[sc["k"][rows[i]] * n:sc["k"][rows[i]] * n + n] for i in idx]
            for b in range(0, len(waves), 256):
                chunks.append((idx[b:b + 256], em.batch(waves[b:b + 256])))
        out = np.zeros((len(rows), chunks[0][1].shape[1]), np.float32)
        for idx, E in chunks:
            out[idx] = E
    else:
        runs = O.runs_of(sc, rows); out = None; last = None
        for i, rr in enumerate(runs):
            ci = sc["clip"][rr[0]]
            if ci != last:
                x, _ = O.load(split, nm[ci]); last = ci
            e = em.one(x[sc["k"][rr[0]] * n:(sc["k"][rr[-1]] + 1) * n])
            if out is None:
                out = np.zeros((len(runs), len(e)), np.float32)
            out[i] = e
    np.save(f, out)
    return out


if __name__ == "__main__":
    for name in sys.argv[1:]:
        em = Embed(name)
        if name == "wespeaker" or name in TRAINED:
            for key in SEEDS_ALL:
                for split in ("val", "test"):
                    embed_runs(name, split, key, em=em)
        for split in ("val", "test"):
            for L in O.LENGTHS:
                for unit in ("slices", "runs"):
                    if (name == "wespeaker" or name in TRAINED) and L == 0.1:
                        continue                       # 100 ms is too short for this model (NaN)
                    t = time.time(); E = embed_units(name, split, L, unit, em)
                    print(f"{name} {split} {int(L * 1000)}ms {unit}: {E.shape} nan {int(np.isnan(E).any(1).sum())} ({time.time() - t:.0f}s)", flush=True)


# ------------------------------------------------------------------ evaluation (notebook 05)

def units_meta(split, L, unit):
    """Per unit: clip, member slice rows (score-file rows), owner (majority energy owner of its slices)."""
    sc, rows = selected(split, L); _, own = O.slice_sir(split, L)
    members = [[r] for r in rows] if unit == "slices" else O.runs_of(sc, rows)
    clip = np.array([sc["clip"][m[0]] for m in members])
    owner = np.array([np.bincount(own[m]).argmax() for m in members])
    return clip, members, owner, own


def pair_auc(E, clip, owner, rng, max_pairs=200000):
    """Within-clip AUC of cosine similarity: same-owner unit pairs against different-owner unit pairs."""
    pos, neg = [], []
    for c in np.unique(clip):
        i = np.where(clip == c)[0]
        if len(i) < 2:
            continue
        a, b = np.triu_indices(len(i), 1)
        if len(a) > 4000:
            s = rng.choice(len(a), 4000, replace=False); a, b = a[s], b[s]
        sim = np.sum(E[i[a]] * E[i[b]], 1); same = owner[i[a]] == owner[i[b]]
        pos.append(sim[same]); neg.append(sim[~same])
    pos, neg = np.concatenate(pos), np.concatenate(neg)
    pos = rng.choice(pos, min(len(pos), 3000), replace=False); neg = rng.choice(neg, min(len(neg), 3000), replace=False)
    return float((pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean())


def cluster_clips(E, clip, members, own, thr=None, given_k=False):
    """Agglomerative clustering per clip; scores over slices (each slice takes its unit's cluster), clip mean."""
    res = []
    for c in np.unique(clip):
        i = np.where(clip == c)[0]; true_sl = np.concatenate([own[members[j]] for j in i])
        lab = O.ahc(E[i], k=len(np.unique(true_sl))) if given_k else O.ahc(E[i], thr=thr)
        res.append(O.cluster_scores(true_sl, np.concatenate([[lab[n]] * len(members[j]) for n, j in enumerate(i)])))
    return {m: float(np.nanmean([r[m] for r in res])) for m in res[0]}


GRID = np.round(np.arange(0.05, 1.51, 0.05), 2)


def evaluate(name, L, unit, rng):
    """Pair AUC (test) and clustering (threshold chosen on val by ARI; test free and with k given)."""
    out = {}
    Ev, Et = embed_units(name, "val", L, unit), embed_units(name, "test", L, unit)
    mv, mt = units_meta("val", L, unit), units_meta("test", L, unit)
    out["pair_AUC"] = pair_auc(Et, mt[0], mt[2], rng)
    va = [cluster_clips(Ev, mv[0], mv[1], mv[3], thr=g)["ARI"] for g in GRID]; g = float(GRID[int(np.nanargmax(va))])
    out["thr"] = g; out["free"] = cluster_clips(Et, mt[0], mt[1], mt[3], thr=g)
    out["k_given"] = cluster_clips(Et, mt[0], mt[1], mt[3], given_k=True)
    return out


# ------------------------------------------------------------------ seed and grow (notebook 05)

MIN_PROFILE_SLICES = 10     # a usable profile: at least 1 s of seed speech (10 slices of 100 ms), purity >= 0.8


def usable_people(prof):
    """{(clip, person)} with a usable profile: at least 1 s of seed speech, purity >= 0.8, they are its main person."""
    return {(c, int(o)) for c, (P, ids, ow, pu, sz) in prof.items() for o, p, n in zip(ow, pu, sz) if p >= 0.8 and n >= MIN_PROFILE_SLICES}


SEEDS = {"p90_0.5s": (0.9, 0.5), "p80_0.5s": (0.8, 0.5), "p80_0.8s": (0.8, 0.8)}
SHORT_SEEDS = {"p90_0.3s": (0.9, 0.3), "p90_0.2s": (0.9, 0.2)}     # notebook 06: usable only if short units embed well
SEEDS_ALL = {**SEEDS, **SHORT_SEEDS}


def seed_runs(split, key, L=0.1):
    """Runs of adjacent 100 ms slices selected at the val threshold for the given SIR>=10 precision, kept if at
    least min_s long. Returns (score table, runs)."""
    prec, min_s = SEEDS_ALL[key]; sc = dict(np.load(O.CACHE / f"scores_{split}_{int(L * 1000)}ms.npz"))
    rows = np.where(sc["score"] >= O.select(L, target=prec))[0]
    return sc, [r for r in O.runs_of(sc, rows) if len(r) * L >= min_s - 1e-9]


def embed_runs(name, split, key, L=0.1, em=None):
    f = O.CACHE / f"e5_{name}_seeds_{key}_{split}.npy"
    if f.exists():
        return np.load(f)
    em = em or Embed(name); sc, runs = seed_runs(split, key, L); nm = O.names(split); n = int(round(L * O.HZ)) * O.FS // O.HZ
    out, last = None, None
    for i, rr in enumerate(runs):
        ci = sc["clip"][rr[0]]
        if ci != last:
            x, _ = O.load(split, nm[ci]); last = ci
        e = em.one(x[sc["k"][rr[0]] * n:(sc["k"][rr[-1]] + 1) * n])
        out = np.zeros((len(runs), len(e)), np.float32) if out is None else out; out[i] = e
    np.save(f, out)
    return out


def seed_meta(split, key, L=0.1):
    sc, runs = seed_runs(split, key, L); _, own = O.slice_sir(split, L)
    return np.array([sc["clip"][r[0]] for r in runs]), runs, own


def profiles(split, key, labels_by_clip, em, L=0.1):
    """Join the audio of every seed cluster into one profile embedding. Returns {clip: (P, cluster ids, owners,
    purity, size)} where owner/purity describe the cluster's seed slices and size is their number (100 ms each)."""
    clip, runs, own = seed_meta(split, key, L); sc = dict(np.load(O.CACHE / f"scores_{split}_{int(L * 1000)}ms.npz"))
    nm = O.names(split); n = int(round(L * O.HZ)) * O.FS // O.HZ; out = {}
    for c, lab in labels_by_clip.items():
        x, _ = O.load(split, nm[c]); i = np.where(clip == c)[0]; P, owners, pur, ids, size = [], [], [], [], []
        for g in np.unique(lab):
            rr = [runs[j] for j, l in zip(i, lab) if l == g]
            audio = np.concatenate([x[sc["k"][r[0]] * n:(sc["k"][r[-1]] + 1) * n] for r in rr])
            sl = np.concatenate([own[r] for r in rr]); cnt = np.bincount(sl)
            P.append(em.one(audio)); owners.append(int(cnt.argmax())); pur.append(cnt.max() / cnt.sum()); ids.append(int(g)); size.append(len(sl))
        out[c] = (np.stack(P), np.array(ids), np.array(owners), np.array(pur), np.array(size))
    return out


def grow_candidates(split, L=0.1, lo=0.2, hi=0.5):
    """Runs of the 90% selection between lo and hi seconds (shorter than seeds, long enough for every model)."""
    sc = dict(np.load(O.CACHE / f"scores_{split}_{int(L * 1000)}ms.npz")); rows = np.where(sc["score"] >= O.select(L, 0.9))[0]
    return sc, [r for r in O.runs_of(sc, rows) if lo - 1e-9 <= len(r) * L < hi - 1e-9]


def embed_candidates(name, split, em=None, L=0.1):
    f = O.CACHE / f"e5_{name}_grow_{split}.npy"
    if f.exists():
        return np.load(f)
    em = em or Embed(name); sc, runs = grow_candidates(split, L); nm = O.names(split); n = int(round(L * O.HZ)) * O.FS // O.HZ
    out, last = None, None
    for i, rr in enumerate(runs):
        ci = sc["clip"][rr[0]]
        if ci != last:
            x, _ = O.load(split, nm[ci]); last = ci
        e = em.one(x[sc["k"][rr[0]] * n:(sc["k"][rr[-1]] + 1) * n])
        out = np.zeros((len(runs), len(e)), np.float32) if out is None else out; out[i] = e
    np.save(f, out)
    return out


def seed_and_grow(name, key, split, thr, em):
    """Cluster seeds (threshold thr), build joined-audio profiles, score candidates against them.
    Returns per-clip profile info and candidate (similarity, correct) arrays."""
    clip, runs, own = seed_meta(split, key); E = embed_runs(name, split, key)
    labels = {int(c): O.ahc(E[clip == c], thr=thr) for c in np.unique(clip)}
    prof = profiles(split, key, labels, em)
    sc, cand = grow_candidates(split); Ec = embed_candidates(name, split, em)
    sims, correct = [], []
    for i, rr in enumerate(cand):
        c = int(sc["clip"][rr[0]])
        if c not in prof:
            continue
        P, ids, owners, pur, size = prof[c]; s = P @ Ec[i]; j = int(s.argmax())
        sims.append(s[j]); correct.append(owners[j] == np.bincount(own[rr]).argmax())
    return prof, np.array(sims), np.array(correct)
