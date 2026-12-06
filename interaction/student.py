"""Short-unit speaker embedding trained by distillation from clean speech (notebook 06).

Teacher: for every person in a clip, the WeSpeaker ResNet34 embedding of their own clean track (stems.py --teacher),
i.e. what the person sounds like with nobody else talking and plenty of speech.
Student: the same pretrained WeSpeaker network, fine-tuned to embed a 200 ms slice of the *mixture* so that it is
closest to the teacher embedding of the slice's owner among the people of that clip (softmax over the clip's
teacher embeddings, temperature TAU). The targets are embeddings, not speaker classes, so the student is not asked
to memorise the 59 training speakers by name.
Training slices: train split, 200 ms grid, mixture above -50 dBFS, SIR >= 5 dB (owner = loudest person).
Model selection: pair AUC on val (same-owner vs different-owner 200 ms units within a clip, as in notebook 05).
Variants (notebook 07): student (train clips only, 59 voices), student_ami (+ extra AMI clips, 90 voices),
student_all (+ extra AMI and LibriSpeech clips, about 170 voices); see extra_train.py.
Usage: python student.py [variant ...]
"""
import os
os.environ["PYANNOTE_METRICS_ENABLED"] = "0"
import time

import numpy as np

import solo as O
import synthlib as S

L = 0.2
N = int(L * O.FS)
TAU = 0.1
OUT = O.CACHE / "student_wespeaker_200ms.pt"


def stems(split, name):
    return np.load(S.DATA / "stems" / split / f"{name}.npz")


def training_slices(split, min_sir=5.0):
    """Mixture slices (n, N) float16, clip index, owner, and per-clip teacher matrices."""
    X, clip, owner, T = [], [], [], []
    n10 = int(L * 100)
    for ci, nm in enumerate(O.names(split)):
        x, _ = O.load(split, nm); z = stems(split, nm); P, tch = z["power"], z["teacher"]; T.append(tch)
        K = P.shape[1] // n10; E = P[:, :K * n10].reshape(len(P), K, n10).sum(2)
        own = E.argmax(0); top = E.max(0); sir = 10 * np.log10(top / (E.sum(0) - top + 1e-12) + 1e-12)
        seg = x[:K * N].reshape(K, N); db = 10 * np.log10((seg ** 2).mean(1) + 1e-12)
        keep = np.where((db >= O.GATE_DB) & (sir >= min_sir) & np.abs(tch[own]).sum(1).astype(bool))[0]
        X.append(seg[keep].astype(np.float16)); clip += [ci] * len(keep); owner += own[keep].tolist()
    return np.concatenate(X), np.array(clip), np.array(owner), T


def extra_slices(source):
    """Slices of extra_train.py clips: (X, clip index, owner, teacher list)."""
    X, clip, owner, T = [], [], [], []
    for i, f in enumerate(sorted((S.DATA / "student_extra" / source).glob("*.npz"))):
        z = np.load(f); X.append(z["X"]); clip += [i] * len(z["X"]); owner += z["owner"].tolist(); T.append(z["teacher"])
    return np.concatenate(X), np.array(clip), np.array(owner), T


def load_model(device="mps", state=None):
    import torch
    from pyannote.audio import Model
    m = Model.from_pretrained("pyannote/wespeaker-voxceleb-resnet34-LM")
    if state is not None:
        m.load_state_dict(torch.load(state, map_location="cpu")["state"])
    return m.to(torch.device(device))


def embed(model, waves, device="mps", bs=512):
    import torch
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(waves), bs):
            e = model(torch.from_numpy(np.asarray(waves[i:i + bs], np.float32))[:, None].to(device)).cpu().numpy()
            out.append(e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-9))
    return np.concatenate(out)


def val_pair_auc(model, rng):
    """Pair AUC on the classifier-selected 200 ms val slices (notebook 05 protocol)."""
    import embedders as M
    sc, rows = M.selected("val", L); nm = O.names("val"); waves = []; x, last = None, None
    for r in rows:
        ci = sc["clip"][r]
        if ci != last:
            x, _ = O.load("val", nm[ci]); last = ci
        waves.append(x[sc["k"][r] * N:sc["k"][r] * N + N])
    E = embed(model, waves); clip, _, owner, _ = M.units_meta("val", L, "slices")
    return M.pair_auc(E, clip, owner, rng)


def train(epochs=8, lr=1e-4, clips_per_batch=16, per_clip=16, seed=0, device="mps", extra=(), out=OUT):
    import torch
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    X, clip, owner, T = training_slices("train")
    for src in extra:
        Xe, ce, oe, Te = extra_slices(src)
        X = np.concatenate([X, Xe]); clip = np.concatenate([clip, ce + len(T)]); owner = np.concatenate([owner, oe]); T = T + Te
    print(f"training slices: {len(X)} from {len(T)} clips (extra: {list(extra)})", flush=True)
    model = load_model(device); opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    by_clip = {c: np.where(clip == c)[0] for c in np.unique(clip)}; cl = np.array(list(by_clip))
    auc0 = val_pair_auc(model, np.random.default_rng(1)); log = [dict(epoch=0, val_pair_AUC=auc0)]
    print(f"epoch 0 (pretrained): val pair AUC {auc0:.3f}", flush=True); best = (auc0, None)
    steps = len(X) // (clips_per_batch * per_clip)
    for ep in range(1, epochs + 1):
        model.train(); t0 = time.time(); losses, accs = [], []
        for _ in range(steps):
            cs = rng.choice(cl, clips_per_batch, replace=False); idx, tgt, Tm, mask = [], [], [], []
            for j, c in enumerate(cs):
                ii = rng.choice(by_clip[c], min(per_clip, len(by_clip[c])), replace=False); idx += ii.tolist()
                tgt += (owner[ii] + 8 * j).tolist()
            Tb = np.zeros((clips_per_batch * 8, 256), np.float32); valid = np.zeros(clips_per_batch * 8, bool)
            for j, c in enumerate(cs):
                t = T[c]; Tb[8 * j:8 * j + len(t)] = t; valid[8 * j:8 * j + len(t)] = np.abs(t).sum(1) > 0
            # each slice competes only with the people of its own clip
            same = np.repeat(np.arange(clips_per_batch), [min(per_clip, len(by_clip[c])) for c in cs])
            allow = (np.arange(clips_per_batch * 8)[None] // 8 == same[:, None]) & valid[None]
            xb = torch.from_numpy(X[idx].astype(np.float32))[:, None].to(device)
            e = torch.nn.functional.normalize(model(xb), dim=1)
            logits = e @ torch.from_numpy(Tb).to(device).T / TAU
            logits = logits.masked_fill(~torch.from_numpy(allow).to(device), -1e4)
            y = torch.tensor(tgt, device=device)
            loss = torch.nn.functional.cross_entropy(logits, y)
            opt.zero_grad(); loss.backward(); opt.step()
            losses.append(loss.item()); accs.append((logits.argmax(1) == y).float().mean().item())
        auc = val_pair_auc(model, np.random.default_rng(1))
        log.append(dict(epoch=ep, train_loss=float(np.mean(losses)), train_acc=float(np.mean(accs)), val_pair_AUC=auc))
        print(f"epoch {ep}: train loss {np.mean(losses):.3f}, train owner-among-clip accuracy {np.mean(accs):.3f}, "
              f"val pair AUC {auc:.3f} ({time.time() - t0:.0f}s)", flush=True)
        if auc > best[0]:
            best = (auc, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
            torch.save(dict(state=best[1], log=log, epoch=ep, extra=list(extra)), out)
    if best[1] is None:
        torch.save(dict(state={k: v.detach().cpu().clone() for k, v in load_model("cpu").state_dict().items()}, log=log, epoch=0, extra=list(extra)), out)
    else:
        d = torch.load(out); d["log"] = log; torch.save(d, out)
    return log


VARIANTS = {"student": (), "student_ami": ("ami",), "student_all": ("ami", "libri")}


def path(variant):
    return OUT if variant == "student" else O.CACHE / f"{variant}_wespeaker_200ms.pt"


if __name__ == "__main__":
    import sys
    for v in sys.argv[1:] or ["student"]:
        train(epochs=8 if v == "student" else 4, extra=VARIANTS[v], out=path(v))   # more data per epoch for the variants
