"""Enrollment samples and speaker embeddings (question 2: speech attributed to people with enrollment).

Enrollment sample of a speaker: their own headset speech from the same AMI meeting, taken only from talk spurts
that never enter the voice pool (no time overlap with any pool segment of that speaker, 0.5 s margin) and in which
other participants' words cover at most 30% of the spurt (their bleed in this headset is about 21 dB below the
wearer). Content is therefore disjoint from every clip. Spurts are taken in
time order and concatenated up to 30 s, at the speaker's pool gain.
"""
import json
from pathlib import Path

import numpy as np
import soundfile as sf

import amivoices as V
import synthlib as S

ENROLL = V.AMI / "enroll"
EMB = S.DATA / "emb_cache"
MODEL = Path(__file__).resolve().parent.parent / "feasibility" / "models" / "spkrec-ecapa-voxceleb"
FS = S.FS


def _pool():
    if not hasattr(_pool, "p"):
        _pool.p = json.load(open(V.AMI / "pool.json"))
    return _pool.p


def build_enrollment(speaker, max_s=30.0, max_overlap=0.3, margin=0.5, min_spurt=1.0, gap=0.2):
    """Return (audio, info) for one speaker; cached in data/ami/enroll/."""
    f = ENROLL / f"{speaker}.wav"; fj = ENROLL / f"{speaker}.json"
    if f.exists():
        return sf.read(f, dtype="float32")[0], json.load(open(fj))
    sel = V.selected()
    meeting, agent = next((m, a) for m, d in sel.items() for a, sp in d["speakers"].items() if sp == speaker)
    h = sel[meeting]["channels"][agent]
    w = V.words(meeting)
    others = np.concatenate([w[a] for a in w if a != agent]) if len(w) > 1 else np.zeros((0, 2))
    used = np.array([(s["start"], s["end"]) for s in _pool()["segments"] if s["speaker"] == speaker]).reshape(-1, 2)
    x = V.headset(meeting, h); gain = _pool()["gains"][speaker]
    parts, total, spans = [], 0.0, []
    for s0, s1, *_ in V.spurts_from_words(w[agent]):
        if s1 - s0 < min_spurt:
            continue
        ov = np.clip(np.minimum(others[:, 1], s1) - np.maximum(others[:, 0], s0), 0, None).sum()
        if ov > max_overlap * (s1 - s0):
            continue
        if ((used[:, 0] < s1 + margin) & (used[:, 1] > s0 - margin)).any():
            continue
        take = min(s1 - s0, max_s - total)
        parts += [x[int(s0 * FS):int((s0 + take) * FS)] * gain, np.zeros(int(gap * FS), np.float32)]
        spans.append((round(s0, 2), round(s0 + take, 2))); total += take
        if total >= max_s:
            break
    audio = np.concatenate(parts).astype(np.float32) if parts else np.zeros(0, np.float32)
    info = dict(speaker=speaker, meeting=meeting, headset=h, speech_s=round(total, 2), spurts=len(spans), spans=spans)
    ENROLL.mkdir(parents=True, exist_ok=True)
    sf.write(f, audio, FS, subtype="PCM_16"); json.dump(info, open(fj, "w"))
    return audio, info


def enrollment_prefix(audio, info, seconds, gap=0.2):
    """The first `seconds` of speech of an enrollment sample (pauses between spurts not counted)."""
    out, need, pos = [], seconds, 0
    for s0, s1 in info["spans"]:
        n = int((s1 - s0) * FS); take = min(n, int(need * FS))
        out.append(audio[pos:pos + take]); need -= take / FS; pos += n + int(gap * FS)
        if need <= 1e-6:
            break
    return np.concatenate(out)


class Embedder:
    """ECAPA-TDNN speaker embeddings (SpeechBrain, VoxCeleb), L2-normalised."""

    def __init__(self):
        import torch
        from speechbrain.inference.speaker import EncoderClassifier
        self.torch = torch
        self.model = EncoderClassifier.from_hparams(source=str(MODEL), savedir=str(MODEL), run_opts={"device": "cpu"})

    def __call__(self, x, min_s=0.5):
        if len(x) < int(min_s * FS):                     # pad very short segments symmetrically with zeros
            p = int(min_s * FS) - len(x); x = np.pad(x, (p // 2, p - p // 2))
        with self.torch.no_grad():
            e = self.model.encode_batch(self.torch.tensor(x[None], dtype=self.torch.float32)).squeeze().numpy()
        return e / (np.linalg.norm(e) + 1e-9)


def segment_embeddings(split, clip, audio, emb: Embedder):
    """Embedding of every segment of the clip, cut from the mixture at its true boundaries (oracle segmentation).
    Cached per clip. Row order = clip['segments'] order."""
    f = EMB / split / f"{clip['name']}.npy"
    if f.exists():
        return np.load(f)
    E = np.stack([emb(audio[int(s * FS):int(e * FS)]) for _, s, e, *_ in clip["segments"]])
    f.parent.mkdir(parents=True, exist_ok=True); np.save(f, E)
    return E


class Enrolled:
    """Enrollment embeddings per (speaker, seconds of speech), computed once."""

    def __init__(self, emb: Embedder):
        self.emb = emb; self.cache = {}

    def __call__(self, speaker, seconds):
        if (speaker, seconds) not in self.cache:
            a, info = build_enrollment(speaker)
            self.cache[(speaker, seconds)] = self.emb(enrollment_prefix(a, info, seconds))
        return self.cache[(speaker, seconds)]

    def matrix(self, clip, seconds):
        """(N, 192) enrollment embeddings of the clip's people, in person order."""
        return np.stack([self(v, seconds) for v in clip["meta"]["voices"]])


def softmax_rows(z):
    z = z - z.max(1, keepdims=True); p = np.exp(z); return p / p.sum(1, keepdims=True)


def segment_S(clip, P, frame=0.5):
    """S from per-segment person posteriors P (n_seg, N): each segment's true word activity, inside its interval,
    is spread over people by P (oracle segmentation, no clustering of segments into voices)."""
    import baselines as B
    act = clip["activity"]; S10 = np.zeros(act.shape, np.float32)
    for (p, s, e, *_), w in zip(clip["segments"], P):
        a, b = int(s * S.LABEL_HZ), int(np.ceil(e * S.LABEL_HZ))
        S10[:, a:b] += w[:, None] * act[int(p), a:b][None]
    return B.s_frames(S10, frame)


def voice_embeddings(E, seg_voice, seg_dur, V):
    """Duration-weighted mean of segment embeddings per voice (oracle diarization), L2-normalised. (V, 192)."""
    out = np.zeros((V, E.shape[1]))
    np.add.at(out, seg_voice, E * seg_dur[:, None])
    return out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-9)
