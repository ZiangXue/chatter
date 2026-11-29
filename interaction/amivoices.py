"""Natural conversational voices from AMI headset recordings, with alignment checks.

AMI word timings (manual transcription, forced-aligned) tell when each participant speaks. Each participant wears a
headset microphone. This module
  1. checks the alignment between annotations and headset audio (channel mapping, time offset, drift,
     word boundaries, crosstalk), and
  2. builds per-speaker pools of clean segments: talk spurts with no other participant speaking within a guard
     interval, whose words are clearly audible in the speaker's own headset.
Segments carry their word intervals, so speech-activity labels come from the aligned words, not from energy.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import dataclass, asdict

import numpy as np
import soundfile as sf

from synthlib import DATA, FS, LABEL_HZ

AMI = DATA / "ami"
AUDIO = AMI / "audio"
WORDS = AMI / "manual" / "words"
FRAME = 0.01                      # energy frame (s)
BC_WORDS = {"yeah", "yes", "yep", "yup", "okay", "ok", "mm", "mm-hmm", "mmm", "hmm", "uh-huh", "mm-mm", "right", "oh",
            "sure", "cool", "alright", "true", "exactly", "wow", "nice", "really", "ah", "aha", "great", "good"}
_W = re.compile(r'<w [^>]*?starttime="([\d.]+)" endtime="([\d.]+)"[^>]*?>([^<]*)</w>')


def selected():
    """Meeting -> {channels: {agent: headset index}, speakers: {agent: global id}, talk_min}."""
    return json.load(open(AMI / "selected_meetings.json"))


def words(meeting, with_text=False):
    """agent -> (n, 2) array of word intervals (s), punctuation removed; with_text also returns agent -> [word]."""
    out, txt = {}, {}
    for f in sorted(WORDS.glob(f"{meeting}.*.words.xml")):
        a = f.name.split(".")[1]; w = []
        for line in open(f, encoding="latin-1"):
            if 'punc="true"' in line:
                continue
            m = _W.search(line)
            if m and float(m.group(2)) > float(m.group(1)):
                w.append((float(m.group(1)), float(m.group(2)), m.group(3).replace("&#39;", "'")))
        w.sort()
        out[a] = np.array([x[:2] for x in w]).reshape(-1, 2); txt[a] = [x[2] for x in w]
    return (out, txt) if with_text else out


def spurts_from_words(w, pause=0.5):
    """Merge word intervals into talk spurts across pauses < pause. Returns list of (start, end, word index range)."""
    out, s0 = [], 0
    for i in range(1, len(w) + 1):
        if i == len(w) or w[i, 0] - w[i - 1, 1] >= pause:
            out.append((w[s0, 0], w[i - 1, 1], s0, i)); s0 = i
    return out


def headset(meeting, h):
    x, fs = sf.read(AUDIO / f"{meeting}.Headset-{h}.wav", dtype="float32")
    assert fs == FS, fs
    return x if x.ndim == 1 else x[:, 0]


def env_db(x):
    n = int(FRAME * FS); m = len(x) // n
    return 10 * np.log10((x[: m * n].reshape(m, n) ** 2).mean(1) + 1e-12)


def mask(intervals, n):
    m = np.zeros(n, bool)
    for s, e in intervals:
        m[int(s / FRAME): int(np.ceil(e / FRAME))] = True
    return m


def _xcorr_lag(a, b, max_lag):
    """Lag (frames) maximising corr(a shifted by lag, b); positive = audio later than annotation."""
    a = (a - a.mean()) / (a.std() + 1e-9); b = (b - b.mean()) / (b.std() + 1e-9)
    n = len(a); L = 1 << int(np.ceil(np.log2(2 * n)))
    c = np.fft.irfft(np.fft.rfft(a, L) * np.conj(np.fft.rfft(b, L)), L)
    lags = np.r_[np.arange(0, max_lag + 1), np.arange(-max_lag, 0)]
    vals = np.r_[c[: max_lag + 1], c[-max_lag:]] / n
    i = int(np.argmax(vals)); return int(lags[i]), float(vals[i])


@dataclass
class SpeakerQC:
    meeting: str
    agent: str
    speaker: str
    headset: int
    level_own_db: float          # own headset, own solo words
    margin_db: float             # own headset minus loudest other headset, during own solo words
    loudest_is_own: bool
    lag_ms: int                  # whole-meeting offset, audio relative to annotation
    lag_corr: float
    chunk_lag_ms: list           # per 5-minute chunk
    onset_db: float              # median level after word-spurt start minus before
    offset_db: float             # median level before spurt end minus after
    sir_db: float                # own speech level minus this headset's level when only others speak
    floor_db: float              # headset level when nobody speaks (median)


def qc_meeting(meeting, info, chunk_s=300.0, max_lag_s=2.0, guard=0.3):
    W = words(meeting)
    env = {h: env_db(headset(meeting, h)) for h in range(4)}
    n = min(len(e) for e in env.values()); env = {h: e[:n] for h, e in env.items()}
    act = {a: mask(W.get(a, np.zeros((0, 2))), n) for a in info["channels"]}
    anyone = np.any(list(act.values()), axis=0)
    out = []
    for a, h in info["channels"].items():
        others = np.any([act[b] for b in act if b != a], axis=0)
        near_others = np.convolve(others, np.ones(2 * int(guard / FRAME) + 1), "same") > 0
        solo = act[a] & ~near_others
        lv = {k: float(np.median(env[k][solo])) for k in range(4)}
        best_other = max(v for k, v in lv.items() if k != h)
        e = np.maximum(env[h], np.percentile(env[h], 10))
        lag, r = _xcorr_lag(e, act[a].astype(float), int(max_lag_s / FRAME))
        chunk = []
        for c0 in range(0, n - int(chunk_s / FRAME) + 1, int(chunk_s / FRAME)):
            sl = slice(c0, c0 + int(chunk_s / FRAME))
            if act[a][sl].mean() > 0.05:
                chunk.append(_xcorr_lag(e[sl], act[a][sl].astype(float), int(max_lag_s / FRAME))[0] * 10)
        sp = spurts_from_words(W[a]) if a in W and len(W[a]) else []
        k20 = int(0.2 / FRAME); on, off = [], []
        for s, t, *_ in sp:
            i, j = int(s / FRAME), int(t / FRAME)
            if i - k20 >= 0 and j + k20 < n and not near_others[max(0, i - k20): j + k20].any():
                on.append(env[h][i: i + k20].mean() - env[h][i - k20: i].mean())
                off.append(env[h][j - k20: j].mean() - env[h][j: j + k20].mean())
        only_others = others & ~act[a]
        out.append(SpeakerQC(meeting, a, info["speakers"][a], h, lv[h], lv[h] - best_other, lv[h] == max(lv.values()),
                             lag * 10, r, chunk, float(np.median(on)) if on else np.nan,
                             float(np.median(off)) if off else np.nan,
                             float(np.median(env[h][act[a]]) - np.median(env[h][only_others])),
                             float(np.median(env[h][~anyone]))))
    return out


# ----------------------------------------------------------------------------------------------- pools
@dataclass
class PoolRules:
    guard: float = 0.3            # no other participant's words within this many s of the segment
    pad: float = 0.08             # padding added around the segment (s), inside the guard
    min_dur: float = 0.25
    max_dur: float = 20.0
    bc_max: float = 1.5           # backchannel: shorter than this and only BC_WORDS
    min_word_active: float = 0.6  # share of word frames at least act_db above the headset floor
    act_db: float = 10.0
    min_margin_db: float = 6.0    # speakers whose headset does not dominate by this much are dropped
    max_abs_lag_ms: int = 50      # speakers whose whole-meeting offset exceeds this are dropped
    min_snr_db: float = 15.0      # speakers whose speech is less than this above their headset floor are dropped
    min_onset_db: float = 6.0     # per segment: energy rise at the first word (alignment check)
    min_offset_db: float = 3.0    # per segment: energy drop after the last word (alignment check)
    bc_min_over_bleed_db: float = 12.0  # backchannels may overlap others; must exceed the surrounding bleed by this


def _boundaries_ok(e, s, t, rules):
    """Energy rise at the first word start and drop after the last word end, 100 ms windows (with a 50 ms margin)."""
    i, j = int(s / FRAME), int(t / FRAME)
    if i - 15 < 0 or j + 15 >= len(e):
        return False
    onset = e[i: i + 10].mean() - e[i - 15: i - 5].mean()
    offset = e[j - 10: j].mean() - e[j + 5: j + 15].mean()
    return onset >= rules.min_onset_db and offset >= rules.min_offset_db


def build_pool(meeting, info, qc: list[SpeakerQC], rules=PoolRules()):
    """Clean segments per speaker of one meeting: dicts with speaker, meeting, headset, start, end, kind, text and
    word intervals relative to the segment start.
    Turn material: runs of the speaker's words with no other participant's word within `guard` s.
    Backchannel material: short runs made only of BC_WORDS, isolated from the speaker's other words; they may overlap
    other people, but must stand `bc_min_over_bleed_db` above the surrounding level in the speaker's own headset.
    Every segment must show an energy rise at its first word and a drop after its last word."""
    W, T = words(meeting, with_text=True)
    env = {q.headset: env_db(headset(meeting, q.headset)) for q in qc}
    n = min(len(e) for e in env.values())
    act = {a: mask(W.get(a, np.zeros((0, 2))), n) for a in info["channels"]}
    segs, dropped = [], defaultdict(int)
    for q in qc:
        if not q.loudest_is_own or q.margin_db < rules.min_margin_db or abs(q.lag_ms) > rules.max_abs_lag_ms \
                or q.level_own_db - q.floor_db < rules.min_snr_db:
            dropped["speaker failed QC"] += 1; continue
        a, h = q.agent, q.headset
        e_h = env[h][:n]
        others = np.any([act[b] for b in act if b != a], axis=0)
        floor = np.percentile(e_h, 10)
        wa, ta = W[a], [t.lower().strip(".,?!") for t in T[a]]
        near = lambda ws, we, g: others[max(0, int((ws - g) / FRAME)): int(np.ceil((we + g) / FRAME))].any()

        def runs(ok):
            out, i = [], 0
            while i < len(wa):
                if not ok[i]:
                    i += 1; continue
                j = i + 1
                while j < len(wa) and ok[j] and wa[j, 0] - wa[j - 1, 1] < 0.5:
                    j += 1
                out.append((wa[i, 0], wa[j - 1, 1], i, j)); i = j
            return out

        def add(s, e, i0, i1, kind):
            segs.append(dict(speaker=q.speaker, meeting=meeting, headset=h, start=round(s - rules.pad, 3),
                             end=round(e + rules.pad, 3), kind=kind, text=" ".join(T[a][i0:i1]),
                             words=[(round(ws - s + rules.pad, 3), round(we - s + rules.pad, 3)) for ws, we in wa[i0:i1]]))

        # turn material
        clean = np.array([not near(ws, we, rules.guard) for ws, we in wa], bool)
        dropped["words near another speaker"] += int((~clean).sum())
        for s, e, i0, i1 in runs(clean):
            if s - rules.pad < 0 or e + rules.pad >= n * FRAME:
                continue
            if not (rules.min_dur <= e - s <= rules.max_dur):
                dropped["duration"] += 1; continue
            if (e_h[mask(wa[i0:i1], n)] > floor + rules.act_db).mean() < rules.min_word_active:
                dropped["words not audible"] += 1; continue
            if not _boundaries_ok(e_h, s, e, rules):
                dropped["boundary check failed"] += 1; continue
            bc_like = e - s < rules.bc_max and all(t in BC_WORDS for t in ta[i0:i1])
            add(s, e, i0, i1, "bc" if bc_like else "turn")
        # backchannel material that overlaps other speakers
        isbc = np.array([t in BC_WORDS for t in ta], bool)
        for s, e, i0, i1 in runs(isbc):
            if all(clean[i0:i1]) or e - s >= rules.bc_max:
                continue                                    # already handled above / too long
            prev_end = wa[i0 - 1, 1] if i0 > 0 else -1e9; next_start = wa[i1, 0] if i1 < len(wa) else 1e9
            if s - prev_end < 0.5 or next_start - e < 0.5 or s - 0.6 < 0 or e + 0.6 >= n * FRAME:
                continue                                    # part of a longer utterance of the same speaker
            i, j = int(s / FRAME), int(np.ceil(e / FRAME))
            around = np.r_[e_h[i - 60: i - 10], e_h[j + 10: j + 60]]
            if np.percentile(e_h[i:j], 75) - np.median(around) < rules.bc_min_over_bleed_db:
                dropped["backchannel not above bleed"] += 1; continue
            add(s, e, i0, i1, "bc")
    return segs, dict(dropped)


# ----------------------------------------------------------------------------------------------- reader
class AmiVoiceReader:
    """Serves speech for one AMI speaker from their clean segments. take(n, kind) returns (audio, activity at
    LABEL_HZ) where activity is the fraction of each label frame covered by aligned words."""

    _cache = {}

    def __init__(self, segs, gain, rng):
        self.rng = rng; self.gain = gain
        self.turn = [s for s in segs if s["kind"] == "turn"]
        # no backchannels for this speaker: fall back to their shortest turn segments
        self.bc = [s for s in segs if s["kind"] == "bc"] or sorted(self.turn, key=lambda s: s["end"] - s["start"])[:5]
        self.order = {"turn": list(rng.permutation(len(self.turn))), "bc": list(rng.permutation(len(self.bc)))}
        self.i = {"turn": 0, "bc": 0}; self.uses = 0

    @classmethod
    def audio(cls, meeting, h):
        k = (meeting, h)
        if k not in cls._cache:
            if len(cls._cache) > 16:
                cls._cache.pop(next(iter(cls._cache)))
            cls._cache[k] = headset(meeting, h)
        return cls._cache[k]

    def _next(self, kind):
        pool = self.turn if kind == "turn" else self.bc
        if self.i[kind] >= len(self.order[kind]):
            self.order[kind] = list(self.rng.permutation(len(pool))); self.i[kind] = 0
        s = pool[self.order[kind][self.i[kind]]]; self.i[kind] += 1; self.uses += 1
        return s

    def take(self, n, kind="turn", gap_s=(0.15, 0.5)):
        out = np.zeros(n, np.float32); words = np.zeros(n // (FS // 100) + 1, bool); w = 0
        while w < n:
            s = self._next(kind)
            x = self.audio(s["meeting"], s["headset"])[int(s["start"] * FS): int(s["end"] * FS)]
            k = min(len(x), n - w)
            seg = x[:k] * self.gain
            f = min(int(0.01 * FS), k // 4)
            if f:
                seg[:f] *= np.linspace(0, 1, f, dtype=np.float32); seg[-f:] *= np.linspace(1, 0, f, dtype=np.float32)
            out[w: w + k] = seg
            for ws, we in s["words"]:
                a, b = w + int(ws * FS), min(w + int(we * FS), w + k)
                if b > a:
                    words[a // (FS // 100): int(np.ceil(b / (FS // 100)))] = True
            w += k + int(self.rng.uniform(*gap_s) * FS)
            if kind == "bc":
                break
        per = 100 // LABEL_HZ; m = len(words) // per
        return out, words[: m * per].reshape(m, per).mean(1)


def speaker_gains(pool, target_dbfs=-26.0):
    """One gain per speaker (not per segment, so natural loudness variation is kept): brings the median active RMS
    of their turn segments to target_dbfs, measured the same way as for LibriSpeech."""
    from synthlib import _active_rms
    by = defaultdict(list)
    for s in pool:
        if s["kind"] == "turn":
            by[s["speaker"]].append(s)
    gains = {}
    for spk, ss in by.items():
        r = [_active_rms(AmiVoiceReader.audio(s["meeting"], s["headset"])[int(s["start"] * FS): int(s["end"] * FS)])
             for s in ss[:: max(1, len(ss) // 40)]]
        gains[spk] = float(10 ** (target_dbfs / 20) / np.median(r))
    return gains


class AmiSource:
    """Voice source over AMI speakers whose meetings are in `meetings`. Pool file: AMI / 'pool.json'
    ({segments, gains, sex}); built in 00_ami_voice_check.ipynb."""

    def __init__(self, meetings, name, min_turn_s=60.0):
        P = json.load(open(AMI / "pool.json"))
        self.by = defaultdict(list)
        for s in P["segments"]:
            if s["meeting"] in meetings:
                self.by[s["speaker"]].append(s)
        tot = {k: sum(s["end"] - s["start"] for s in v if s["kind"] == "turn") for k, v in self.by.items()}
        self.speakers = sorted(k for k, t in tot.items() if t >= min_turn_s)
        self.gains = P["gains"]; self.sex = P["sex"]; self.name = name

    def pick(self, n, rng):
        sp = [self.speakers[i] for i in rng.choice(len(self.speakers), size=n, replace=False)]
        return ([AmiVoiceReader(self.by[k], self.gains[k], rng) for k in sp], sp, [self.sex.get(k, "?") for k in sp])
