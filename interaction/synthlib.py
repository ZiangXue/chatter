"""Synthetic dataset for interaction sensing: 2-minute clips of 6-8 people in conversation groups of 2-4.

Pipeline (see 01_synthesize_dataset.ipynb):
  1. SALSA gives, every 3 s, the floor position of 18 people and their conversation groups (F-formations).
     Groups are linked over time into conversation tracks; one-step flicker is removed.
  2. A clip picks a 2-minute window and 6-8 people: whole conversation groups at the clip start, each cut to
     2-4 members (larger groups are randomly subsampled). Only the chosen people exist in the clip.
  3. Each conversation (restricted to the chosen people) gets a turn-taking timeline drawn from statistics
     fitted on AMI meetings: turn length, floor-transfer offset, next-speaker choice, backchannels.
  4. Each person gets one LibriSpeech voice; turns are filled with that voice. All voices are summed into
     one channel at equal level with low pink noise. No room acoustics.

Labels per clip: speech activity per person at 10 Hz, positions at 10 Hz, conversation track per person per 3 s step,
soft pairwise co-membership G per 10 s window.
"""
from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from dataclasses import dataclass, asdict, field
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
SALSA = DATA / "salsa" / "annotation"
AMI_WORDS = DATA / "ami" / "manual" / "words"
LIBRI = DATA / "librispeech" / "LibriSpeech"
OUT = DATA / "synth_clips"

FS = 16000
STEP = 3.0          # SALSA annotation step (s)
LABEL_HZ = 10       # activity and position label rate
SCENES = {"cpp": "salsa_cpp", "ps": "salsa_ps"}


# ----------------------------------------------------------------------------------------------- SALSA
@dataclass
class Scene:
    name: str
    t: np.ndarray            # (K,) annotation times, s
    pos: np.ndarray          # (N, K, 2) floor positions, m (NaN where invalid)
    people: list             # SALSA person IDs, index order of pos
    groups: list             # K lists of frozensets (raw F-formations)
    track: np.ndarray = None  # (N, K) conversation track ID, -1 = not in a conversation

    @property
    def duration(self):
        return float(self.t[-1] + STEP)


def load_scene(name: str, smooth=True) -> Scene:
    d = SALSA / SCENES[name]
    people, pos = [], []
    for f in sorted((d / "geometryGT").glob("*.csv")):
        a = np.loadtxt(f, delimiter=",")
        xy = a[:, 1:3].copy()
        xy[a[:, 6] == 0] = np.nan
        people.append(int(f.stem)); pos.append(xy)
        t = a[:, 0]
    rows = defaultdict(list)
    for line in open(d / "fformationGT.csv"):
        v = [x for x in line.strip().split(",") if x.strip()]
        if v:
            rows[round(float(v[0]), 1)].append(frozenset(int(float(x)) for x in v[1:]))
    sc = Scene(name, t, np.stack(pos), people, [rows[round(x, 1)] for x in t])
    sc.track = track_conversations(sc, smooth=smooth)
    return sc


def track_conversations(sc: Scene, jaccard=0.5, smooth=True) -> np.ndarray:
    """Link groups (size >= 2) across steps into conversation tracks; optionally remove one-step flicker
    (a person's track A, B, A becomes A, A, A). Returns (N, K) track IDs, -1 = not in a conversation."""
    idx = {p: i for i, p in enumerate(sc.people)}
    N, K = len(sc.people), len(sc.t)
    tr = -np.ones((N, K), int)
    live, n_tracks = {}, 0
    for k in range(K):
        gs = [g for g in sc.groups[k] if len(g) > 1]
        cand = sorted(((len(g & h) / len(g | h), g, h) for g in gs for h in live), key=lambda x: -x[0])
        new, ug, uh = {}, set(), set()
        for j, g, h in cand:
            if j < jaccard or g in ug or h in uh:
                continue
            new[g] = live[h]; ug.add(g); uh.add(h)
        for g in gs:
            if g not in new:
                new[g] = n_tracks; n_tracks += 1
        for g, tid in new.items():
            for p in g:
                tr[idx[p], k] = tid
        live = new
    if smooth:
        for i in range(N):
            for k in range(1, K - 1):
                if tr[i, k - 1] == tr[i, k + 1] != tr[i, k]:
                    tr[i, k] = tr[i, k - 1]
    return single_member_off(tr)


def single_member_off(tr):
    """A track with fewer than two members at a step is not a conversation at that step."""
    tr = tr.copy()
    for k in range(tr.shape[1]):
        ids, cnt = np.unique(tr[:, k][tr[:, k] >= 0], return_counts=True)
        for tid in ids[cnt < 2]:
            tr[tr[:, k] == tid, k] = -1
    return tr


def positions_10hz(sc: Scene) -> np.ndarray:
    """(N, T, 2) positions at LABEL_HZ over the whole scene, linear interpolation between 3 s annotations."""
    tq = np.arange(int(sc.duration * LABEL_HZ)) / LABEL_HZ
    k = np.clip(np.floor((tq - sc.t[0]) / STEP).astype(int), 0, len(sc.t) - 1)
    out = np.full((len(sc.people), len(tq), 2), np.nan)
    for i in range(len(sc.people)):
        for c in range(2):
            v = sc.pos[i, :, c]; ok = ~np.isnan(v)
            out[i, :, c] = np.interp(tq, sc.t[ok], v[ok])
            out[i, ~ok[k], c] = np.nan
    return out


def g_windows(track: np.ndarray, step_t: np.ndarray, duration: float, win=10.0, hop=5.0):
    """Soft pairwise co-membership: G[i, j, w] = fraction of 3 s steps in window w where i and j share a
    conversation track. Returns (G, window start times)."""
    N = track.shape[0]
    starts = np.arange(0.0, duration - win + 1e-9, hop)
    G = np.zeros((N, N, len(starts)), np.float32)
    for w, s in enumerate(starts):
        ks = np.where((step_t >= s) & (step_t < s + win))[0]
        if len(ks):
            tk = track[:, ks]
            G[:, :, w] = ((tk[:, None, :] == tk[None, :, :]) & (tk[:, None, :] >= 0)).mean(-1)
    G[np.arange(N), np.arange(N)] = 1.0
    return G, starts


# ----------------------------------------------------------------------------------------------- AMI
_W = re.compile(r'<w [^>]*?starttime="([\d.]+)" endtime="([\d.]+)"[^>]*?>')


def ami_spurts(pause=0.5):
    """Per meeting: list of (speaker, start, end) talk spurts (words merged across gaps < pause s)."""
    out = defaultdict(list)
    for f in sorted(AMI_WORDS.glob("*.words.xml")):
        meeting, spk = f.name.split(".")[:2]
        ws = []
        for line in open(f, encoding="latin-1"):
            if 'punc="true"' in line:
                continue
            m = _W.search(line)
            if m:
                s, e = float(m.group(1)), float(m.group(2))
                if e > s:
                    ws.append((s, e))
        ws.sort()
        cur = None
        for s, e in ws:
            if cur and s - cur[1] < pause:
                cur[1] = max(cur[1], e)
            else:
                if cur:
                    out[meeting].append((spk, cur[0], cur[1]))
                cur = [s, e]
        if cur:
            out[meeting].append((spk, cur[0], cur[1]))
    for m in out:
        out[m].sort(key=lambda x: x[1])
    return out


def ami_turns(spurts, bc_max=1.0):
    """Floor-holder segmentation of one meeting. A short spurt (< bc_max s) by a non-holder that starts while the
    holder's turn is running is a backchannel; any other spurt by a new speaker is a floor transfer."""
    turns, bcs = [], []
    for spk, s, e in spurts:
        if not turns:
            turns.append([spk, s, e]); continue
        h = turns[-1]
        if spk == h[0]:
            h[2] = max(h[2], e)
        elif e - s < bc_max and s < h[2]:
            bcs.append((spk, s, e))
        else:
            turns.append([spk, s, e])
    return [tuple(t) for t in turns], bcs


@dataclass
class TurnStats:
    turn_dur: np.ndarray       # turn durations, s
    fto: np.ndarray            # floor-transfer offsets (next start - previous end), s; < 0 = overlap
    bc_dur: np.ndarray         # backchannel durations, s
    bc_rate: float             # backchannels per listener per second of someone else's turn
    p_return: float            # P(next speaker = the one before the current) when >= 3 people are available
    n_meetings: int


def fit_ami(pause=0.5, bc_max=1.0, cap_turn=60.0) -> TurnStats:
    sp = ami_spurts(pause)
    td, fto, bcd = [], [], []
    n_bc = listen_time = 0.0
    ret = opp = 0
    for m, s in sp.items():
        turns, bcs = ami_turns(s, bc_max)
        n_spk = len({x[0] for x in s})
        td += [min(e - b, cap_turn) for _, b, e in turns]
        fto += [turns[i + 1][1] - turns[i][2] for i in range(len(turns) - 1)]
        bcd += [e - b for _, b, e in bcs]
        n_bc += len(bcs)
        listen_time += sum((e - b) * (n_spk - 1) for _, b, e in turns)
        for i in range(2, len(turns)):
            if turns[i - 2][0] != turns[i - 1][0]:
                opp += 1; ret += turns[i][0] == turns[i - 2][0]
    fto = np.array(fto)
    fto = fto[(fto > -5) & (fto < 10)]
    return TurnStats(np.array(td), fto, np.array(bcd), n_bc / listen_time, ret / opp, len(sp))


# ----------------------------------------------------------------------------------------------- timelines
def conversation_timeline(members, rng, st: TurnStats, t_end, min_start_gap=0.3, self_gap=0.1):
    """Turn-taking for one conversation track within a clip.
    members: dict step index (0 = clip start, STEP s each) -> set of person indices in the track at that step.
    Returns segments [(person, start, end, kind)] with kind 'turn' or 'bc'.
    A person never overlaps themselves: a new turn starts no earlier than their own previous segment end + self_gap,
    and a backchannel that would overlap the person's own speech is dropped."""
    steps = sorted(members)
    if not steps:
        return []
    mem_at = lambda t: members.get(int(np.floor(t / STEP)), set())

    def leave_time(p, t):
        k = int(np.floor(t / STEP))
        while p in members.get(k, set()):
            k += 1
        return k * STEP

    own = defaultdict(list)                      # person -> [(start, end)]
    busy = lambda p, a, b: any(s < b and a < e for s, e in own[p])
    seg = []
    t = steps[0] * STEP + rng.uniform(0, 2.0)
    prev = prev2 = None
    while t < t_end:
        M = mem_at(t)
        if len(M) < 2:
            nxt = [k for k in steps if k * STEP > t and len(members[k]) >= 2]
            if not nxt:
                break
            t = nxt[0] * STEP + rng.uniform(0, 1.0); prev = prev2 = None
            continue
        cand = sorted(M - {prev})
        if prev2 is not None and prev2 in cand and len(cand) >= 2 and rng.random() < st.p_return:
            s = prev2
        else:
            s = cand[rng.integers(len(cand))]
        t_s = max(t, max((e for _, e in own[s]), default=-1) + self_gap)   # self-overlap fix
        e = min(t_s + float(rng.choice(st.turn_dur)), leave_time(s, t_s), t_end)
        if e - t_s > 0.2 and s in mem_at(t_s):
            seg.append((s, t_s, e, "turn")); own[s].append((t_s, e))
            for m in sorted(M - {s}):
                for _ in range(rng.poisson(st.bc_rate * (e - t_s))):
                    b0 = rng.uniform(t_s, e); b1 = min(b0 + float(rng.choice(st.bc_dur)), leave_time(m, b0), t_end)
                    if b1 - b0 > 0.15 and not busy(m, b0, b1):
                        seg.append((m, b0, b1, "bc")); own[m].append((b0, b1))
            prev2, prev = prev, s
            t = max(e + float(rng.choice(st.fto)), t_s + min_start_gap)
        else:
            t = t_s + min_start_gap
    # a later turn may still start inside an earlier backchannel of the same person: drop such backchannels
    out = []
    for p in {x[0] for x in seg}:
        mine = sorted([x for x in seg if x[0] == p], key=lambda x: x[1])
        turns = [x for x in mine if x[3] == "turn"]
        for x in mine:
            if x[3] == "bc" and any(tu[1] < x[2] and x[1] < tu[2] for tu in turns):
                continue
            out.append(x)
    return sorted(out, key=lambda x: x[1])


def self_overlap(segs):
    """Total seconds in which a person overlaps their own speech (should be 0)."""
    by = defaultdict(list)
    for p, s, e, *_ in segs:
        by[p].append((s, e))
    tot = 0.0
    for v in by.values():
        v.sort(); end = -1e9
        for s, e in v:
            tot += max(0.0, min(e, end) - s); end = max(end, e)
    return tot


# ----------------------------------------------------------------------------------------------- clips
@dataclass
class ClipRules:
    duration: float = 120.0
    n_min: int = 6
    n_max: int = 8
    g_min: int = 2
    g_max: int = 4
    min_conv_frac: float = 0.7   # share of person-steps that must stay in a conversation within the clip
    tries: int = 40


def pick_people(sc: Scene, k0, rng, rules: ClipRules):
    """Whole conversation groups at step k0, totalling n_min..n_max people. A group keeps its real size when it has
    at most g_max members and fits; otherwise g_min..g_max of its members are drawn at random.
    Returns [(track id, chosen person indices, source group size)] or None."""
    tids = [t for t in np.unique(sc.track[:, k0]) if t >= 0]
    groups = {t: list(np.where(sc.track[:, k0] == t)[0]) for t in tids}
    groups = {t: g for t, g in groups.items() if len(g) >= rules.g_min}
    for _ in range(rules.tries):
        order = list(rng.permutation(list(groups))); chosen, total = [], 0
        for t in order:
            g = groups[t]
            room = rules.n_max - total
            hi = min(rules.g_max, len(g), room)
            if hi < rules.g_min:
                continue
            size = len(g) if len(g) <= hi else int(rng.integers(rules.g_min, hi + 1))
            chosen.append((t, list(rng.choice(g, size=size, replace=False)), len(g))); total += size
            if total >= rules.n_min and rng.random() < 0.5:
                break
        if rules.n_min <= total <= rules.n_max and len(chosen) >= 2:
            return chosen
    return None


def clip_track(sc: Scene, people, k0, K, jaccard=0.5):
    """Conversation tracks restricted to the chosen people over steps k0..k0+K, re-linked over time using only the
    chosen members (so a non-chosen person leaving does not start a new conversation), numbered from 0."""
    raw = single_member_off(sc.track[people, k0:k0 + K])
    out = -np.ones_like(raw); live, n_tr = {}, 0
    for k in range(raw.shape[1]):
        gs = [frozenset(np.where(raw[:, k] == t)[0]) for t in np.unique(raw[:, k][raw[:, k] >= 0])]
        cand = sorted(((len(g & h) / len(g | h), g, h) for g in gs for h in live), key=lambda x: -x[0])
        new, ug, uh = {}, set(), set()
        for j, g, h in cand:
            if j >= jaccard and g not in ug and h not in uh:
                new[g] = live[h]; ug.add(g); uh.add(h)
        for g in gs:
            if g not in new:
                new[g] = n_tr; n_tr += 1
        for g, tid in new.items():
            out[list(g), k] = tid
        live = new
    return out


def clip_ok(tr, rules: ClipRules):
    if (tr >= 0).mean() < rules.min_conv_frac:
        return False
    for k in range(tr.shape[1]):
        _, cnt = np.unique(tr[:, k][tr[:, k] >= 0], return_counts=True)
        if len(cnt) and cnt.max() > rules.g_max:
            return False
    return True


def clip_timeline(tr, rng, st: TurnStats, duration):
    segs = []
    for tid in np.unique(tr[tr >= 0]):
        members = defaultdict(set)
        for i, k in zip(*np.where(tr == tid)):
            members[int(k)].add(int(i))
        segs += [(p, s, e, kind, int(tid)) for p, s, e, kind in conversation_timeline(members, rng, st, duration)]
    return sorted(segs, key=lambda x: x[1])


# ----------------------------------------------------------------------------------------------- voices
@dataclass
class Voice:
    speaker: str
    sex: str
    split: str
    files: list = field(default_factory=list)   # [(path, n_samples, gain)]


def _active_rms(x, fs=FS, win=0.02, rel_db=-35):
    n = int(win * fs); m = len(x) // n
    if m == 0:
        return float(np.sqrt(np.mean(x ** 2)) + 1e-9)
    e = (x[: m * n].reshape(m, n) ** 2).mean(1)
    return float(np.sqrt(e[e > e.max() * 10 ** (rel_db / 10)].mean()) + 1e-9)


def load_voices(split: str, target_dbfs=-26.0, cache=True):
    """LibriSpeech speakers of one split ('dev-clean' or 'test-clean'), each utterance level-normalised to
    target_dbfs active RMS. The per-file gain table is cached as JSON."""
    cpath = DATA / "librispeech" / f"voices_{split}.json"
    if cache and cpath.exists():
        return [Voice(**v) for v in json.load(open(cpath))]
    sexes = {}
    for line in open(LIBRI / "SPEAKERS.TXT"):
        if not line.startswith(";"):
            f = [x.strip() for x in line.split("|")]
            if len(f) >= 3:
                sexes[f[0]] = f[1]
    voices = []
    for spk_dir in sorted((LIBRI / split).iterdir()):
        if spk_dir.is_dir():
            v = Voice(spk_dir.name, sexes.get(spk_dir.name, "?"), split)
            for f in sorted(spk_dir.rglob("*.flac")):
                x, fs = sf.read(f, dtype="float32")
                v.files.append((str(f.relative_to(LIBRI)), len(x), float(10 ** (target_dbfs / 20) / _active_rms(x))))
            voices.append(v)
    json.dump([asdict(v) for v in voices], open(cpath, "w"))
    return voices


class VoiceReader:
    """Serves consecutive speech for one voice: utterances in shuffled order, each from its start on the first pass;
    later passes start at a random offset with a short fade-in."""

    def __init__(self, voice: Voice, rng):
        self.v = voice; self.rng = rng
        self.order = list(rng.permutation(len(voice.files))); self.i = 0; self.uses = 0; self.passes = 0

    def take(self, n, kind="turn", gap_s=(0.15, 0.5)):
        out = np.zeros(n, np.float32); w = 0
        while w < n:
            if self.i >= len(self.order):
                self.order = list(self.rng.permutation(len(self.v.files))); self.i = 0; self.passes += 1
            path, ns, g = self.v.files[self.order[self.i]]; self.i += 1; self.uses += 1
            off = int(self.rng.integers(0, max(1, ns // 2))) if self.passes else 0
            x, _ = sf.read(LIBRI / path, start=off, frames=min(ns - off, n - w), dtype="float32")
            if off:
                fi = min(int(0.02 * FS), len(x)); x[:fi] *= np.linspace(0, 1, fi, dtype=np.float32)
            out[w: w + len(x)] = x * g
            w += len(x) + int(self.rng.uniform(*gap_s) * FS)
        fade = min(int(0.03 * FS), n // 4)
        if fade:
            out[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
        return out, None   # activity is measured from energy by render()


class LibriSource:
    """Voice source over LibriSpeech speakers of one split."""

    def __init__(self, split):
        self.pool = load_voices(split); self.name = f"librispeech/{split}"

    def pick(self, n, rng):
        vs = [self.pool[i] for i in rng.choice(len(self.pool), size=n, replace=False)]
        return [VoiceReader(v, rng) for v in vs], [v.speaker for v in vs], [v.sex for v in vs]


# ----------------------------------------------------------------------------------------------- rendering
def pink_noise(n, rng):
    f = np.fft.rfftfreq(n, 1 / FS); f[0] = f[1]
    x = np.fft.irfft((rng.standard_normal(len(f)) + 1j * rng.standard_normal(len(f))) / np.sqrt(f), n).astype(np.float32)
    return x / np.sqrt(np.mean(x ** 2))


def activity_frames(x, hz=LABEL_HZ, level_dbfs=-26.0, rel_db=-30.0):
    """Fraction of 10 ms sub-frames above (speech level + rel_db) within each 1/hz frame."""
    sub = FS // 100; m = len(x) // sub
    on = 10 * np.log10((x[: m * sub].reshape(m, sub) ** 2).mean(1) + 1e-12) > (level_dbfs + rel_db)
    per = 100 // hz; mm = len(on) // per
    return on[: mm * per].reshape(mm, per).mean(1)


@dataclass
class RenderConfig:
    snr_db: float = 20.0          # speech level over pink noise
    level_dbfs: float = -26.0


def render(duration, n_people, segs, readers, rng, cfg=RenderConfig()):
    """Mix all segments into one channel. Returns mix (float32), activity (N, T) fraction at LABEL_HZ,
    the kept segments and utterance uses per person."""
    n = int(duration * FS)
    mix = np.zeros(n, np.float32)
    act = np.zeros((n_people, int(duration * LABEL_HZ)), np.float32)
    kept = []
    for p, s, e, kind, tid in segs:
        a, b = int(s * FS), min(int(e * FS), n)
        if b - a < FS // 20:
            continue
        x, fr = readers[p].take(b - a, kind)
        mix[a:b] += x
        if fr is None:
            fr = activity_frames(x, LABEL_HZ, cfg.level_dbfs)
        k0 = int(round(s * LABEL_HZ)); k1 = min(k0 + len(fr), act.shape[1])
        act[p, k0:k1] = np.maximum(act[p, k0:k1], fr[: k1 - k0])
        kept.append((p, s, e, kind, tid))
    mix += pink_noise(n, rng) * 10 ** ((cfg.level_dbfs - cfg.snr_db) / 20)
    peak = np.abs(mix).max()
    if peak > 0.99:
        mix *= 0.99 / peak
    return mix, act, kept, [r.uses for r in readers]


# ----------------------------------------------------------------------------------------------- dataset
def make_clip(sc: Scene, pos10, k0, rng, st: TurnStats, source, rules=ClipRules(), cfg=RenderConfig()):
    """One clip starting at SALSA step k0, or None if no valid choice of people exists there."""
    K = int(round(rules.duration / STEP))
    if k0 + K > len(sc.t):
        return None
    for _ in range(rules.tries):
        chosen = pick_people(sc, k0, rng, rules)
        if chosen is None:
            return None
        people = [int(p) for _, mem, _ in chosen for p in mem]
        tr = clip_track(sc, people, k0, K)
        if clip_ok(tr, rules):
            break
    else:
        return None
    segs = clip_timeline(tr, rng, st, rules.duration)
    readers, names, sexes = source.pick(len(people), rng)
    mix, act, kept, uses = render(rules.duration, len(people), segs, readers, rng, cfg)
    step_t = np.arange(K) * STEP
    G, gs = g_windows(tr, step_t, rules.duration)
    t0 = sc.t[k0]; i0 = int(round(t0 * LABEL_HZ)); T = int(rules.duration * LABEL_HZ)
    return dict(
        audio=mix, activity=act.astype(np.float16), positions=pos10[people, i0:i0 + T].astype(np.float32),
        track_steps=tr, G=G, G_starts=gs,
        segments=np.array([(p, s, e, kind == "bc", tid) for p, s, e, kind, tid in kept], dtype=np.float32).reshape(-1, 5),
        meta=dict(scene=sc.name, t0=float(t0), people=[sc.people[p] for p in people], n=len(people),
                  groups_at_start=[len(m) for _, m, _ in chosen], source_group_sizes=[s for _, _, s in chosen],
                  voice_source=source.name, voices=names, voice_sex=sexes, utterances_used=uses,
                  self_overlap_s=self_overlap(kept)))


def save_clip(clip, d: Path, name: str):
    d.mkdir(parents=True, exist_ok=True)
    sf.write(d / f"{name}.wav", clip["audio"], FS, subtype="PCM_16")
    np.savez_compressed(d / f"{name}.npz", **{k: v for k, v in clip.items() if k not in ("audio", "meta")})
    json.dump(clip["meta"], open(d / f"{name}.json", "w"))


def load_clip(d: Path, name: str):
    audio, _ = sf.read(d / f"{name}.wav", dtype="float32")
    z = dict(np.load(d / f"{name}.npz"))
    z["activity"] = z["activity"].astype(np.float32)
    return dict(audio=audio, **z, meta=json.load(open(d / f"{name}.json")))
