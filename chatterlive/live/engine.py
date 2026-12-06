"""Streaming version of the self-built-profile diarization (notebooks 04-08), for the live viewer.

Audio arrives continuously (a file at playback speed, or a microphone). At each update, using only the audio heard so far:
  1. seeds:     the notebook 04 classifier scores the new 100 ms slices; runs of >= 0.2 s of selected slices
                (score >= val threshold for 90% SIR >= 10 dB, level >= -50 dBFS) are seeds;
  2. profiles:  every finished seed is embedded with the student (notebook 06) and joins the most similar online
                profile if cosine >= 0.4 (online threshold chosen on val, notebook 07), else starts a new one;
                a profile with >= 1 s of seed speech becomes a voice (a lane); its reference embedding is the
                student embedding of its joined seed audio (last 30 s);
  3. labelling: pyannote's segmentation model runs on the last 10 s; each local speaker is embedded (audio where
                it is alone if >= 0.5 s, else all its audio) and assigned to the most similar voice; if no voice
                exists yet, or the best cosine is below UNKNOWN_BELOW, its speech goes to "unknown".
                Each update outputs labels up to LOOKAHEAD s before now, so the segmentation sees 1 s of right
                context: about 1 s of latency. Updates can run at any hop (e.g. every 0.25 s).
  4. merging:   every few seconds, two voices are merged if their profiles are similar enough and they were never
                heard at the same time (two voices speaking at once are two people).
Thresholds are tunable while running (Stream.params). No enrollment and no truth are used. The truth is only sent to
the viewer for display.
"""
import os
os.environ["PYANNOTE_METRICS_ENABLED"] = "0"
import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "investigations" / "synthetic-scenes"))   # research modules (solo, synthlib)
import solo as O          # noqa: E402

FS, HZ, N = 16000, 10, 1600
WIN, LOOKAHEAD = 10.0, 1.0
MIN_SEED, MIN_VOICE = 2, 10          # slices of 100 ms
JOIN_SIM = 0.4                       # online profile threshold: 1 - 0.6 (val, notebook 07)
UNKNOWN_BELOW = 0.2
REF_AUDIO_S = 30.0


class Models:
    """Loaded once; shared by all streams (calls serialised by a lock)."""

    def __init__(self):
        import torch
        import diarize as D
        import embedders as M
        from pyannote.audio import Inference, Pipeline
        self.lock = threading.Lock()
        d = torch.load(O.CACHE / "solonet_100ms.pt", map_location="cpu", weights_only=False)
        self.net = O.model(10); self.net.load_state_dict(d["state"]); self.net.eval(); self.mu, self.sd = d["mu"], d["sd"]
        self.sel = float(O.select(0.1, 0.9))
        p = Pipeline.from_pretrained(D.PIPELINE)
        self.seg = Inference(p._segmentation.model, window="whole", device=torch.device("mps"))
        self.em = M.Embed("student"); self.ws = M.Embed("wespeaker")
        self.seg({"waveform": torch.zeros(1, int(WIN * FS)), "sample_rate": FS}); self.em.one(np.zeros(FS, np.float32)); self.ws.one(np.zeros(FS, np.float32))

    def slice_scores(self, x, k0, k1):
        """Classifier score and dBFS of slices k0..k1-1 of x (with 1 s of left context for the spectrogram)."""
        import torch
        c0 = max(0, k0 - 10); seg = x[c0 * N:k1 * N]; Mx = O.logmel(seg)
        X = np.stack([Mx[:, (k - c0) * 10:(k - c0) * 10 + 10] for k in range(k0, k1)]).astype(np.float32)
        X = (X - self.mu) / self.sd
        with torch.no_grad():
            s = torch.sigmoid(self.net(torch.from_numpy(X).float())).numpy()
        db = 10 * np.log10((x[k0 * N:k1 * N].reshape(k1 - k0, N) ** 2).mean(1) + 1e-12)
        return s, db

    def segment(self, w):
        import torch
        return np.asarray(self.seg({"waveform": torch.from_numpy(w)[None], "sample_rate": FS}))   # (F, 3) 0/1


DEFAULTS = dict(wespeaker=1.0, long_units=1.0, long_min_s=1.5, long_max_s=3.0, use_seeds=1.0, recluster=1.0, recluster_every_s=5.0, batch_dist=0.75, chan_norm=0.0, merge_on=0.0, join_sim=0.25, unknown_below=0.15, voice_s=MIN_VOICE / HZ,
                merge_sim=0.4, merge_min_s=3.0, merge_every_s=3.0, cannot_s=0.3, enroll_min=0.15)


class Stream:
    """Pipeline state for one recording. Audio is either given whole (file mode, processed up to the playback time)
    or appended with push() (microphone mode). `params` can be changed while running (see DEFAULTS):
      join_sim       a seed joins its most similar profile if cosine >= join_sim, else starts a new profile
      unknown_below  a local speaker whose best cosine to any voice is below this goes to "unknown"
      voice_s        seconds of seed speech for a profile to become a voice (a lane)
      chan_norm      channel normalisation before any cosine (removes what all voices share: microphone, room,
                     loudspeaker): 0 off; 1 minus the mean of this session's seed embeddings; 2 minus the mean of
                     the profile centroids, each profile weighted equally (so the main talker does not dominate it)
      long_units     also build profiles from long units: stretches where the segmentation hears exactly one
                     speaker for >= long_min_s (cut into pieces of at most long_max_s), embedded whole; 2-4 s of
                     one voice separates people far better than the 0.2-0.5 s classifier seeds on real recordings
      wespeaker      embed everything (units, profiles, local speakers) with the pretrained WeSpeaker instead of
                     the student of notebook 06 (the student was tuned on synthetic 200 ms mixtures; on real
                     recordings the pretrained model separates long stretches better); seeds are then not used
      use_seeds      use the classifier seeds (0: long units only)
      recluster      every recluster_every_s, all seeds heard so far are clustered again from scratch
                     (agglomerative, average linkage, cut at cosine distance batch_dist; notebook 07's batch mode),
                     and the new clusters are matched to the existing lanes by shared seeds, so lane numbers stay
                     stable; between reclusterings new seeds join profiles online as before
      merge_on       automatic merging of voices (off by default)
      merge_sim      two voices are merged if the cosine of their profile embeddings is >= merge_sim, both hold
                     >= merge_min_s of seed speech, and they were never heard at the same time for >= cannot_s
                     (two voices speaking at once are two people); checked every merge_every_s."""

    def __init__(self, models, x=None):
        self.m = models
        self.x = np.zeros(0, np.float32) if x is None else x
        self.pending = []                    # pushed chunks not yet appended
        self.plock = threading.Lock()
        self.params = dict(DEFAULTS)
        self.run_start = None                # open run of selected slices
        self.profiles = []                   # dict(sum, seeds[(a, b)], n, voice, ref, dead)
        self.lanes = {}                      # lane id -> profile index (active lanes only)
        self.next_lane = 0
        self.co = {}                         # (lane, lane) -> seconds heard at the same time
        self.k_done = 0                      # slices scored
        self.out_done = 0.0                  # output emitted up to this time (s)
        self.last_merge = 0.0
        self.stats = dict(seeds=0)
        self.emb_sum = None                  # sum of all seed embeddings (channel mean)
        self.all_seeds = []                  # (first slice, end slice, embedding) of every seed
        self.last_recluster = 0.0
        self.ref_cache = {}                  # frozenset of seeds -> reference embedding
        self.solo_start = None               # open stretch with exactly one speaker (s)
        self.enroll = None                   # (N, d) WeSpeaker embeddings of the enrolled people (unit norm)
        self.enroll_names = []
        self.pos = None                      # microphone mode: fixed positions (N, 2) in metres, same order as enroll_names
        self.pgroups = None                  # conversation group per person, from the positions

    def set_enrollment(self, names, E):
        """Enrolled people: names and their WeSpeaker embeddings (N, d). Each local speaker is then also attributed
        to a person (notebook 11, route B: enrollment samples used directly as profiles)."""
        E = np.asarray(E, np.float64)
        self.enroll = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9); self.enroll_names = list(names)

    def enroll_audio(self, name, audio):
        """Add (or replace) one person from a clean sample of their speech (microphone mode). Returns their index."""
        with self.m.lock:
            e = self.m.ws.one(np.asarray(audio, np.float32))
        names = list(self.enroll_names); E = [] if self.enroll is None else list(self.enroll)
        if name in names:
            E[names.index(name)] = e
        else:
            names.append(name); E.append(e)
        self.set_enrollment(names, np.stack(E))
        return names.index(name)

    def _c(self, e):
        """Embedding(s) as compared: unit norm, minus the session mean if channel normalisation is on."""
        e = np.asarray(e, np.float64); mode = self.params["chan_norm"]
        if mode == 1 and self.emb_sum is not None and self.stats["seeds"] >= 5:
            e = e - self.emb_sum / self.stats["seeds"]
        elif mode == 2:                      # mean over profiles, each weighted equally (no talker dominates it)
            C = [p["sum"] / len(p["seeds"]) for p in self.profiles if not p["dead"]]
            if len(C) >= 3:
                C = np.stack(C); e = e - (C / np.linalg.norm(C, axis=1, keepdims=True)).mean(0)
        return e / (np.linalg.norm(e, axis=-1, keepdims=True) + 1e-9)

    def push(self, samples):
        with self.plock:
            self.pending.append(np.asarray(samples, np.float32))

    def available(self):
        """Seconds of audio received so far."""
        with self.plock:
            return (len(self.x) + sum(len(c) for c in self.pending)) / FS

    def _emb(self, w):
        return (self.m.ws if self.params["wespeaker"] else self.m.em).one(w)

    def _ref(self, p):
        key = (frozenset(p["seeds"]), self.params["wespeaker"])
        if key in self.ref_cache:
            return self.ref_cache[key]
        parts, tot = [], 0
        for s0, s1 in reversed(p["seeds"]):
            parts.append(self.x[s0 * N:s1 * N]); tot += s1 - s0
            if tot >= REF_AUDIO_S * HZ:
                break
        r = self._emb(np.concatenate(parts[::-1])); self.ref_cache[key] = r
        return r

    def _recluster(self, t, ev):
        """Cluster all seeds from scratch; keep lane ids by matching clusters to lanes on shared seed time."""
        from scipy.optimize import linear_sum_assignment
        if len(self.all_seeds) < 2:
            return
        P = self.params; E = self._c(np.stack([e for _, _, e in self.all_seeds]))
        lab = O.ahc(E, thr=P["batch_dist"])
        profiles = []
        for g in np.unique(lab):
            idx = np.flatnonzero(lab == g); seeds = sorted((self.all_seeds[i][0], self.all_seeds[i][1]) for i in idx)
            profiles.append(dict(sum=sum(self.all_seeds[i][2] for i in idx), seeds=seeds, n=sum(b - a for a, b in seeds),
                                 voice=None, ref=None, dead=False, born=min(b for _, b in seeds) / HZ))
        big = [j for j, p in enumerate(profiles) if p["n"] >= P["voice_s"] * HZ]
        old = list(self.lanes); oldset = {l: set(self.profiles[self.lanes[l]]["seeds"]) for l in old}
        ov = np.array([[sum(b - a for a, b in profiles[j]["seeds"] if (a, b) in oldset[l]) for l in old] for j in big]).reshape(len(big), len(old))
        lanes = {}
        if len(big) and len(old):
            r, c = linear_sum_assignment(-ov)
            for i, k in zip(r, c):
                if ov[i, k] > 0:
                    lanes[old[k]] = big[i]
        for j in big:
            if j not in lanes.values():
                lanes[self.next_lane] = j; ev["new_lanes"].append(dict(lane=self.next_lane, t=round(t, 1))); self.next_lane += 1
        for l in old:
            if l not in lanes:
                ev["retired"].append(dict(lane=l, t=round(t, 1)))
        for l, j in lanes.items():
            profiles[j]["voice"] = l; profiles[j]["ref"] = self._ref(profiles[j])
        self.profiles, self.lanes = profiles, lanes

    def _lane_of(self, j):
        return self.profiles[j]["voice"]

    # 1-2. seeds and online profiles
    def _close_run(self, a, b, ev):
        if b - a < MIN_SEED or not self.params["use_seeds"] or self.params["wespeaker"]:
            return
        self._add_unit(a, b, self._emb(self.x[a * N:b * N]), ev, "seed")

    def _close_long(self, t0, t1, ev):
        """A stretch with exactly one speaker heard, t0..t1 s: a long unit if it lasts >= long_min_s."""
        a, b = int(np.ceil(t0 * HZ)), int(np.floor(t1 * HZ))
        if (b - a) / HZ >= self.params["long_min_s"]:
            self._add_unit(a, b, self._emb(self.x[a * N:b * N]), ev, "long")

    def _add_unit(self, a, b, e, ev, kind):
        P = self.params; self.stats["seeds"] += 1
        self.emb_sum = e.copy() if self.emb_sum is None else self.emb_sum + e
        self.all_seeds.append((a, b, e))
        live = [j for j, p in enumerate(self.profiles) if not p["dead"]]
        best, j = -1.0, None
        if live:
            sims = self._c(np.stack([self.profiles[i]["sum"] / len(self.profiles[i]["seeds"]) for i in live])) @ self._c(e)
            k = int(sims.argmax()); best = float(sims[k]); j = live[k]
        new = j is None or best < P["join_sim"]
        if new:
            self.profiles.append(dict(sum=np.zeros_like(e), seeds=[], n=0, voice=None, ref=None, dead=False, born=b / HZ))
            j = len(self.profiles) - 1
        p = self.profiles[j]; p["sum"] = p["sum"] + e; p["seeds"].append((a, b)); p["n"] += b - a
        if p["n"] >= P["voice_s"] * HZ:
            p["ref"] = self._ref(p)
            if p["voice"] is None:
                p["voice"] = self.next_lane; self.lanes[self.next_lane] = j; self.next_lane += 1
                ev["new_lanes"].append(dict(lane=p["voice"], t=round(b / HZ, 1)))
        ev["seed_log"].append(dict(t=round(a / HZ, 1), dur=round((b - a) / HZ, 1), profile=j, lane=p["voice"], kind=kind,
                                   new=new, sim=round(best, 2), profile_s=round(p["n"] / HZ, 1)))

    # merging of voices
    def _merge(self, t, ev):
        P = self.params
        while True:
            act = [(l, j) for l, j in self.lanes.items() if self.profiles[j]["n"] >= P["merge_min_s"] * HZ]
            best = None
            for i in range(len(act)):
                for k in range(i + 1, len(act)):
                    (la, ja), (lb, jb) = act[i], act[k]
                    if self.co.get((min(la, lb), max(la, lb)), 0.0) >= P["cannot_s"]:
                        continue
                    sim = float(self._c(self.profiles[ja]["ref"]) @ self._c(self.profiles[jb]["ref"]))
                    if sim >= P["merge_sim"] and (best is None or sim > best[0]):
                        best = (sim, min(la, lb), max(la, lb))
            if best is None:
                return
            sim, keep, gone = best; jk, jg = self.lanes[keep], self.lanes[gone]
            pk, pg = self.profiles[jk], self.profiles[jg]
            pk["sum"] = pk["sum"] + pg["sum"]; pk["seeds"] = sorted(pk["seeds"] + pg["seeds"]); pk["n"] += pg["n"]
            pk["ref"] = self._ref(pk); pg["dead"] = True; pg["voice"] = keep; del self.lanes[gone]
            for (u, v), c in list(self.co.items()):            # co-activity of the removed lane moves to the kept one
                if gone in (u, v):
                    o = v if u == gone else u; del self.co[(u, v)]
                    if o != keep:
                        key = (min(o, keep), max(o, keep)); self.co[key] = self.co.get(key, 0.0) + c
            ev["merges"].append(dict(t=round(t, 1), into=keep, gone=gone, sim=round(sim, 2)))

    def step_to(self, t):
        """Process the audio up to t seconds (any hop). Output covers [previous output end, t - LOOKAHEAD].
        Returns dict(t, out_end, new_lanes, merges, seed_log, segs=[(lane, start, end)], lane_info, counts, timing)."""
        m = self.m; P = self.params; t0 = time.perf_counter()
        with self.plock:
            pend, self.pending = self.pending, []
        if pend:
            self.x = np.concatenate([self.x] + pend)
        t = min(t, len(self.x) / FS)
        ev = dict(new_lanes=[], merges=[], retired=[], seed_log=[]); segs = []; sims_out = []; psegs = []
        with m.lock:
            k1 = int(t * HZ + 1e-6)
            if k1 > self.k_done:
                s, db = m.slice_scores(self.x, self.k_done, k1)
                for k, ok in zip(range(self.k_done, k1), (s >= m.sel) & (db >= O.GATE_DB)):
                    if ok and self.run_start is None:
                        self.run_start = k
                    elif not ok and self.run_start is not None:
                        self._close_run(self.run_start, k, ev); self.run_start = None
                self.k_done = k1
            t1 = time.perf_counter()
            # 3. label [out_done, t - LOOKAHEAD] with the 10 s window ending at t
            out_a, out_b = self.out_done, t - LOOKAHEAD
            if out_b > out_a + 0.05:
                w0 = t - WIN; a = int(max(0, w0) * FS); w = self.x[a:int(t * FS)]
                w = np.pad(w, (int(WIN * FS) - len(w), 0)) if len(w) < WIN * FS else w[-int(WIN * FS):]
                act = m.segment(w).astype(bool); F = len(act); ft = w0 + (np.arange(F) + 0.5) * WIN / F
                alone = act & (act.sum(1, keepdims=True) == 1)
                ids = list(self.lanes); refs = self._c(np.stack([self.profiles[self.lanes[l]]["ref"] for l in ids])) if ids else None
                inwin = (ft >= out_a) & (ft < out_b); lane_of_local = {}; enr = {}   # local -> WeSpeaker embedding
                span = lambda s0, s1: (round(float(max(out_a, ft[s0] - WIN / F / 2)), 3), round(float(min(out_b, ft[s1 - 1] + WIN / F / 2)), 3))
                for j in range(act.shape[1]):
                    on = act[:, j] & inwin
                    if act[:, j].sum() * WIN / F < 0.2 or not on.any():
                        continue
                    msk = alone[:, j] if alone[:, j].sum() * WIN / F >= 0.5 else act[:, j]
                    hop = int(FS * WIN / F); idx = (ft[msk] * FS).astype(int); idx = idx[(idx >= hop // 2) & (idx < len(self.x) - hop // 2)]
                    lane, best = -1, None
                    wav = np.concatenate([self.x[i - hop // 2:i + hop // 2] for i in idx]) if len(idx) else None
                    if refs is not None and wav is not None:
                        e = self._emb(wav); sim = refs @ self._c(e)
                        k = int(sim.argmax()); best = float(sim[k]); lane = ids[k] if best >= P["unknown_below"] else -1
                        if self.enroll is not None:
                            enr[j] = e if P["wespeaker"] else m.ws.one(wav)
                    elif self.enroll is not None and wav is not None:
                        enr[j] = m.ws.one(wav)
                    sims_out.append(dict(local=j, lane=lane, sim=None if best is None else round(best, 2)))
                    lane_of_local[j] = lane
                    for s0, s1 in _runs(on):
                        segs.append((lane, *span(s0, s1)))
                if enr:                                          # local speakers -> enrolled people, all different
                    from scipy.optimize import linear_sum_assignment
                    js = list(enr); Em = np.stack([enr[j] for j in js]); Em = Em / (np.linalg.norm(Em, axis=1, keepdims=True) + 1e-9)
                    Sm = Em @ self.enroll.T; r, c = linear_sum_assignment(-Sm)
                    for i, k in zip(r, c):
                        ok = Sm[i, k] >= P["enroll_min"]
                        for d in sims_out:
                            if d["local"] == js[i]:
                                d["person"] = int(k) if ok else -1; d["psim"] = round(float(Sm[i, k]), 2)
                        if ok:
                            for s0, s1 in _runs(act[:, js[i]] & inwin):
                                psegs.append((int(k), *span(s0, s1)))
                L = list(lane_of_local.items())                  # voices heard at the same time are different people
                for i in range(len(L)):
                    for k in range(i + 1, len(L)):
                        (ja, la), (jb, lb) = L[i], L[k]
                        if la >= 0 and lb >= 0 and la != lb:
                            both = (act[:, ja] & act[:, jb] & inwin).sum() * WIN / F
                            if both > 0:
                                key = (min(la, lb), max(la, lb)); self.co[key] = self.co.get(key, 0.0) + both
                if P["long_units"]:                             # long units: one speaker heard, no break
                    cnt = act.sum(1); fi = np.flatnonzero(inwin); prev = None
                    for f in fi:
                        if cnt[f] == 1:
                            who = int(act[f].argmax())
                            if self.solo_start is not None and prev is not None and who != prev:
                                self._close_long(self.solo_start, ft[f], ev); self.solo_start = None
                            if self.solo_start is None:
                                self.solo_start = ft[f]
                            elif ft[f] - self.solo_start >= P["long_max_s"]:
                                self._close_long(self.solo_start, ft[f], ev); self.solo_start = ft[f]
                            prev = who
                        elif self.solo_start is not None:
                            self._close_long(self.solo_start, ft[f], ev); self.solo_start = None; prev = None
                self.out_done = out_b
            if P["recluster"] and t - self.last_recluster >= P["recluster_every_s"]:
                self._recluster(t, ev); self.last_recluster = t
            if P["merge_on"] and t - self.last_merge >= P["merge_every_s"]:
                self._merge(t, ev); self.last_merge = t
            t2 = time.perf_counter()
        info = {int(l): dict(seconds=round(self.profiles[j]["n"] / HZ, 1), seeds=len(self.profiles[j]["seeds"]))
                for l, j in self.lanes.items()}
        cannot = [[u, v, round(c, 1)] for (u, v), c in self.co.items() if c >= P["cannot_s"]]
        ids = sorted(self.lanes); R = [self._c(self.profiles[self.lanes[l]]["ref"]) for l in ids]
        pair_sim = [[ids[i], ids[k], round(float(R[i] @ R[k]), 2)] for i in range(len(ids)) for k in range(i + 1, len(ids))]
        return dict(t=round(t, 3), out_end=round(self.out_done, 3), **ev, segs=segs, psegs=psegs, local=sims_out, lane_info=info,
                    cannot=cannot, pair_sim=pair_sim, seeds=self.stats["seeds"], profiles=sum(not p["dead"] for p in self.profiles),
                    voices=len(self.lanes), ms_seeds=round(1000 * (t1 - t0)), ms_label=round(1000 * (t2 - t1)))


def _runs(b):
    out, k = [], 0
    while k < len(b):
        if b[k]:
            j = k
            while j < len(b) and b[j]:
                j += 1
            out.append((k, j)); k = j
        else:
            k += 1
    return out
