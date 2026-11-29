"""From one microphone + tracked positions to S and G (notebook 10).

Pipeline, each module replaceable by the truth to measure what it costs:
  1. diarization: anonymous voices and when each speaks. Ours: self-built profiles (notebook 08: seeds -> student
     embeddings -> clustering at the val-tuned threshold, built from the whole recording) assigned to pyannote's local
     speakers. Oracle: the true speech of every person, shuffled into anonymous voices.
  2. voice-to-person link: which tracked person each voice is. Structural: posterior over assignments of voices to
     people, scored by how well voice-pair turn-taking agrees with positional groups (baselines.OracleMatch, extended
     to a number of voices different from the number of people). Oracle: each voice goes to the person whose speech
     it overlaps most.
  3. S[i, k] = sum over voices of P(voice v is person i) * activity of v in frame k;
     G[i, j, w] = posterior same-conversation probability (positions + voice-pair turn-taking).
Data: the 5 min recordings of notebook 07 (val 16, test 16), with positions, per-person speech and conversation
tracks (people may change conversation). The truth is used only by the oracle modules and to score.
"""
import itertools
import json

import numpy as np

import baselines as B
import diarize as D
import online as LG
import synthlib as S

OUT = D.OUT / "long" / "pipeline"
MAX_PERMS_N = 8


def load_long(split):
    """Recordings as baselines-style clip dicts (activity, positions, track_steps, segments, G, G_starts)."""
    out = []
    for n in LG.names(split):
        z = dict(np.load(LG.LONG / split / f"{n}.npz")); z["activity"] = z["activity"].astype(np.float32)
        dur = z["activity"].shape[1] / B.HZ
        z["G"], z["G_starts"] = S.g_windows(z["track_steps"], np.arange(z["track_steps"].shape[1]) * S.STEP, dur)
        z["name"] = n; z["meta"] = json.load(open(LG.LONG / split / f"{n}.json")); out.append(z)
    return out


# ------------------------------------------------------------------ 1. diarization (ours), cached
def diarize_profiles(split, thr=None):
    """Profile diarization of every recording; returns {name: (voice activity (V, K) bool at 10 Hz, profile
    embeddings (V, d))}. Cached in data/diar_cache/long/pipeline/<split>/<name>.npz."""
    (OUT / split).mkdir(parents=True, exist_ok=True); res, todo = {}, []
    for n in LG.names(split):
        f = OUT / split / f"{n}.npz"
        if f.exists():
            z = np.load(f); res[n] = (z["A"], z["P"])
        else:
            todo.append(n)
    if todo:
        import os
        os.environ["PYANNOTE_METRICS_ENABLED"] = "0"
        import torch
        from pyannote.audio import Pipeline
        import embedders as M
        import merge as G
        p = Pipeline.from_pretrained(D.PIPELINE); p.to(torch.device("mps")); p.training = True
        em = M.Embed(G.EMB); thr = thr or LG.tune(G.EMB, G.MIN_S, "batch")
        for n in todo:
            r = G.Recording(split, n, em); K = r.act.shape[1]
            P, _ = G.build(r, K / LG.HZ, thr)
            turns = G.diarize_with(p, G.local_cache(split, n, p, em), P)
            labs = sorted({t[2] for t in turns}); A = D.hyp_matrix(turns, K)
            Pv = P[[int(l) for l in labs]] if labs else np.zeros((0, P.shape[1]))
            np.savez(OUT / split / f"{n}.npz", A=A, P=Pv); res[n] = (A, Pv)
    return res


def oracle_voices(c, rng):
    """True speech of every person as anonymous voices (shuffled). Returns (A (V, K) bool, sigma: voice -> person)."""
    sigma = rng.permutation(len(c["activity"]))
    return (c["activity"] >= 0.5)[sigma], sigma


def voice_segments(A, min_gap=0.3):
    """Turns (voice, start, end, 0, 0) from voice activity at 10 Hz, bridging gaps shorter than min_gap."""
    rows = []
    for v, a in enumerate(A):
        on = np.flatnonzero(np.diff(np.r_[0, a.astype(int), 0]) == 1); off = np.flatnonzero(np.diff(np.r_[0, a.astype(int), 0]) == -1)
        segs = []
        for s, e in zip(on, off):
            if segs and (s - segs[-1][1]) / B.HZ < min_gap:
                segs[-1][1] = e
            else:
                segs.append([s, e])
        rows += [(v, s / B.HZ, e / B.HZ, 0, 0) for s, e in segs]
    return np.array(rows, np.float32).reshape(-1, 5)


# ------------------------------------------------------------------ 2. voice-to-person link
_perms = {}


def perms(N):
    if N not in _perms:
        _perms[N] = np.array(list(itertools.permutations(range(N))), np.int8)
    return _perms[N]


def link_scores(om, c, A, ceiling_sigma=None):
    """Structural score of every assignment of V voices to N people (V <= N: voice v -> person P[m, v]).
    om: a fitted baselines.OracleMatch. ceiling_sigma (oracle voices only): replace both evidence sources by the true
    groups, the identifiability limit of matching by conversation structure. Returns dict for link_posterior."""
    N, V = len(c["activity"]), len(A)
    Gp, Dw = om.posg.predict(c); Gp = np.clip(Gp, 1e-3, 1 - 1e-3)
    if ceiling_sigma is not None:
        Gp = np.clip(c["G"], 0.02, 0.98); Y = Gp[np.ix_(ceiling_sigma, ceiling_sigma)]
    else:
        seg = voice_segments(A)
        F = pair_feats(om, c, A, seg)
        Y = om.audio.predict(F.reshape(-1, F.shape[-1])).reshape(V, V, -1)
        Y = np.clip((Y + Y.transpose(1, 0, 2)) / 2, 1e-3, 1 - 1e-3)
    R = (Y / (1 - Y)) / (om.prior / (1 - om.prior))
    P = perms(N); iv, iw = B.pairs(V); sc = np.zeros(len(P))
    for a in range(0, len(P), 8192):
        Pc = P[a:a + 8192]
        g = Gp[Pc[:, iv], Pc[:, iw]]
        sc[a:a + 8192] = np.log(g * R[iv, iw][None] + 1 - g).sum((1, 2))
    return dict(N=N, V=V, A=A, Gp=Gp, D=Dw, R=R, Y=Y, score=sc)


def pair_feats(om, c, A, seg):
    return B.pair_audio_features(A, c["G_starts"], B.voice_turns(seg, om.min_turn))


def link_posterior(sc, tau):
    """M[v, i] = P(voice v is person i), M2[v, u, i, j] pairwise marginals."""
    N, V = sc["N"], sc["V"]; P = perms(N)[:, :V]
    lw = sc["score"] / tau; w = np.exp(lw - lw.max()); w /= w.sum()
    keep = w > 1e-7 * w.max(); P, w = P[keep], w[keep]
    O = np.eye(N)[P]
    return np.einsum("m,mvi->vi", w, O), np.einsum("m,mvi,muj->vuij", w, O, O)


def oracle_link(c, A):
    """Each voice -> the person whose speech it overlaps most (one-hot M)."""
    T = c["activity"] >= 0.5; K = min(T.shape[1], A.shape[1])
    ov = A[:, :K].astype(int) @ T[:, :K].T.astype(int)
    M = np.zeros((len(A), len(T))); M[np.arange(len(A)), ov.argmax(1)] = 1.0
    return M


# ------------------------------------------------------------------ 3. S and G
def s_from(M, A, frame):
    """S (N, K) = M^T @ per-frame voice activity, capped at 1."""
    return np.minimum(M.T @ B.s_frames(A.astype(np.float32), frame), 1.0)


def g_from(sc, M2):
    post = lambda g, r: g * r / (g * r + 1 - g)
    G = np.einsum("vuij,vuijw->ijw", M2, post(sc["Gp"][None, None], sc["R"][:, :, None, None]))
    N = len(G); G[np.arange(N), np.arange(N)] = 1.0
    # pairs of people with no voice assigned keep the positional estimate, weighted by the chance of no voice
    cover = np.einsum("vuij->ij", M2)
    return G + (1 - np.clip(cover, 0, 1))[:, :, None] * sc["Gp"] * (1 - np.eye(N))[:, :, None]


def reduce_voices(A, P, N):
    """At most N voices for the structural link: keep the N with most speech; every other voice is attached to the
    kept voice with the most similar profile. Returns (kept activity, kept indices, attach: voice -> kept row)."""
    order = np.argsort(-A.sum(1)); keep = np.sort(order[:N])
    attach = np.array([list(keep).index(v) if v in keep else int(np.argmax(P[keep] @ P[v])) for v in range(len(A))])
    return A[keep], keep, attach


# ------------------------------------------------------------------ the ladder
RUNGS = ["floor", "oracle diarization + oracle link", "oracle diarization + structural link, true groups",
         "oracle diarization + structural link",
         "our diarization + oracle link", "our diarization + structural link"]
TAUS = [1, 2, 3, 5, 10, 20, 30, 50, 100, 200]
FRAMES = (0.5, 2.0)


def fit_models():
    """Positional G model and voice-pair turn-taking model, fitted on the 2 min train clips (as in notebook 02)."""
    tr = B.load_split("train")
    pg = B.PositionsG().fit(tr); om = B.OracleMatch(pg).fit(tr)
    rate = float(np.mean([B.s_frames(c["activity"]).mean() for c in tr]))
    return pg, om, rate


def ladder_inputs(split, om, seed=0):
    """Profile-independent pieces per recording: link scores for oracle and our voices."""
    clips = load_long(split); diar = diarize_profiles(split); rng = np.random.default_rng(seed); out = []
    for c in clips:
        Ao, sigma = oracle_voices(c, rng); A, P = diar[c["name"]]
        K = min(A.shape[1], c["activity"].shape[1]); A = A[:, :K]
        Ak, keep, attach = reduce_voices(A, P, len(c["activity"]))
        out.append(dict(c=c, Ao=Ao, sigma=sigma, so=link_scores(om, c, Ao), A=A, attach=attach, sk=link_scores(om, c, Ak),
                        sc=link_scores(om, c, Ao, ceiling_sigma=sigma)))
    return out


def predict(x, rung, tau, rate, frame):
    """(S (N, K), G (N, N, W)) of one rung for one recording."""
    c = x["c"]; N = len(c["activity"]); K = B.s_frames(c["activity"], frame).shape[1]
    if rung == "floor":
        return np.full((N, K), rate), x["so"]["Gp"]
    if rung == "oracle diarization + oracle link":
        return B.s_frames(c["activity"], frame), np.clip(c["G"], 0, 1)
    if rung == "oracle diarization + structural link, true groups":
        M, M2 = link_posterior(x["sc"], tau); return s_from(M, x["Ao"], frame)[:, :K], g_from(x["sc"], M2)
    if rung == "oracle diarization + structural link":
        M, M2 = link_posterior(x["so"], tau); return s_from(M, x["Ao"], frame)[:, :K], g_from(x["so"], M2)
    if rung == "our diarization + oracle link":
        return s_from(oracle_link(c, x["A"]), x["A"], frame)[:, :K], x["so"]["Gp"]
    Mk, M2 = link_posterior(x["sk"], tau)
    return s_from(Mk[x["attach"]], x["A"], frame)[:, :K], g_from(x["sk"], M2)


def score(xs, rung, tau, rate, frame=0.5):
    """S metrics (README 7.2), group-level S, and G metrics."""
    clips = [x["c"] for x in xs]; pr = [predict(x, rung, tau, rate, frame) for x in xs]
    s = B.s_metrics(clips, [p[0] for p in pr], frame); g = B.group_table(clips, [p[0] for p in pr], frame)
    y, p, d = B.g_table(clips, [q[1] for q in pr], [x["so"]["D"] for x in xs])
    gm = B.g_metrics(y, p, d)
    return dict(mass_on_speaker=s["mass_on_speaker"], AUC=s["AUC"], AP=s["AP"], speak_time_err=s["speak_time_err"],
                mass_on_active_group=g["mass_on_active_group"], G_AUC=gm["AUC"], G_AUC_ambiguous=gm["AUC_ambiguous"])


def run_ladder():
    """Fit on train, choose tau per rung on val (mass on speaker, 0.5 s frames), score test. Cached."""
    import pickle
    f = OUT / "ladder.pkl"
    if f.exists():
        return pickle.load(open(f, "rb"))
    pg, om, rate = fit_models()
    xv, xt = ladder_inputs("val", om), ladder_inputs("test", om)
    res = dict(tau={}, val={}, test={}, rate=rate)
    for r in RUNGS:
        if "structural" in r:
            sweep = {t: score(xv, r, t, rate)["mass_on_speaker"] for t in TAUS}
            res["tau"][r] = max(sweep, key=sweep.get); res["val"][r] = sweep
        tau = res["tau"].get(r, 1)
        res["test"][r] = {fr: score(xt, r, tau, rate, fr) for fr in FRAMES}
    res["voices"] = dict(test=[(len(x["A"]), len(x["c"]["activity"])) for x in xt])
    pickle.dump(res, open(f, "wb"))
    return res


# ------------------------------------------------------------------ with clean enrollment (notebook 11)
ENROLL_S = (5, 10, 30)


def enrollment_embeddings(split, seconds, em):
    """{recording: (N, d)} student embeddings of each person's clean enrollment sample (first `seconds` of speech;
    own headset, same meeting, content disjoint from the recordings; enroll.py)."""
    import enroll as R
    out, cache = {}, {}
    for c in load_long(split):
        rows = []
        for v in c["meta"]["voices"]:
            if v not in cache:
                a, info = R.build_enrollment(v); cache[v] = em.one(R.enrollment_prefix(a, info, seconds))
            rows.append(cache[v])
        out[c["name"]] = np.stack(rows)
    return out


def enrollment_link(P, Ee, tau):
    """M[v, i] = softmax over people of cosine(profile of voice v, enrollment of person i) / tau."""
    z = (P @ Ee.T) / tau; z = np.exp(z - z.max(1, keepdims=True)); return z / z.sum(1, keepdims=True)


def diarize_enrolled(split, Ee, p, em):
    """Enrollment samples used directly as the profiles of notebook 08: every pyannote local speaker is assigned to
    the most similar enrolled person. Returns {recording: activity (N, K) bool per person}."""
    import merge as G
    out = {}
    for c in load_long(split):
        n = c["name"]; K = c["activity"].shape[1]; N = len(c["activity"])
        turns = G.diarize_with(p, G.local_cache(split, n, p, em), Ee[n])
        A = np.zeros((N, K), bool)
        for s, e, l in turns:
            A[int(l), int(round(s * B.HZ)):int(round(e * B.HZ))] = True
        out[n] = A
    return out


def score_preds(clips, S_list, G_list, D_list, frame=0.5):
    """README metrics for given predictions (as `score`)."""
    s = B.s_metrics(clips, S_list, frame); g = B.group_table(clips, S_list, frame)
    gm = B.g_metrics(*B.g_table(clips, G_list, D_list))
    return dict(mass_on_speaker=s["mass_on_speaker"], AUC=s["AUC"], AP=s["AP"], speak_time_err=s["speak_time_err"],
                mass_on_active_group=g["mass_on_active_group"], G_AUC=gm["AUC"], G_AUC_ambiguous=gm["AUC_ambiguous"])


# ------------------------------------------------------------------ who talks with whom among anonymous voices (Q0)
def voice_pair_probs(om, c, A):
    """P(voices u and v are in the same conversation) per 10 s window, from voice-pair turn-taking only (no
    positions): the audio model of baselines.OracleMatch. (V, V, W)."""
    F = pair_feats(om, c, A, voice_segments(A))
    Y = om.audio.predict(F.reshape(-1, F.shape[-1])).reshape(len(A), len(A), -1)
    return (Y + Y.transpose(1, 0, 2)) / 2


def q0_units(c, A, Y, ctx=10.0, win=10.0):
    """Per 10 s window: the voices heard within +-ctx s, their pair probabilities, and their true conversation.
    A voice's truth is the person it overlaps most within the window (scoring only); a person in no conversation
    is their own group. Voices of the same person therefore belong together."""
    T = c["activity"] >= 0.5; out = []
    for w, s0 in enumerate(c["G_starts"]):
        a, b = max(0, int((s0 - ctx) * B.HZ)), int((s0 + win + ctx) * B.HZ)
        voices = np.nonzero(A[:, a:b].any(1))[0]
        if not len(voices):
            continue
        own = (A[voices, a:b].astype(int) @ T[:, a:b].T.astype(int)).argmax(1)
        k = min(int((s0 + win / 2) / S.STEP), c["track_steps"].shape[1] - 1)
        lab = c["track_steps"][own, k].astype(int); lab = np.where(lab >= 0, lab, 1000 + own)
        out.append((Y[np.ix_(voices, voices)][:, :, w], lab))
    return out
