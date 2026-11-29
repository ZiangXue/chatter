"""Offline score of what the graph view shows, on the 5 min test recordings (as fast as possible, same code path as
the live server, hop 1 s). Per 100 ms frame and person:
  lit when speaking   share of a person's speaking frames where that person's node is lit (recall)
  speaking when lit   share of lit frames where that person really speaks (precision)
  right node          among frames with exactly one true speaker and at least one lit node: the lit node is that person
G: per tick, pairs of people both in a conversation (truth label >= 0): predicted same-group vs true same-group
(accuracy and pair AUC of p(same group)); pairs closer than 1.5 m reported separately.
Usage: python eval_graph.py [n_recordings] [--no-enroll]"""
import json
import sys
import time

import numpy as np
import soundfile as sf

import app as AP
import engine as E
import groups as GR
import synthlib as S

HZ = 10


def run(name, models, pg, enroll=True, hop=1.0):
    base = S.DATA / "long_clips" / "test" / name
    x, _ = sf.read(f"{base}.wav", dtype="float32"); A, tracks, meta = AP.truth(base); pos = np.load(f"{base}.npz")["positions"]
    st = E.Stream(models, x)
    if enroll:
        st.set_enrollment([chr(65 + i) for i in range(len(A))], AP.enrollment(meta["voices"]))
    N, K = A.shape; lit = np.zeros((N, K), bool); gy, gp, gd, gpr = [], [], [], []
    for i in range(1, int(len(x) / E.FS / hop) + 1):
        t = i * hop; r = st.step_to(t)
        for p, a, b in r["psegs"]:
            lit[p, int(a * HZ):int(np.ceil(b * HZ))] = True
        k = min(int(t * HZ), pos.shape[1] - 1); P, lab = GR.groups(pg, pos[:, max(0, k - 100):k + 1])
        tg = tracks[:, min(int(t / S.STEP), tracks.shape[1] - 1)]; d = np.linalg.norm(pos[:, None, k] - pos[None, :, k], axis=-1)
        for u in range(N):
            for v in range(u + 1, N):
                if tg[u] >= 0 and tg[v] >= 0 and not np.isnan(d[u, v]):
                    gy.append(tg[u] == tg[v]); gp.append(lab[u] == lab[v]); gpr.append(P[u, v]); gd.append(d[u, v])
    end = int(st.out_done * HZ)
    return A[:, :end], lit[:, :end], np.array(gy), np.array(gp), np.array(gpr), np.array(gd)


def summary(res):
    from sklearn.metrics import roc_auc_score
    Tf = np.concatenate([r[0].ravel() for r in res]); Lf = np.concatenate([r[1].ravel() for r in res])
    right, only, anylit, speech = [], [], [], []
    for T, L, *_ in res:                                       # per frame (people differ between recordings)
        sel = (T.sum(0) == 1) & L.any(0)
        right.append((L[:, sel] & T[:, sel]).any(0)); only.append((L[:, sel].sum(0) == 1) & (L[:, sel] & T[:, sel]).any(0))
        anylit.append(L.any(0)); speech.append(T.any(0))
    right, only, anylit, speech = (np.concatenate(v) for v in (right, only, anylit, speech))
    gy = np.concatenate([r[2] for r in res]); gp = np.concatenate([r[3] for r in res]); gpr = np.concatenate([r[4] for r in res]); gd = np.concatenate([r[5] for r in res])
    near = gd < 1.5
    out = dict(lit_when_speaking=float(Lf[Tf].mean()), speaking_when_lit=float(Tf[Lf].mean()),
               right_node_single_speaker=float(right.mean()), only_right_node_single_speaker=float(only.mean()),
               frames_lit_share=float(anylit.mean()), frames_speech_share=float(speech.mean()),
               G_pair_accuracy=float((gy == gp).mean()), G_pair_AUC=float(roc_auc_score(gy, gpr)),
               G_pair_accuracy_near=float((gy[near] == gp[near]).mean()), G_pairs=int(len(gy)), G_same_share=float(gy.mean()))
    return out


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 99
    enroll = "--no-enroll" not in sys.argv
    AP.MODELS = models = E.Models(); pg = GR.model()
    names = sorted(p.stem for p in (S.DATA / "long_clips" / "test").glob("*.wav"))[:n]
    import pickle
    cache = S.DATA / "diar_cache" / f"eval_graph_{len(names)}rec{'' if enroll else '_noenroll'}.pkl"
    if cache.exists():
        res = pickle.load(open(cache, "rb"))
    else:
        res = []; t0 = time.time()
        for nm in names:
            res.append(run(nm, models, pg, enroll)); print(f"{nm} done ({time.time() - t0:.0f} s)", flush=True)
        pickle.dump(res, open(cache, "wb"))
    s = summary(res); print(json.dumps(s, indent=1))
    out = S.DATA / "live_logs" / f"eval_graph_{len(names)}rec{'' if enroll else '_noenroll'}.json"
    json.dump(dict(recordings=names, **s), open(out, "w"), indent=1)
