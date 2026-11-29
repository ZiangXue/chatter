"""Live viewer: python live/app.py [port], then open http://localhost:<port>.
File mode: the browser plays a recording while the server runs the pipeline of engine.py on it at playback speed.
Microphone mode: the browser sends 16 kHz microphone audio (POST /mic/push) and the server runs the pipeline on it
as it arrives. Results are pushed as server-sent events every `hop` seconds. Standard library server only."""
import json
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import soundfile as sf

import engine as E
import groups as GR
import synthlib as S

HERE = Path(__file__).resolve().parent
MIC = {}                                   # session id -> engine.Stream (file and microphone sessions)
LOGS = S.DATA / "live_logs"                # one JSON line per event and session (no audio), for diagnosis


class SessionLog:
    """<id>.jsonl: every event of a session (and parameter changes and live annotations); <id>.wav: the microphone
    audio, only if the user ticked "save audio"."""

    def __init__(self, sid, what, save_audio=False):
        LOGS.mkdir(parents=True, exist_ok=True)
        self.id = f"{time.strftime('%Y%m%d_%H%M%S')}_{what}_{sid[:6]}"
        self.f = open(LOGS / f"{self.id}.jsonl", "w"); self.lock = threading.Lock()
        self.wav = sf.SoundFile(LOGS / f"{self.id}.wav", "w", samplerate=E.FS, channels=1, subtype="PCM_16") if save_audio else None

    def write(self, obj):
        with self.lock:
            self.f.write(json.dumps(obj) + "\n"); self.f.flush()

    def audio(self, x):
        if self.wav is not None:
            with self.lock:
                self.wav.write(x); self.wav.flush()

    def close(self):
        with self.lock:
            if self.wav is not None:
                self.wav.close(); self.wav = None


SLOG = {}                                  # session id -> SessionLog (microphone sessions)


SOURCES = {"2 min clips": S.DATA / "synth_clips", "5 min recordings": S.DATA / "long_clips"}


def clip_path(kind, split, name):
    d = SOURCES[kind] / split
    assert (d / f"{name}.wav").exists() and "/" not in name and ".." not in name
    return d / name


def catalogue():
    out = []
    for kind, root in SOURCES.items():
        for split in ("test", "val", "train"):
            for f in sorted((root / split).glob("*.wav")):
                out.append(dict(kind=kind, split=split, name=f.stem))
    return out


ENROLL_S = 5.0
ENROLL_CACHE = S.DATA / "diar_cache" / "live_enroll_ws"


def enrollment(voices):
    """WeSpeaker embeddings of each voice's first 5 s of clean enrollment speech (own headset, same meeting, content
    disjoint from the recordings; enroll.py, notebook 11). Cached."""
    import enroll as R
    ENROLL_CACHE.mkdir(parents=True, exist_ok=True); out = []
    for v in voices:
        f = ENROLL_CACHE / f"{v}_{int(ENROLL_S)}s.npy"
        if not f.exists():
            a, info = R.build_enrollment(v); np.save(f, MODELS.ws.one(R.enrollment_prefix(a, info, ENROLL_S)))
        out.append(np.load(f))
    return np.stack(out)


def truth(base):
    """Per-person activity at 10 Hz, conversation track per 3 s step, voice names."""
    z = np.load(f"{base}.npz"); meta = json.load(open(f"{base}.json"))
    return (z["activity"].astype(np.float32) >= 0.5), z["track_steps"], meta


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype):
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(body)))
        self.end_headers(); self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path); q = {k: v[0] for k, v in parse_qs(u.query).items()}; self.q = q
        if u.path == "/":
            return self._send(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
        if u.path == "/api/clips":
            return self._send(200, json.dumps(catalogue()).encode(), "application/json")
        if u.path == "/audio":
            data = Path(f"{clip_path(q['kind'], q['split'], q['name'])}.wav").read_bytes()
            rng = self.headers.get("Range")
            if rng:
                a, _, b = rng.replace("bytes=", "").partition("-"); a = int(a); b = int(b) if b else len(data) - 1
                self.send_response(206); self.send_header("Content-Type", "audio/wav"); self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Range", f"bytes {a}-{b}/{len(data)}"); self.send_header("Content-Length", str(b - a + 1))
                self.end_headers(); self.wfile.write(data[a:b + 1]); return
            self.send_response(200); self.send_header("Content-Type", "audio/wav"); self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data); return
        if u.path == "/stream":
            return self.stream(clip_path(q["kind"], q["split"], q["name"]), float(q.get("hop", 0.25)))
        if u.path == "/mic/events":
            return self.mic_events(q["sid"], float(q.get("hop", 0.25)))
        self._send(404, b"not found", "text/plain")

    def do_POST(self):
        u = urlparse(self.path); q = {k: v[0] for k, v in parse_qs(u.query).items()}
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        if u.path == "/mic/start":
            sid = uuid.uuid4().hex; MIC[sid] = E.Stream(MODELS); SLOG[sid] = SessionLog(sid, "mic", q.get("save") == "1")
            return self._send(200, json.dumps(dict(sid=sid, log_id=SLOG[sid].id)).encode(), "application/json")
        if u.path == "/mic/push" and q.get("sid") in MIC:
            x = np.frombuffer(body, np.int16).astype(np.float32) / 32768.0
            MIC[q["sid"]].push(x)
            if q["sid"] in SLOG:
                SLOG[q["sid"]].audio(x)
            return self._send(204, b"", "text/plain")
        if u.path == "/mark" and q.get("sid") in SLOG:
            SLOG[q["sid"]].write(dict(type="mark", **json.loads(body)))
            return self._send(204, b"", "text/plain")
        if u.path == "/params" and q.get("sid") in MIC:
            st = MIC[q["sid"]]; upd = json.loads(body or b"{}")
            for k, v in upd.items():
                if k in E.DEFAULTS:
                    st.params[k] = float(v)
            if q["sid"] in SLOG:
                SLOG[q["sid"]].write(dict(type="params", t=round(st.available(), 2), params=dict(st.params)))
            return self._send(200, json.dumps(st.params).encode(), "application/json")
        if u.path == "/enroll" and q.get("sid") in MIC:     # body {name, t0, t1}: that stretch of the microphone audio
            st = MIC[q["sid"]]; b = json.loads(body); t0, t1 = float(b["t0"]), float(b["t1"])
            for _ in range(60):                                # wait until the stream has taken in that audio
                if len(st.x) / E.FS >= t1:
                    break
                time.sleep(0.1)
            a = st.x[int(t0 * E.FS):int(t1 * E.FS)]
            if len(a) < E.FS:
                return self._send(400, b"enrollment audio too short", "text/plain")
            i = st.enroll_audio(b["name"], a)
            lvl = float(10 * np.log10(np.mean(a ** 2) + 1e-12))
            if q["sid"] in SLOG:
                SLOG[q["sid"]].write(dict(type="enroll", name=b["name"], t0=t0, t1=t1, index=i, dbfs=round(lvl, 1)))
            return self._send(200, json.dumps(dict(index=i, names=st.enroll_names, dbfs=round(lvl, 1))).encode(), "application/json")
        if u.path == "/positions" and q.get("sid") in MIC:  # body {pos: [[x, y], ...]} in enrollment order, metres
            st = MIC[q["sid"]]; pos = np.array(json.loads(body)["pos"], float)
            st.pos = pos; _, lab = GR.groups(PG, pos); st.pgroups = [int(v) for v in lab]
            if q["sid"] in SLOG:
                SLOG[q["sid"]].write(dict(type="positions", t=round(st.available(), 2), pos=pos.round(2).tolist(), pgroups=st.pgroups))
            return self._send(200, json.dumps(dict(pgroups=st.pgroups)).encode(), "application/json")
        if u.path == "/mic/stop":
            MIC.pop(q.get("sid"), None); lg = SLOG.pop(q.get("sid"), None)
            if lg:
                lg.close()
            return self._send(204, b"", "text/plain")
        self._send(404, b"not found", "text/plain")

    def event(self, obj):
        if getattr(self, "slog", None):
            self.slog.write(obj)
        self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode()); self.wfile.flush()

    def sse_headers(self):
        self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.send_header("Cache-Control", "no-cache")
        self.end_headers()

    def stream(self, base, hop):
        self.sse_headers()
        x, _ = sf.read(f"{base}.wav", dtype="float32"); A, tracks, meta = truth(base)
        dur = len(x) / E.FS; st = E.Stream(MODELS, x); sid = uuid.uuid4().hex; MIC[sid] = st
        self.slog = SessionLog(sid, "file_" + base.name)
        if "params" in self.q:
            st.params.update({k: float(v) for k, v in json.loads(self.q["params"]).items() if k in E.DEFAULTS})
        people = [dict(id=i, name=chr(65 + i)) for i in range(len(A))]
        pos = np.load(f"{base}.npz")["positions"] if Path(f"{base}.npz").exists() else None
        if self.q.get("enroll", "1") == "1" and "voices" in meta:
            st.set_enrollment([p["name"] for p in people], enrollment(meta["voices"]))
        box = None
        if pos is not None:
            lo, hi = np.nanmin(pos, (0, 1)), np.nanmax(pos, (0, 1)); box = [float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1])]
        try:
            self.event(dict(type="ready", mode="file", sid=sid, log_id=self.slog.id, params=st.params, duration=dur, people=people, lookahead=E.LOOKAHEAD, hop=hop,
                            enrolled=st.enroll is not None, box=box))
            start = time.time(); overlap = {}; truth_done = 0; i = 0
            while True:
                i += 1; target = start + i * hop; wait = target - time.time()
                if wait > 0:
                    time.sleep(wait)
                t = min(dur, time.time() - start)          # process everything played so far (catches up if behind)
                r = st.step_to(t)
                for mg in r["merges"]:                        # merged voices share their truth overlap
                    if mg["gone"] in overlap:
                        overlap[mg["into"]] = overlap.get(mg["into"], 0) + overlap.pop(mg["gone"])
                for lane, a, b in r["segs"]:                  # display only: which person each voice overlaps
                    if lane >= 0:
                        ov = A[:, int(a * 10):int(np.ceil(b * 10))].sum(1); overlap[lane] = overlap.get(lane, 0) + ov
                labels = {int(l): dict(person=chr(65 + int(np.argmax(v))), share=round(float(v.max() / max(1, v.sum())), 2))
                          for l, v in overlap.items() if v.sum() > 0}
                k1 = min(int(t * 10), A.shape[1]); tsegs = []
                for p in range(len(A)):
                    for s0, s1 in E._runs(A[p, truth_done:k1]):
                        tsegs.append((p, (truth_done + s0) / 10, (truth_done + s1) / 10))
                truth_done = k1
                groups = [int(g) for g in tracks[:, min(int(t / S.STEP), tracks.shape[1] - 1)]]
                extra = {}
                if pos is not None:
                    k = min(int(t * 10), pos.shape[1] - 1); w = pos[:, max(0, k - int(GR.WIN_S * 10)):k + 1]
                    Pg, lab = GR.groups(PG, w)
                    extra = dict(pos=[[None if np.isnan(v) else round(float(v), 2) for v in p] for p in pos[:, k]],
                                 pgroups=[int(v) for v in lab], pg=[[round(float(v), 2) for v in row] for row in Pg])
                self.event(dict(type="tick", **r, truth=tsegs, groups=groups, labels=labels, lag=round(time.time() - target, 3), **extra))
                if t >= dur:
                    break
            self.event(dict(type="end"))
        except (BrokenPipeError, ConnectionResetError):
            pass
        MIC.pop(sid, None)

    def mic_events(self, sid, hop):
        self.sse_headers(); st = MIC.get(sid)
        if st is None:
            return
        self.slog = SLOG.get(sid)
        try:
            if "params" in self.q:
                st.params.update({k: float(v) for k, v in json.loads(self.q["params"]).items() if k in E.DEFAULTS})
            self.event(dict(type="ready", mode="mic", sid=sid, log_id=self.slog.id, params=st.params, duration=None, people=[], lookahead=E.LOOKAHEAD, hop=hop))
            done = 0.0
            while sid in MIC:
                time.sleep(hop / 2)
                avail = st.available()
                if avail - done < hop:
                    continue
                t_call = time.time(); r = st.step_to(avail); done = avail
                self.event(dict(type="tick", **r, truth=[], groups=[], labels={}, lag=round(time.time() - t_call, 3),
                                names=st.enroll_names, pgroups=st.pgroups))
        except (BrokenPipeError, ConnectionResetError):
            pass
        MIC.pop(sid, None)
        lg = SLOG.pop(sid, None)
        if lg:
            lg.close()


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    print("loading models ...", flush=True); MODELS = E.Models(); PG = GR.model()
    print(f"open http://localhost:{port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
