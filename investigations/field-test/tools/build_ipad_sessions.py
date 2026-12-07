"""One-off (2026-12-06): rebuild the afternoon hub sessions for pushing back to the iPad.

For each take: the iPad session folder from raw/, the repaired hub WAV where the app crashed, the full iPhone session in
iphone/ (take A's iPhone session started before the iPad restart, so its id differs), and, for takes recorded after the
restart, take A's four enrollment clips added as if enrolled before the recording started (enroll + enroll_clip events at
t = 0, track unknown, marked "repaired"). Unchanged big files are hard links; edited files are new files. raw/ is never
modified.

usage: build_ipad_sessions.py <field folder> <output folder>
"""
import json, os, shutil, sys
from pathlib import Path

field, out = Path(sys.argv[1]), Path(sys.argv[2])
raw_ipad, raw_iph = field / "raw/ipad", field / "raw/iphone"
ENROLL_FROM = "20261206_162706"
takes = {  # ipad session -> iphone session
    "20261206_162706": "20261206_162642",
    "20261206_163707": "20261206_163707",
    "20261206_164355": "20261206_164355",
    "20261206_164946": "20261206_164946",
}
src_enroll = raw_ipad / f"session_{ENROLL_FROM}"
src_events = [json.loads(l) for l in open(src_enroll / "events.jsonl") if l.strip()]
enrolls = {e["index"]: e for e in src_events if e.get("kind") == "enroll"}
clips = {e["index"]: e for e in src_events if e.get("kind") == "enroll_clip"}

def link_tree(src: Path, dst: Path):
    for p in src.rglob("*"):
        if p.is_file():
            q = dst / p.relative_to(src); q.parent.mkdir(parents=True, exist_ok=True)
            os.link(p, q)

for ipad_id, iph_id in takes.items():
    s, d = raw_ipad / f"session_{ipad_id}", out / f"session_{ipad_id}"
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    for p in s.iterdir():
        if p.is_file() and p.name not in ("events.jsonl", "audio_hub.wav"):
            os.link(p, d / p.name)
    rep = field / f"repaired/ipad_{ipad_id.split('_')[1]}/audio_hub.wav"
    os.link(rep if rep.exists() else s / "audio_hub.wav", d / "audio_hub.wav")
    link_tree(raw_iph / f"session_{iph_id}", d / "iphone")       # full iPhone session (replaces the partial export)
    note = [f"Rebuilt on the Mac 2026-12-06 from the raw pulls (raw copies are kept on the Mac).",
            f"iphone/ = full iPhone session {iph_id}."]
    rv = field / f"repaired/iphone_{iph_id.split('_')[1]}/video.mp4"
    if rv.exists():
        os.link(rv, d / "iphone/video_repaired.mp4")
        note.append("iphone/video.mov was never finalized by the iPhone; iphone/video_repaired.mp4 is the rebuilt copy (30 fps).")
    if rep.exists():
        note.append("audio_hub.wav: header size fixed (the app crashed before closing the file); samples unchanged.")
    lines = open(s / "events.jsonl").read().splitlines()
    if ipad_id != ENROLL_FROM:
        start = json.loads((s / "audio_hub.wav.json").read_text())["start_host"]
        extra = []
        for i in sorted(clips):
            f = clips[i]["file"]
            shutil.copy2(src_enroll / f, d / f)
            e = enrolls.get(i, {})
            extra.append({"kind": "enroll", "index": i, "name": clips[i]["name"], "track": -1, "t0": None,
                          "dbfs": e.get("dbfs"), "dbfs_speech": e.get("dbfs_speech"), "host": start,
                          "repaired": f"enrollment copied from session {ENROLL_FROM}"})
            extra.append({"kind": "enroll_clip", "index": i, "name": clips[i]["name"], "file": f, "seconds": clips[i]["seconds"],
                          "host": start, "repaired": f"enrollment copied from session {ENROLL_FROM}"})
        lines = [json.dumps(x) for x in extra] + lines
        note.append(f"enroll_*.wav: the four enrollment clips of session {ENROLL_FROM} (same people), added as enrolled "
                    "before the recording; their position tracks are unknown (track -1). Events marked \"repaired\".")
    (d / "events.jsonl").write_text("\n".join(lines) + "\n")
    (d / "REPAIRED.txt").write_text("\n".join(note) + "\n")
    print(d.name, sum(p.stat().st_size for p in d.rglob('*') if p.is_file()) / 1e6, "MB")
