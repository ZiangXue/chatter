# Field test: ChatterLive with four people (2026-12-06)

The first real multi-person run of the final system: four people in a living room, the iPhone 15 Pro Max on a tripod as
position sensor, the iPad Pro as hub (microphone and on-device inference), and a third phone recording audio continuously.

**Data are not shared.** The recordings contain the participants' faces, voices and private conversation; they stay on the
devices and on the author's machine (`chatterlive/data/`, gitignored). This folder holds only code, the anonymous `G`
labels and the results. Participants are referred to as P1-P4.

## What was recorded

| Take | Hub audio | iPhone (video, LiDAR depth, poses, detections, audio) | Notes |
|---|---|---|---|
| A | 8.2 min, all four enrollments (15 s each) | 10.3 min | hub app crashed twice; the iPhone kept recording |
| C | 5.2 min | 5.1 min | complete, both sync beacons |
| D | 5.8 min | 5.8 min | complete |
| E | 2.1 min | 3.5 min | hub stopped early; the iPhone video was never finalized and was rebuilt (`tools/recover_mov.py`, all 6276 frames) |

A third microphone (a phone voice recorder) covered the whole afternoon (28 min) in one file.

- **Sync.** The hub plays a chirp beacon at start and stop. It is found by cross-correlation in every audio track: iPad-iPhone
  start and end beacons agree within 1.4 ms over 5 min; the third microphone matches 9 of 11 beacons with -9.8 ppm drift and
  residuals under 15 ms (`tools/align.py`, `tools/align_memo.py`).
- **Enrollment.** The hub app restarted after crashes, so only take A has live enrollments. The same four clips were added to
  the other takes (same people), as if enrolled before recording (`tools/build_ipad_sessions.py`).
- **Protocol.** The planned phases (solo turns, pair swaps) were not followed or logged; what happened was free conversation in
  two or three threads.

## Identity of tracked people

The original iPhone tracker matched people only by position, so a person who left the camera view and came back got a new id.
It was replaced by `RosterTracker.swift`: a fixed number of identities (like a fixed set of tags), each with a floor position
and an appearance model (mean Vision feature print of the upper-body box). Lost people are re-identified by appearance
anywhere in view, and once the roster is full no new id is created. The same Swift file runs on the iPhone and, on the Mac,
over the recorded detections (`chatterlive/ios/checks/roster/`).

- Every take ends with exactly ids 1-4; a person who left and re-entered (two ids from the old tracker) keeps one id.
- Checked by eye on crops sampled evenly over time: 2 wrong of 56 in the 10-minute take with walking, leaning and back
  views; about 2 wrong of 110 over the four takes replayed as one run.
- Known limit: a person seen first from the back and then from the front can miss re-identification before the roster is
  full.

The afternoon sessions were relabelled with these ids (person k = enrollment k), so enrollments, positions and the logged
outputs refer to the same people (`tools/roster_map.py`, `tools/relabel_sessions.py`).

## Who is with whom (`G`)

**Labels.** `labels_g.json`: conversation membership per pair, for 13 minutes of takes C, D and E. Conversation threads were
separated in an automatic transcript of the session audio (Whisper, not released and not part of the pipeline), placed in
time with the video, and confirmed by a participant. In take C, P1 first talks with P3 and P4 (P2 apart), then turns to P2.
In takes D and E, P1, P3 and P4 talk; P2 joins only now and then, so pairs with P2 are not scored there.

**Positions alone cannot give `G` here.** Mean distance per pair while together and while apart:

| Pair | Together | Apart |
|---|---|---|
| P1-P2 | 1.85 m | 1.81 m |
| P1-P3 | 2.35 m | 2.13 m |
| P1-P4 | 1.67 m | 1.53 m |
| P3-P4 | 0.76 m | (never apart) |

The same pair stands at the same distance whether talking or not, and P1 talks with P3 from farther away than when they are
apart. No distance threshold separates the classes (the best one puts everyone together).

**Adding turn-taking.** People in one conversation take turns; people in different conversations speak independently. The
synthetic-scene study's voice-pair model (18 turn-taking features over 10 s and 120 s windows, a 2 x 64 MLP fitted on the
synthetic train clips, `tools/fit_g_models.py`) is now in the iPad app (`TurnTaking.swift`). It reads the enrolled-person
speech (`S`) that the engine already produces and multiplies a likelihood ratio into the positional odds of every pair of
bound tracks. A pair where either person spoke less than 10 s in the last 250 s gets ratio 1 (silence is not evidence).

`S` comes from replaying the hub audio through `Engine.swift` with the four enrollments (`chatterlive/ios/checks/replay/`,
the iPad's own code on the Mac); the Swift turn-taking output matches the Python reference (median difference 0.0004).

Scored every second for every labelled pair (pair-seconds; rows are the truth):

| Positions only (previous app) | predicted same | predicted different |
|---|---|---|
| same conversation | 544 | 1432 |
| different conversations | 19 | 871 |

| Positions + turn-taking (current app) | predicted same | predicted different |
|---|---|---|
| same conversation | 1241 | 735 |
| different conversations | 265 | 625 |

- Positions alone miss 72% of same-conversation pair-seconds; they find mainly the two people sitting next to each other.
  When they say "same", they are right 96.6% of the time.
- With turn-taking the misses are halved (same-conversation recall 27.5% -> 62.8%), at the cost of more false "same"
  (different-conversation accuracy 97.9% -> 70.2%; precision of "same" 82.4%). Balanced accuracy 62.7% -> 66.5%.
- Example: P1 and P3 talking 2.35 m apart are grouped 0% of the time by positions and 98.7% with turn-taking.

**Limits.** One room, one layout, four people, 13 labelled minutes. The labels were made after the fact. The 10 s silence
threshold was chosen on this same data. People who speak little (P2 and P4 here: 1-40 s of speech per take in `S`) give the audio
little evidence, and the 120 s window reacts slowly when someone switches conversation (P1 in take C). `S` itself has no
ground truth in this recording and is not scored.

## Live performance

On the iPad, one engine step (1 s of audio) took mostly 0.2-0.5 s (peaks 2.5 s) with four enrolled people; the output stayed
1 s behind the audio. On the Mac, the replay of a 5-minute take, including turn-taking, takes about 8.5 s.

## Tools

All take the local data folder as input; outputs that show people (crops, frames) stay there.

| Tool | What |
|---|---|
| `tools/recover_mov.py` | rebuild an HEVC .mov that was never finalized |
| `tools/align.py`, `tools/align_memo.py` | beacon and clock alignment of the hub, iPhone and third microphone |
| `tools/build_ipad_sessions.py` | rebuild the hub sessions with enrollments and full iPhone data, for pushing back to the iPad |
| `tools/roster_map.py`, `tools/relabel_sessions.py` | map old tracker ids to roster ids and relabel the hub sessions |
| `tools/contact_sheet.py`, `tools/frame_grid.py` | local visual checks: crops per id, frames with ids |
| `tools/score_g.py` | score the `G` the hub logged live |
| `tools/fit_g_models.py`, `tools/eval_turn_g.py` | fit the `G` models; score positions, turn-taking and both against the labels |
