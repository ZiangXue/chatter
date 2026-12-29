# Chatter: who talks to whom, and where

**Project P08** · ECE M202A / CS M213A, Fall 2026, UCLA · Team: Joseph Seok, Ziang Xue
Website: https://ziangxue.github.io/chatter/ · Repository: https://github.com/ZiangXue/chatter

| | |
|---|---|
| Reproduce | [REPRODUCING.md](REPRODUCING.md) (environment, smoke tests, data, what is not shared) |
| Contributions | [CONTRIBUTIONS.md](CONTRIBUTIONS.md) |
| Final report | [index.md](index.md) (the website: https://ziangxue.github.io/chatter/) |
| ChatterLive product page | [chatterlive/index.html](chatterlive/index.html) (https://ziangxue.github.io/chatter/chatterlive/) |
| Slides | [Final presentation (Dec 9, 2026)](docs/slides/final-presentation.pdf) ([HTML source](docs/slides/final-presentation.html)) · [Midterm checkpoint (Nov 7, 2026)](docs/slides/midterm-checkpoint.pdf) |
| Earlier milestone page | [docs/milestone-page.md](docs/milestone-page.md) (the November project page and plans, kept for the record) |

## The problem

In a room where several small conversations happen at once, we want a live picture of **who is talking to whom, and where**:
each person placed on a floor map, lit while they speak, and joined by lines to the people in the same conversation. It should
work from ambient sensors in the room (no headsets, no audio sent anywhere) and run on a device in the room.

## What was built

**ChatterLive** (`chatterlive/ios/`), an iOS system of two devices:

- **iPhone 15 Pro Max as position sensor:** ARKit camera + LiDAR. Vision finds upper bodies, LiDAR depth puts each on the floor
  in a metric, gravity-aligned frame (no calibration); people are tracked at 5 Hz and sent to the iPad.
- **iPad Pro (M1) as hub:** one microphone, enrollment (5-30 s per person, bound to their tracked position), on-device inference
  of two speaker pipelines (with enrollment, and with voice profiles built from the recording itself), conversation groups from
  positions, and the live graph. It can record a full session on both devices (audio, video, LiDAR depth, poses, events), export
  it, and replay it through a fresh engine.

The study behind it (`investigations/synthetic-scenes/`, notebooks `00`-`11`) uses a synthetic dataset of 2-minute and 5-minute scenes with 6-8 people
in 2-4 conversations, built from real conversation layouts (SALSA) and real meeting speech (AMI), all from one microphone.

## Main findings

- **Groups come from positions.** A logistic model on pairwise distances separates same-conversation pairs with AUC 0.95 on the
  synthetic scenes (errors at 0.5-2 m); in the hallway simulation, with positions known, audio picks the talking group 85-87% of
  the time (chance 43%).
- **Audio alone cannot tie a voice to a person.** In the real two-person hallway recording, the distance of the conversation is
  recoverable from levels at four devices (midpoint error 78 -> 49 cm), but which side, and who is talking, are at chance.
- **The hard part is identity-resolved speech activity.** With oracle diarization *and* 5 s enrollment per person, speech is
  attributed to the right person almost perfectly (Q2 0.82-0.83, voice identity 97.5-98.7%); without enrollment, oracle
  diarization alone gives Q2 0.20 (ceiling 0.30). Off-the-shelf diarization (pyannote community-1) on the synthetic clips finds
  2.6 of 7.2 speakers (DER 0.59); voice profiles built from the recording itself reach DER 0.50 vs 0.54 for pyannote on 5-minute
  recordings.
- **The pipeline runs on the iPad.** The Swift/Core ML port reproduces the Python engine frame for frame on a 5-minute recording
  (both pipelines, identity 1.0000); it processes 300 s of audio in about 7 s on the development Mac.

- **In a real room, positions are not enough for groups.** In a four-person field test (`investigations/field-test/`), people in
  the same conversation stood at the same distances as people who were not talking; positions alone missed 72% of
  same-conversation pair-seconds. Turn-taking evidence from the enrolled-person speech, now part of the iPad pipeline, halves
  the misses (recall 27.5% -> 62.8%) at the cost of more false groupings (balanced accuracy 62.7% -> 66.5%).
- **Identities stay fixed.** The iPhone tracker re-identifies people by appearance with a fixed roster, so a person who leaves
  the view comes back with the same id (about 2 wrong of 110 checked crops).

The numbers come from synthetic data, simulation, one real two-person session and one real four-person session, as stated in
each line.

## Status

| Part | State |
|---|---|
| Synthetic dataset, baselines, diarization and enrollment studies | done; notebooks saved with outputs |
| Python live engine and viewer (`chatterlive/live/`) | done |
| iOS app: tracking, link, enrollment, both pipelines, graph | implemented; parity with Python verified on the Mac; run on device with four people |
| iOS recording sessions, export, playback | implemented; used for the four-person field test (about 25 min) |
| Fixed-roster identity tracking (iPhone), turn-taking `G` (iPad) | implemented; checked offline on the field recording with the app's Swift code |
| Real multi-person evaluation | one four-person session: identities and `G` scored; `S` not scored (no ground truth) |

## Repository map

| Folder | What | Entry points |
|---|---|---|
| [`chatterlive/`](chatterlive/) | the final system ([README](chatterlive/README.md)) | `ios/`, `live/` below |
| [`chatterlive/ios/`](chatterlive/ios/) | the iOS app, Core ML models, model conversion, parity checks ([README](chatterlive/ios/README.md)) | `ChatterLive.xcodeproj`; `checks/` (smoke tests); `convert_models.py` |
| [`chatterlive/live/`](chatterlive/live/) | Python reference engine and browser live viewer | `engine.py`, `app.py` |
| [`investigations/`](investigations/) | the four studies behind it: single-speaker localisation, two-person hallway, acoustic simulation, and the synthetic-scene study that defined the task and chose the pipeline; plus the four-person field test of the final system ([README](investigations/README.md)) | each folder's README |
| [`investigations/synthetic-scenes/`](investigations/synthetic-scenes/) | task definition, synthetic dataset, baselines, diarization and enrollment studies ([README](investigations/synthetic-scenes/README.md): problem, dataset, results) | notebooks `00_ami_voice_check.ipynb` to `11_with_clean_enrollment.ipynb`; `get_data.py`; `requirements.txt` |
| [`docs/`](docs/) | proposal, literature review, references, slides, earlier milestone page | `docs/slides/` |

Credits for reused datasets and models: SALSA (CC BY-NC-SA 3.0), AMI (CC BY 4.0), LibriSpeech (CC BY 4.0), pyannote
speaker-diarization-community-1 and WeSpeaker ResNet34-LM (CC BY 4.0, see `chatterlive/ios/ChatterLive/Models/NOTICE.md`),
pyroomacoustics, Ultralytics YOLO pose (feasibility and hallway tracking).
