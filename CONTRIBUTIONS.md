# Contributions

## Ziang Xue

### Project definition
- Wrote the literature review (`docs/literature-review.md`) and drafted the project proposal (`docs/proposal.md`).
- Reframed the project after the early investigations into the final task: one ambient microphone plus people's positions, giving
  speech activity per person (`S`) and conversation membership (`G`) (`investigations/synthetic-scenes/README.md`, sections 1-5).

### Single-speaker localisation (`investigations/feasibility/`)
- Built the ground-truth setup: ceiling camera, floor-grid calibration from measured landmarks, YOLO-pose live tracker with a
  recording tab, session planning and coverage tools.
- Recorded three sessions with three phones and the camera; wrote the audio and visual clap detection, clock-offset and drift
  estimation, and the synced audio + position dataset.
- Ran the main experiments (`experiment.ipynb`, `experiment_zones*.ipynb`): broadband, band-level, log-mel and raw-audio
  features with ridge, kNN, MLP and CNN models, coordinate regression and zone classifiers, and the GCC-PHAT baseline.

### Two-person hallway recording (`investigations/multispeaker/`)
- Organised and recorded the 25-minute two-person session with four devices and a camera.
- Wrote the recording sync (claps, drift), the 4-channel WAV builder, the hallway floor-grid fit, the video sync, and the
  YOLO-pose tracking that gives both speakers' positions.
- Wrote analysis notebooks `01` to `06`: speech activity, who speaks, speaker count, localisation, window length, zones.

### Acoustic simulation (`investigations/simulation/`)
- Built the pyroomacoustics model of the hallway and calibrated it to the real session (reverberation, voice spectrum, device
  placement, head orientation) until it reproduced the real localisation numbers.
- Generated random multi-group scenes and measured what fixed devices can tell about which group is talking, with and
  without known positions.

### Synthetic-scene study behind ChatterLive (`investigations/synthetic-scenes/`, notebooks `00` to `11`)
- Built the synthetic dataset: SALSA conversation layouts, AMI turn-taking statistics and AMI voices, with per-speaker
  alignment checks and a clean voice pool; LibriSpeech voices for extra training data.
- Baselines: positional `G`, oracle diarization, enrollment-based attribution.
- Diarization studies: pyannote off the shelf and with oracle segmentation, single-speaker slices as anonymous enrollment,
  short-slice embedders and seed-and-grow, a 200 ms student embedding distilled from clean speech, long recordings with online
  voice profiles, self-built profile diarization, profile merging, the `S` pipeline ladder, and the clean-enrollment study.
- Wrote the Python live engine (both pipelines) and the browser live viewer (`chatterlive/live/`).

### ChatterLive iOS system (`chatterlive/ios/`)
- Chose the device architecture under the constraints (no budget, no TestFlight, no third-party UWB): iPhone LiDAR as the
  position sensor, iPad as the hub.
- iPhone: ARKit + Vision + LiDAR people tracker on the floor, coverage display, re-identification after a person leaves range.
- Link: MultipeerConnectivity between the devices, clock-sync pings, remote recording commands, file transfer for export.
- Converted the pyannote segmentation model and the WeSpeaker embedding to Core ML, rewrote the Kaldi filterbank in Swift, and
  ported the engine, clustering, Hungarian matching and the positional group model to Swift; parity checks show frame-identical
  output against Python.
- iPad hub: enrollment (selectable length, waveform, playback), live graph with per-person colours and voice-to-person labels,
  recording sessions on both devices (audio, video, LiDAR depth, poses, detections, beacon sync, guided protocol with logged
  ground truth), export, playback through a fresh engine, app icon.
- Fixed-roster identity tracking on the iPhone (appearance re-identification with Vision feature prints), checked offline on
  the recorded video with the app's own Swift code.
- Turn-taking `G` on the iPad: the study's voice-pair model ported to Swift and fused with the positional model, checked
  against the Python reference on recorded sessions.

### Four-person field test (`investigations/field-test/`)
- Organised and ran the four-person recording with the iPhone sensor, the iPad hub and a third microphone.
- Pulled and repaired the recordings (crashed sessions, an unfinalized video), aligned all devices with the sync beacon,
  carried the enrollments over to every take and relabelled the sessions with fixed identities.
- Labelled conversation membership after the fact and evaluated `G` from positions and from positions plus turn-taking.

### Repository and reproducibility
- Wrote `REPRODUCING.md`, the dataset downloader, the committed reference data and smoke tests, the model licence notices, and
  reorganised the repository.

## Joseph Seok

### Project definition and milestones
- Co-wrote the project proposal: the feasibility, resources and fallback section and the first division of work
  (`docs/proposal.md`).
- Made the midterm checkpoint slides (`docs/slides/midterm-checkpoint.pdf`) and kept the project updates in the README
  through the midterm (feasibility result, temporal smoothing, phone ablation).

### Single-speaker localisation (`investigations/feasibility/experiment/`)
- Temporal smoothing (`experiment_temporal.ipynb`): combined the zone probabilities of neighbouring windows, centred and
  past-only (usable live), chose the span on validation and measured the gain on the held-out session with a block bootstrap.
- Phone ablation (`experiment_phone_ablation.ipynb`): re-implemented the 8-band zone model and retrained it with each phone
  left out, with paired bootstrap intervals on the difference.

### Two-person hallway recording: who speaks when (`investigations/multispeaker/analysis/07_speaker_id_grouping.ipynb`)
- Was one of the two speakers in the hallway session.
- Device sync on top of the start-clap offsets: per-device clock drift measured from the speech (GCC-PHAT, robust line fit)
  and checked against the mid-session claps, which the fit does not use.
- Diarization of the real session: choice of the input device without labels, by cross-device agreement; pyannote
  community-1 and WeSpeaker embeddings; timeline and listening checks.
- Speaker ID over time: enrollment-length study (open-set and closed-set), streaming ID with periodic re-clustering so that
  people can join mid-session.
- Conversation grouping from turn-taking alone: response-timing and overlap scores, a time-shifted negative control to choose
  the listening window, a virtual 4-person / 2-group demo and an interactive viewer (audio, speaking timeline, groups).
- Hand labels: designed and built a blind listening quiz inside the notebook (clips drawn by pyannote's own answer and
  re-weighted to the whole session, bootstrap intervals), labelled the hallway clips (157), and scored pyannote against them.
- First version as a standalone repository:
  [MisterInsomniac/chatter-speaker-grouping](https://github.com/MisterInsomniac/chatter-speaker-grouping).

### Cross-check on the synthetic scenes (`investigations/multispeaker/analysis/08_07_on_synthetic_clips.ipynb`)
- Ran the hallway method of `07` unchanged on the synthetic test clips of `investigations/synthetic-scenes/` and scored it
  with the same metrics (DER, Q0 ARI), so the two approaches can be compared directly.

### Presentations
- Gave the midterm checkpoint and the final presentation together with Ziang.
- The hallway slides of the final presentation (`docs/slides/joseph/`).

## Shared work and overlaps

Several questions were worked on by both of us, usually one after the other. Where the answers meet, they agree.

| Topic | Ziang | Joseph | How they relate |
|---|---|---|---|
| Proposal | Literature review, first draft | Feasibility, resources and fallback, division of work | Written together |
| Single-speaker localisation | Setup, recordings, sync, dataset, all main models | Temporal smoothing, phone ablation | Joseph's notebooks build on Ziang's dataset and saved predictions; his re-implemented zone model reproduces Ziang's result (59 cm against 60 cm) |
| Hallway sync | Start-clap offsets and the 4-channel WAV; drift bounded from speech loudness (at most -15 ppm, MacBook), not corrected | Drift measured from speech timing and corrected; mid-session claps used as a check | Same answer: MacBook -15.1 ppm, and the mid-session claps confirm it (-15.3 ms measured against -14.8 ms predicted) |
| Who speaks, hallway | Level and timbre features (`02`): at chance | pyannote, checked by ear (`07`) | Same answer: left/right loudness does not tell the speakers apart (hand labels: AUC 0.54) |
| Diarization | pyannote on the synthetic scenes (DER 0.59 / 0.54) | pyannote on the hallway, and on the synthetic clips (`08`) | `08` reproduces Ziang's numbers (0.57 / 0.54) |
| Grouping from turn-taking | Learned voice-pair model on the synthetic scenes (ARI 0.91), ported to the iPad | Rule-based scores on the hallway (`07`) | Developed separately; `08` compares them on the same clips: the rules reach ARI 0.16-0.19, the learned model 0.91. ChatterLive uses the learned model |
| Midterm checkpoint | Feasibility experiments behind it | Slides, project updates | Presented together |
| Final presentation | Report, slides, layout | Hallway slides | Presented together; Joseph's slides are included as he made them |
