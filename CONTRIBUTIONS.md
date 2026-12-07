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
