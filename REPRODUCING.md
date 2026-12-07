# Reproducing the results

How to inspect the work and reproduce its main results from a fresh clone. Sections 2 and 3 need no dataset and no account.
Section 6 lists exactly what is **not** in the repository, why, and what that means for reproducibility.

Layout: `chatterlive/` holds the final system (iOS app, Python live engine); the studies behind it are in `investigations/` (`feasibility/`, `multispeaker/`, `simulation/`, and `synthetic-scenes/`, which designed and evaluated the pipeline the system runs). Overview in `README.md`.

## 1. Tested environment

| Part | Version |
|---|---|
| macOS | Darwin 27.2 (the machine the work was done on) |
| Xcode / XcodeGen | Xcode 27.2; XcodeGen 2.49 only if `project.yml` is changed (the generated project is committed) |
| Python | 3.13 in a venv; packages in `investigations/synthetic-scenes/requirements.txt` (`investigations/feasibility/requirements.txt` for that phase) |
| Devices (app) | iPhone 15 Pro Max (LiDAR) and iPad Pro 12.9" 5th gen (M1), both iOS 27.2 |
| Accounts | A free Apple ID in Xcode is enough to run the app on a device (apps expire after 7 days). The Python pipeline needs a Hugging Face account that accepted the conditions of `pyannote/speaker-diarization-community-1` (CC BY 4.0; the form only asks for contact details) |

Not tested: Linux and Windows, other Xcode versions, other devices, a fresh Python environment built from `requirements.txt`
(the versions are those of the environment the results were produced in).
Set `PYANNOTE_METRICS_ENABLED=0` to stop pyannote from sending usage metrics.

## 2. Smoke tests (about 10 minutes, no data, no accounts)

Run from `chatterlive/ios/`. They were run from a fresh `git clone` of `main`.

**a) The app builds from the clone** (no signing):
```
xcodebuild -project ChatterLive.xcodeproj -scheme ChatterLive -destination 'generic/platform=iOS' CODE_SIGNING_ALLOWED=NO build
```
Expected: `BUILD SUCCEEDED`; the app bundle contains `Segmentation.mlmodelc`, `WeSpeaker.mlmodelc`, `positions_g.json`.
To run it on a device, choose your own team under Signing & Capabilities.

**b) Fbank, clustering, matching and the positional group model in Swift agree with Python:**
```
swiftc -O ChatterLive/Fbank.swift checks/fbank/main.swift -o /tmp/fbank_check && /tmp/fbank_check checks/ref
swiftc -O ChatterLive/Cluster.swift checks/cluster/main.swift -o /tmp/cluster_check
/tmp/cluster_check checks/ref/cluster_cases.json /tmp/cluster_out.json ChatterLive/Models/positions_g.json
python checks/cluster/compare.py checks/ref/cluster_cases.json /tmp/cluster_out.json
```
Expected: fbank max abs error about 2.8e-4; clustering `30 / 30`, Hungarian `30 / 30`, G partitions `30 / 30`.

**c) The whole Swift engine reproduces the Python engine on a 5-minute recording** (Core ML models and the committed reference clip):
```
mkdir -p /tmp/models && for m in Segmentation WeSpeaker; do xcrun coremlcompiler compile ChatterLive/Models/$m.mlpackage /tmp/models; done
cp ChatterLive/Models/powerset.json /tmp/models/
swiftc -O ChatterLive/Fbank.swift ChatterLive/Cluster.swift ChatterLive/SpeechModels.swift ChatterLive/Engine.swift checks/engine/main.swift -o /tmp/engine_check
/tmp/engine_check /tmp/models checks/ref cpp_long_0      # about 7 s on the development Mac; overwrites checks/ref/engine_cpp_long_0_swift.json
python checks/engine/compare.py checks/ref cpp_long_0
```
Expected: enrolled-person frames identical `1.0000` (5319 lit frames in both); self-built voices 3 vs 3, identical after lane mapping `1.0000`.
(`xcrun` and `swiftc` need `DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer` if `xcode-select` points to the Command Line Tools.)

## 3. The complete ChatterLive inference pipeline

Everything needed to run it is in the repository.

| Stage | Where |
|---|---|
| Positions from the iPhone (ARKit camera + LiDAR, Vision upper bodies, floor tracking with re-identification) | `chatterlive/ios/ChatterLive/PeopleTracker.swift` |
| iPhone to iPad link (MultipeerConnectivity), command channel, file transfer | `Link.swift` |
| Microphone, 5-30 s enrollment, both pipelines, graph, recording sessions, export | `Mic.swift`, `Hub.swift`, `RawRecorder.swift`, `SessionRecorder.swift` |
| Speech models: segmentation + WeSpeaker embedding (Core ML) | `Models/*.mlpackage`, `SpeechModels.swift`, `Fbank.swift` |
| Engine (enrollment pipeline and self-built voice profiles), clustering, positional G | `Engine.swift`, `Cluster.swift`, `Models/positions_g.json` |
| Playback of a recorded session through a fresh engine | `Playback.swift` |
| Python reference of the engine, the live viewer and the evaluation | `chatterlive/live/engine.py`, `groups.py`, `app.py`, `eval_graph.py` |
| Model conversion (PyTorch to Core ML) and its checks | `chatterlive/ios/convert_models.py`, `checks/` |

The converted models are committed (CC BY 4.0, credits and changes in `ChatterLive/Models/NOTICE.md`). To regenerate them from the
original weights: `python convert_models.py` (needs the Hugging Face access above and `investigations/synthetic-scenes/data/long_clips`, see section 6).

Python reference engine, live viewer: see `chatterlive/live/` (`python app.py 8765`, then open http://localhost:8765); it needs the
Hugging Face access and, for file replay, a recording.

## 4. Reproducing the results by phase

| Phase | What reproduces | How | Needs |
|---|---|---|---|
| `investigations/synthetic-scenes/` synthetic dataset and baselines (README sections 6-7) | dataset, baselines, diarization ladder, enrollment results | `python investigations/synthetic-scenes/get_data.py --what all` (public data, about 7.5 GB), download SALSA by hand (see the script header), then run notebooks `00` to `11` in order. Random seeds are set in the code; the exact reruns of every notebook from an empty `data/` were **not** repeated | Hugging Face access, GPU not required, disk about 14 GB for data and caches |
| `chatterlive/ios` | parity of the iOS port | section 2 | nothing |
| `investigations/feasibility/` | single-speaker localisation from three phones (README results) | `investigations/feasibility/experiment/*.ipynb` on the committed phone recordings and positions in `presets/apartment/dataset/`; the 3-channel WAVs are rebuilt with `python tools/make_wav.py presets/apartment/dataset/session1 ...` (needs `ffmpeg`); results and trained models are also committed | `investigations/feasibility/requirements.txt` |
| `investigations/multispeaker/` | two-speaker hallway analyses | needs the raw recordings, which are not in git (section 6); steps and checksums in `investigations/multispeaker/README.md` | the recordings |
| `investigations/simulation/` | acoustic digital twin and multi-group scenes | notebooks `01` to `03`; the calibration reads `investigations/multispeaker/data/audio_4ch.wav` and `investigations/multispeaker/hallway/`, so it needs the private recordings (not tested without them) | the multispeaker recordings for calibration |
| `chatterlive/ios/checks/roster`, `checks/replay` and `investigations/field-test/` | fixed-roster identities, turn-taking `G` and the four-person field-test results (README there) | section 5b below | the field recording, which is not in git (section 6) |
| On-device recording sessions (hub Record button) | none yet: raw data of the final recording session is not in git | see below | iPhone + iPad |

**Recording a session with the app.** Open ChatterLive on both devices (iPad becomes the hub, iPhone the sensor), press Record on the
iPad, enroll people, follow the phases listed in the panel, press Stop. Export from the Sessions list (the iPhone files come over
the link), or copy `Documents/session_<id>/` with `xcrun devicectl device copy from --device <udid> --domain-type appDataContainer
--domain-identifier edu.m202a.chatter.live --source Documents/session_<id> --destination <dir>`. File formats are described at the top
of `ios/ChatterLive/RawRecorder.swift` (video HEVC, LiDAR depth as per-frame deflate blobs, poses and detections as JSONL, audio as WAV).

### 4b. Field test with four people (Part 3)

The recordings contain faces and voices and are not in git. With the local data folder (`chatterlive/data/field_20261206/`, same layout
as the device `Documents` folders), the reported numbers are reproduced by:

```sh
# 1. Swift tools, compiled on the Mac (Xcode: DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer)
cd chatterlive/ios
xcrun swiftc -O checks/roster/extract_features.swift -o /tmp/extract_features
xcrun swiftc -O ChatterLive/Cluster.swift ChatterLive/RosterTracker.swift checks/roster/main.swift -o /tmp/run_roster
# 2. identities: feature prints per take, then the roster tracker over the four afternoon takes as one run
for t in 162642 163707 164355 164946; do /tmp/extract_features <data>/raw/iphone/session_20261206_$t <video> <data>/features/$t.jsonl; done
cat <data>/features/{162642,163707,164355,164946}.jsonl > <data>/features/afternoon_all.jsonl
/tmp/run_roster <data>/features/afternoon_all.jsonl 4 <data>/roster/afternoon_all.jsonl
# 3. the hub sessions replayed through the engine with turn-taking (checks/replay/, built as in its README)
# 4. Python: G models, scoring and figures (Python with numpy, scipy, matplotlib, pillow)
cd ../../investigations/field-test
python tools/fit_g_models.py /tmp/pg_om.pkl /tmp/turn_g.json      # synthetic train set, about 4 minutes
python tools/eval_turn_g.py <data> <relabelled sessions> /tmp/pg_om.pkl 10 swift   # the G table and confusion counts
python tools/score_g.py <data> <relabelled sessions> labels_g.json                 # G scored from the live hub log
python tools/make_figures.py <data> <relabelled sessions> ../../docs/figures
```

Here `<data>` is the local folder `chatterlive/data/field_20261206/` and `<relabelled sessions>` the hub sessions after
`tools/relabel_sessions.py`. Identity steps are in `investigations/field-test/README.md`.

`checks/replay/` (built as in its README) turns a session into the turn-taking output that `eval_turn_g.py` reads. The
labels are in `investigations/field-test/labels_g.json` (anonymous, P1-P4). Expected: positions-only same-conversation recall 27.5%,
with turn-taking 62.8%; balanced accuracy 62.7% and 66.5%. The per-take sessions are relabelled with
`tools/roster_map.py` and `tools/relabel_sessions.py`; the steps are in `investigations/field-test/README.md`.

## 5. Where the main numbers come from

Each number in the READMEs points to its notebook: `investigations/synthetic-scenes/README.md` section 7 (baselines and the ladder), the
`investigations/synthetic-scenes/figures/` plots, `investigations/feasibility/README.md` (phone ablation, temporal smoothing, zones), `investigations/multispeaker/README.md` (two-speaker
analyses), `investigations/simulation/README.md` (twin calibration, multi-group scenes, 85% talking-group result) and `chatterlive/ios/README.md`
(port parity: section 2 above). The notebooks are saved with their outputs.

## 6. What is not in the repository

| Item | Size | In git? | Why | How to get it / consequence |
|---|---|---|---|---|
| AMI headset audio (35 meetings, 140 files), AMI annotations | about 6.2 GB | no | public, CC BY 4.0, too large | `investigations/synthetic-scenes/get_data.py` (download links checked; the full 6 GB download was not repeated) |
| LibriSpeech dev-clean and test-clean | about 0.5 GB | no | public, CC BY 4.0, too large | `investigations/synthetic-scenes/get_data.py` |
| SALSA annotations and badge data | about 0.4 GB | no | CC BY-NC-SA 3.0, and I found no direct link that can be fetched automatically | download by hand from http://tev.fbk.eu/salsa |
| Synthetic clips, stems, caches (`synth_clips`, `long_clips`, `stems`, `solo_cache`, `emb_cache`, `diar_cache`, `student_extra`, `spatial`) | about 3 GB | no | generated, derived from the public data above | regenerated by notebooks `00` to `11`; one 5-minute clip is committed in `ios/checks/ref/` |
| Raw hallway recordings (4 devices, `investigations/multispeaker/data/`) and camera frames/video | about 0.4 GB | no | voices and faces of other people | `investigations/multispeaker/hallway/recordings.sha256` lists the checksums; shared with the instructor by a drive link (to be added to the submission). Results that use them (`investigations/multispeaker/`, calibration in `investigations/simulation/`) cannot be reproduced from the repository alone; derived tracks, grids and sync files are committed |
| Camera frames, unblurred video, camera credentials of `investigations/feasibility/` | | no | faces and credentials | blurred samples are committed; the phone recordings and positions are committed |
| 3-channel WAVs of `investigations/feasibility/` | | no | 2.3x the size of the committed m4a | rebuilt with `tools/make_wav.py` |
| Live-viewer logs with microphone recordings (`investigations/synthetic-scenes/data/live_logs`) | 6 MB | no | contains voices recorded at the microphone | not needed for any result |
| Hugging Face token | | never | secret | log in with your own account |
| Raw data of the final on-device recording session (video, LiDAR depth, audio of the participants) | | no | faces and voices of participants | not shareable; the app writes them to the devices only. Analysis outputs (numbers, plots) will be committed, the raw files cannot be reproduced without repeating the recording |
| Field-test recordings (video, LiDAR, audio, the hub's sessions, the third microphone) and the transcript used for the labels | about 4 GB | no | faces, voices and private conversation of four participants | not shareable; `investigations/field-test/labels_g.json` (anonymous labels) and the code are in git
| Core ML models | 31 MB | **yes** | CC BY 4.0, redistribution allowed with credit | `ios/ChatterLive/Models/NOTICE.md` |

## 7. Known limitations of this repository

- The on-device recording, export and playback features were exercised on one four-person session (section 4b). Real-room accuracy of `S` is
  not evaluated (no ground truth); `G` was scored on about 13 labelled minutes from one room. The inference parity (section 2) is verified.
- Full reruns of all notebooks from empty data folders, and `pip install -r investigations/synthetic-scenes/requirements.txt` into a clean environment,
  were not repeated for this submission.
- The multispeaker and simulation-calibration results depend on private recordings (section 6).
- The app needs a device signed with your own Apple ID; free-account builds expire after 7 days.
