# ChatterLive (iOS)

On-device version of the live graph: people placed by position, a node lights when that person speaks, same-group people are joined by lines.

- **iPhone (sensor)**: ARKit camera + LiDAR. Vision finds upper bodies, LiDAR depth places each one on the floor in a metric, gravity-aligned world frame (no calibration). Positions go to the iPad at 5 Hz over MultipeerConnectivity. Identities come from a fixed roster (`RosterTracker.swift`, set the number of people on the iPhone; "reset IDs" starts over): each person also has an appearance model (Vision feature print of the upper body), so someone who leaves the view and comes back keeps their id.
- **iPad (hub)**: microphone, enrollment, both speaker pipelines and the graph. Tap a person on the map, type a name, press "Enroll 5 s": the 5 s become that person's voice and the name is bound to that track. Enrolled people light on the map; voices found without enrollment (self-built profiles) light as anonymous chips. Groups come from the positional model over the last 10 s, combined with turn-taking between enrolled people (`TurnTaking.swift`: people who take turns are likely in the same conversation; a near-silent person gives no audio evidence).

The role is picked by device type (iPad = hub, iPhone = sensor). No audio or video is stored; logs in the app's Documents folder hold positions and labels only.

## Recording sessions, export, playback

The hub's **Record** button starts one explicit session on both devices (the iPhone is commanded over the link). Files stay in each app's Documents folder, never in git.

- **iPad** (`session_<id>/`): hub microphone (16 kHz WAV), every enrollment clip, all events (inference steps with timings and thermal state, enrollments, bindings, phases, solo turns, positions received, clock-sync pings), the sync beacon template.
- **iPhone** (same session id): camera video (HEVC, ~30 fps), LiDAR depth and confidence (~10 Hz, raw maps, deflate per frame), camera poses and intrinsics, Vision detections and tracker output (5 Hz), microphone audio, battery and thermal log.
- **Time alignment**: a beacon (three chirps) is played by the iPad at start and end; both microphones record it, and ping/pong tuples give a second clock-offset estimate.
- **Protocol**: seven phases (beacon, enrollment, automatic solo round-robin, two pairs, swapped pairs, all four, end beacon); names and pairings are logged, so ground truth needs no hand labelling.
- **Export**: the hub pulls the iPhone's files over the link (only missing files), zips the session and opens the share sheet; the files also show up in Files > On My iPad > Chatter.
- **Playback**: a recorded session is replayed in real time through a fresh engine (enrollments, positions, groups, lit nodes); read-only, nothing is saved.

Voices and faces are in these recordings: they are not committed. `make_icon.py` builds the layered app icon.

## Parity with the Python pipeline

All checks run on the Mac (`checks/`), against `live/engine.py` and the notebooks' models:

| Part | Result |
|---|---|
| Segmentation (Core ML vs pyannote community-1) | frame argmax identical |
| WeSpeaker ResNet34 embedding | cosine 1.000 |
| Kaldi fbank (Swift) | max abs error 2.8e-4 |
| AHC, Hungarian match, positional G | identical on 30 random cases each |
| Full engine, 5 min recording, 5 s enrollment | enrolled lights and self-built voices frame-identical |
| Turn-taking `G` (`checks/replay/`, field recording) | P(same conversation) vs the Python reference: median difference 0.0004 |
| Roster tracker (`checks/roster/`, field recording) | ids 1-4 kept through re-entries; about 2 wrong of 110 crops checked by eye |

Swift processes 300 s of audio in 10 s on an M1 Mac.

## Build

```
# The converted Core ML models are committed (ChatterLive/Models/, CC BY 4.0, see NOTICE.md). To regenerate them from the
# original weights (needs a Hugging Face account that accepted the pyannote community-1 conditions): python convert_models.py
xcodegen generate                    # optional: ChatterLive.xcodeproj is committed; project.yml is its source
DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer xcodebuild -project ChatterLive.xcodeproj \
  -scheme ChatterLive -destination 'id=<UDID>' -allowProvisioningUpdates build
xcrun devicectl device install app --device <UDID> <DerivedData>/Build/Products/Debug-iphoneos/ChatterLive.app
```

To build for a device, select your own team under Signing & Capabilities in Xcode (or `DEVELOPMENT_TEAM` in `project.yml`).
To check that it compiles from a fresh clone without signing: `xcodebuild -project ChatterLive.xcodeproj -scheme ChatterLive -destination 'generic/platform=iOS' CODE_SIGNING_ALLOWED=NO build`.
