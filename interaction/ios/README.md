# ChatterLive (iOS)

On-device version of the live graph: people placed by position, a node lights when that person speaks, same-group people are joined by lines.

- **iPhone (sensor)**: ARKit camera + LiDAR. Vision finds upper bodies, LiDAR depth places each one on the floor in a metric, gravity-aligned world frame (no calibration). Positions go to the iPad at 5 Hz over MultipeerConnectivity.
- **iPad (hub)**: microphone, enrollment, both speaker pipelines and the graph. Tap a person on the map, type a name, press "Enroll 5 s": the 5 s become that person's voice and the name is bound to that track. Enrolled people light on the map; voices found without enrollment (self-built profiles) light as anonymous chips. Groups come from the positional model over the last 10 s.

The role is picked by device type (iPad = hub, iPhone = sensor). No audio or video is stored; logs in the app's Documents folder hold positions and labels only.

## Parity with the Python pipeline

All checks run on the Mac (`checks/`), against `live/engine.py` and the notebooks' models:

| Part | Result |
|---|---|
| Segmentation (Core ML vs pyannote community-1) | frame argmax identical |
| WeSpeaker ResNet34 embedding | cosine 1.000 |
| Kaldi fbank (Swift) | max abs error 2.8e-4 |
| AHC, Hungarian match, positional G | identical on 30 random cases each |
| Full engine, 5 min recording, 5 s enrollment | enrolled lights and self-built voices frame-identical |

Swift processes 300 s of audio in 10 s on an M1 Mac.

## Build

```
python convert_models.py             # writes ChatterLive/Models/*.mlpackage (needs the HF models)
xcodegen generate
DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer xcodebuild -project ChatterLive.xcodeproj \
  -scheme ChatterLive -destination 'id=<UDID>' -allowProvisioningUpdates build
xcrun devicectl device install app --device <UDID> <DerivedData>/Build/Products/Debug-iphoneos/ChatterLive.app
```

Set `DEVELOPMENT_TEAM` in `project.yml` to your own team.
