# Session replay on the Mac

Runs a recorded hub session (`session_<id>/` from the iPad) through the app's own `Engine.swift` and `TurnTaking.swift`,
like the iPad's playback mode: the session's enrollment clips are enrolled at t = 0, the hub audio is stepped once per
second, and every step's enrolled-person speech feeds the turn-taking model.

```sh
DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
mkdir -p /tmp/models && for m in Segmentation WeSpeaker; do xcrun coremlcompiler compile ../../ChatterLive/Models/$m.mlpackage /tmp/models; done
cp ../../ChatterLive/Models/powerset.json ../../ChatterLive/Models/turn_g.json /tmp/models/
xcrun swiftc -O ../../ChatterLive/{Fbank,Cluster,SpeechModels,Engine,TurnTaking}.swift main.swift -o /tmp/replay
/tmp/replay /tmp/models <session dir> out.json [gain]
```

Output: `psegs` (person index, start, end), `segs` (self-built voices), per-step timings, and `turn`
(step, person a, person b, P(same conversation | audio), likelihood ratio). Used by
`investigations/field-test/tools/eval_turn_g.py`; a 5-minute session takes about 8.5 s on an M4 Pro.
