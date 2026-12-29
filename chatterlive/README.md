# ChatterLive: the final system

Product page: https://ziangxue.github.io/chatter/chatterlive/ (`index.html` and `site/` in this folder).

A live picture of **who talks to whom, and where**, on two Apple devices: people on a floor map, lit while they speak, joined
by lines to the people in the same conversation.

| Folder | What | Read |
|---|---|---|
| [`ios/`](ios/) | the iOS app (iPhone LiDAR position sensor + iPad hub with microphone, enrollment, both speaker pipelines, graph, recording, export, playback), the Core ML models, model conversion, parity checks with reference data | [ios/README.md](ios/README.md) |
| [`live/`](live/) | the Python reference engine (`engine.py`, both pipelines), groups from positions (`groups.py`), a browser live viewer (`app.py`) and its evaluation (`eval_graph.py`) | docstrings at the top of each file |

The task, the synthetic dataset and the studies that chose this pipeline are in
[`../investigations/synthetic-scenes/`](../investigations/synthetic-scenes/); `live/` and the iOS conversion tools import its
modules (`solo.py`, `synthlib.py`, `diarize.py`) from there. How to build, run and check everything: [../REPRODUCING.md](../REPRODUCING.md).
