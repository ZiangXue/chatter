# Reference data for the parity checks

Small files that let anyone check that the Swift code reproduces the Python pipeline, without any dataset or account.

| File | What it is |
|---|---|
| `fbank_in.f32`, `fbank_out.f32` | 2 s of audio and the Kaldi fbank PyTorch computes for it (check of `Fbank.swift`) |
| `cluster_cases.json`, `cluster_swift.json` | 30 random cases each for average-linkage clustering, Hungarian matching and the positional G model, with the Python answers and the Swift answers |
| `engine_cpp_long_0.f32` | a synthetic 5-minute recording (16 kHz mono float32, 19 MB) used to run the whole engine |
| `engine_cpp_long_0_py.json`, `engine_cpp_long_0_swift.json` | what the Python engine (`live/engine.py`) and `Engine.swift` output on it, with the same 5 s enrollment embeddings |

`engine_cpp_long_0.f32` is built from AMI headset speech (CC BY 4.0, https://groups.inf.ed.ac.uk/ami) mixed with the scene
structure of the SALSA annotations (CC BY-NC-SA 3.0, http://tev.fbk.eu/salsa), so use of this file is non-commercial and
share-alike. It contains no recording made by this project: no voices or faces of the team or of participants.
