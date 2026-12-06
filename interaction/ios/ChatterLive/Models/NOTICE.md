# Model notice

The Core ML models in this folder are converted copies of two pretrained models, redistributed under their licenses
(Creative Commons Attribution 4.0 International, https://creativecommons.org/licenses/by/4.0/).

| File | Original | License | Credit |
|---|---|---|---|
| `Segmentation.mlpackage`, `powerset.json` | segmentation model of `pyannote/speaker-diarization-community-1` (https://huggingface.co/pyannote/speaker-diarization-community-1) | CC BY 4.0 | pyannote.audio, Hervé Bredin et al. |
| `WeSpeaker.mlpackage` | `pyannote/wespeaker-voxceleb-resnet34-LM` (https://huggingface.co/pyannote/wespeaker-voxceleb-resnet34-LM), a wrapper of the WeSpeaker `wespeaker-voxceleb-resnet34-LM` model (https://github.com/wenet-e2e/wespeaker) | CC BY 4.0 (follows the VoxCeleb dataset license) | WeSpeaker authors; pyannote.audio |
| `positions_g.json` | our own logistic-regression weights (trained on the synthetic dataset of this project) | this repository | |

Changes made by this project: converted to Core ML (`convert_models.py`); the learnable sinc filterbank of the segmentation
network is folded into a fixed convolution; the Kaldi filterbank is removed from the embedding model (it is computed in
`Fbank.swift`); the segmentation output is the original powerset logits. The converted outputs were checked against the
original PyTorch models (segmentation frame decisions identical; embedding cosine 1.000).
