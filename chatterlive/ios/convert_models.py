"""Convert the two networks of the live pipeline (live/engine.py) to Core ML for the iPad app, and check them.

  Segmentation.mlpackage  pyannote community-1 segmentation (PyanNet, powerset): waveform (1, 1, 160000) at 16 kHz
                          -> log-probabilities (1, 589, 7) over the 7 powerset classes; the app takes the argmax and
                          maps it to 3 local speakers with POWERSET (same as pyannote's Inference / to_multilabel).
  WeSpeaker.mlpackage     WeSpeaker ResNet34-LM as packaged by pyannote, without its fbank front end:
                          fbank (1, T, 80), T = 10..6000 frames (0.1-60 s) -> embedding (1, 256). The app computes the Kaldi
                          fbank itself (Fbank.swift; 25 ms Hamming, 10 ms hop, 80 mel, x 32768, minus the mean).
Writes ios/ChatterLive/Models/*.mlpackage and ios/ChatterLive/Models/powerset.json; prints the agreement with PyTorch
on a test recording. Usage: python convert_models.py"""
import json
import os
import sys
from pathlib import Path

os.environ["PYANNOTE_METRICS_ENABLED"] = "0"
import coremltools as ct
import numpy as np
import soundfile as sf
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "investigations" / "synthetic-scenes"))   # research modules (diarize, synthlib)
import diarize as D       # noqa: E402
import synthlib as S      # noqa: E402

OUT = HERE / "ChatterLive" / "Models"
FS, WIN = 16000, 160000


class Seg(torch.nn.Module):
    """PyanNet.forward (eval mode) rebuilt from its plain submodules: the Lightning module itself cannot be traced."""

    def __init__(self, m):
        super().__init__()
        enc = m.sincnet.conv1d[0]                       # learnable sinc filterbank -> fixed Conv1d with the same filters
        with torch.no_grad():
            W = enc.filterbank.filters()
        conv = torch.nn.Conv1d(1, W.shape[0], W.shape[-1], stride=enc.stride, padding=enc.padding, bias=False)
        conv.weight.data.copy_(W)
        m.sincnet.conv1d[0] = conv
        self.sincnet, self.lstm, self.linear, self.classifier, self.activation = m.sincnet, m.lstm, m.linear, m.classifier, m.activation
        self.mono, self.nlin = m.hparams.lstm["monolithic"], m.hparams.linear["num_layers"]
        assert self.mono

    def forward(self, x):
        o, _ = self.lstm(self.sincnet(x).transpose(1, 2))
        if self.nlin > 0:
            for lin in self.linear:
                o = torch.nn.functional.leaky_relu(lin(o))
        return self.activation(self.classifier(o))


class Res(torch.nn.Module):
    """ResNet.forward(fbank)[1] rebuilt with shape-free ops (einops rearrange and std(correction=1) do not convert)."""

    def __init__(self, resnet):
        super().__init__(); self.r = resnet

    def forward(self, f):
        r = self.r; F = torch.nn.functional
        o = F.relu(r.bn1(r.conv1(f.permute(0, 2, 1).unsqueeze(1))))
        o = r.layer4(r.layer3(r.layer2(r.layer1(o)))).flatten(1, 2)          # (B, C * F', T')
        mean = o.mean(-1)
        n = torch.ones_like(o).sum(-1)
        std = (((o - mean.unsqueeze(-1)) ** 2).sum(-1) / (n - 1)).sqrt()      # unbiased, as StatsPool
        a = r.seg_1(torch.cat([mean, std], -1))
        if r.two_emb_layer:
            return r.seg_2(r.seg_bn_1(F.relu(a)))
        return a


def main():
    from pyannote.audio import Pipeline
    from pyannote.audio.pipelines.speaker_verification import PretrainedSpeakerEmbedding
    from pyannote.audio.utils.powerset import Powerset
    OUT.mkdir(parents=True, exist_ok=True)
    x, _ = sf.read(sorted((S.DATA / "long_clips" / "test").glob("*.wav"))[0], dtype="float32")

    # segmentation
    seg = Seg(Pipeline.from_pretrained(D.PIPELINE)._segmentation.model.cpu().eval())
    ps = Powerset(3, 2).mapping.numpy().astype(int)
    json.dump(ps.tolist(), open(OUT / "powerset.json", "w"))
    ex = torch.from_numpy(x[:WIN])[None, None]
    with torch.no_grad():
        tr = torch.jit.trace(seg, ex)
    ml = ct.convert(tr, inputs=[ct.TensorType(name="waveform", shape=(1, 1, WIN))], outputs=[ct.TensorType(name="logp")],
                    minimum_deployment_target=ct.target.iOS17, compute_precision=ct.precision.FLOAT32)
    ml.save(str(OUT / "Segmentation.mlpackage"))
    agree = []
    for k in range(0, 20):
        w = x[k * FS * 10:(k + 1) * FS * 10]
        if len(w) < WIN:
            break
        with torch.no_grad():
            a = seg(torch.from_numpy(w)[None, None]).numpy()[0]
        b = ml.predict({"waveform": w[None, None]})["logp"][0]
        agree.append((a.argmax(1) == b.argmax(1)).mean())
    print(f"segmentation: powerset argmax agreement torch vs Core ML over {len(agree)} windows: {np.mean(agree):.4f} (min {np.min(agree):.4f})")

    # embedding
    emb = PretrainedSpeakerEmbedding("pyannote/wespeaker-voxceleb-resnet34-LM", device=torch.device("cpu"))
    wm = emb.model_.cpu().eval()
    res = Res(wm.resnet).eval()
    fb = lambda w: wm.compute_fbank(torch.from_numpy(w)[None, None])          # (1, T, 80)
    with torch.no_grad():
        tr = torch.jit.trace(res, fb(x[:3 * FS]))
    ml = ct.convert(tr, inputs=[ct.TensorType(name="fbank", shape=(1, ct.RangeDim(10, 6000, default=298), 80))],
                    outputs=[ct.TensorType(name="embedding")], minimum_deployment_target=ct.target.iOS17,
                    compute_precision=ct.precision.FLOAT32)
    ml.save(str(OUT / "WeSpeaker.mlpackage"))
    cos = []
    for k, L in enumerate([0.5, 1.0, 2.0, 5.0, 10.0, 25.0]):
        w = x[k * 5 * FS:k * 5 * FS + int(L * FS)]
        with torch.no_grad():
            a = emb(torch.from_numpy(w)[None, None])[0]
        b = ml.predict({"fbank": fb(w).numpy()})["embedding"][0]
        cos.append(float(a @ b / np.linalg.norm(a) / np.linalg.norm(b)))
    print("wespeaker: cosine torch vs Core ML at 0.5/1/2/5/10/25 s:", np.round(cos, 5))
    # reference fbank for the Swift check (fbank_check.swift), written outside the app bundle
    ref = Path(__file__).resolve().parent / "checks" / "ref"; ref.mkdir(exist_ok=True)
    x[:2 * FS].astype("<f4").tofile(ref / "fbank_in.f32")
    fb(x[:2 * FS]).numpy()[0].astype("<f4").tofile(ref / "fbank_out.f32")




def export_g():
    """Positional G (live/groups.py = baselines.PositionsG fitted on the train clips) -> Models/positions_g.json."""
    sys.path.insert(0, str(HERE.parent / "live"))
    import groups as GR
    pg = GR.model(); m = pg.model
    json.dump(dict(w=np.asarray(m.w).tolist(), mu=np.asarray(m.mu).tolist(), sd=np.asarray(m.sd).tolist(), fill=pg.fill,
                   cut=0.5, win_s=GR.WIN_S), open(OUT / "positions_g.json", "w"), indent=1)
    rng = np.random.default_rng(0); pos = rng.uniform(0, 5, (6, 2))
    P, lab = GR.groups(pg, pos)
    print("G check (6 random fixed positions):", json.dumps(dict(pos=pos.round(3).tolist(), P=P.round(4).tolist(), labels=lab.tolist())))


if __name__ == "__main__":
    if "--g-only" not in sys.argv:
        main()
    export_g()
