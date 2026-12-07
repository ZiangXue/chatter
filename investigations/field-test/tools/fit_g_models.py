"""Fit the positional G model and the voice-pair turn-taking model on the synthetic train clips (as in
synthetic-scenes/pipeline.py fit_models) and save them for eval_turn_g.py; also export the turn-taking MLP as the
iPad's chatterlive/ios/ChatterLive/Models/turn_g.json. About 4 minutes on an M4 Pro. Needs the synthetic dataset
(synthetic-scenes/get_data.py).

usage: fit_g_models.py <out pg_om.pkl> [turn_g.json]
"""
import json, pickle, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "synthetic-scenes"))
import baselines as B  # noqa

tr = B.load_split("train")
pg = B.PositionsG().fit(tr); om = B.OracleMatch(pg).fit(tr)
pickle.dump((pg, om), open(sys.argv[1], "wb"))
if len(sys.argv) > 2:
    m = om.audio
    layers = [{"W": l.weight.detach().numpy().tolist(), "b": l.bias.detach().numpy().tolist()} for l in m.net if hasattr(l, "weight")]
    json.dump({"mu": m.mu.tolist(), "sd": m.sd.tolist(), "layers": layers, "prior": om.prior, "ctx": [10.0, 120.0], "win": 10.0,
               "handover": 1.5, "min_turn": 1.0, "hz": B.HZ, "min_talk": 10.0,
               "note": "Voice-pair turn-taking model (baselines.OracleMatch.audio, 2x64 MLP on pair_audio_features), fitted on the "
                       "synthetic train clips. Audio abstains (likelihood ratio 1) for a pair if either person spoke less than "
                       "min_talk s in the last 250 s."}, open(sys.argv[2], "w"))
print("prior", om.prior)
