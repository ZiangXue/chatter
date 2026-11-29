# Simulation: the hallway in pyroomacoustics

An acoustic model of the hallway from `../multispeaker`. It is checked against the real recording, then used to ask
what four fixed devices can do with several people and conversations in the room.

## Notebooks

| notebook | question | headline |
|---|---|---|
| `01_room_model` | how the hallway is modelled | RT60 about 0.7 s (from the real claps) is matched in the simulation. Synthetic voices match the real long-term spectrum to about 1 dB. Level maps explain the real result: the depth cue changes along the whole hall, while the side cue is nearly flat in the middle of the hall, where the real conversation was |
| `02_digital_twin` | does the simulation reproduce the real session? | The twin replays the real camera tracks through the real analysis pipeline. A first guess at the geometry is too optimistic (38 vs 50 cm). **As built** (devices on the floor, open ends) plus people turning their heads 30-60 degrees reproduces the real numbers: midpoint 50-53 cm (real 50), across-hall correlation 0.22-0.26 (real 0.20), near/mid/far 0.59-0.66 (real 0.61) |
| `03_random_scenes` | 1-6 people in 1-3 groups facing each other: where are conversations? | **With positions known**, the talking group is picked 85-87% of the time (chance 43%), and conversation heat maps have about 9% error. Audio alone gives poor heat maps (error about 100%). Groups 1-1.5 m apart along the hall: 0.71 balanced accuracy; 4-5 m apart: 0.90. Side is learnable when a group stands more than about 0.5 m off the centre line |

## Model

`simlib.py` holds everything.

- **Room:** a shoebox (3.04 m wide, 10 m long, ceiling 2.7 m), with the four devices at their measured floor
  positions, 5 cm above the floor.
  - The corridor ends are open, modelled as fully absorbing end walls.
  - The other surfaces' absorption is fitted so that the simulated RT60 is 0.7 s.
  - Image sources up to order 80.
- **Talkers:** a cardioid-family directivity (6 dB quieter behind). Mouths are 1.5 m above the floor.
- **Voices:** synthetic (glottal pulses, formants, fricatives) with turn-taking. There is no recorded speech and no
  words. An EQ matches the long-term spectrum to the real session.
- **Noise:** real background noise from the quiet parts of the real recording. Speech level is set to the real
  session's median SNR.
- **Features and models:** the same as `../multispeaker/analysis`, with the code copied, not imported. The real
  recording is run through the same code for the comparison in 02.

**Calibrated models** (`simlib.MODELS`): `main` = as built + head turns of 30 degrees; `pessimistic` = as built + 60
degrees. Together they bracket the real session.

**Not modelled:** furniture, people's bodies (blocking and absorbing sound), diffraction, people walking during a
scene, real voices.

## Running

```
cd simulation
/Users/ziangxue/.venvs/chatter-feas/bin/jupyter lab     # or VS Code with that interpreter
```

- **Needs:** `pyroomacoustics` (0.10.1), numpy, scipy, torch, matplotlib.
- **Reads (read-only):** `../multispeaker/data/audio_4ch.wav` and `../multispeaker/hallway/` (devices, positions). It
  reuses `../multispeaker/data/analysis_cache/` when present.
- **Cache:** `cache/`, not in git, about 2 GB. It holds RIRs, rendered-scene windows and twin results.
- **First-run time:**
  - 01: a few minutes.
  - 02: about 1.5 hours, 19 twin renders of 25 minutes each (the as-built ones are the slow ones).
  - 03: about 10 minutes of scene rendering per model, plus about 10 minutes of training.
- **Later runs:** they hit the cache and take minutes.

Run the notebooks in order: 01 fits the voice EQ, which 02 and 03 use.

The notebooks contain only plots of simulated levels, floor positions and scores. They hold no real audio and no
camera frames.

## Limits

- The simulator is checked against one real session with one conversation (two people).
- Multi-group results (03) are trained and tested on the simulator, so they are an upper bound for real data.
- The next real recording with several people and groups should be used to check task B ("which group is talking")
  directly.
