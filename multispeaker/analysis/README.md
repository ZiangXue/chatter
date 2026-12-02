# Multispeaker analysis: hallway session

Two people talking for 25 minutes, 4 devices in the corners of a hallway, camera positions for both people
(`../hallway/positions.csv`). Questions:

1. Can we tell **nobody / one / two** people talking from the audio alone?
2. Can the audio tell **where** the speaker(s) are?

All numbers come from **one session**, with cross-validation over 5 contiguous time blocks (about 5 min each), so
neighbouring windows are never split between training and test. Differences of a few cm are within noise.

## Notebooks

| notebook | question | headline |
|---|---|---|
| `01_activity` | when is anyone talking; what to do with silence | unsupervised speech detector (level above a running noise floor, mixture threshold); the four devices agree (kappa 0.75-0.86); 81% of frames are speech; sets the silence policy |
| `02_who_speaks` | who is talking (unsupervised) | **not recoverable** with level/timbre features here: voice and spatial clusters agree with a camera-based label at chance level (50-56%); the level pattern encodes where the *pair* is along the hall, not which side the talker is on |
| `03_speaker_count` | one or two speakers (unsupervised), tested on synthetic overlap | only the envelope "fill-in" works (AUC 0.64-0.76, better for longer pieces); spatial scores point the wrong way; even a trained model reaches only AUC 0.6-0.67; past 2-3 s most windows contain a pause (likely both voices), so the count question needs windows of 1 s or less |
| `04_localization` | audio -> position: features, models, targets, silence policy | conversation **midpoint 78 -> 49 cm**; more bands help; ridge = kNN = MLP = CNN within a few cm; **all the gain is along the hall** (across-hall correlation 0.20); per-person A/B positions only reproduce the prior "A right, B left" (swapped windows: 67 -> 149 cm); the silence policy does not change the scores |
| `05_windows` | window length and step | longer is better up to 8 s (52 -> 42 cm); the step does not matter (only the number of independent rows does); smoothing 1 s predictions gives about half of the gain |
| `06_zones` | zones instead of coordinates | conversation depth near/mid/far: **balanced accuracy 0.60** (chance 0.33), better than regression-then-bin (0.47); two depth classes 0.78; left/right zones are again only the prior; use balanced accuracy, not accuracy |
| `07_speaker_id_grouping` | who speaks when (speaker embeddings), clock drift, conversation groups | pyannote diarization + WeSpeaker embeddings: **open-set speaker ID 93.6 %** vs. closed-set 76.5 % (scored against pyannote labels, not hand labels yet); devices agree 84.7–91.3 %, iPad most consistent (88.0 %); **clock drift from speech alone**, no end claps: MacBook −15.1 ppm vs. iPhone Air (≈ 23 ms over the session; matches the −15 ppm loudness bound); turn-taking separates real from time-shifted pairs (AUC 0.91 at 20 s), but 4-person grouping is still weak (64.5 %) without real two-group data. Runs in Colab |

`common.py` holds the shared code: the frame table (16 kHz, 32 ms frames every 10 ms, 40 mel bands x 4 devices), the
speech detector, positions, window features, models (ridge, kNN, MLP), time-block folds and zones.

## Running

```
cd multispeaker/analysis
/Users/ziangxue/.venvs/chatter-feas/bin/jupyter lab      # or open the notebooks in VS Code with that interpreter
```

Run `01_activity` first (it saves the speech mask); the rest in any order. Needs `../data/audio_4ch.wav` (see
`../README.md` to rebuild it) and `../hallway/positions.csv`. Caches go to `../data/analysis_cache/` (not in git,
about 470 MB, mostly the 16 kHz audio; built in under a minute). Running everything takes about 10 minutes (04 is the slowest, about 5 min, mostly
the CNN). Python packages: numpy, scipy, torch, matplotlib (no scikit-learn needed).

The notebooks contain only plots of audio features and floor positions: no camera frames, no audio.

## What the results mean for the project

* **Silence is solved; who-talks is the bottleneck.** Every per-speaker question (which person, whose position, two
  voices in one window) needs a who-spoke-when signal, and level and timbre features do not give one in this layout.
  Options: hand-label a few minutes (also calibrates everything in 02 and 03), a pretrained speaker-embedding model
  (needs a download), or a close-talk mic per person in the next recording.
* **The array hears depth, not side.** Along the hall the error halves against the baseline; across the hall there is
  nothing. With the devices in the four corners, the two people facing each other across a 3 m hall, and a level slope
  of only about 2.5 dB per doubling of distance (02), the left/right cue is a few dB and competes with which way the
  talker faces.
* **The uneven coverage is measurable.** Each person stays on one side, so a per-person model learns the side from the
  identity (04: swap test; 06: side accuracy equals the prior). A new session where the two **swap sides** and cover
  the ends of the hall is the cleanest fix; the ends are also where errors are largest (04, section 6).
* **Window choice depends on the question.** For "where is the conversation", 5-8 s windows are best. For counting
  speakers or attributing a turn, windows of 1 s or less, then smoothing over time.

## Possible next steps

1. Hand-label 5-10 minutes (silence / A / B / both), to measure the speech detector and the who-talks methods.
2. Record a short structured session: each person alone at marked points on both sides and at both ends, then both
   talking at once (exact overlap labels), then swapping sides.
3. Try low-frequency time differences between devices (the feasibility test found waveform timing unreliable in the
   apartment, but the hallway geometry is different and the side cue lives in the low bands).
4. Speaker embeddings (for example ECAPA) for who-spoke-when, if installing a pretrained model is acceptable.
