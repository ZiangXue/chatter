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
| `07_speaker_id_grouping` | who speaks when (speaker embeddings), clock drift, conversation groups | pyannote diarization (iPad channel, chosen by mean cross-device agreement, 85.7–88.0 % across inputs) + WeSpeaker embeddings. **Clock drift from speech alone:** MacBook −15.1 ppm vs. the iPhone Air, confirmed by the mid-session claps (measured −15.3 ms, predicted −14.8 ms); iPhone 8 / iPad about 1 ppm, not checkable (their mid-clap lags spread 33–39 ms). **Speaker ID** is scored against pyannote's labels, not hand labels, and voices separate weakly (EER 31 %): open-set 93.6 % with 4 IDs for 2 people; the closed-set 76.5 % is one ID for everyone, i.e. the majority-speaker baseline. Streaming ID 87.1 % but **13 IDs created for 2 people**. **Same vs. shifted conversation:** AUC 0.91 at 20 s (one real pair). **Virtual 4-person / 2-group grouping: 64.5 %, below the no-grouping baseline of 66.7 %.** **Checked by ear (section 15):** a blind listening quiz on 3 s clips drawn by pyannote's answer (157 clips with the earlier random pilot), re-weighted to the whole session: B, the main speaker, is found 91 % of the time (95 % CI 85–96 %), A only 63 % (48–82 %), and **overlapped speech only 20 % (12–34 %)**; about a quarter of A's speech is labelled B. Right-minus-left wall level does not separate A from B (AUC 0.54), confirming 02. Key numbers: `results/07_summary.json`, `results/07_hand_quiz_scores.csv`. Runs locally or in Colab |
| `08_07_on_synthetic_clips` | does 07's method work with 6-8 people in 2-4 conversations? (Ziang's synthetic clips from `interaction/`, true speech and groups known) | 07's steps unchanged, scored with Ziang's own metrics on 88 two-minute test clips. **pyannote reproduces Ziang's numbers** (DER 0.57 with no speaker count, 0.54 with the true count; his 0.59 / 0.54), so the comparison is fair. **07's speaker ID makes it worse:** 49 % of windows matched to the true speaker (pyannote's own labels 51 %), DER 0.59-0.62 after relabelling. **07's turn-taking grouping does not carry over:** ARI 0.16-0.19 on true voice activity and 0.06-0.07 on pyannote's voices, against 0.91 for Ziang's turn-taking MLP (floor 0). Rules that work for one pair in a hallway do not separate several simultaneous conversations; a learned model does. Needs Ziang's clips (not in git), a Hugging Face token and a GPU |

**Who did what:** `01`–`06` and `common.py`: Ziang Xue. `07` and `08`: Joseph Seok (07: diarization input choice, clock-drift
check against the mid-session claps, streaming speaker ID, turn-taking grouping, the listening quiz and its
stratified scoring, and the 157 hand labels; 08: 07's method on Ziang's synthetic clips, scored with his metrics).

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

The notebooks contain only plots of audio features and floor positions and no camera frames. Exception: the committed
`07` keeps the audio players of sections 8 and 14 (short clips and the 25-min session as mp3, by agreement); clear
those outputs before committing if that changes.

## What the results mean for the project

* **Silence is solved; who-talks is the bottleneck.** Every per-speaker question (which person, whose position, two
  voices in one window) needs a who-spoke-when signal, and level and timbre features do not give one in this layout.
  A pretrained diarizer (07) gives a usable timeline for the main speaker, but, scored against hand labels, it loses
  much of the quieter speaker's speech and marks only a fifth of the overlapped speech: **overlap, not voice identity,
  is now the main error.**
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

1. ~~Hand labels~~: done in `07` as a listening quiz (section 15; answers in `results/07_hand_quiz_answers.csv`).
   Still open: use them to score the speech detector (01) and the unsupervised who-talks methods (02, 03).
2. Record a short structured session: each person alone at marked points on both sides and at both ends, then both
   talking at once (exact overlap labels), then swapping sides.
3. Try low-frequency time differences between devices (the feasibility test found waveform timing unreliable in the
   apartment, but the hallway geometry is different and the side cue lives in the low bands).
4. ~~Speaker embeddings for who-spoke-when~~: done in `07` (pyannote + WeSpeaker), and scored against hand labels.
   Still open: handle overlapped speech (overlap-aware or separation models, scored with the same quiz), stop the
   streaming ID from splitting one person into many IDs, and test grouping on a real recording with two simultaneous
   conversations (the virtual scene in 07 is at baseline).
5. Correct the MacBook clock drift (−15.1 ppm, from 07) in `tools/make_wav4.py` before any timing-based method.
