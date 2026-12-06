# Interaction sensing: who talks to whom, and where

This study defines the task of the project and designs and evaluates, on synthetic scenes, the pipeline that the final system runs; the system itself (iOS app and Python live engine) is in `../../chatterlive/`. The other studies are `../feasibility/` (single-speaker localisation), `../multispeaker/` (real two-speaker hallway data) and `../simulation/` (acoustic digital twin).

## 1. Problem statement

Several people move around a shared space and hold concurrent conversations. Their number and positions are known from an external tracker (UWB tags, cameras, or an existing badge-based locating system). A single ambient microphone records the room; nobody wears a microphone. The goal is to estimate, over time, who is speaking, who is in conversation with whom, and where these conversations happen.

A microphone on every person would make speech attribution nearly direct, at the cost of hardware, power, synchronisation and privacy, and is impossible when positions come from cameras. The question is how close one ambient microphone plus positions gets to that.

Localization come from the tracker; audio supplies speech activity and conversation structure.

## 2. Inputs

| Name | Shape | Description |
|---|---|---|
| `audio` | `(T * fs,)` | Single-channel recording of the whole space, duration `T` seconds, sample rate `fs`. |
| `positions` | `N` trajectories `p_i(t) = (x, y)` | Plane coordinates in metres of each of the `N` people, one fixed ID per person (the tracker tag). `N` is known. People move freely. |

### Variant: with enrollment

One potential enhancement for the acuraccy of matching a specific voice from the recording to an actual speaker, is to do "enrollment", where each speaker provides a sample of their voice before the session.

Each person `i` additionally has a short clean reference recording `e_i` (for example 10 to 30 s, captured when the tag is assigned), bound to the same ID. The input becomes `N` pairs of (trajectory, voice sample) plus the room audio.

## 3. Outputs

All model outputs are probabilities, not hard labels. When the input cannot distinguish two hypotheses, the output splits probability between them instead of guessing.

### 3.1 Speech activity: who speaks when

`S[i, k]` in `[0, 1]`, shape `(N, K)`: probability that person `i` speaks in frame `k`. Frames are short (about 0.5 to 1 s, to be fixed). The labels are tracker IDs, not anonymous speaker clusters.

### 3.2 Conversation membership: who talks to whom

`G[i, j, w]` in `[0, 1]`, shape `(N, N, W)`: probability that persons `i` and `j` belong to the same conversation during window `w`. Symmetric, with `G[i, i, w] = 1`. Estimated per time window; windows are longer than frames (about 10 to 30 s, to be fixed) because group membership changes more slowly than turns.

A hard partition per window, for example `{a, b}, {c, d, e}, {f}`, is derived from `G`. A singleton means the person is in no conversation.

### 3.3 Derived outputs

Computed from `S`, `G` and `positions` without further modelling:

- **Speech activity heat map:** accumulate `S[i, k]` at `p_i(k)` over the plane.
- **Social graph:** time-averaged `G` as edge weights between people.
- **Summary statistics:** speaking time per person, location and duration of each conversation group.

## 4. Evaluation levels

| Level | Question | Expected to need enrollment |
|---|---|---|
| Group | Which conversation is active, and who belongs to which conversation | No |
| Individual | Which specific person within a conversation is speaking | Yes |

Some cases are ambiguous without enrollment by construction: the identity of speakers within a group, and the assignment between two groups of equal size. Probabilistic outputs make this measurable: individual-level scores show what enrollment adds, group-level scores should be largely unaffected.

## 5. Research questions

Who stands near whom, and most of who belongs to which conversation, follows from positions alone (section 7.5). The questions below are about what the audio adds.

| | Question | Input | Output |
|---|---|---|---|
| **Q0** | How many conversations are there, and how many speakers in each? | audio alone | partition of the voices heard |
| **Q1** | Which conversation group is talking in each frame? | audio + positions | speech activity per group |
| **Q2** | Which person is talking in each frame? | audio + positions + enrollment | `S[i, k]` |

Q2 is also asked without enrollment, to measure what enrollment adds.

## 6. Synthetic dataset

Code: `synthlib.py` (scenes, clips, turn-taking, mixing), `amivoices.py` (voice pool and alignment checks). Notebooks: `00_ami_voice_check.ipynb` (alignment checks, voice pool), `01_synthesize_dataset.ipynb` (dataset generation and overview). Data lives in `data/`, which is not in git.

### 6.1 Sources

| Source | Used for | Licence |
|---|---|---|
| SALSA (FBK, 2015): cocktail party (25 min) and poster session (32 min), 18 people | Floor positions (m) and conversation groups (F-formations), every 3 s | CC BY-NC-SA 3.0 |
| AMI meeting corpus, manual annotations 1.6.2, all 171 meetings | Turn-taking statistics from word timings | CC BY 4.0 |
| AMI headset audio, 35 scenario meetings (one per series), 140 speakers | Voices: clean conversational speech segments with aligned word times | CC BY 4.0 |

SALSA's non-commercial, share-alike terms apply to the derived dataset. SALSA's own badge audio is not usable as speaking status: badge clocks are offset by up to 22 s, and the recorded energy follows room noise rather than the wearer.

### 6.2 Construction

One data point is a **2-minute clip of 6 to 8 people in 2 to 4 conversation groups of 2 to 4 people each**, recorded by one microphone.

1. **Scene skeleton.** SALSA groups are linked over time into conversation tracks (Jaccard overlap of members at least 0.5 between 3 s steps), so a conversation persists while people join and leave. One-step flicker in a person's membership is removed.
2. **People.** At the clip start, whole conversation groups are taken in random order until 6-8 people are chosen. A group of 2-4 keeps its real size; a larger group contributes 2-4 random members. Only the chosen people exist in the clip: someone who walks off to a group with no chosen members falls silent, and tracks are re-linked over the chosen people only. A clip is kept if the chosen people are in a conversation at least 70% of the time and no conversation exceeds 4 people.
3. **Turn-taking.** Each conversation gets a timeline drawn from AMI statistics: turn duration (median 3.4 s), floor-transfer offset (median 0.2 s, 40% of transfers overlap), probability 0.46 that the next speaker is the one before the current speaker, and backchannels at 0.019 per listener per second. A person never overlaps their own speech.
4. **Voices.** Each person gets one AMI speaker. Turns are filled with that speaker's clean segments; backchannels with their real backchannels ("yeah", "okay", "mm-hmm", "mm", ...). One gain per speaker sets their median active level to -26 dBFS.
5. **Mix.** All voices are summed into one channel at 16 kHz with pink noise 20 dB below speech level. There is no room acoustics: every voice reaches the microphone at the same level, without distance attenuation or reverberation.

### 6.3 Voice pool and alignment quality

Alignment between AMI word times and headset audio, checked per speaker (140 speakers):

| Check | Result |
|---|---|
| Channel mapping: own headset loudest during own words | 140 / 140; median margin over the next headset 20.7 dB |
| Offset of audio against word times | 0-30 ms for every speaker |
| Drift across 5-minute chunks | median 20 ms, 95th percentile 50 ms |
| Energy change at talk-spurt start / end | +24.9 dB / -18.5 dB (medians) |
| Crosstalk: own speech over other people's bleed | 21.4 dB (median) |

Pool rules: speakers must have their own headset at least 6 dB louder than any other, an offset within 50 ms, and speech at least 15 dB above the headset floor (138 of 140 pass). Turn segments are runs of words with no other participant's word within 0.3 s, padded by 80 ms, with at least 60% of word frames 10 dB above the floor. Every segment must show an energy rise of at least 6 dB at its first word and a drop of at least 3 dB after its last word. Backchannels (under 1.5 s, backchannel words only, 0.5 s away from the speaker's other words) may overlap other people but must be 12 dB above the surrounding level in the speaker's own headset.

Result: 7,999 segments, 3.6 h of turn speech (median 1.4 min per speaker, 10th-90th percentile 0.7-2.5 min) and a median of 30 backchannels per speaker. A speaker needs at least 60 s of turn speech to be used.

### 6.4 Splits and size

Splits are disjoint in time (part of each SALSA session) and in voices (AMI meetings).

| Split | SALSA time | AMI meetings | Speakers used | Clips | Hours | Size |
|---|---|---|---|---|---|---|
| train | 0-65% | 23 | 59 | 255 | 8.5 | 0.99 GB |
| val | 65-80% | 5 | 18 | 56 | 1.9 | 0.22 GB |
| test | 80-100% | 7 | 21 | 92 | 3.1 | 0.36 GB |

A clip may start every 15 s (train: 2 clips per start, val and test: 3), so neighbouring clips overlap in time. Each speaker's turn material is reused about 9-12 times within a split.

### 6.5 Labels and files

Per split folder `data/synth_clips/<split>/`: `index.csv`, and per clip

| File | Content |
|---|---|
| `<clip>.wav` | Input audio: 120 s, 16 kHz, mono |
| `<clip>.npz` `positions` | Input positions: `(N, 1200, 2)`, metres, 10 Hz (linear interpolation of 3 s annotations; NaN where SALSA marks a position invalid) |
| `<clip>.npz` `activity` | Speech activity: `(N, 1200)`, fraction of each 0.1 s frame covered by the person's aligned words. `S` for any frame length is its average over the frame |
| `<clip>.npz` `G`, `G_starts` | Conversation membership: `(N, N, 23)`, 10 s windows with 5 s hop; fraction of 3 s steps in the window in which the pair shares a conversation |
| `<clip>.npz` `track_steps` | Conversation ID per person per 3 s step (`-1` = not in a conversation) |
| `<clip>.npz` `segments` | Every turn and backchannel: person, start, end, is-backchannel, conversation ID |
| `<clip>.json` | SALSA scene, start time and person IDs, AMI speaker per person, group sizes |

### 6.6 Properties (training split)

- People per clip: 6 (16%), 7 (43%), 8 (41%); groups per clip: 2 (46%), 3 (51%), 4 (2%).
- Speaking time per person: median 25%.
- People speaking at once: 0 (5%), 1 (26%), 2 (47%), 3 or more (22%).
- 34% of people change conversation during a clip; 10% of person-time is outside any conversation.
- `G` over all pairs and windows: same conversation 27%, different 71%, partial (membership changed within the window) 2%.
- Generated timing matches AMI: turn duration median 3.1 s (AMI 3.4 s), floor-transfer offset median 0.23 s (AMI 0.21 s), overlapping transfers 39% (AMI 40%).

### 6.7 Limitations

- No room acoustics (by design).
- A turn is natural speech stitched from one or more clean segments of the same speaker with 0.15-0.5 s pauses; its words do not follow the conversation.
- Turn-taking follows AMI timing statistics from four-person meetings; who speaks next ignores addressing and content.
- All clips come from two SALSA sessions; validation and test situations are unseen in time but come from the later part of each event.
- In the poster session many groups have more than 4 people; clips keep 2-4 of them.
- Group membership and positions come from 3 s annotations.
- AMI speakers are mostly male (44 F, 96 M) and many are non-native English speakers.

## 7. Baselines

Notebook: `02_baselines.ipynb`; code: `baselines.py`, `enroll.py`. Fitted on train, every threshold and temperature chosen on val, all numbers below on test (92 clips).

### 7.1 Methods

| Method | What it is given | Notes |
|---|---|---|
| Floor | nothing about the clip | Q0: the most common group-size pattern in train for the number of voices heard, random membership. Q1/Q2: the same constant speaking probability for everyone, so a group gets its share of the people. |
| Energy VAD | real mixture audio + positions | Logistic regression on frame energy; knows when someone speaks, not who. |
| Oracle diarization | true speech times of every voice, voices anonymous | Voices are grouped by turn-taking (2x64 MLP on pairwise turn-taking features), then each one-to-one voice-to-person assignment is scored by how well the voice groups agree with the positional groups. Does not use the waveform. |
| Structural ceiling | as oracle diarization, plus true conversation groups | The limit of matching voices to people by conversation structure alone. |
| Enrollment | as oracle diarization, plus a 5, 10 or 30 s voice sample per person | ECAPA-TDNN embeddings (SpeechBrain, VoxCeleb), cosine similarity to each person's sample, added to the structure score. Also run per segment without grouping segments into voices. |
| Perfect assignment | true voice of every person | Top of the scale, below 1 because stray words of other people in a frame also count. |

**Oracle diarization, the structural ceiling and all enrollment rows use the true speech times of each voice.** They correspond to a setting where every person's speech is already separated, close to a microphone per person. Only the floor and the energy VAD use real single-microphone input; a real diarization baseline is the next step.

### 7.2 Metrics

- **Q0** (unit: the voices heard in a 30 s span, 2116 spans): ARI between predicted and true partition (1 = identical, 0 = chance); share of spans with the exact number of groups; share with the exact group sizes.
- **Q1** (unit: 0.5 s frames with exactly one active group): *mass on active group*, the share of predicted speech placed on the group that is actually talking.
- **Q2** (unit: 0.5 s frames per person): *mass on speaker*, the share of predicted speech placed on the person who is actually talking; for enrollment also *voice identity accuracy*, the share of voices assigned to the right person.

### 7.3 Results

![Summary on one scale](figures/summary_scale.png)

*All three questions on one scale (test). Markers are methods. For Q1 and Q2 the blue band runs from the floor to the structural ceiling, the range open to a method without an identity cue; the hatched band up to the perfect assignment (black bar) needs one. The pink marker is enrollment (30 s, with diarization and structure).*

| Method | Q0 ARI | Q0 count exact | Q0 sizes exact | Q1 mass on active group | Q2 mass on speaker |
|---|---|---|---|---|---|
| Floor | 0.00 | 0.69 | 0.62 | 0.41 | 0.14 |
| Energy VAD | | | | 0.41 | |
| Oracle diarization | 0.91 | 0.87 | 0.83 | 0.55 | 0.20 |
| Structural ceiling | | | | 0.73 | 0.30 |
| Enrollment 30 s + oracle diarization + structure | | | | | 0.83 |
| Perfect assignment | 1 | 1 | 1 | 0.85 | 0.83 |

**Q0. Given diarization, audio alone recovers the conversation structure.** Grouping voices by turn-taking gives ARI 0.91 and the right number of groups in 87% of spans. Errors are mostly 4 or 5 concurrent groups merged into 3. Silent listeners are invisible to audio.

![Q0 number of groups](figures/q0_group_count.png)

*Number of groups per 30 s span, truth (rows, span count in brackets) against prediction with oracle diarization. Each row sums to 1; below the diagonal means groups were merged.*

**Q1. Which group is talking is limited by identifiability, not by the audio model.** Without an identity or level cue, conversation structure is the only link between a voice and a position. Two equal-size groups whose members never change are indistinguishable: the ceiling equals the floor on these clips.

| Test clips | Clips | Floor | Oracle diarization | Structural ceiling |
|---|---|---|---|---|
| static, equal group sizes | 8 | 0.50 | 0.47 | 0.50 |
| static, mixed group sizes | 34 | 0.39 | 0.55 | 0.67 |
| someone changes group, equal sizes | 7 | 0.44 | 0.47 | 0.85 |
| someone changes group, mixed sizes | 43 | 0.40 | 0.59 | 0.82 |

**Q2. Enrollment identifies people almost perfectly, once segments are grouped into voices.**

| Enrollment per person | Per segment | + oracle diarization | + oracle diarization + structure |
|---|---|---|---|
| 5 s | 0.40 | 0.77 (voice identity 92.7%) | 0.82 (97.5%) |
| 10 s | 0.44 | 0.79 (94.8%) | 0.83 (98.5%) |
| 30 s | 0.46 | 0.80 (95.8%) | 0.83 (98.7%) |

Per segment, attribution stays low because with 2-4 concurrent conversations 95% of segments of 2 s or more overlap other speech for most of their length; the few clean segments are identified 92-100% correctly. Pooling all segments of a voice removes most of the problem. 5 s of enrollment is enough.

![Q2 enrollment](figures/q2_enrollment.png)

*Mass on speaker against enrollment length for the three ways of using enrollment; horizontal lines are the methods without enrollment and the perfect assignment.*

### 7.4 Conclusions

- Given each voice's speech times, one microphone recovers the conversation structure (Q0) and, with 5 s of enrollment, attributes speech to people at the level of a perfect assignment (Q2).
- Without enrollment, which group is talking (Q1) is only partly identifiable from conversation structure; equal-size static groups need an identity or level cue.
- The remaining problem for a real system is therefore diarization of overlapping concurrent speech from one microphone.

### 7.5 Positional component

The positional groups used by Q1 and Q2 come from logistic regression on the pairwise distance per 10 s window (hop 5 s) and average-linkage clustering. Same-conversation pairs are separated with AUC 0.95 (raw distance 0.94), error rate 11.5%, with errors concentrated at 0.5-2 m.

### 7.6 Limitations

- Every number above the floor, except the energy VAD, assumes oracle diarization.
- The synthetic audio has no room acoustics: all voices arrive at the same level, so distance gives no level cue.
- Enrollment samples come from the same meeting and headset as the pool voices, a favourable match.

### 7.7 Intermediate conclusion: the problem reduces to estimating `S`

**Who talks to whom, and where, follows from identity-resolved speech activity plus positions.** If `S[i, k]` is known for every tracked person, i.e. when each person at a known position speaks, then:

- *who talks to whom*: people are grouped into conversations by turn-taking (Q0: ARI 0.91), with positions as a strong prior;
- *where*: the positions of each group's members;
- *who speaks, and how much*: `S` itself.

Two things remain out of reach of audio: the group of a person who never speaks (positions only), and the addressee within a group (turn adjacency only, which is what "to whom" means here).

**`G` is mostly solved by positions.** Position clustering separates same-conversation pairs with AUC 0.95; its errors concentrate on pairs 0.5-2 m apart, which `S` can correct (people who stand close but never take turns with each other). The synthetic `G` labels are spatial F-formations, so this likely overstates what positions give in crowded scenes or with noisy (camera) positions.

**`S` needs two parts, and both are needed.**

| Part | What it gives | Evidence |
|---|---|---|
| Diarization | anonymous voices: when voice A, B, ... speaks | With oracle diarization, conversation structure is recovered (Q0), but voices are not tied to positions: Q2 0.20 (ceiling 0.30). |
| Voice-to-person link | which tracked person each voice is | Enrollment gives it almost perfectly given diarization (Q2 0.82-0.83, voice identity 97.5-98.7%); conversation structure alone gives it only partly; level cues (distance, a second microphone) are untested. |

**Real diarization is the open part.** Off-the-shelf pyannote (`speaker-diarization-community-1`, run locally) on the test clips finds 2.6 speakers where 7.2 speak, with DER 0.59 (missed speech 0.26, speaker confusion 0.29); no output speaker has 80% or more of its speech from one person. Giving it the number of tracked people as an upper bound changes nothing; giving it the true number of speakers lowers DER only to 0.54. The data has 2-3 people speaking at once most of the time (2: 42%, 3: 35% of frames), from different conversations; off-the-shelf diarization is built for one conversation with occasional overlap.

**Resulting research question.** Given everyone's positions, under which conditions can `S` be estimated reliably?

| Factor | Options |
|---|---|
| Recording | one microphone or two; with or without level differences from distance and reverberation |
| Extra input | none; enrollment beforehand; self-enrollment from single-speaker stretches of the recording |
| Processing | oracle diarization (upper bound); off-the-shelf diarization; diarization fine-tuned on this data; target-speaker detection (TS-VAD, needs enrollment) |
| Scene (reported, not chosen) | number of concurrent conversations; silent people; position noise |

Main metric: Q2 mass on speaker; Q1 as its group-level version; `G` reported on ambiguous pairs and under position noise.

## 8. Open parameters

- Frame length for `S`.
- Window length and hop for `G`.
- Position sampling rate.

## 9. Discussion and analysis

_To be filled as work proceeds._

## 10. Log

_To be filled as work proceeds._
