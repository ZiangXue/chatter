---
title: "Chatter: who talks to whom, and where"
---

# Chatter: who talks to whom, and where

**Project P08** · ECE M202A / CS M213A, Fall 2026, UCLA · Joseph Seok, Ziang Xue

Final report, December 2026. The November milestone page is kept separately as
[docs/milestone-page.md](docs/milestone-page.md); it describes plans that this report replaces.

[Repository](https://github.com/ZiangXue/chatter) ·
[Reproducing](REPRODUCING.md) ·
[Contributions](CONTRIBUTIONS.md) ·
[Final presentation (Dec 9, 2026): PDF](docs/slides/final-presentation.pdf), [HTML](docs/slides/final-presentation.html) ·
[Midterm checkpoint (Nov 7, 2026)](docs/slides/midterm-checkpoint.pdf)

## Summary

In a room where several small conversations happen at once, we want a live picture of who is talking to whom, and where:
each person on a floor map, lit while they speak, joined by lines to the people in the same conversation. Everything should
run on a device in the room, without headsets and without sending audio anywhere.

We first tried to get positions from audio alone. One speaker could be placed to about 60 cm with three phones, but with two
people the audio could not tell who was talking or on which side. So we changed the design: positions come from a separate
sensor, and audio is used only for who speaks (`S`) and who is with whom (`G`). On a synthetic dataset of concurrent
conversations we found that off-the-shelf speaker diarization fails, that a short enrollment per person solves the
voice-to-person link, and that voice profiles built from single-speaker stretches of the recording do a little better than
the off-the-shelf pipeline.

The final system, ChatterLive, runs on an iPhone (LiDAR position sensor) and an iPad (microphone and all inference). We
tested it with four people. Identities stay fixed when people leave and come back. The main finding of the field test is that
positions alone do not tell who is with whom in a real room: people talking to each other stood at the same distances as
people who were not. Adding turn-taking evidence from `S` halved the missed groupings, at the cost of more false ones.

## 1. Problem and motivation

Picture a party, an open office or a class doing group work: six to ten people, two or three conversations at the same time,
people drifting between them. A map of who talks with whom is useful for studying group interaction, for meeting tools, and
for assistive listening (a hearing aid that follows your own conversation). Today this needs a microphone on every person, or
cameras and manual annotation.

**Research question.** With one ambient microphone in the room and the positions of the people, how well can a device in the
room estimate who speaks (`S`) and who is in conversation with whom (`G`), in real time and on-device?

**How the scope changed.** The original proposal asked whether microphones alone could locate speakers and detect
conversation groups. Part 1 below shows why we dropped audio-only localisation: audio can place one speaker roughly, but it
cannot tie a voice to a person when several people talk. From late November the question became the one above, with positions
given by a separate sensor.

## 2. Related work and our contribution

- **Conversation grouping from room microphones.** Kawaguchi et al. [1] detect concurrent conversations from turn-taking and
  direction of arrival with microphone arrays. Our turn-taking `G` follows the same idea with one microphone and known positions.
- **Groups from positions.** F-formation detection groups people by position and orientation [2]; datasets such as SALSA [3]
  label groups this way. Our positional `G` is of this kind.
- **Speaker diarization.** pyannote [4] and online diarization systems segment speech, embed it and cluster it. They are built
  for one conversation with occasional overlap; on our concurrent conversations they fail (DER 0.59, Part 2).
- **Localisation from microphones.** Time-delay methods (GCC-PHAT [5]) need coherent signals between microphones; on our
  separate phones they failed (183 cm median error, Part 1).
- **Wearables.** Sociometric badges and UWB tags [6] give positions and per-person audio, at the cost of everyone wearing a device.

**What is ours.**
- Three real recordings and one acoustic simulation that show where audio-only localisation stops working (Part 1).
- A synthetic benchmark of concurrent conversations with positions (SALSA layouts, AMI voices and turn-taking), and a set of
  baselines on it (Part 2).
- Mini-slice auto-enrollment: profiles built from single-speaker stretches of the recording, studied from 100 ms slices up to
  long units (Part 2). The general idea (embed single-speaker regions, cluster them online) is standard in diarization; our
  contribution is the design and evaluation for concurrent conversations.
- ChatterLive, an on-device system on two Apple devices: a Core ML port of the speech pipeline that matches the Python version
  frame for frame, a fixed-roster person tracker, turn-taking `G`, recording, export and playback (Part 3).
- A four-person field test with a diagnosed result: why positions fail for `G` in a real room, and how much turn-taking helps.

## 3. Part 1: can audio alone place the speakers?

### 3.1 One speaker, three phones (October-November)

*Setup.* An apartment, three phones recording, a ceiling camera with a calibrated floor grid for ground truth. One person walked
and talked in three sessions; models were trained on sessions 1-2 and tested once on session 3. Metric: median position error
in cm on session 3. Code and notebooks: `investigations/feasibility/`.

| Method | Median error (cm) |
|---|---|
| Always predict the mean position (baseline) | 98 |
| GCC-PHAT time delays between phones | 183 |
| 8-band levels, small MLP | 62 |
| Log-mel CNN | 60 |
| Raw-audio CNN | 80 |
| 50 cm zones as classes | 49 |

Level differences between phones carry position, but coarsely; inside the area walked during training the error was about
50 cm, outside it 80-90 cm. Time delays failed in this reverberant room. This was the milestone result in November.

### 3.2 Two people in a hallway (November)

*Setup.* 25 minutes, two people talking in a hallway, four devices on the floor, a camera for positions. Five time-block folds.
Code: `investigations/multispeaker/`.

- The distance of the conversation along the hallway can be recovered: the pair midpoint error went from 78 cm (baseline) to
  49 cm, and near/mid/far zones reached 0.60 balanced accuracy (chance 0.33).
- Which side each person was on, and who was talking, were at chance.

**Checking who speaks when, by ear (Joseph, notebook 07).** Off-the-shelf diarization (pyannote community-1) was run on the
hallway session and scored against hand labels. The labels come from a blind listening quiz: 157 three-second clips, drawn
by pyannote's own answer so that rare cases are covered, re-weighted to the whole session, with bootstrap 95% intervals.

| | Found | 95% interval |
|---|---|---|
| Speaker B (the main speaker) | 91% | 85-96 |
| Speaker A (the quieter speaker) | 63% | 48-82 |
| Overlapped speech | 20% | 12-34 |

The totals are right (A has 23% of the speech by ear and by pyannote) but the moments are not: overlap is the main error.
Loudness between the two walls does not tell the speakers apart (AUC 0.54), which agrees with the result above. One
session, two people, one listener.

### 3.3 Acoustic simulation of the hallway

A pyroomacoustics [7] twin of the hallway, calibrated on the real session, reproduced the real numbers (midpoint error 50-53 cm
vs 50 cm measured). In random simulated scenes with 1-6 people in 1-3 groups, a model that is given the positions picks the
talking group 85-87% of the time (chance 43%). Code: `investigations/simulation/`.

**Conclusion of Part 1.** Audio can say roughly where a conversation is, but not who is speaking. With positions from another
sensor, audio becomes useful for deciding which group is talking. This changed the project.

## 4. Part 2: positions from a sensor, audio for `S` and `G`

### 4.1 Definitions

- `S[i, k]`: probability that tracked person `i` speaks in frame `k` (0.5-1 s frames). Labels are tracked people, not anonymous
  speaker clusters.
- `G[i, j, w]`: probability that persons `i` and `j` are in the same conversation in window `w` (about 10 s). A partition into
  groups is derived from it.

### 4.2 Where positions come from

The course suggested UWB tags. We had no budget for tags, AirTags cannot be read as positioning tags by our own app, and the
iPhone's UWB only measures distances to other UWB devices. We used the iPhone 15 Pro Max LiDAR and camera instead, as a
stand-in for a fixed set of tags: a known number of people with one fixed id each, within the LiDAR's range of about 5 m. We did
not measure its position accuracy.

### 4.3 Synthetic dataset

No public dataset has one room microphone, known positions and several concurrent conversations, so we built one
(`investigations/synthetic-scenes/`, notebooks 00-01). Conversation layouts come from SALSA [3]; turn-taking statistics and
voices from the AMI meeting corpus [8] (headset recordings, alignment checked per speaker). Each 2-minute clip has 6-8 people
in 2-4 conversations; 5-minute recordings with fixed voices test online methods.

| Split | Clips | Hours | Voices (AMI speakers) |
|---|---|---|---|
| train | 255 | 8.5 | 59 |
| val | 56 | 1.9 | 18 |
| test | 92 | 3.1 | 21 |

Splits are disjoint in time and in speakers. Every threshold was chosen on val; all numbers below are on test.

### 4.4 What we found on synthetic data

We ran 12 notebooks on this setup. The main results:

| Question | Result | Note |
|---|---|---|
| `G` from positions | pair AUC 0.95 | errors concentrated at 0.5-2 m |
| Off-the-shelf diarization (pyannote community-1) | DER 0.59, finds 2.6 of 7.2 speakers | concurrent conversations: 2-3 people speak at once most of the time |
| Same, with perfect segmentation | DER 0.42 | the embeddings of overlapped speech cannot separate people |
| Conversation structure from true speech times | ARI 0.91 | upper bound: diarization is assumed perfect |
| Speech attributed to the right person, true speech times + 5 s enrollment | 0.82 (perfect assignment 0.83) | enrollment solves the voice-to-person link |
| Same, without enrollment | 0.20 (structural ceiling 0.30) | conversation structure alone cannot name people |

The last two rows use "mass on speaker": the share of predicted speech placed on the person who is actually talking.

As a cross-check (Joseph, notebook 08), the hallway method of notebook 07 was run on these synthetic clips with the same
metrics on 88 test clips: pyannote gives DER 0.57 without a speaker count and 0.54 with the true count (ours: 0.59 and 0.54),
and the rule-based turn-taking grouping of notebook 07 reaches ARI 0.16-0.19 on true speech times, where the learned voice-pair
model reaches 0.91. Rules that work for one pair in a hallway do not separate several simultaneous conversations.

### 4.5 Mini-slice auto-enrollment

Enrollment works, so we asked whether the recording can enroll people by itself: find moments where exactly one person is
talking, and grow a voice profile from them. We developed this step by step (notebooks 04-08):

1. **100 ms single-speaker slices.** A small classifier finds slices where one person is at least 10 dB above everyone else
   (AP 0.84). But one 100 ms slice does not carry identity: embeddings of single slices are near chance (pair AUC 0.55), and
   off-the-shelf speaker models fail below 0.5 s (AUC 0.50-0.67).
2. **A 200 ms student embedding.** We fine-tuned WeSpeaker [9] on 92k mixture slices with a teacher on each person's clean
   track. Pair AUC on 200 ms rose from 0.57 to 0.78, and clustering ARI from 0.04 to 0.41.
3. **Longer recordings, online profiles.** On 5-minute recordings, the share of people with a usable profile grew from 31%
   after 1 minute to 64% after 5 minutes; building profiles online came within 0-6 points of batch.
4. **Profiles instead of pyannote's clustering.** On 5-minute recordings: DER 0.50 vs 0.54 for pyannote. About 0.24 of the
   error is missed speech from the segmentation model, which caps all variants.

**From research to the device.** When we tested the live viewer on real microphone recordings, the short classifier seeds were
near chance, while 2 s stretches of one voice separated people well (pair AUC 0.97 with the student, 0.99 with pretrained
WeSpeaker). So ChatterLive keeps the idea and changes the unit: a profile is built from stretches where the segmentation hears
one person for 1.5-3 s, embedded with pretrained WeSpeaker, clustered online and re-clustered every 5 s. These are the
"Voice 1, 2, ..." lanes in the app.

### 4.6 Conclusion of Part 2

Given positions, the problem reduces to identity-resolved `S`. `G` looked mostly solved by positions on this data (but the
labels are spatial groups by construction, so this was an optimistic test). Real diarization of concurrent speech is the hard
part; a one-time enrollment per person is the most reliable way to name voices, with self-built profiles as the fallback.

## 5. Part 3: ChatterLive

### 5.1 Pipeline

![ChatterLive pipeline](docs/figures/architecture.png)

- **iPhone (sensor).** ARKit with LiDAR depth; Vision finds upper bodies; the depth inside each box gives a point on the floor in
  a metric, gravity-aligned frame. No calibration. A roster tracker keeps a fixed number of identities (below). Positions go to
  the iPad at 5 Hz over MultipeerConnectivity.
- **iPad (hub).** One microphone. Enrollment: tap a person on the map, speak 5-30 s. Every second the engine runs speech
  segmentation (pyannote segmentation, Core ML) on the last 10 s and speaker embeddings (WeSpeaker, Core ML) and outputs two
  things: which enrolled person speaks, and self-built voices. `G` combines the positional model with turn-taking between
  enrolled people. Output: the live graph.
- **Recording, export, playback.** One button records a session on both devices (audio, video, LiDAR depth, poses, detections,
  every inference step) with a sync beacon played by the iPad. A recorded session can be replayed through a fresh engine.

**One step of the engine.** The engine is a sliding window: 10 s long, moved by 1 s, so consecutive windows share 9 s.

1. *Window.* Once per second the engine takes the last 10 s of audio.
2. *Segment.* The segmentation model marks, frame by frame, which of up to three local speakers are active in these 10 s. The
   local speakers are anonymous and their numbering means nothing outside this window.
3. *Identify.* For each local speaker who is active in the newest part, the engine collects that speaker's audio from the whole
   window, preferring the frames where nobody else talks, and computes one voice embedding. The embedding is compared with the
   enrolled people and with the voices the engine has built since the start of the session. So the 10 s decide who is active,
   and the profiles accumulated over the session decide who that is.
4. *Output.* Only the new second is emitted, and it ends 1 s before the newest audio (look-ahead): the model is less sure
   about the edge of its window. The other 9 s were emitted by earlier steps and are not changed.
5. *Profiles and `G`.* Stretches of 1.5-3 s where one person talks alone become new units for the self-built voices, which
   are clustered again every 5 s. The new speech of enrolled people goes to the turn-taking model, and `G` is updated.

Why 10 s and not just the newest second: one second is too short to identify a voice (Section 4.5), with overlapping speech
it is a mixture of people, and the segmentation model takes 10 s as its input.

### 5.2 Design decisions that explain the results

| Decision | Why | Cost |
|---|---|---|
| All inference on the iPad | privacy; no audio leaves the room | compute budget of one tablet |
| One step per second, 1 s look-ahead | the segmentation model needs right context | output about 1 s behind |
| Microphone in measurement mode | no automatic gain, so levels and voice prints stay comparable | quiet audio (median about -69 dBFS on the iPad) |
| Fixed roster on the iPhone | a person who leaves and returns keeps their id, so the enrollment stays bound | the number of people is set by hand |
| Turn-taking `G` only for enrolled pairs | turn-taking needs to know who speaks | people who did not enroll get positions only |
| Free developer account | no budget | apps expire after 7 days |

### 5.3 What we used, adapted and built

| | |
|---|---|
| Used as is | pyannote segmentation (community-1) [4], WeSpeaker ResNet34-LM [9], ARKit, Vision, MultipeerConnectivity, AMI [8], SALSA [3], LibriSpeech, pyroomacoustics [7], YOLO pose (ground truth in Part 1); Whisper [10] only to make field-test labels, not in the pipeline |
| Adapted | both speech models converted to Core ML; the Kaldi filterbank re-implemented in Swift; the student embedding (fine-tuned WeSpeaker) |
| Built | the synthetic dataset and baselines; the Python engine and live viewer; the Swift engine; the iOS app (sensor, hub, link, recording, export, playback); the roster tracker; turn-taking `G`; the field-test tools |

**Status.** Implemented and tested on device with four people: tracking, link, enrollment, both speech pipelines, positional `G`,
recording, export, playback. Implemented and checked offline with the app's Swift code on the field recording: roster tracker,
turn-taking `G` (installed on the devices after the test). Not evaluated: `S` accuracy in a real room (no ground truth).

**Parity checks** (`chatterlive/ios/checks/`, part of `REPRODUCING.md`): segmentation argmax identical to pyannote, WeSpeaker
cosine 1.000, filterbank max error 2.8e-4, clustering and assignment identical on 30 random cases, the full engine frame-identical
to Python on a 5-minute recording.

### 5.4 Field test

*Setup.* 2026-12-06, a living room, four people (P1-P4), about 25 minutes in four takes. The iPhone on a tripod, the iPad on the
coffee table, and a third phone recording audio continuously. Data are not shared (faces, voices, private conversation);
code, anonymous labels and results are in `investigations/field-test/`.

*Why this is a hard test.* The four people mostly sat or stood in place. The conversations changed fast and were loose: P1
talked with P3 and P4, then turned to P2; P2 joined the next conversation only now and then. Positions barely change while the
groups do. That is the case where positional `G` should fail, and it is also hard for audio (short turns, people who say little).

*What went wrong.* The iPad app crashed twice and restarted, so only the first take has live enrollments; the same clips were
added to the other takes afterwards (same people). One iPhone video was never finalized and was rebuilt. The planned protocol
(solo turns, partner swaps) was not followed or logged, so `G` was labelled after the fact.

*Sync.* The iPad plays a chirp beacon at start and stop, found by cross-correlation in every audio track: iPad and iPhone agree
within 1.4 ms over 5 minutes; the third microphone matches 9 of 11 beacons with residuals under 15 ms.

*Labels.* For 13 minutes (three takes) we labelled which pairs were in the same conversation: conversation threads were
separated in an automatic transcript (Whisper, not released and not used by the pipeline), placed in time with the video, and
confirmed by a participant. Pairs with P2 in the last two takes were not scored.

### 5.5 Identities

The first iPhone tracker matched people by position only, so a person who left the view and came back became a new person.
The roster tracker gives each person an appearance model (the mean Vision feature print of their upper body) and assigns
detections to identities with the Hungarian method: a person seen in the last second must be near their last position; a lost
person is re-identified by appearance anywhere in view. Once all ids are taken, no new id is created.

Replayed on the recorded video with the same Swift code, every take ended with exactly ids 1-4, and a person who had two ids
from the old tracker kept one. We checked crops of each id sampled evenly over time: about 2 wrong out of 110. It fails when a
person is first seen from the back and later from the front, before the roster is full.

### 5.6 Who speaks (`S`)

We have no ground truth for who spoke when, so `S` is not scored. What the replay shows: with four enrolled people, the engine
attributed up to 135 s of speech per person per take, but P2 and P4 spoke little (1-42 s per take), which matters for `G` below.
Without enrollment, the self-built voices split the four people into 8, 9 and 4 voices in the three takes. In a real room the
one-time enrollment is not optional.

### 5.7 Who is with whom (`G`)

**Positions alone cannot do it here.** The same pair stood at the same distance whether they were talking or not, and P1 talked
with P3 from farther away than when they were apart:

![Distance per pair, together vs apart](docs/figures/g_distance.png)

No distance threshold separates the two classes; the best one puts everyone in one group.

**Turn-taking.** People in one conversation take turns; people in different conversations talk independently. We ported the
voice-pair model from Part 2 (18 turn-taking features over 10 s and 120 s windows, a 2 x 64 MLP trained on the synthetic train
clips, not on this data) into the iPad app. For every pair of tracked people who are enrolled, its likelihood ratio multiplies
the positional odds; a pair where one person spoke less than 10 s in the last 250 s gets no audio evidence. Scored every second
for every labelled pair (`S` from replaying the hub audio through the app's engine):

![Confusion matrices](docs/figures/g_confusion.png)

- Positions alone miss 72% of the same-conversation pair-seconds. They find mainly the two people sitting next to each other.
  When they do say "same", they are right 97% of the time.
- With turn-taking, the misses are halved (recall 27.5% to 62.8%) and the precision of "same" is 82%, but different-conversation
  accuracy drops from 98% to 70%. Balanced accuracy goes from 62.7% to 66.5%.
- Example: P1 and P3 talking 2.35 m apart were grouped 0% of the time by positions and 98.7% with turn-taking.

The turn-taking output of the Swift code matches the Python reference (median difference 0.0004).

### 5.8 Latency, performance and energy

All numbers are from the app's own logs during the field test (iPad Pro M1, iPhone 15 Pro Max, both unplugged).

![Step time on the iPad](docs/figures/latency.png)

- **Latency.** One step processes 1 s of audio. Median 251 ms, mean 409 ms, p90 1.15 s, max 2.5 s over 1269 live steps. 16.5% of
  steps took longer than 1 s. Segmentation is stable at about 30 ms; all slow steps are embedding time and come every 3-5 s,
  which matches the 5 s re-clustering and the embedding of new 1.5-3 s units (a plausible explanation; we did not log the two
  separately). The engine always processed all audio received so far, so outputs stayed 1 s behind the audio at the step, with
  1-2.5 s extra display delay after a slow step.
- **Offline speed.** On an M4 Pro Mac, the same Swift engine with turn-taking replays a 5-minute take in about 8.5 s.

![Battery and thermal state](docs/figures/power_thermal.png)

- **Energy.** iOS reports battery in 5% steps, so these are rough. The iPad (microphone and inference) went from 100% to 85% in
  25 minutes, about 35% per hour, so 2.5-3 hours on a charge. The iPhone (video, LiDAR, tracking, recording) went from 100% to
  90% in 26 minutes, about 4-5 hours.
- **Heat.** The iPhone reached thermal state "fair" after 5 minutes and "serious" after 11 minutes, and stayed there. The iPad
  stayed nominal. For longer sessions the sensor phone, not the hub, is the limit; recording raw video and depth is the main load.
- **Storage.** The iPhone writes about 133 MB per minute while recording (video 92, depth 38), about 8 GB per hour. The hub
  audio is 1.9 MB per minute.
- Not measured: the roster tracker's cost on the iPhone (installed after the test).

## 6. What worked, what did not, what we learned

**Worked.**
- The full pipeline runs on two consumer devices, in real time on average, and the Swift port is identical to the Python reference.
- Positions and identities from a phone's LiDAR are good enough for the map; the roster tracker fixed identity switches.
- Recording raw data on both devices with a sync beacon made it possible to rebuild and re-analyse everything afterwards,
  including after crashes.

**Did not work, or only partly.**
- Audio-only localisation (Part 1): coarse for one speaker, no speaker identity with two.
- Off-the-shelf diarization on concurrent conversations (Part 2).
- Very short single-speaker slices for auto-enrollment on real audio; we moved to 1.5-3 s units.
- Positional `G` in the field test; turn-taking helps but is not enough on its own.
- The iPad app crashed during the test (two causes identified in the crash logs); the planned protocol was not followed.

**Supported by evidence vs plausible.**
- Supported: in this recording, distance does not separate talking pairs from non-talking pairs (measured distances); turn-taking
  halves the misses (scored against labels).
- Plausible, not tested: the 120 s turn-taking window reacts slowly when someone switches conversation (P1 in take C); people
  who speak little give too little evidence; the slow steps come from re-clustering.

**Limits of the evidence.** One room, one layout, four people, 13 labelled minutes, labels made after the fact. The 10 s silence
rule was chosen on the same data. `S` was not scored in a real room. Synthetic results have no room acoustics.

## 7. Conclusion and next steps

**Takeaway.** In a real room, who is with whom cannot be read from positions; it has to come from the structure of the
conversation, with positions as a prior. Our system makes that possible on-device because it ties speech to tracked people
through a one-time enrollment.

**Next steps.**
- Score `S` in a real room: label a few minutes of who speaks when.
- A shorter or adaptive turn-taking window, and a turn-taking model trained on real conversations.
- Use the extra microphones: the field test recorded three, and in simulation a second microphone raised short-unit speaker
  separation from AUC 0.67 to 0.82.
- A segmentation model for three or more overlapping speakers: on synthetic data the current one misses about a quarter of the
  speech, mostly when three people talk at once.

**Open research question.** How can conversation membership be inferred when spatial cues carry no information, from one
microphone and noisy speech attribution, quickly enough to follow people who switch conversations?

## 8. Contributions

The same list with file pointers is in [CONTRIBUTIONS.md](CONTRIBUTIONS.md).

### Ziang Xue

**Project definition**
- Wrote the literature review and drafted the project proposal.
- Reframed the project after Part 1 (positions from a sensor, audio for `S` and `G`); defined `S`, `G` and the research questions.

**Part 1: audio-only localisation**
- Built the ground-truth setup for the single-speaker study: ceiling camera, floor-grid calibration from measured landmarks,
  YOLO-pose live tracker, session planning and coverage tools.
- Recorded the three single-speaker sessions with three phones; wrote the clap sync, clock-drift estimation and the synced
  audio + position dataset.
- Ran all single-speaker localisation experiments: level, log-mel and raw-audio features; ridge, kNN, MLP and CNN models;
  zone classifiers; the GCC-PHAT baseline.
- Organised and recorded the 25-minute two-person hallway session with four devices and a camera; wrote its sync, 4-channel
  WAV builder, floor-grid fit, video sync and the tracking that gives both speakers' positions.
- Wrote the hallway analysis notebooks 01-06 (speech activity, who speaks, speaker count, localisation, window length, zones).
- Built the pyroomacoustics model of the hallway, calibrated it to the real session, and ran the multi-group scene study.

**Part 2: synthetic benchmark and pipeline study**
- Built the synthetic benchmark: SALSA layouts, AMI voices and turn-taking, per-speaker alignment checks, splits, 5-minute
  recordings; LibriSpeech voices for extra training data.
- Wrote all baselines and studies in notebooks 00-11: positional `G`, oracle diarization, enrollment, off-the-shelf and
  oracle-segmentation diarization, mini-slice auto-enrollment, the 200 ms student embedding, online profiles, profile
  diarization and merging, the `S` pipeline ladder, the clean-enrollment study.
- Wrote the Python live engine (both pipelines) and the browser live viewer.

**Part 3: ChatterLive**
- Chose the device architecture under the constraints (iPhone LiDAR as position sensor, iPad as hub).
- Wrote the iPhone people tracker (ARKit, Vision, LiDAR) and the fixed-roster tracker with appearance re-identification.
- Wrote the device link: MultipeerConnectivity, clock-sync pings, remote recording commands, file transfer for export.
- Converted both speech models to Core ML, rewrote the Kaldi filterbank in Swift, ported the engine, clustering, Hungarian
  matching and positional `G` to Swift, and wrote all parity checks against Python.
- Built the iPad hub: enrollment, live graph, two-device recording with a sync beacon, export, playback, the app icon.
- Ported the turn-taking model to the iPad and fused it into `G`.

**Field test and evaluation**
- Organised and ran the four-person field test.
- Pulled, repaired and aligned all recordings (crashed sessions, an unfinalized video, three microphones), carried the
  enrollments over and relabelled the sessions with fixed identities.
- Made the `G` labels; ran the identity, `G`, latency and energy analyses.

**Repository and report**
- Organised the repository; wrote `REPRODUCING.md`, the dataset downloader, the committed reference data and smoke tests,
  the model licence notices, this report and the slides.

### Joseph Seok

- Made the midterm checkpoint slides; updated the proposal and the README.
- Single-speaker study: the temporal-smoothing notebook and the drop-one-phone ablation notebook.
- Hallway study, notebook 07: speaker ID and clock-drift analysis, the blind listening quiz (157 clips) and the stratified
  scoring of pyannote against the hand labels.
- Notebook 08: the method of notebook 07 on the synthetic clips, scored with the study's metrics.
- The five slides on the hallway labels in the final presentation.

## 9. Reproducing the results

Full instructions: [REPRODUCING.md](REPRODUCING.md). Where each result comes from:

| Result | Code | Data |
|---|---|---|
| Part 1, one speaker | `investigations/feasibility/experiment/` | own recordings (not shared: faces and voices) |
| Part 1, hallway | `investigations/multispeaker/analysis/` notebooks 01-06 | own recording (not shared) |
| Part 1, hand labels; Part 2 cross-check | `investigations/multispeaker/analysis/` notebooks 07-08, `results/` | own recording (not shared); hand labels in `results/` |
| Part 1, simulation | `investigations/simulation/` | generated |
| Part 2, all tables | `investigations/synthetic-scenes/` notebooks 00-11 | AMI, SALSA, LibriSpeech via `get_data.py` |
| Part 3, parity checks | `chatterlive/ios/checks/` | committed reference data |
| Part 3, identities | `chatterlive/ios/checks/roster/`, `investigations/field-test/tools/` | field recording (not shared) |
| Part 3, `G` | `investigations/field-test/tools/eval_turn_g.py`, labels in `investigations/field-test/labels_g.json` | field recording (not shared) |
| Part 3, latency and energy | `investigations/field-test/tools/make_figures.py` | app logs from the field recording (not shared) |

## 10. References

1. Kawaguchi et al., "Turn taking-based conversation detection by using DOA estimation," Interspeech 2010.
2. F-formation detection survey, arXiv:2108.06181, 2021.
3. X. Alameda-Pineda et al., "SALSA: A novel dataset for multimodal group behavior analysis," IEEE TPAMI, 2016.
4. A. Plaquet and H. Bredin, "Powerset multi-class cross entropy loss for neural speaker diarization," Interspeech 2023;
   pyannote `speaker-diarization-community-1`.
5. C. Knapp and G. Carter, "The generalized correlation method for estimation of time delay," IEEE TASSP, 1976.
6. UWB tags for communication visualization and community structure estimation, arXiv:2510.06797, 2025.
7. R. Scheibler et al., "Pyroomacoustics: A Python package for audio room simulations and array processing algorithms," ICASSP 2018.
8. J. Carletta et al., "The AMI meeting corpus," MLMI 2005.
9. H. Wang et al., "WeSpeaker: A research and production oriented speaker embedding learning toolkit," ICASSP 2023.
10. A. Radford et al., "Robust speech recognition via large-scale weak supervision," ICML 2023.
11. V. Panayotov et al., "LibriSpeech: an ASR corpus based on public domain audio books," ICASSP 2015.

Model and data licences: AMI, LibriSpeech, pyannote community-1 and WeSpeaker are CC BY 4.0; SALSA is CC BY-NC-SA 3.0
(`chatterlive/ios/ChatterLive/Models/NOTICE.md`).

## Disclosure

We used an AI assistant (Claude, Anthropic) for parts of the coding, data analysis and writing. All design decisions,
experiments and results were checked by us.
