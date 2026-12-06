# Earlier investigations

Four studies that led to the final system in `../chatterlive/`. Each folder is self-contained (its own README, code and
notebooks); they reference each other only as siblings (`simulation` reads `../multispeaker`, `multispeaker` reuses
`../feasibility/tools` and its YOLO weights).

| Folder | Question | Setup | What it showed | Led to |
|---|---|---|---|---|
| [`feasibility/`](feasibility/) | Can a few separate phone microphones locate one speaker on the floor? | apartment, 3 phones, ceiling camera with a calibrated floor grid for ground truth, 3 recorded sessions, trained on two and tested on the third | median error 98 cm without audio, 60-62 cm with small learned models on the level balance between phones, 49 cm as a 50 cm zone classifier; time-delay (GCC-PHAT) localisation fails (183 cm) | single-microphone-per-device level cues carry position, but coarsely |
| [`multispeaker/`](multispeaker/) | With two people talking, what can the audio tell: who speaks, how many, where? | hallway, 25 min, 2 people, 4 devices, camera positions | the distance of the conversation along the hall is recoverable (midpoint 78 -> 49 cm; near/mid/far 0.60 balanced accuracy); left/right side and *who* is talking are not (chance level) | audio alone cannot tie a voice to a person: positions must come from another sensor |
| [`simulation/`](simulation/) | Does an acoustic model reproduce the hallway, and what happens with several groups? | pyroomacoustics twin of the hallway, calibrated on the real session, then random scenes of 1-6 people in 1-3 groups | the twin reproduces the real numbers (midpoint 50-53 cm vs 50 cm real); **with positions known**, the talking group is picked 85-87% of the time (chance 43%), in simulation only | final design: positions from a dedicated sensor, audio for who speaks and which group is talking |
| [`synthetic-scenes/`](synthetic-scenes/) | Given positions and one microphone, how well can we get who speaks (`S`) and who is with whom (`G`), and which pipeline should the system run? | synthetic 2- and 5-minute scenes of 6-8 people in 2-4 conversations (SALSA layouts, AMI turn-taking and voices), one microphone | positions give `G` (pair AUC 0.95); with oracle diarization and 5 s enrollment, speech goes to the right person (Q2 0.82-0.83); off-the-shelf diarization fails on concurrent conversations (DER 0.59); voice profiles built from the recording reach DER 0.50 | the two pipelines in ChatterLive (enrollment, and self-built voice profiles), ported to the iPad |

The raw recordings of `multispeaker/` (voices and faces) are not in git; see `../REPRODUCING.md` section 6.
