# Roster tracker check

`ChatterLive/RosterTracker.swift` gives a fixed number of people stable ids on the iPhone (the LiDAR sensor stands in
for a fixed set of tags). Each id has a floor position and an appearance model: the mean Vision feature print
(`VNGenerateImageFeaturePrintRequest`, revision 2) of the person's upper-body box. A lost person is re-identified by
appearance anywhere in view. Once the roster is full, no new id is ever created.

The tracker is plain Swift, so the app's own file is compiled into an offline replay of recorded sessions:

```sh
DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
xcrun swiftc -O -o extract_features extract_features.swift
xcrun swiftc -O -o run_roster main.swift ../../ChatterLive/RosterTracker.swift ../../ChatterLive/Cluster.swift
./extract_features <iphone session dir> <video.mov> features.jsonl   # feature print per recorded detection
./run_roster features.jsonl 4 roster.jsonl                            # ids per detection, per tick
python ../../../../investigations/field-test/tools/contact_sheet.py <iphone session dir> <video.mov> roster.jsonl sheet.jpg
```

Result on the 2026-12-06 four-person recording, checked by eye on contact sheets (crops of each id sampled evenly
over time):
- every take ends with exactly ids 1-4;
- the 10-minute take with walking, leaning and back views: 2 wrong crops out of 56;
- the old tracker gave one person two ids after they left and re-entered; the roster tracker keeps one.

Known limit: appearance only. A person seen first from the back and then from the front can miss re-identification;
if this happens before the roster is full, they get a second id and a later newcomer takes their old one. Enroll
after everyone has been in view for a few seconds; the iPhone's "reset IDs" button starts the roster over.
