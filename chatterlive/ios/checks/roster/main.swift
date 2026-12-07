// Offline replay of RosterTracker (the app's code, compiled in) over the features of a recorded session.
// usage: run_roster <features.jsonl from extract_features> <roster size> <out.jsonl>
// Output per tick: {"t", "ids": [id or -1 per detection, in the tracks.jsonl order], "people": [[id, x, z, visible]]}.
import Foundation
import simd

let a = CommandLine.arguments
let rows = (try! String(contentsOfFile: a[1], encoding: .utf8)).split(separator: "\n").map {
    try! JSONSerialization.jsonObject(with: Data($0.utf8)) as! [String: Any]
}
let tr = RosterTracker(size: Int(a[2])!)
var events: [String: Int] = [:]
tr.onEvent = { k, info in
    events[k, default: 0] += 1
    print(k, info.map { "\($0.key)=\($0.value)" }.sorted().joined(separator: " "))
}
FileManager.default.createFile(atPath: a[3], contents: nil)
let fh = FileHandle(forWritingAtPath: a[3])!
for r in rows {
    let t = r["t"] as! Double
    let raw = r["dets"] as! [[String: Any]]
    var idx: [Int] = []; var dets: [RosterDet] = []
    for (i, d) in raw.enumerated() {
        guard let x = d["x"] as? Double, let z = d["z"] as? Double else { continue }
        let f = (d["f"] as? [Double]).flatMap { $0.isEmpty ? nil : $0.map(Float.init) }
        let b = (d["box"] as! [Double]).map(Float.init)
        idx.append(i); dets.append(RosterDet(floor: SIMD2(Float(x), Float(z)), feat: f, box: SIMD4(b[0], b[1], b[2], b[3])))
    }
    let got = tr.update(dets, t)
    var ids = [Int](repeating: -1, count: raw.count)
    for (k, i) in idx.enumerated() { ids[i] = got[k] ?? -1 }
    let ps = tr.people.filter { t - $0.lastSeen <= 4 }.map { [$0.id, $0.floor.x, $0.floor.y, $0.visible] as [Any] }
    fh.write(try! JSONSerialization.data(withJSONObject: ["t": t, "ids": ids, "people": ps])); fh.write("\n".data(using: .utf8)!)
}
print("events", events)
