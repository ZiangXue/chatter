// Replay a recorded hub session through Engine.swift on the Mac, like the iPad's playback mode: the session's enrollment
// clips are enrolled at t = 0 (in index order), then the hub audio is stepped once per second.
// Usage: <bin> <models dir with .mlmodelc + powerset.json + turn_g.json> <session dir> <out.json> [gain]
// Also runs TurnTaking.swift after every step and writes P(same conversation | audio) for every enrolled pair.
// Output: {"names", "segs": [[voice, a, b]], "psegs": [[person index, a, b]], "ms_step": [...]} in hub WAV seconds.
import Foundation
let a = CommandLine.arguments
let models = URL(fileURLWithPath: a[1]), dir = URL(fileURLWithPath: a[2]), out = URL(fileURLWithPath: a[3])
func wav(_ u: URL) -> [Float] {
    let d = try! Data(contentsOf: u)
    return d.withUnsafeBytes { raw in let p = raw.bindMemory(to: Int16.self); return (22..<p.count).map { Float(Int16(littleEndian: p[$0])) / 32768 } }
}
let gain = a.count > 4 ? Float(a[4])! : 1                       // optional linear gain on all audio (default 1 = as recorded)
let eng = Engine(models: try! SpeechModels(dir: models))
var names: [String] = []
var clips: [(Int, String, String)] = []
for line in try! String(contentsOf: dir.appendingPathComponent("events.jsonl"), encoding: .utf8).split(separator: "\n") {
    guard let o = try? JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any], o["kind"] as? String == "enroll_clip",
          let i = o["index"] as? Int, let f = o["file"] as? String else { continue }
    if !clips.contains(where: { $0.0 == i }) { clips.append((i, o["name"] as? String ?? f, f)) }
}
for (i, name, f) in clips.sorted(by: { $0.0 < $1.0 }) {
    let idx = eng.enrollAudio(name: name, audio: wav(dir.appendingPathComponent(f)).map { $0 * gain })
    print("enrolled", i, name, "->", idx as Any); names.append(name)
}
let x = wav(dir.appendingPathComponent("audio_hub.wav")).map { $0 * gain }
eng.push(x)
var segs: [[Double]] = [], psegs: [[Double]] = [], ms: [Double] = [], turn: [[Double]] = []
let tt = TurnTaking(model: TurnModel.load(models.appendingPathComponent("turn_g.json"))!)
let t0 = CFAbsoluteTimeGetCurrent()
for i in 1...(x.count / 16000) {
    let r = eng.stepTo(Double(i)); ms.append(r.msSeg + r.msEmb)
    segs += r.segs.map { [Double($0.who), $0.a, $0.b] }; psegs += r.psegs.map { [Double($0.who), $0.a, $0.b] }
    tt.add(r.psegs.map { (who: $0.who, a: $0.a, b: $0.b) })
    let R = tt.ratios(Array(names.indices), at: Double(i))
    for (p, row) in tt.last { for (q, y) in row where q > p { turn.append([Double(i), Double(p), Double(q), y, R[p]![q]!]) } }
}
print(String(format: "done in %.1f s for %.0f s of audio", CFAbsoluteTimeGetCurrent() - t0, Double(x.count) / 16000))
try! JSONSerialization.data(withJSONObject: ["names": names, "segs": segs, "psegs": psegs, "ms_step": ms, "gain": gain, "turn": turn]).write(to: out)
