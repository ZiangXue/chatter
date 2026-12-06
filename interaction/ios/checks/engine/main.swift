// Run Engine.swift on the recording written by run_python.py (same enrollment, hop 1 s) and write its outputs.
// Usage: <bin> <models dir with .mlmodelc + powerset.json> <ref dir> <name>
import Foundation
let a = CommandLine.arguments
let dir = URL(fileURLWithPath: a[1]), ref = a[2], name = a[3]
let raw = FileManager.default.contents(atPath: "\(ref)/engine_\(name).f32")!
let x: [Float] = raw.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
let py = try! JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: "\(ref)/engine_\(name)_py.json"))) as! [String: Any]
let E = (py["enroll"] as! [[Double]]).map { $0.map(Float.init) }
let eng = Engine(models: try! SpeechModels(dir: dir))
eng.setEnrollment(names: E.indices.map { String(UnicodeScalar(65 + $0)!) }, embeddings: E)
eng.push(x)
var segs: [[Double]] = [], psegs: [[Double]] = []
let t0 = CFAbsoluteTimeGetCurrent(); var seg = 0.0, emb = 0.0
for i in 1...(x.count / 16000) {
    let r = eng.stepTo(Double(i)); seg += r.msSeg; emb += r.msEmb
    segs += r.segs.map { [Double($0.who), $0.a, $0.b] }; psegs += r.psegs.map { [Double($0.who), $0.a, $0.b] }
}
print(String(format: "swift done in %.1f s (segmentation %.1f s, embeddings %.1f s) for %.0f s of audio", CFAbsoluteTimeGetCurrent() - t0, seg / 1000, emb / 1000, Double(x.count) / 16000))
try! JSONSerialization.data(withJSONObject: ["segs": segs, "psegs": psegs, "out_end": eng.outDone]).write(to: URL(fileURLWithPath: "\(ref)/engine_\(name)_swift.json"))
