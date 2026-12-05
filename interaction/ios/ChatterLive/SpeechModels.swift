// The two networks of the pipeline in Core ML (converted by convert_models.py, identical to PyTorch on the Mac):
//   segmentation: 10 s window -> 589 frames x 3 local speakers (powerset argmax mapped to multilabel, as pyannote)
//   embedding:    WeSpeaker ResNet34 on our Kaldi fbank -> 256-d unit vector
import CoreML
import Foundation

final class SpeechModels {
    static let fs = 16000
    static let win = 160000
    let seg: MLModel
    let emb: MLModel
    let powerset: [[Int]]
    private let fbank = Fbank()

    /// dir: folder holding Segmentation.mlmodelc, WeSpeaker.mlmodelc and powerset.json (default: the app bundle).
    init(dir: URL? = nil, units: MLComputeUnits = .cpuAndGPU) throws {
        let base = dir ?? Bundle.main.resourceURL!
        let cfg = MLModelConfiguration(); cfg.computeUnits = units
        seg = try MLModel(contentsOf: base.appendingPathComponent("Segmentation.mlmodelc"), configuration: cfg)
        emb = try MLModel(contentsOf: base.appendingPathComponent("WeSpeaker.mlmodelc"), configuration: cfg)
        let d = try Data(contentsOf: base.appendingPathComponent("powerset.json"))
        powerset = try JSONDecoder().decode([[Int]].self, from: d)
    }

    /// w: exactly 160000 samples. Returns 589 frames x 3 booleans.
    func segment(_ w: [Float]) -> [[Bool]] {
        precondition(w.count == SpeechModels.win)
        let a = try! MLMultiArray(shape: [1, 1, NSNumber(value: SpeechModels.win)], dataType: .float32)
        let p = a.dataPointer.bindMemory(to: Float.self, capacity: w.count)
        w.withUnsafeBufferPointer { p.update(from: $0.baseAddress!, count: w.count) }
        let out = try! seg.prediction(from: try! MLDictionaryFeatureProvider(dictionary: ["waveform": a]))
        let y = out.featureValue(for: "logp")!.multiArrayValue!
        let F = y.shape[1].intValue, C = y.shape[2].intValue
        let s1 = y.strides[1].intValue, s2 = y.strides[2].intValue
        var res = [[Bool]](repeating: [false, false, false], count: F)
        withMultiArrayFloats(y) { v in
            for f in 0..<F {
                var best = -Float.infinity, k = 0
                for c in 0..<C { let x = v(f * s1 + c * s2); if x > best { best = x; k = c } }
                for s in 0..<3 { res[f][s] = powerset[k][s] == 1 }
            }
        }
        return res
    }

    /// Unit-norm embedding, or nil if the audio is too short (< 10 fbank frames, about 0.11 s).
    func embed(_ w: [Float]) -> [Float]? {
        var x = w
        if x.count > 60 * SpeechModels.fs { x = Array(x.suffix(60 * SpeechModels.fs - 400)) }
        let (f, T) = fbank.compute(x)
        guard T >= 10 else { return nil }
        let a = try! MLMultiArray(shape: [1, NSNumber(value: T), 80], dataType: .float32)
        let p = a.dataPointer.bindMemory(to: Float.self, capacity: f.count)
        f.withUnsafeBufferPointer { p.update(from: $0.baseAddress!, count: f.count) }
        let out = try! emb.prediction(from: try! MLDictionaryFeatureProvider(dictionary: ["fbank": a]))
        let y = out.featureValue(for: "embedding")!.multiArrayValue!
        let n = y.shape.last!.intValue, st = y.strides.last!.intValue
        var e = [Float](repeating: 0, count: n)
        withMultiArrayFloats(y) { v in for i in 0..<n { e[i] = v(i * st) } }
        return Vec.unit(e)
    }
}

/// Read an MLMultiArray of float32 or float16 by flat (strided) index.
private func withMultiArrayFloats(_ a: MLMultiArray, _ body: ((Int) -> Float) -> Void) {
    switch a.dataType {
    case .float32:
        let p = a.dataPointer.bindMemory(to: Float.self, capacity: a.count)
        body { p[$0] }
    case .float16:
        let p = a.dataPointer.bindMemory(to: Float16.self, capacity: a.count)
        body { Float(p[$0]) }
    default:
        body { a[$0].floatValue }
    }
}
