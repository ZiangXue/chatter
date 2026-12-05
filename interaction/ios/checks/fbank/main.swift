// Mac check of Fbank.swift against PyTorch (reference written by convert_models.py to data/ios_ref/).
// Run: swiftc -O ChatterLive/Fbank.swift checks/fbank/main.swift -o /tmp/fbank_check && /tmp/fbank_check <ref dir>
import Foundation

func readF32(_ path: String) -> [Float] {
    let d = FileManager.default.contents(atPath: path)!
    return d.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
}

let dir = CommandLine.arguments[1]
let x = readF32(dir + "/fbank_in.f32"), ref = readF32(dir + "/fbank_out.f32")
let (f, T) = Fbank().compute(x)
var maxErr: Float = 0, sumErr: Float = 0
for i in 0..<min(f.count, ref.count) { let e = abs(f[i] - ref[i]); maxErr = max(maxErr, e); sumErr += e }
print("frames swift \(T) ref \(ref.count / 80); max abs err \(maxErr), mean abs err \(sumErr / Float(ref.count))")
