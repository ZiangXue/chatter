// Offline: Vision feature prints of every tracker detection in a recorded iPhone session, computed the same way the app
// does live (VNGenerateImageFeaturePrintRequest on the camera image, region of interest = the upper-body box).
// usage: extract_features <iphone session dir> <video file> <out.jsonl>
// Output: one line per tracker tick {"t", "dets": [{"x","z","box","f": [floats]}]} (detections without depth are kept with x/z null).
import AVFoundation
import Foundation
import Vision

let args = CommandLine.arguments
let dir = URL(fileURLWithPath: args[1]), video = URL(fileURLWithPath: args[2]), outURL = URL(fileURLWithPath: args[3])

func lines(_ u: URL) -> [[String: Any]] {
    (try! String(contentsOf: u, encoding: .utf8)).split(separator: "\n").compactMap {
        try? JSONSerialization.jsonObject(with: Data($0.utf8)) as? [String: Any]
    }
}
let ticks = lines(dir.appendingPathComponent("tracks.jsonl"))
let t0 = (lines(dir.appendingPathComponent("pose.jsonl")).first!["t"] as! Double)   // first video frame = first pose line

let asset = AVURLAsset(url: video)
let track = try! await asset.loadTracks(withMediaType: .video)[0]
let reader = try! AVAssetReader(asset: asset)
let out = AVAssetReaderTrackOutput(track: track, outputSettings: [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr8BiPlanarFullRange])
reader.add(out); reader.startReading()

FileManager.default.createFile(atPath: outURL.path, contents: nil)
let fh = try! FileHandle(forWritingTo: outURL)
var cur: CMSampleBuffer? = out.copyNextSampleBuffer()
var nxt: CMSampleBuffer? = out.copyNextSampleBuffer()
func pts(_ s: CMSampleBuffer?) -> Double { s.map { CMSampleBufferGetPresentationTimeStamp($0).seconds } ?? .infinity }
var n = 0
for tick in ticks {
    let t = tick["t"] as! Double, rel = t - t0
    while nxt != nil && abs(pts(nxt) - rel) <= abs(pts(cur) - rel) { cur = nxt; nxt = out.copyNextSampleBuffer() }
    guard let sb = cur, let pb = CMSampleBufferGetImageBuffer(sb) else { break }
    var dets: [[String: Any]] = []
    for d in (tick["dets"] as? [[String: Any]]) ?? [] {
        let b = d["box"] as! [Double]                                  // top-left origin, normalized
        let roi = CGRect(x: b[0], y: 1 - b[1] - b[3], width: b[2], height: b[3]).intersection(CGRect(x: 0, y: 0, width: 1, height: 1))
        let req = VNGenerateImageFeaturePrintRequest()
        req.revision = VNGenerateImageFeaturePrintRequestRevision2       // same as the app
        req.regionOfInterest = roi
        try? VNImageRequestHandler(cvPixelBuffer: pb, orientation: .up).perform([req])
        var f: [Float] = []
        if let o = req.results?.first as? VNFeaturePrintObservation {
            f = o.data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        }
        dets.append(["x": d["x"] ?? NSNull(), "z": d["z"] ?? NSNull(), "box": b, "conf": d["conf"] ?? 0,
                     "dt_frame": pts(sb) - rel, "f": f])
    }
    let line: [String: Any] = ["t": t, "dets": dets]
    fh.write(try! JSONSerialization.data(withJSONObject: line)); fh.write("\n".data(using: .utf8)!)
    n += 1
    if n % 500 == 0 { print(n, "ticks") }
}
print("done", n, "ticks; first frame t0", t0)
