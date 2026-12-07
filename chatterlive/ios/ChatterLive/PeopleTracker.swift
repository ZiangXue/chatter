// People positions on the floor from the camera + LiDAR (ARKit).
// Vision finds upper bodies in the camera image; the LiDAR depth inside each box gives a 3D point;
// ARKit's world frame is metric and gravity aligned (y up), so (x, z) is the position on the floor.
// No calibration. Identities come from RosterTracker: a fixed number of people keep their ids (appearance re-identification
// with Vision feature prints), so a person who leaves the view and comes back is not a new person. Outside a recording session only floor positions are published and logged; during a session the
// raw frames, LiDAR depth and tracker detections are also written by RawRecorder.
import ARKit
import Foundation
import Vision
import simd

struct Detection {
    var box: CGRect          // normalized view rect (top-left origin) for drawing
    var depth: Float?        // metres along the camera axis, nil if LiDAR had no valid return
}

struct Person: Identifiable {
    let id: Int
    var floor: SIMD2<Float>  // world (x, z), metres
    var local: SIMD2<Float>  // relative to the iPad: (right, forward), metres
    var lastSeen: TimeInterval
    var visible: Bool
}

final class PeopleTracker: NSObject, ObservableObject, ARSessionDelegate {
    @Published var people: [Person] = []
    @Published var detections: [Detection] = []
    @Published var status = "starting"
    @Published var rate: Double = 0
    @Published var fovDeg: Float = 0                     // horizontal field of view of the camera / LiDAR depth, from the intrinsics

    let session = ARSession()
    var raw: RawRecorder?                                // set by the sensor session
    var onUpdate: (([Person]) -> Void)?                 // called at 5 Hz on the tracker queue (sensor -> hub link)
    var viewportSize = CGSize(width: 1, height: 1)    // set by the camera view

    private let queue = DispatchQueue(label: "tracker")
    private var lastRun: TimeInterval = 0
    private var tracks: [Person] = []
    private let period: TimeInterval = 0.2             // 5 Hz
    private let holdS: TimeInterval = 4                 // publish a person not seen for up to this long (greyed out)
    @Published var rosterSize: Int = UserDefaults.standard.object(forKey: "rosterSize") as? Int ?? 4
    private lazy var roster: RosterTracker = {
        let r = RosterTracker(size: rosterSize)
        r.onEvent = { [weak self] k, info in self?.raw?.event(k, info) }
        return r
    }()
    private var log: FileHandle?
    private var t0: TimeInterval?

    /// Set the number of people and forget all identities (they are handed out again from id 1).
    func resetRoster(size: Int) {
        let n = max(1, min(8, size))
        rosterSize = n; UserDefaults.standard.set(n, forKey: "rosterSize")
        queue.async { self.roster.reset(size: n); self.tracks = []; self.raw?.event("roster_reset", ["size": n]) }
    }

    func start() {
        guard ARWorldTrackingConfiguration.supportsFrameSemantics(.sceneDepth) else {
            status = "This device has no LiDAR depth"; return
        }
        let c = ARWorldTrackingConfiguration()
        c.frameSemantics = [.sceneDepth]
        c.planeDetection = [.horizontal]
        session.delegate = self
        session.delegateQueue = queue
        session.run(c)
        openLog()
    }

    // MARK: ARSessionDelegate

    func session(_ session: ARSession, didUpdate frame: ARFrame) {
        let t = frame.timestamp
        raw?.feed(frame)
        guard t - lastRun >= period else { return }
        let dt = t - lastRun; lastRun = t
        if t0 == nil {
            t0 = t
            let h = 2 * atan(Float(frame.camera.imageResolution.width) / (2 * frame.camera.intrinsics[0][0])) * 180 / .pi
            DispatchQueue.main.async { self.fovDeg = h }
        }

        let tracking: String
        switch frame.camera.trackingState {
        case .normal: tracking = "tracking ok"
        case .limited(let r): tracking = "tracking limited (\(r))"
        case .notAvailable: tracking = "tracking not available"
        }
        let floors = frame.anchors.compactMap { $0 as? ARPlaneAnchor }.filter { $0.classification == .floor }.count

        let req = VNDetectHumanRectanglesRequest()
        req.upperBodyOnly = true
        let handler = VNImageRequestHandler(cvPixelBuffer: frame.capturedImage, orientation: .up)
        try? handler.perform([req])
        let obs = (req.results ?? []).filter { $0.confidence > 0.5 }

        let disp = frame.displayTransform(for: .landscapeRight, viewportSize: viewportSize)
        var dets: [Detection] = []
        var rdets: [RosterDet] = []
        var rdetIndex: [Int] = []                                    // rawDets index of each roster detection
        var rawDets: [[String: Any]] = []
        // appearance: one Vision feature print per upper-body box (same request as checks/roster/extract_features.swift)
        let fps = obs.map { o -> VNGenerateImageFeaturePrintRequest in
            let r = VNGenerateImageFeaturePrintRequest()
            r.revision = VNGenerateImageFeaturePrintRequestRevision2
            r.regionOfInterest = o.boundingBox.intersection(CGRect(x: 0, y: 0, width: 1, height: 1))
            return r
        }
        try? handler.perform(fps)
        for (k, o) in obs.enumerated() {
            let b = o.boundingBox                                    // normalized, bottom-left origin
            let r = CGRect(x: b.minX, y: 1 - b.maxY, width: b.width, height: b.height)   // top-left origin
            // torso region of the upper-body box: middle 40 % wide, 25-60 % down
            let s = CGRect(x: r.minX + 0.3 * r.width, y: r.minY + 0.25 * r.height, width: 0.4 * r.width, height: 0.35 * r.height)
            let d = medianDepth(frame, s)
            dets.append(Detection(box: r.applying(disp), depth: d))
            var rd: [String: Any] = ["box": [r.minX, r.minY, r.width, r.height], "torso": [s.minX, s.minY, s.width, s.height],
                                     "conf": o.confidence]
            if let d = d {
                let fp = floorPoint(frame, CGPoint(x: s.midX, y: s.midY), d)
                rd["depth"] = d; rd["x"] = fp.x; rd["z"] = fp.y
                let feat = (fps[k].results?.first as? VNFeaturePrintObservation).map { f in
                    f.data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
                }
                rdets.append(RosterDet(floor: fp, feat: feat, box: SIMD4(Float(r.minX), Float(r.minY), Float(r.width), Float(r.height))))
                rdetIndex.append(rawDets.count)
            }
            rawDets.append(rd)
        }

        // camera pose on the floor, for the iPad-relative view
        let T = frame.camera.transform
        let cam = SIMD2<Float>(T.columns.3.x, T.columns.3.z)
        let fwd = simd_normalize(SIMD2<Float>(-T.columns.2.x, -T.columns.2.z))
        let right = simd_normalize(SIMD2<Float>(T.columns.0.x, T.columns.0.z))

        let ids = roster.update(rdets, t)
        for (k, i) in rdetIndex.enumerated() { rawDets[i]["id"] = ids[k] ?? -1 }
        tracks = roster.people.filter { t - $0.lastSeen <= holdS }.map {
            Person(id: $0.id, floor: $0.floor, local: .zero, lastSeen: $0.lastSeen, visible: $0.visible)
        }
        for i in tracks.indices {
            let v = tracks[i].floor - cam
            tracks[i].local = SIMD2(simd_dot(v, right), simd_dot(v, fwd))
        }
        writeLog(t - (t0 ?? t))

        let snapshot = tracks
        raw?.logTick(t, dets: rawDets, tracks: snapshot)
        onUpdate?(snapshot)
        let st = "\(tracking) · floor planes \(floors) · \(obs.count) bodies, \(rdets.count) with depth · roster \(roster.people.count)/\(roster.size)"
        DispatchQueue.main.async {
            self.people = snapshot; self.detections = dets; self.status = st
            self.rate = dt > 0 ? 1 / dt : 0
        }
    }

    // MARK: geometry

    /// Median LiDAR depth inside a normalized image rect (top-left origin), medium/high confidence only.
    private func medianDepth(_ frame: ARFrame, _ r: CGRect) -> Float? {
        guard let sd = frame.sceneDepth else { return nil }
        let dm = sd.depthMap
        CVPixelBufferLockBaseAddress(dm, .readOnly); defer { CVPixelBufferUnlockBaseAddress(dm, .readOnly) }
        let W = CVPixelBufferGetWidth(dm), H = CVPixelBufferGetHeight(dm)
        let rowD = CVPixelBufferGetBytesPerRow(dm)
        guard let baseD = CVPixelBufferGetBaseAddress(dm) else { return nil }
        var baseC: UnsafeMutableRawPointer? = nil
        var rowC = 0
        if let cm = sd.confidenceMap {
            CVPixelBufferLockBaseAddress(cm, .readOnly)
            baseC = CVPixelBufferGetBaseAddress(cm); rowC = CVPixelBufferGetBytesPerRow(cm)
        }
        defer { if let cm = sd.confidenceMap { CVPixelBufferUnlockBaseAddress(cm, .readOnly) } }

        let x0 = max(0, Int(r.minX * CGFloat(W))), x1 = min(W - 1, Int(r.maxX * CGFloat(W)))
        let y0 = max(0, Int(r.minY * CGFloat(H))), y1 = min(H - 1, Int(r.maxY * CGFloat(H)))
        guard x1 >= x0, y1 >= y0 else { return nil }
        var vals: [Float] = []
        for y in y0...y1 {
            let rowPtr = baseD.advanced(by: y * rowD).assumingMemoryBound(to: Float32.self)
            for x in x0...x1 {
                if let bc = baseC {
                    let c = bc.advanced(by: y * rowC).assumingMemoryBound(to: UInt8.self)[x]
                    if c < 1 { continue }                          // ARConfidenceLevel.low
                }
                let v = rowPtr[x]
                if v.isFinite && v > 0.2 { vals.append(v) }
            }
        }
        guard vals.count >= 3 else { return nil }
        vals.sort()
        return vals[vals.count / 2]
    }

    /// Unproject a normalized image point at depth d to the world, keep (x, z).
    private func floorPoint(_ frame: ARFrame, _ p: CGPoint, _ d: Float) -> SIMD2<Float> {
        let K = frame.camera.intrinsics
        let res = frame.camera.imageResolution
        let px = Float(p.x) * Float(res.width), py = Float(p.y) * Float(res.height)
        let x = (px - K[2][0]) / K[0][0] * d
        let y = -(py - K[2][1]) / K[1][1] * d
        let w = frame.camera.transform * SIMD4<Float>(x, y, -d, 1)
        return SIMD2(w.x, w.z)
    }

    // MARK: log (Documents/positions_*.jsonl, floor positions only)

    private func openLog() {
        let dir = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        let f = DateFormatter(); f.dateFormat = "yyyyMMdd_HHmmss"
        let url = dir.appendingPathComponent("positions_\(f.string(from: Date())).jsonl")
        FileManager.default.createFile(atPath: url.path, contents: nil)
        log = try? FileHandle(forWritingTo: url)
    }

    private func writeLog(_ t: TimeInterval) {
        guard let log = log else { return }
        let ps = tracks.map { "{\"id\":\($0.id),\"x\":\(String(format: "%.3f", $0.floor.x)),\"z\":\(String(format: "%.3f", $0.floor.y)),\"right\":\(String(format: "%.3f", $0.local.x)),\"fwd\":\(String(format: "%.3f", $0.local.y)),\"vis\":\($0.visible)}" }
        let line = "{\"t\":\(String(format: "%.2f", t)),\"people\":[\(ps.joined(separator: ","))]}\n"
        log.write(line.data(using: .utf8)!)
    }
}
