// iPhone side of a recording session (started and stopped by the hub's Record button over the link).
// Everything is written into Documents/session_<id>/ on the iPhone:
//   video.mov        camera frames, HEVC ~12 Mbit/s, ~30 fps, native sensor orientation (landscape right);
//                    presentation time = ARKit frame timestamp - video_t0 (see camera.json)
//   depth.bin        LiDAR sceneDepth + confidence at ~10 Hz, raw Float32 / UInt8 maps, each deflate-compressed
//                    (Python: zlib.decompress(blob, -15)); depth_index.jsonl gives time, size and byte offsets
//   pose.jsonl       camera pose (4x4, column major) + intrinsics + tracking state per video frame
//   tracks.jsonl     5 Hz tracker output: Vision boxes, torso depth, floor points, tracked people
//   audio_sensor.wav iPhone microphone, 16 kHz mono (+ .json with the start on the host clock)
//   camera.json, events.jsonl, meta.json
// All times are on the iPhone's clock (CACurrentMediaTime base == ARFrame.timestamp). Nothing leaves the phone.
import ARKit
import AVFoundation
import Compression
import UIKit

final class RawRecorder {
    private let q = DispatchQueue(label: "raw-write")
    private let lock = NSLock()
    private var active = false
    private var backlog = 0
    private var dir: URL?

    // touched on the ARKit queue
    private var lastVideo = -1.0, lastDepth = -1.0

    // touched on q
    private var writer: AVAssetWriter?
    private var vin: AVAssetWriterInput?
    private var adaptor: AVAssetWriterInputPixelBufferAdaptor?
    private var videoT0: Double?
    private var depthFile: FileHandle?, depthIndex: FileHandle?, poseLog: FileHandle?, tracksLog: FileHandle?, eventLog: FileHandle?
    private var depthOffset: UInt64 = 0
    private(set) var counts = (video: 0, depth: 0, dropped: 0, videoDropped: 0)

    var isActive: Bool { lock.lock(); defer { lock.unlock() }; return active }

    func start(dir: URL) {
        q.sync {
            self.dir = dir
            func open(_ n: String) -> FileHandle? {
                let u = dir.appendingPathComponent(n)
                FileManager.default.createFile(atPath: u.path, contents: nil)
                return try? FileHandle(forWritingTo: u)
            }
            depthFile = open("depth.bin"); depthIndex = open("depth_index.jsonl"); poseLog = open("pose.jsonl")
            tracksLog = open("tracks.jsonl"); eventLog = open("events.jsonl")
            depthOffset = 0; writer = nil; vin = nil; adaptor = nil; videoT0 = nil
            counts = (0, 0, 0, 0)
            var sys = utsname(); uname(&sys)
            let machine = withUnsafeBytes(of: &sys.machine) { String(cString: $0.bindMemory(to: CChar.self).baseAddress!) }
            let meta: [String: Any] = ["device": machine, "os": UIDevice.current.systemVersion,
                                       "wall_start": ISO8601DateFormatter().string(from: Date()), "host_start": CACurrentMediaTime(),
                                       "video": "video.mov HEVC ~30 fps", "depth": "depth.bin, zlib raw deflate per map, see depth_index.jsonl",
                                       "clock": "CACurrentMediaTime == ARFrame.timestamp base"]
            if let d = try? JSONSerialization.data(withJSONObject: meta, options: [.prettyPrinted]) {
                try? d.write(to: dir.appendingPathComponent("meta.json"))
            }
            lastVideo = -1; lastDepth = -1
        }
        lock.lock(); active = true; backlog = 0; lock.unlock()
        event("start", [:])
    }

    func event(_ kind: String, _ extra: [String: Any]) {
        var d = extra; d["kind"] = kind; d["host"] = CACurrentMediaTime()
        q.async {
            guard let h = self.eventLog, let data = try? JSONSerialization.data(withJSONObject: d) else { return }
            h.write(data); h.write("\n".data(using: .utf8)!)
        }
    }

    /// Every ARKit frame (ARKit queue). Cheap: copies the depth maps, hands the rest to the writer queue.
    func feed(_ f: ARFrame) {
        lock.lock()
        let on = active
        let busy = backlog > 8
        if on && !busy { backlog += 1 }
        lock.unlock()
        guard on else { return }
        if busy { counts.dropped += 1; return }

        let ts = f.timestamp
        var depth: (Data, Data, Int, Int)? = nil
        if ts - lastDepth >= 0.1, let sd = f.sceneDepth {
            lastDepth = ts
            let d = copyMap(sd.depthMap, bytesPerPixel: 4)
            let c = sd.confidenceMap.map { copyMap($0, bytesPerPixel: 1) } ?? Data()
            depth = (d, c, CVPixelBufferGetWidth(sd.depthMap), CVPixelBufferGetHeight(sd.depthMap))
        }
        let doVideo = ts - lastVideo >= 1.0 / 31.0
        if doVideo { lastVideo = ts }
        let pb = doVideo ? f.capturedImage : nil
        let T = f.camera.transform, K = f.camera.intrinsics, res = f.camera.imageResolution
        let tracking: String
        switch f.camera.trackingState {
        case .normal: tracking = "normal"
        case .limited(let r): tracking = "limited:\(r)"
        case .notAvailable: tracking = "none"
        }

        q.async {
            defer { self.lock.lock(); self.backlog -= 1; self.lock.unlock() }
            if let pb = pb { self.video(pb, ts, T, K, res, tracking, depth.map { ($0.2, $0.3) }) }
            if let (d, c, w, h) = depth { self.depth(ts, d, c, w, h) }
        }
    }

    /// 5 Hz tracker output (ARKit queue).
    func logTick(_ t: Double, dets: [[String: Any]], tracks: [Person]) {
        guard isActive else { return }
        let ps: [[String: Any]] = tracks.map { ["id": $0.id, "x": $0.floor.x, "z": $0.floor.y, "right": $0.local.x, "fwd": $0.local.y, "vis": $0.visible] }
        let d: [String: Any] = ["t": t, "dets": dets, "people": ps]
        q.async {
            guard let h = self.tracksLog, let data = try? JSONSerialization.data(withJSONObject: d) else { return }
            h.write(data); h.write("\n".data(using: .utf8)!)
        }
    }

    func stop(done: @escaping () -> Void) {
        lock.lock(); active = false; lock.unlock()
        event("stop", ["video_frames": counts.video, "depth_frames": counts.depth, "dropped_busy": counts.dropped, "video_dropped_encoder": counts.videoDropped])
        q.async {
            let finish = {
                for h in [self.depthFile, self.depthIndex, self.poseLog, self.tracksLog, self.eventLog] { try? h?.close() }
                self.depthFile = nil; self.depthIndex = nil; self.poseLog = nil; self.tracksLog = nil; self.eventLog = nil
                DispatchQueue.main.async(execute: done)
            }
            if let w = self.writer, let v = self.vin {
                v.markAsFinished()
                w.finishWriting { self.q.async { self.writer = nil; finish() } }
            } else { finish() }
        }
    }

    // MARK: writer queue

    private func video(_ pb: CVPixelBuffer, _ ts: Double, _ T: simd_float4x4, _ K: simd_float3x3, _ res: CGSize,
                       _ tracking: String, _ depthRes: (Int, Int)?) {
        if writer == nil, videoT0 == nil, let dir = dir {
            videoT0 = ts
            let settings: [String: Any] = [
                AVVideoCodecKey: AVVideoCodecType.hevc,
                AVVideoWidthKey: CVPixelBufferGetWidth(pb), AVVideoHeightKey: CVPixelBufferGetHeight(pb),
                AVVideoCompressionPropertiesKey: [AVVideoAverageBitRateKey: 12_000_000, AVVideoExpectedSourceFrameRateKey: 30,
                                                  AVVideoMaxKeyFrameIntervalKey: 30]]
            let url = dir.appendingPathComponent("video.mov")
            if let w = try? AVAssetWriter(url: url, fileType: .mov) {
                let input = AVAssetWriterInput(mediaType: .video, outputSettings: settings)
                input.expectsMediaDataInRealTime = true
                // the adaptor must exist before writing starts (otherwise AVFoundation raises an exception)
                let ad = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: input, sourcePixelBufferAttributes: nil)
                if w.canAdd(input) {
                    w.add(input)
                    if w.startWriting() { w.startSession(atSourceTime: .zero); writer = w; vin = input; adaptor = ad }
                }
            }
            let cam: [String: Any] = [
                "video_t0": ts, "host_at_first_frame": CACurrentMediaTime(),
                "image_width": CVPixelBufferGetWidth(pb), "image_height": CVPixelBufferGetHeight(pb),
                "pixel_format": CVPixelBufferGetPixelFormatType(pb),
                "intrinsics_row_major_fx_0_cx_0_fy_cy_0_0_1": [K[0][0], K[1][0], K[2][0], K[0][1], K[1][1], K[2][1], K[0][2], K[1][2], K[2][2]],
                "intrinsics_image_resolution": [res.width, res.height],
                "depth_width": depthRes?.0 ?? 0, "depth_height": depthRes?.1 ?? 0,
                "pose_convention": "ARKit camera transform, column major; camera looks along -z, y up",
                "writer_started": writer != nil]
            if let d = try? JSONSerialization.data(withJSONObject: cam, options: [.prettyPrinted]) { try? d.write(to: dir.appendingPathComponent("camera.json")) }
        }
        if let v = vin, let a = adaptor, let t0 = videoT0 {
            if v.isReadyForMoreMediaData, writer?.status == .writing {
                if a.append(pb, withPresentationTime: CMTime(seconds: ts - t0, preferredTimescale: 1000)) { counts.video += 1 } else { counts.videoDropped += 1 }
            } else { counts.videoDropped += 1 }
        }
        let m: [Float] = (0..<4).flatMap { c in (0..<4).map { r in T[c][r] } }
        let line: [String: Any] = ["t": ts, "T": m, "tracking": tracking]
        if let h = poseLog, let d = try? JSONSerialization.data(withJSONObject: line) { h.write(d); h.write("\n".data(using: .utf8)!) }
    }

    private func depth(_ ts: Double, _ d: Data, _ c: Data, _ w: Int, _ h: Int) {
        let dz = deflate(d), cz = deflate(c)
        depthFile?.write(dz); depthFile?.write(cz)
        let line: [String: Any] = ["t": ts, "w": w, "h": h, "offset": depthOffset, "depth_bytes": dz.count, "conf_bytes": cz.count,
                                   "depth_raw_bytes": d.count, "conf_raw_bytes": c.count, "depth_dtype": "float32", "conf_dtype": "uint8"]
        depthOffset += UInt64(dz.count + cz.count)
        if let hh = depthIndex, let data = try? JSONSerialization.data(withJSONObject: line) { hh.write(data); hh.write("\n".data(using: .utf8)!) }
        counts.depth += 1
    }

    private func copyMap(_ pb: CVPixelBuffer, bytesPerPixel: Int) -> Data {
        CVPixelBufferLockBaseAddress(pb, .readOnly); defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        let w = CVPixelBufferGetWidth(pb), h = CVPixelBufferGetHeight(pb), bpr = CVPixelBufferGetBytesPerRow(pb)
        guard let base = CVPixelBufferGetBaseAddress(pb) else { return Data() }
        var out = Data(capacity: w * h * bytesPerPixel)
        for y in 0..<h { out.append(Data(bytes: base.advanced(by: y * bpr), count: w * bytesPerPixel)) }
        return out
    }

    private func deflate(_ d: Data) -> Data {
        if d.isEmpty { return d }
        var out = Data(count: d.count + 1024)
        let n = d.withUnsafeBytes { s in out.withUnsafeMutableBytes { o in
            compression_encode_buffer(o.bindMemory(to: UInt8.self).baseAddress!, o.count, s.bindMemory(to: UInt8.self).baseAddress!, s.count, nil, COMPRESSION_ZLIB) } }
        return n > 0 ? out.prefix(n) : d
    }
}

/// The iPhone's recording session: commanded by the hub (rec_start / rec_stop / mark), owns the raw recorder and the mic.
final class SensorSession: ObservableObject {
    @Published var recording = false
    @Published var info = "not recording"
    let raw = RawRecorder()
    let audio = SessionRecorder()
    private let mic = Mic()
    private var dir: URL?
    private var startHost = 0.0
    private var timer: Timer?
    var sendStatus: ((String) -> Void)?

    func begin(_ id: String) {
        guard !recording else { return }
        UIDevice.current.isBatteryMonitoringEnabled = true
        let d = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0].appendingPathComponent("session_\(id)")
        try? FileManager.default.createDirectory(at: d, withIntermediateDirectories: true)
        dir = d; startHost = CACurrentMediaTime()
        raw.start(dir: d)
        audio.start(in: d, name: "audio_sensor.wav")
        AVAudioApplication.requestRecordPermission { ok in
            DispatchQueue.main.async {
                guard ok else { self.raw.event("mic_denied", [:]); return }
                self.mic.onSamples = { [weak self] s in self?.audio.append(s) }
                do { try self.mic.start() } catch { self.raw.event("mic_failed", ["error": "\(error)"]) }
            }
        }
        recording = true; info = "recording"
        timer = Timer.scheduledTimer(withTimeInterval: 1, repeats: true) { [weak self] _ in self?.tick() }
    }

    func end() {
        guard recording else { return }
        timer?.invalidate(); timer = nil
        mic.stop(); audio.stop()
        info = "saving…"; sendStatus?("saving")
        raw.stop { self.recording = false; self.info = "saved"; self.sendStatus?("saved") }
    }

    func mark(_ s: String) { raw.event("mark", ["label": s]) }

    /// Hub asked for this session's files (Export): manifest first, then the files one by one, smallest first.
    /// `arg` is JSON {"id": session id, "have": {file name: bytes already on the hub}}; only missing or different files are sent.
    func sendSession(_ arg: String, _ link: Link) {
        if recording { link.sendManifest("busy"); return }
        guard let d = arg.data(using: .utf8), let o = try? JSONSerialization.jsonObject(with: d) as? [String: Any],
              let id = o["id"] as? String else { link.sendManifest("empty"); return }
        let have = (o["have"] as? [String: Any]) ?? [:]
        let fm = FileManager.default
        let dir = fm.urls(for: .documentDirectory, in: .userDomainMask)[0].appendingPathComponent("session_\(id)")
        let names = ((try? fm.contentsOfDirectory(atPath: dir.path)) ?? []).filter { !$0.hasPrefix(".") }
        let all = names.compactMap { n -> (String, Int)? in
            let sz = (try? fm.attributesOfItem(atPath: dir.appendingPathComponent(n).path)[.size] as? Int) ?? 0
            return sz > 0 ? (n, sz) : nil
        }.sorted { $0.1 < $1.1 }
        if all.isEmpty { link.sendManifest("empty"); return }
        let missing = all.filter { (have[$0.0] as? Int) != $0.1 }
        if missing.isEmpty { link.sendManifest("uptodate"); return }
        let items = missing
        let list = items.map { ["n": $0.0, "b": $0.1] as [String: Any] }
        let json = (try? JSONSerialization.data(withJSONObject: list)).flatMap { String(data: $0, encoding: .utf8) } ?? "[]"
        link.sendManifest(json)
        func next(_ i: Int) {
            guard i < items.count else { return }
            link.sendFile(dir.appendingPathComponent(items[i].0), name: "\(id)/\(items[i].0)") { _ in next(i + 1) }
        }
        next(0)
    }

    private func tick() {
        let free = (try? URL(fileURLWithPath: NSHomeDirectory()).resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey]))?
            .volumeAvailableCapacityForImportantUsage ?? 0
        let c = raw.counts
        let dev = UIDevice.current, th = ProcessInfo.processInfo.thermalState.rawValue
        let s = String(format: "rec %.0f s · video %d · depth %d · dropped %d/%d · audio %.0f s · %.1f GB free · bat %.0f%% · thermal %d",
                       CACurrentMediaTime() - startHost, c.video, c.depth, c.dropped, c.videoDropped, audio.seconds, Double(free) / 1e9,
                       max(0, dev.batteryLevel) * 100, th)
        if Int(CACurrentMediaTime() - startHost) % 10 == 0 {
            raw.event("power", ["battery": dev.batteryLevel, "state": dev.batteryState.rawValue, "thermal": th,
                                "low_power": ProcessInfo.processInfo.isLowPowerModeEnabled, "free_gb": Double(free) / 1e9])
        }
        info = s; sendStatus?(s)
    }
}
