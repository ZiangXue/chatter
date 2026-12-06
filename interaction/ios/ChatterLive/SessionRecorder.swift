// Audio file writer for session recordings: 16 kHz mono 16-bit WAV inside the session folder in Documents.
// Files stay on the device (pulled with devicectl, never committed to git). The sidecar `<name>.json` holds the host
// clock (CACurrentMediaTime, same base as the ARKit frame timestamps) at the first sample of the file.
import Foundation
import QuartzCore

final class SessionRecorder: ObservableObject {
    @Published private(set) var recording = false
    @Published private(set) var seconds = 0.0
    private(set) var file: String?
    private(set) var startHost = 0.0
    private var handle: FileHandle?
    private var url: URL?
    private var samples = 0
    private let lock = NSLock()

    @discardableResult
    func start(in dir: URL, name: String) -> Bool {
        lock.lock(); defer { lock.unlock() }
        guard handle == nil else { return false }
        let u = dir.appendingPathComponent(name)
        FileManager.default.createFile(atPath: u.path, contents: Data(header(0)))
        guard let h = try? FileHandle(forWritingTo: u) else { return false }
        h.seekToEndOfFile()
        handle = h; url = u; samples = 0; file = name; startHost = 0
        DispatchQueue.main.async { self.recording = true; self.seconds = 0 }
        return true
    }

    /// Any thread. The first call stamps the file start (now minus the duration of this chunk).
    func append(_ x: [Float]) {
        lock.lock(); defer { lock.unlock() }
        guard let h = handle, let u = url else { return }
        if samples == 0 {
            startHost = CACurrentMediaTime() - Double(x.count) / 16000
            let side = "{\"file\":\"\(u.lastPathComponent)\",\"start_host\":\(startHost),\"sample_rate\":16000}"
            try? side.write(to: u.appendingPathExtension("json"), atomically: true, encoding: .utf8)
        }
        var d = Data(capacity: x.count * 2)
        for v in x { withUnsafeBytes(of: Int16(max(-1, min(1, v)) * 32767).littleEndian) { d.append(contentsOf: $0) } }
        h.write(d)
        let before = samples / 16000
        samples += x.count
        if samples / 16000 != before { fixHeader(h); let s = Double(samples) / 16000; DispatchQueue.main.async { self.seconds = s } }
    }

    func stop() {
        lock.lock(); defer { lock.unlock() }
        guard let h = handle else { return }
        fixHeader(h); try? h.close(); handle = nil
        DispatchQueue.main.async { self.recording = false }
    }

    private func fixHeader(_ h: FileHandle) {
        let end = h.offsetInFile
        h.seek(toFileOffset: 0); h.write(Data(header(samples))); h.seek(toFileOffset: end)
    }

    private func header(_ n: Int) -> [UInt8] {
        var d = Data()
        func u32(_ v: UInt32) { withUnsafeBytes(of: v.littleEndian) { d.append(contentsOf: $0) } }
        func u16(_ v: UInt16) { withUnsafeBytes(of: v.littleEndian) { d.append(contentsOf: $0) } }
        d.append("RIFF".data(using: .ascii)!); u32(UInt32(36 + n * 2)); d.append("WAVE".data(using: .ascii)!)
        d.append("fmt ".data(using: .ascii)!); u32(16); u16(1); u16(1); u32(16000); u32(32000); u16(2); u16(16)
        d.append("data".data(using: .ascii)!); u32(UInt32(n * 2))
        return [UInt8](d)
    }
}
