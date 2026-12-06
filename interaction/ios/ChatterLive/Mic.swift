// Microphone -> 16 kHz mono float samples. Measurement mode: no automatic gain or voice processing, so the level and
// spectrum stay comparable over the session (and with the enrollment samples).
import AVFoundation

final class Mic {
    private let engine = AVAudioEngine()
    private var converter: AVAudioConverter?
    private let out = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 16000, channels: 1, interleaved: false)!
    var onSamples: (([Float]) -> Void)?
    private(set) var level: Float = -100            // dBFS of the last buffer

    func start() throws {
        let s = AVAudioSession.sharedInstance()
        // playAndRecord (not record) so the hub can play an enrollment back for debugging.
        try s.setCategory(.playAndRecord, mode: .measurement, options: [.defaultToSpeaker])
        try s.setActive(true)
        let input = engine.inputNode
        let inFmt = input.outputFormat(forBus: 0)
        converter = AVAudioConverter(from: inFmt, to: out)
        input.installTap(onBus: 0, bufferSize: 4096, format: inFmt) { [weak self] buf, _ in self?.handle(buf) }
        try engine.start()
    }

    func stop() { engine.inputNode.removeTap(onBus: 0); engine.stop() }

    private func handle(_ buf: AVAudioPCMBuffer) {
        guard let conv = converter else { return }
        let cap = AVAudioFrameCount(Double(buf.frameLength) * 16000 / buf.format.sampleRate) + 64
        guard let o = AVAudioPCMBuffer(pcmFormat: out, frameCapacity: cap) else { return }
        var fed = false
        var err: NSError?
        conv.convert(to: o, error: &err) { _, status in
            if fed { status.pointee = .noDataNow; return nil }
            fed = true; status.pointee = .haveData; return buf
        }
        guard err == nil, let p = o.floatChannelData?[0], o.frameLength > 0 else { return }
        let s = Array(UnsafeBufferPointer(start: p, count: Int(o.frameLength)))
        var e: Float = 0
        for v in s { e += v * v }
        level = 10 * log10(e / Float(s.count) + 1e-12)
        onSamples?(s)
    }
}
