// Kaldi log-mel filterbank, as torchaudio.compliance.kaldi.fbank with the WeSpeaker settings used by pyannote:
// input x 32768, 25 ms frames (400) every 10 ms (160), snip_edges, no dither, DC offset removed, pre-emphasis 0.97,
// Hamming window (symmetric), zero padded to 512, power spectrum, 80 triangular mel bins 20 Hz - 8 kHz
// (mel = 1127 ln(1 + f / 700)), log with floor 1.19e-7; then the mean over frames is subtracted (pyannote's centering).
// Checked against PyTorch by fbank_check.swift.
import Accelerate
import Foundation

final class Fbank {
    static let bins = 80
    private let win = 400, hop = 160, nfft = 512
    private let window: [Float]
    private let mel: [[Float]]            // 80 x 257
    private let dft: vDSP_DFT_Setup

    init() {
        window = (0..<400).map { 0.54 - 0.46 * cos(2 * Float.pi * Float($0) / 399) }
        let fs: Float = 16000, nbins = 256
        let m = { (f: Float) -> Float in 1127 * log(1 + f / 700) }
        let lo = m(20), hi = m(fs / 2), delta = (hi - lo) / Float(Fbank.bins + 1)
        var bank = [[Float]](repeating: [Float](repeating: 0, count: nbins + 1), count: Fbank.bins)
        for b in 0..<Fbank.bins {
            let l = lo + Float(b) * delta, c = lo + Float(b + 1) * delta, r = lo + Float(b + 2) * delta
            for i in 0..<nbins {
                let v = m(fs / Float(512) * Float(i))
                let up = (v - l) / (c - l), down = (r - v) / (r - c)
                bank[b][i] = max(0, min(up, down))
            }
        }
        mel = bank
        dft = vDSP_DFT_zrop_CreateSetup(nil, vDSP_Length(512), .FORWARD)!
    }

    deinit { vDSP_DFT_DestroySetup(dft) }

    /// Centred log-mel features (frames x 80), row-major. Empty if the audio is shorter than one frame.
    func compute(_ x: [Float]) -> (data: [Float], frames: Int) {
        guard x.count >= win else { return ([], 0) }
        let T = 1 + (x.count - win) / hop
        var out = [Float](repeating: 0, count: T * Fbank.bins)
        var frame = [Float](repeating: 0, count: nfft)
        var re = [Float](repeating: 0, count: nfft / 2), im = [Float](repeating: 0, count: nfft / 2)
        var ore = [Float](repeating: 0, count: nfft / 2), oim = [Float](repeating: 0, count: nfft / 2)
        var power = [Float](repeating: 0, count: nfft / 2 + 1)
        for t in 0..<T {
            let s = t * hop
            var mean: Float = 0
            for i in 0..<win { frame[i] = x[s + i] * 32768; mean += frame[i] }
            mean /= Float(win)
            for i in 0..<win { frame[i] -= mean }
            for i in stride(from: win - 1, through: 1, by: -1) { frame[i] -= 0.97 * frame[i - 1] }
            frame[0] -= 0.97 * frame[0]
            for i in 0..<win { frame[i] *= window[i] }
            for i in win..<nfft { frame[i] = 0 }
            for i in 0..<(nfft / 2) { re[i] = frame[2 * i]; im[i] = frame[2 * i + 1] }
            vDSP_DFT_Execute(dft, re, im, &ore, &oim)
            // vDSP packs DC in ore[0] and Nyquist in oim[0]; values are 2x the plain DFT
            power[0] = (ore[0] * ore[0]) / 4
            power[nfft / 2] = (oim[0] * oim[0]) / 4
            for k in 1..<(nfft / 2) { power[k] = (ore[k] * ore[k] + oim[k] * oim[k]) / 4 }
            for b in 0..<Fbank.bins {
                var e: Float = 0
                vDSP_dotpr(power, 1, mel[b], 1, &e, vDSP_Length(nfft / 2 + 1))
                out[t * Fbank.bins + b] = log(max(e, 1.1920929e-07))
            }
        }
        for b in 0..<Fbank.bins {
            var m: Float = 0
            for t in 0..<T { m += out[t * Fbank.bins + b] }
            m /= Float(T)
            for t in 0..<T { out[t * Fbank.bins + b] -= m }
        }
        return (out, T)
    }
}
