// Turn-taking evidence for G: people in the same conversation take turns (one stops, the other starts within
// 1.5 s) and rarely talk over each other; people in different conversations talk independently.
// From the engine's enrolled-person speech (psegs) this keeps a 10 Hz activity record per person and, for every pair,
// computes the study's voice-pair features over two causal windows (10 s and 120 s of context around a 10 s window,
// baselines.pair_audio_features) and the study's 2 x 64 MLP (baselines.OracleMatch.audio, Models/turn_g.json).
// The output is a likelihood ratio per pair, multiplied into the positional odds of being in the same group.
// A pair where either person spoke less than minTalk seconds recently gets ratio 1: silence is not evidence.
import Foundation

struct TurnModel: Codable {
    struct Layer: Codable { var W: [[Double]]; var b: [Double] }
    var mu: [Double]; var sd: [Double]; var layers: [Layer]; var prior: Double
    var ctx: [Double]; var win: Double; var handover: Double; var min_turn: Double; var hz: Double; var min_talk: Double

    static func load(_ url: URL? = Bundle.main.url(forResource: "turn_g", withExtension: "json")) -> TurnModel? {
        guard let url = url, let d = try? Data(contentsOf: url) else { return nil }
        return try? JSONDecoder().decode(TurnModel.self, from: d)
    }

    func predict(_ x: [Double]) -> Double {
        var h = zip(x.indices, x).map { ($0.1 - mu[$0.0]) / sd[$0.0] }
        for (k, l) in layers.enumerated() {
            var o = l.b
            for r in o.indices { var s = o[r]; for c in h.indices { s += l.W[r][c] * h[c] }; o[r] = k < layers.count - 1 ? max(0, s) : s }
            h = o
        }
        return 1 / (1 + exp(-h[0]))
    }
}

final class TurnTaking {
    let m: TurnModel
    private var act: [Int: [UInt8]] = [:]            // person -> 10 Hz activity from t = 0
    private var turns: [(who: Int, a: Double, b: Double)] = []
    private var open: [Int: (a: Double, b: Double)] = [:]
    private(set) var last: [Int: [Int: Double]] = [:]  // latest P(same | audio) per pair, for logging

    init(model: TurnModel) { m = model }

    /// Add one engine step's enrolled-person segments (seconds of hub audio).
    func add(_ segs: [(who: Int, a: Double, b: Double)]) {
        for s in segs.sorted(by: { $0.a < $1.a }) {
            var x = act[s.who] ?? []
            let i0 = Int(s.a * m.hz), i1 = Int(s.b * m.hz)
            if x.count < i1 { x += [UInt8](repeating: 0, count: i1 - x.count) }
            if i1 > i0 { for i in i0..<i1 { x[i] = 1 } }
            act[s.who] = x
            if let o = open[s.who], s.a - o.b <= 0.3 { open[s.who] = (o.a, max(o.b, s.b)) }
            else { if let o = open[s.who] { turns.append((s.who, o.a, o.b)) }; open[s.who] = (s.a, s.b) }
        }
    }

    /// Likelihood ratio of "same conversation" for every pair of the given people at time t (seconds of hub audio).
    func ratios(_ people: [Int], at t: Double) -> [Int: [Int: Double]] {
        var out: [Int: [Int: Double]] = [:]; var probs: [Int: [Int: Double]] = [:]
        let ps = people.filter { act[$0] != nil }.sorted()
        guard ps.count >= 2, t > 12 else { last = [:]; return out }
        let T = Int(t * m.hz)
        let allTurns = (turns + open.map { ($0.key, $0.value.a, $0.value.b) }).filter { $0.2 <= t && $0.2 - $0.1 >= m.min_turn }
        func row(_ p: Int) -> [UInt8] { let x = act[p] ?? []; return x.count >= T ? Array(x[0..<T]) : x + [UInt8](repeating: 0, count: T - x.count) }
        let X = Dictionary(uniqueKeysWithValues: ps.map { ($0, row($0)) })
        var feats: [Int: [Int: [Double]]] = [:]
        for cx in m.ctx {
            let s0 = t - m.win - cx
            let a = max(0, Int((s0 - cx) * m.hz)), b = min(T, Int((s0 + m.win + cx) * m.hz)), n = Double(max(1, b - a))
            let t0 = Double(a) / m.hz, t1 = Double(b) / m.hz
            let st = allTurns.filter { $0.1 >= t0 && $0.1 < t1 }, en = allTurns.filter { $0.2 >= t0 && $0.2 < t1 }
            var H: [Int: [Int: Double]] = [:]
            for (v, _, ev) in en {
                let us = Set(st.filter { $0.1 > ev - m.handover && $0.1 < ev + m.handover && $0.0 != v }.map { $0.0 })
                for u in us { H[v, default: [:]][u, default: 0] += 1 }
            }
            var nt: [Int: Double] = [:]; for (v, _, _) in en { nt[v, default: 0] += 1 }
            var actv: [Int: Double] = [:]
            for p in ps { var s = 0.0; if b > a { for k in a..<b { s += Double(X[p]![k]) } }; actv[p] = s / n }
            for i in ps { for j in ps where j != i {
                var both = 0.0, one = 0.0, none = 0.0
                if b > a { for k in a..<b { let s = Int(X[i]![k]) + Int(X[j]![k]); if s == 2 { both += 1 } else if s == 1 { one += 1 } else { none += 1 } } }
                both /= n; one /= n; none /= n
                let ind = actv[i]! * actv[j]!, lo = min(actv[i]!, actv[j]!), hi = max(actv[i]!, actv[j]!)
                let lr = log((both + 1e-3) / (ind + 1e-3))
                let hs = (H[i]?[j] ?? 0) + (H[j]?[i] ?? 0)
                let f = [lr, both / (lo + 1e-3), one, none, hs, hs / (((nt[i] ?? 0) + 1) * ((nt[j] ?? 0) + 1)).squareRoot(), lo, hi, lr * lo]
                feats[i, default: [:]][j, default: []] += f
            } }
        }
        let k0 = max(0, T - Int(250 * m.hz))
        var talk: [Int: Double] = [:]
        for p in ps { var s = 0.0; for k in k0..<T { s += Double(X[p]![k]) }; talk[p] = s / m.hz }
        let po = m.prior / (1 - m.prior)
        for i in ps { for j in ps where j > i {
            let y = min(1 - 1e-3, max(1e-3, (m.predict(feats[i]![j]!) + m.predict(feats[j]![i]!)) / 2))
            let r = min(talk[i]!, talk[j]!) < m.min_talk ? 1.0 : (y / (1 - y)) / po
            out[i, default: [:]][j] = r; out[j, default: [:]][i] = r
            probs[i, default: [:]][j] = y; probs[j, default: [:]][i] = y
        } }
        last = probs
        return out
    }
}
