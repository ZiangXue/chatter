// Swift port of live/engine.py with its default settings (wespeaker=1, long_units=1, recluster=1, merge off,
// chan_norm off). Two outputs from one pass over the audio:
//   self-built profiles (no enrollment): long units (one speaker heard for >= 1.5 s, cut at 3 s) are embedded and form
//     online profiles (join if cosine >= 0.25); every 5 s all units are clustered again (average linkage, cosine
//     distance 0.75) and matched to the existing voices by shared units; a profile with >= 1 s becomes a voice (lane);
//     each local speaker of the segmentation goes to its most similar voice (cosine >= 0.15), else "unknown" (-1).
//   enrollment: each local speaker is also matched to the enrolled people (5 s samples) by Hungarian assignment on
//     cosine, accepted if >= 0.15; people heard at the same time map to different persons.
// Segmentation runs on the last 10 s at every step; labels are emitted up to t - 1 s (1 s of look-ahead).
import Foundation

struct EngineParams {
    var longMinS = 1.5, longMaxS = 3.0
    var reclusterEveryS = 5.0, batchDist = 0.75
    var joinSim: Float = 0.25, unknownBelow: Float = 0.15, voiceS = 1.0, enrollMin: Float = 0.15
}

struct Seg { var who: Int; var a: Double; var b: Double }        // lane (or -1) / person index, seconds

struct StepResult {
    var t: Double
    var outStart: Double
    var outEnd: Double
    var segs: [Seg] = []            // self-built voices (lanes), -1 = unknown
    var psegs: [Seg] = []           // enrolled people
    var newLanes: [Int] = []
    var voices: Int = 0
    var units: Int = 0
    var msSeg: Double = 0
    var msEmb: Double = 0
}

final class Engine {
    static let fs = 16000, hz = 10, n = 1600              // 100 ms slices
    static let win = 10.0, lookahead = 1.0

    let m: SpeechModels
    var params = EngineParams()
    private(set) var x: [Float] = []
    private var pending: [[Float]] = []
    private let plock = NSLock()

    private final class Profile {
        var sum: [Float]; var seeds: [(Int, Int)]; var n: Int; var voice: Int?; var ref: [Float]?; var dead = false
        init(sum: [Float], seeds: [(Int, Int)], n: Int) { self.sum = sum; self.seeds = seeds; self.n = n }
    }
    private var profiles: [Profile] = []
    private var lanes: [Int: Int] = [:]                    // lane -> profile index
    private var laneOrder: [Int] = []                      // insertion order of lanes (python dict order)
    private var nextLane = 0
    private var allUnits: [(a: Int, b: Int, e: [Float])] = []
    private var lastRecluster = 0.0
    private var refCache: [String: [Float]] = [:]
    private var soloStart: Double?
    private(set) var outDone = 0.0
    private var msEmb = 0.0

    private(set) var enroll: [[Float]] = []               // unit-norm WeSpeaker embeddings of enrolled people
    private(set) var enrollNames: [String] = []

    init(models: SpeechModels) { m = models }

    // MARK: audio in

    func push(_ s: [Float]) { plock.lock(); pending.append(s); plock.unlock() }

    func available() -> Double {
        plock.lock(); defer { plock.unlock() }
        return Double(x.count + pending.reduce(0) { $0 + $1.count }) / Double(Engine.fs)
    }

    /// Audio between t0 and t1 seconds (call on the engine queue).
    func audio(_ t0: Double, _ t1: Double) -> [Float] {
        absorb()
        let a = max(0, Int(t0 * Double(Engine.fs))), b = min(x.count, Int(t1 * Double(Engine.fs)))
        return a < b ? Array(x[a..<b]) : []
    }

    private func absorb() {
        plock.lock(); let p = pending; pending = []; plock.unlock()
        for c in p { x.append(contentsOf: c) }
    }

    // MARK: enrollment

    func setEnrollment(names: [String], embeddings: [[Float]]) {
        enrollNames = names; enroll = embeddings.map(Vec.unit)
    }

    /// Indices of the enrolled people (the `who` of psegs).
    var enrolledIndices: [Int] { Array(enroll.indices) }

    /// Add or replace one person from a clean sample. Returns their index, or nil if the audio is too short.
    @discardableResult
    func enrollAudio(name: String, audio: [Float]) -> Int? {
        guard let e = m.embed(audio) else { return nil }
        if let i = enrollNames.firstIndex(of: name) { enroll[i] = e; return i }
        enrollNames.append(name); enroll.append(e); return enroll.count - 1
    }

    // MARK: profiles

    /// Display only: for every self-built voice (lane) the closest enrolled person by cosine between the voice's centroid and
    /// the person's enrollment embedding. Does not change any decision of the two pipelines. Call on the engine queue.
    func laneMatches() -> [Int: (person: Int, sim: Float)] {
        var out: [Int: (person: Int, sim: Float)] = [:]
        guard !enroll.isEmpty else { return out }
        for (lane, pi) in lanes where pi < profiles.count && !profiles[pi].dead && !profiles[pi].seeds.isEmpty {
            let p = profiles[pi]
            let c = Vec.unit(Vec.scale(p.sum, 1 / Float(p.seeds.count)))
            var best: (person: Int, sim: Float) = (-1, -1)
            for (i, e) in enroll.enumerated() { let sim = Vec.dot(c, e); if sim > best.sim { best = (i, sim) } }
            out[lane] = best
        }
        return out
    }

    private func emb(_ w: [Float]) -> [Float]? {
        let t0 = CFAbsoluteTimeGetCurrent(); defer { msEmb += (CFAbsoluteTimeGetCurrent() - t0) * 1000 }
        return m.embed(w)
    }

    private func ref(_ p: Profile) -> [Float]? {
        let key = p.seeds.map { "\($0.0)-\($0.1)" }.joined(separator: ",")
        if let r = refCache[key] { return r }
        var parts: [ArraySlice<Float>] = [], tot = 0
        for (s0, s1) in p.seeds.reversed() {
            parts.append(x[(s0 * Engine.n)..<min(x.count, s1 * Engine.n)]); tot += s1 - s0
            if Double(tot) >= 30.0 * Double(Engine.hz) { break }
        }
        var w: [Float] = []
        for s in parts.reversed() { w.append(contentsOf: s) }
        let r = emb(w); if let r = r { refCache[key] = r }
        return r
    }

    private func newLane(_ j: Int, _ t: Double, _ res: inout StepResult) {
        profiles[j].voice = nextLane; lanes[nextLane] = j; laneOrder.append(nextLane)
        res.newLanes.append(nextLane); nextLane += 1
    }

    private func addUnit(_ a: Int, _ b: Int, _ e: [Float], _ res: inout StepResult) {
        allUnits.append((a, b, e))
        let live = profiles.indices.filter { !profiles[$0].dead }
        var best: Float = -1, j: Int? = nil
        for i in live {
            let p = profiles[i]
            let s = Vec.dot(Vec.unit(Vec.scale(p.sum, 1 / Float(p.seeds.count))), Vec.unit(e))
            if s > best { best = s; j = i }
        }
        if j == nil || best < params.joinSim {
            profiles.append(Profile(sum: [Float](repeating: 0, count: e.count), seeds: [], n: 0)); j = profiles.count - 1
        }
        let p = profiles[j!]
        p.sum = Vec.add(p.sum, e); p.seeds.append((a, b)); p.n += b - a
        if Double(p.n) >= params.voiceS * Double(Engine.hz) {
            p.ref = ref(p)
            if p.voice == nil { newLane(j!, Double(b) / 10, &res) }
        }
    }

    private func closeLong(_ t0: Double, _ t1: Double, _ res: inout StepResult) {
        let a = Int(ceil(t0 * 10)), b = Int(floor(t1 * 10))
        guard Double(b - a) / 10 >= params.longMinS, a >= 0, b * Engine.n <= x.count else { return }
        if let e = emb(Array(x[(a * Engine.n)..<(b * Engine.n)])) { addUnit(a, b, e, &res) }
    }

    private func recluster(_ t: Double, _ res: inout StepResult) {
        guard allUnits.count >= 2 else { return }
        let lab = ahcCosine(allUnits.map { $0.e }, cut: params.batchDist)
        let k = (lab.max() ?? -1) + 1
        var newP: [Profile] = []
        for g in 0..<k {
            let idx = lab.indices.filter { lab[$0] == g }
            let seeds = idx.map { (allUnits[$0].a, allUnits[$0].b) }.sorted { $0.0 != $1.0 ? $0.0 < $1.0 : $0.1 < $1.1 }
            var s = [Float](repeating: 0, count: allUnits[0].e.count)
            for i in idx { s = Vec.add(s, allUnits[i].e) }
            newP.append(Profile(sum: s, seeds: seeds, n: seeds.reduce(0) { $0 + $1.1 - $1.0 }))
        }
        let big = newP.indices.filter { Double(newP[$0].n) >= params.voiceS * Double(Engine.hz) }
        let old = laneOrder.filter { lanes[$0] != nil }
        let oldSet = old.map { l in Set(profiles[lanes[l]!].seeds.map { "\($0.0)-\($0.1)" }) }
        var newLanes: [Int: Int] = [:], order: [Int] = []
        if !big.isEmpty && !old.isEmpty {
            let ov = big.map { j in old.indices.map { k in
                Double(newP[j].seeds.filter { oldSet[k].contains("\($0.0)-\($0.1)") }.reduce(0) { $0 + $1.1 - $1.0 }) } }
            for (i, kk) in assignMax(ov) where ov[i][kk] > 0 { newLanes[old[kk]] = big[i]; order.append(old[kk]) }
        }
        for j in big where !newLanes.values.contains(j) {
            newLanes[nextLane] = j; order.append(nextLane); res.newLanes.append(nextLane); nextLane += 1
        }
        profiles = newP; lanes = newLanes; laneOrder = order
        for (l, j) in newLanes { profiles[j].voice = l; profiles[j].ref = ref(profiles[j]) }
    }

    // MARK: step

    func stepTo(_ tReq: Double) -> StepResult {
        absorb()
        let t = min(tReq, Double(x.count) / Double(Engine.fs))
        msEmb = 0
        var res = StepResult(t: t, outStart: outDone, outEnd: outDone)
        let outA = outDone, outB = t - Engine.lookahead
        if outB > outA + 0.05 {
            let ts = CFAbsoluteTimeGetCurrent()
            let w0 = t - Engine.win
            let a = Int(max(0, w0) * Double(Engine.fs)), e = Int(t * Double(Engine.fs))
            var w = Array(x[a..<e])
            if w.count < SpeechModels.win { w = [Float](repeating: 0, count: SpeechModels.win - w.count) + w }
            else if w.count > SpeechModels.win { w = Array(w.suffix(SpeechModels.win)) }
            let act = m.segment(w)
            res.msSeg = (CFAbsoluteTimeGetCurrent() - ts) * 1000
            let F = act.count, fdur = Engine.win / Double(F)
            let ft = (0..<F).map { w0 + (Double($0) + 0.5) * fdur }
            let cnt = act.map { $0.filter { $0 }.count }
            let inwin = ft.map { $0 >= outA && $0 < outB }
            let ids = laneOrder.filter { lanes[$0] != nil && profiles[lanes[$0]!].ref != nil }
            let refs = ids.map { profiles[lanes[$0]!].ref! }
            let hop = Int(Double(Engine.fs) * Engine.win / Double(F)), h2 = hop / 2
            func span(_ s0: Int, _ s1: Int) -> (Double, Double) {
                (max(outA, ft[s0] - fdur / 2), min(outB, ft[s1 - 1] + fdur / 2))
            }
            var enr: [(Int, [Float])] = []
            for j in 0..<3 {
                let on = (0..<F).map { act[$0][j] && inwin[$0] }
                let total = Double(act.filter { $0[j] }.count) * fdur
                if total < 0.2 || !on.contains(true) { continue }
                let alone = (0..<F).map { act[$0][j] && cnt[$0] == 1 }
                let msk = Double(alone.filter { $0 }.count) * fdur >= 0.5 ? alone : act.map { $0[j] }
                var wav: [Float] = []
                for f in 0..<F where msk[f] {
                    let i = Int(ft[f] * Double(Engine.fs))
                    if i >= h2 && i < x.count - h2 { wav.append(contentsOf: x[(i - h2)..<(i + h2)]) }
                }
                var lane = -1
                if !wav.isEmpty && (!refs.isEmpty || !enroll.isEmpty), let e = emb(wav) {
                    if !refs.isEmpty {
                        var best: Float = -2, k = 0
                        for (i, r) in refs.enumerated() { let s = Vec.dot(r, e); if s > best { best = s; k = i } }
                        if best >= params.unknownBelow { lane = ids[k] }
                    }
                    if !enroll.isEmpty { enr.append((j, e)) }
                }
                for (s0, s1) in runs(on) { let (p, q) = span(s0, s1); res.segs.append(Seg(who: lane, a: p, b: q)) }
            }
            if !enr.isEmpty {
                let S = enr.map { (_, e) in enroll.map { Double(Vec.dot(e, $0)) } }
                for (i, k) in assignMax(S) where S[i][k] >= Double(params.enrollMin) {
                    let j = enr[i].0
                    for (s0, s1) in runs((0..<F).map { act[$0][j] && inwin[$0] }) {
                        let (p, q) = span(s0, s1); res.psegs.append(Seg(who: k, a: p, b: q))
                    }
                }
            }
            // long units: one speaker heard without a break
            var prev: Int? = nil
            for f in 0..<F where inwin[f] {
                if cnt[f] == 1 {
                    let who = act[f].firstIndex(of: true)!
                    if let s = soloStart, let pv = prev, who != pv { closeLong(s, ft[f], &res); soloStart = nil }
                    if soloStart == nil { soloStart = ft[f] }
                    else if ft[f] - soloStart! >= params.longMaxS { closeLong(soloStart!, ft[f], &res); soloStart = ft[f] }
                    prev = who
                } else if let s = soloStart {
                    closeLong(s, ft[f], &res); soloStart = nil; prev = nil
                }
            }
            outDone = outB
        }
        if t - lastRecluster >= params.reclusterEveryS { recluster(t, &res); lastRecluster = t }
        res.outEnd = outDone; res.voices = lanes.count; res.units = allUnits.count; res.msEmb = msEmb
        return res
    }
}

func runs(_ b: [Bool]) -> [(Int, Int)] {
    var out: [(Int, Int)] = [], k = 0
    while k < b.count {
        if b[k] { var j = k; while j < b.count && b[j] { j += 1 }; out.append((k, j)); k = j } else { k += 1 }
    }
    return out
}
