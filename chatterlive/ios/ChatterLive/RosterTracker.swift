// Fixed-roster people tracker: a known number of people (like a fixed set of tags) keep the same id for the whole run.
// Each identity has a floor position and an appearance model (mean Vision feature print of the upper-body box).
// Every tick, detections are assigned to identities with the Hungarian method:
//   - an identity seen within the last second must be near its last position (motion gate) and look similar;
//   - an identity that was lost (left the frame, occluded) is re-identified by appearance only, anywhere in view.
// Ids 1...size are handed out to new people until the roster is full; after that no new id is ever created, so a person
// who leaves the camera and comes back gets their old id. Pure Swift (no ARKit) so the same code runs on the Mac over
// recorded sessions (checks/roster/).
import Foundation
import simd

struct RosterDet {
    var floor: SIMD2<Float>      // world (x, z), metres
    var feat: [Float]?           // unit-norm appearance feature, nil if Vision gave none
    var box: SIMD4<Float> = .zero  // image box (x, y, w, h), normalized; used to skip appearance learning under occlusion
}

struct RosterPerson {
    let id: Int
    var floor: SIMD2<Float>
    var lastSeen: Double
    var visible: Bool
    var mean: [Float]            // appearance model (unit norm), empty until a feature arrives
    var nFeat: Int
    var sightings: Int
}

final class RosterTracker {
    private(set) var size: Int
    private(set) var people: [RosterPerson] = []
    var onEvent: ((String, [String: Any]) -> Void)?

    // parameters (feature-print distances: same person about 0.45-0.5, different people 0.7-1.0)
    let trackS = 1.0             // an identity seen this recently is "tracked": motion gate applies
    let gateM: Float = 1.0       // max move between ticks for a tracked identity
    let appTrackMax: Float = 0.85  // a tracked identity may not take a detection that looks this different
    let appReidMax: Float = 0.68   // a lost identity takes a detection only if it looks this similar
    let learnMax: Float = 0.6    // update the appearance model only from confident matches
    let posW: Float = 0.3        // cost weight of the distance moved (per metre) for tracked identities
    let lostPenalty: Float = 0.15  // prefer continuing a tracked identity over reviving a lost one
    let modelCap = 300           // running mean over at most this many samples (slow adaptation afterwards)
    let candHits = 3             // a new person must be seen this many ticks in a row before getting an id
    let evictS = 60.0            // a slot seen for less than evictMin ticks and gone this long can be reused
    let evictMin = 25
    let overlapMax: Float = 0.15 // a box overlapping another this much (fraction of the smaller box) is "occluded"
    let reviveMax: Float = 0.8   // roster not full: a confirmed newcomer this similar to a lost identity is that identity

    private struct Cand { var floor: SIMD2<Float>; var feats: [[Float]]; var hits: Int; var lastSeen: Double }
    private var cands: [Cand] = []

    init(size: Int) { self.size = max(1, size) }

    func reset(size: Int? = nil) {
        if let s = size { self.size = max(1, s) }
        people = []; cands = []
    }

    /// Assign this tick's detections. Returns the identity id per detection (nil = not assigned: unconfirmed or extra).
    @discardableResult
    func update(_ dets: [RosterDet], _ t: Double) -> [Int?] {
        var out = [Int?](repeating: nil, count: dets.count)
        var freeDet = Set(dets.indices)
        let clean = dets.indices.map { i in !dets.indices.contains { j in j != i && overlap(dets[i].box, dets[j].box) > overlapMax } }
        if !people.isEmpty && !dets.isEmpty {
            var S = [[Double]](repeating: [Double](repeating: -1e9, count: dets.count), count: people.count)
            var allowed = [[Bool]](repeating: [Bool](repeating: false, count: dets.count), count: people.count)
            for (pi, p) in people.enumerated() {
                let tracked = t - p.lastSeen <= trackS
                for (di, d) in dets.enumerated() {
                    let app: Float? = (d.feat != nil && p.nFeat > 0) ? simd_distance_vec(d.feat!, p.mean) : nil
                    let dist = simd_distance(p.floor, d.floor)
                    var cost: Float
                    if tracked {
                        guard dist <= gateM, (app ?? 0) <= appTrackMax else { continue }
                        cost = (app ?? 0.6) + posW * dist
                    } else {
                        if let a = app {
                            guard a <= appReidMax else { continue }
                            cost = a + lostPenalty
                        } else {
                            guard dist <= 0.5 else { continue }       // no appearance: only right where it was lost
                            cost = 0.6 + lostPenalty
                        }
                    }
                    S[pi][di] = Double(10 - cost); allowed[pi][di] = true
                }
            }
            for (pi, di) in assignMax(S) where allowed[pi][di] {
                let d = dets[di]
                var p = people[pi]
                let wasLost = t - p.lastSeen > trackS
                if wasLost { onEvent?("reid", ["id": p.id, "lost_s": t - p.lastSeen]) }
                p.floor = wasLost ? d.floor : 0.5 * p.floor + 0.5 * d.floor
                p.lastSeen = t; p.visible = true; p.sightings += 1
                if clean[di], let f = d.feat, p.nFeat == 0 || simd_distance_vec(f, p.mean) <= learnMax { learn(&p, f) }
                people[pi] = p
                out[di] = p.id; freeDet.remove(di)
            }
        }
        for pi in people.indices where people[pi].lastSeen != t { people[pi].visible = false }

        // new people: confirm over a few ticks, then take a free id (or a stale slot that barely existed)
        var nextCands: [Cand] = []
        var usedCand = Set<Int>()
        for di in freeDet.sorted() {
            let d = dets[di]
            var best: Int? = nil; var bd: Float = 0.6
            for (ci, c) in cands.enumerated() where !usedCand.contains(ci) && t - c.lastSeen <= 0.6 {
                let dd = simd_distance(c.floor, d.floor); if dd < bd { bd = dd; best = ci }
            }
            var c = best.map { cands[$0] } ?? Cand(floor: d.floor, feats: [], hits: 0, lastSeen: t)
            if let b = best { usedCand.insert(b) }
            c.floor = d.floor; c.hits += 1; c.lastSeen = t
            if clean[di], let f = d.feat { c.feats.append(f) }
            if c.hits >= candHits, !c.feats.isEmpty, let pi = lostMatch(c, t) {
                // a lost member of the roster came back looking different enough to miss the re-identification gate
                var p = people[pi]
                onEvent?("reid", ["id": p.id, "lost_s": t - p.lastSeen, "via": "newcomer"])
                p.floor = d.floor; p.lastSeen = t; p.visible = true; p.sightings += c.hits
                people[pi] = p
                out[di] = p.id
            } else if c.hits >= candHits, !c.feats.isEmpty, let id = freeId(t) {
                var p = RosterPerson(id: id, floor: d.floor, lastSeen: t, visible: true, mean: [], nFeat: 0, sightings: c.hits)
                for f in c.feats { learn(&p, f) }
                people.removeAll { $0.id == id }
                people.append(p); people.sort { $0.id < $1.id }
                onEvent?("new_id", ["id": id])
                out[di] = id
            } else {
                nextCands.append(c)
            }
        }
        cands = nextCands
        return out
    }

    /// The lost identity a confirmed newcomer most likely is: when the roster is full every newcomer must be one of the
    /// lost members (closest appearance wins); otherwise only if it looks similar enough.
    private func lostMatch(_ c: Cand, _ t: Double) -> Int? {
        let m = meanOf(c.feats)
        var best: (Int, Float)? = nil
        for (pi, p) in people.enumerated() where t - p.lastSeen > trackS && p.nFeat > 0 {
            let d = simd_distance_vec(m, p.mean)
            if best == nil || d < best!.1 { best = (pi, d) }
        }
        guard let b = best else { return nil }
        return (people.count >= size || b.1 <= reviveMax) ? b.0 : nil
    }

    private func meanOf(_ fs: [[Float]]) -> [Float] {
        var m = [Float](repeating: 0, count: fs[0].count)
        for f in fs { for i in m.indices { m[i] += f[i] } }
        var n: Float = 0; for v in m { n += v * v }; n = n.squareRoot()
        return n > 0 ? m.map { $0 / n } : m
    }

    /// Intersection over the smaller box's area.
    private func overlap(_ a: SIMD4<Float>, _ b: SIMD4<Float>) -> Float {
        let ix = max(0, min(a.x + a.z, b.x + b.z) - max(a.x, b.x)), iy = max(0, min(a.y + a.w, b.y + b.w) - max(a.y, b.y))
        let m = min(a.z * a.w, b.z * b.w)
        return m > 0 ? ix * iy / m : 0
    }

    private func freeId(_ t: Double) -> Int? {
        let used = Set(people.map(\.id))
        if let id = (1...size).first(where: { !used.contains($0) }) { return id }
        // roster full: reuse a slot that was probably a false detection (few sightings) and has been gone a long time
        return people.filter { $0.sightings < evictMin && t - $0.lastSeen > evictS }.min { $0.lastSeen < $1.lastSeen }?.id
    }

    private func learn(_ p: inout RosterPerson, _ f: [Float]) {
        if p.nFeat == 0 || p.mean.count != f.count { p.mean = f; p.nFeat = 1; return }
        let w = 1 / Float(min(p.nFeat + 1, modelCap))
        var m = p.mean
        for i in m.indices { m[i] += w * (f[i] - m[i]) }
        var n: Float = 0; for v in m { n += v * v }; n = n.squareRoot()
        if n > 0 { for i in m.indices { m[i] /= n } }
        p.mean = m; p.nFeat += 1
    }
}

/// Euclidean distance between two equal-length vectors.
func simd_distance_vec(_ a: [Float], _ b: [Float]) -> Float {
    var s: Float = 0
    for i in 0..<min(a.count, b.count) { let d = a[i] - b[i]; s += d * d }
    return s.squareRoot()
}
