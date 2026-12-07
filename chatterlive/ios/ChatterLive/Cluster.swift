// Small numeric helpers shared by the engine and G: vectors, average-linkage clustering (scipy linkage "average" +
// fcluster "distance"), Hungarian assignment (scipy linear_sum_assignment), and the positional G model
// (live/groups.py = baselines.PositionsG). Checked on the Mac by checks/cluster/main.swift.
import Foundation

enum Vec {
    static func dot(_ a: [Float], _ b: [Float]) -> Float {
        var s: Float = 0
        for i in 0..<min(a.count, b.count) { s += a[i] * b[i] }
        return s
    }
    static func unit(_ a: [Float]) -> [Float] {
        let n = sqrt(dot(a, a)) + 1e-9
        return a.map { $0 / n }
    }
    static func add(_ a: [Float], _ b: [Float]) -> [Float] { zip(a, b).map { $0 + $1 } }
    static func scale(_ a: [Float], _ s: Float) -> [Float] { a.map { $0 * s } }
}

/// Average-linkage agglomerative clustering on a full distance matrix; merges while the closest pair of clusters is
/// at distance <= cut (= fcluster(linkage(., "average"), cut, "distance")). Returns labels 0..k-1 in order of first member.
func averageLinkage(_ D: [[Double]], cut: Double) -> [Int] {
    let n = D.count
    if n == 0 { return [] }
    if n == 1 { return [0] }
    var members: [[Int]] = (0..<n).map { [$0] }
    var alive = [Bool](repeating: true, count: n)
    var d = D
    while true {
        var best = Double.infinity, bi = -1, bj = -1
        for i in 0..<n where alive[i] {
            for j in (i + 1)..<n where alive[j] && d[i][j] < best { best = d[i][j]; bi = i; bj = j }
        }
        if bi < 0 || best > cut { break }
        let ni = Double(members[bi].count), nj = Double(members[bj].count)
        for k in 0..<n where alive[k] && k != bi && k != bj {
            let v = (ni * d[bi][k] + nj * d[bj][k]) / (ni + nj)
            d[bi][k] = v; d[k][bi] = v
        }
        members[bi] += members[bj]; alive[bj] = false
    }
    var lab = [Int](repeating: -1, count: n)
    var order: [(Int, Int)] = []
    for i in 0..<n where alive[i] { order.append((members[i].min()!, i)) }
    order.sort { $0.0 < $1.0 }
    for (c, (_, i)) in order.enumerated() { for m in members[i] { lab[m] = c } }
    return lab
}

/// Cosine-distance average linkage of unit vectors.
func ahcCosine(_ E: [[Float]], cut: Double) -> [Int] {
    let U = E.map(Vec.unit)
    let D = U.map { a in U.map { b in Double(1 - Vec.dot(a, b)) } }
    return averageLinkage(D, cut: cut)
}

/// Maximum-score assignment (rows to distinct columns), like scipy linear_sum_assignment(-S).
/// Returns (row, col) pairs; min(rows, cols) of them.
func assignMax(_ S: [[Double]]) -> [(Int, Int)] {
    let r = S.count
    guard r > 0, let c0 = S.first?.count, c0 > 0 else { return [] }
    let transpose = r > c0
    let A: [[Double]] = transpose ? (0..<c0).map { j in (0..<r).map { i in S[i][j] } } : S
    let n = A.count, m = A[0].count                     // n <= m
    // Hungarian (e-maxx), minimising cost = -A, 1-based arrays
    var u = [Double](repeating: 0, count: n + 1), v = [Double](repeating: 0, count: m + 1)
    var p = [Int](repeating: 0, count: m + 1), way = [Int](repeating: 0, count: m + 1)
    for i in 1...n {
        p[0] = i
        var j0 = 0
        var minv = [Double](repeating: .infinity, count: m + 1)
        var used = [Bool](repeating: false, count: m + 1)
        repeat {
            used[j0] = true
            let i0 = p[j0]
            var delta = Double.infinity, j1 = 0
            for j in 1...m where !used[j] {
                let cur = -A[i0 - 1][j - 1] - u[i0] - v[j]
                if cur < minv[j] { minv[j] = cur; way[j] = j0 }
                if minv[j] < delta { delta = minv[j]; j1 = j }
            }
            for j in 0...m {
                if used[j] { u[p[j]] += delta; v[j] -= delta } else { minv[j] -= delta }
            }
            j0 = j1
        } while p[j0] != 0
        repeat {
            let j1 = way[j0]; p[j0] = p[j1]; j0 = j1
        } while j0 != 0
    }
    var out: [(Int, Int)] = []
    for j in 1...m where p[j] != 0 { out.append(transpose ? (j - 1, p[j] - 1) : (p[j] - 1, j - 1)) }
    return out.sorted { $0.0 < $1.0 }
}

/// Positional G: logistic regression on pair features of the window-mean distances, then average linkage on 1 - P
/// cut at 1 - 0.5. Parameters exported by convert_models.py (Models/positions_g.json).
struct PositionsG: Codable {
    var w: [Double]
    var mu: [Double]
    var sd: [Double]
    var fill: Double
    var cut: Double
    var win_s: Double

    static func load() -> PositionsG? {
        guard let url = Bundle.main.url(forResource: "positions_g", withExtension: "json"),
              let d = try? Data(contentsOf: url) else { return nil }
        return try? JSONDecoder().decode(PositionsG.self, from: d)
    }

    /// D: (N, N) window-mean distances, NaN where unknown. Returns P(same group) and group labels.
    /// R (optional): per-pair likelihood ratio from turn-taking (TurnTaking.swift), multiplied into the positional odds.
    func groups(_ D0: [[Double]], ratio R: [[Double]]? = nil) -> (P: [[Double]], labels: [Int]) {
        let N = D0.count
        if N < 2 { return ([[Double]](repeating: [Double](repeating: 1, count: N), count: N), [Int](repeating: 0, count: N)) }
        let D = D0.map { $0.map { $0.isNaN ? fill : $0 } }
        let near = (0..<N).map { i in (0..<N).filter { $0 != i }.map { D[i][$0] }.min()! }
        var P = [[Double]](repeating: [Double](repeating: 1, count: N), count: N)
        for i in 0..<N {
            for j in 0..<N where j != i {
                let d = D[i][j], r1 = d / (near[i] + 0.05), r2 = d / (near[j] + 0.05)
                let f = [d, log(d + 0.1), min(r1, r2), max(r1, r2)]
                var z = w[0]
                for k in 0..<4 { z += w[k + 1] * (f[k] - mu[k]) / sd[k] }
                P[i][j] = 1 / (1 + exp(-z))
            }
        }
        var S = P
        for i in 0..<N { for j in 0..<N { S[i][j] = i == j ? 1 : (P[i][j] + P[j][i]) / 2 } }
        if let R = R {
            for i in 0..<N { for j in 0..<N where i != j && R[i][j] != 1 {
                let g = min(1 - 1e-3, max(1e-3, S[i][j])); S[i][j] = g * R[i][j] / (g * R[i][j] + 1 - g)
            } }
        }
        let lab = averageLinkage(S.map { $0.map { max(0, 1 - $0) } }.enumerated().map { i, row in
            row.enumerated().map { j, v in i == j ? 0 : v } }, cut: 1 - cut)
        return (S, lab)
    }
}
