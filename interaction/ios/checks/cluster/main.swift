// Runs Cluster.swift on the cases of make_cases.py and writes the answers as JSON (compared by compare.py).
// Run: swiftc ChatterLive/Cluster.swift checks/cluster/main.swift -o <bin> && <bin> <cases.json> <out.json> <positions_g.json>
import Foundation
let a = CommandLine.arguments
let cases = try! JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: a[1]))) as! [String: Any]
let g = try! JSONDecoder().decode(PositionsG.self, from: Data(contentsOf: URL(fileURLWithPath: a[3])))
var out: [String: Any] = [:]
out["ahc"] = (cases["ahc"] as! [[String: Any]]).map { c -> [Int] in
    let X = (c["X"] as! [[Double]]).map { $0.map(Float.init) }
    return ahcCosine(X, cut: c["cut"] as! Double)
}
out["hung"] = (cases["hung"] as! [[String: Any]]).map { c -> Double in
    let S = c["S"] as! [[Double]]
    return assignMax(S).reduce(0) { $0 + S[$1.0][$1.1] }
}
let gs = (cases["g"] as! [[String: Any]]).map { g.groups($0["D"] as! [[Double]]) }
out["gP"] = gs.map { $0.P }; out["glab"] = gs.map { $0.labels }
try! JSONSerialization.data(withJSONObject: out).write(to: URL(fileURLWithPath: a[2]))
