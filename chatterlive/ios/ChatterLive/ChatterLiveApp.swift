import ARKit
import SceneKit
import AVFoundation
import SwiftUI

@main
struct ChatterLiveApp: App {
    var body: some Scene {
        WindowGroup { RootView() }
    }
}

/// iPhone = position sensor (camera + LiDAR), iPad = hub (microphone, enrollment, inference, graph).
/// The role follows the device; it can be switched for testing.
struct RootView: View {
    @State private var role: Link.Role = UIDevice.current.userInterfaceIdiom == .pad ? .hub : .sensor
    var body: some View {
        Group {
            switch role {
            case .sensor: SensorView()
            case .hub: HubView()
            }
        }
        .id(role == .sensor ? 0 : 1)
        .contextMenu {
            Button("Run as position sensor") { role = .sensor }
            Button("Run as hub") { role = .hub }
        }
    }
}

// MARK: - sensor (iPhone)

struct SensorView: View {
    @StateObject private var tracker = PeopleTracker()
    @StateObject private var link = Link(role: .sensor)
    @StateObject private var session = SensorSession()

    var body: some View {
        VStack(spacing: 0) {
            HStack {
                Text("Chatter · position sensor").font(.headline)
                Text(link.connected.map { "→ \($0)" } ?? "waiting for hub").font(.caption)
                    .foregroundColor(link.connected == nil ? .orange : .green)
                Spacer()
                Text(session.recording ? "● " + session.info : "recording is started from the iPad")
                    .font(.caption.monospaced()).foregroundColor(session.recording ? .red : .gray).lineLimit(1)
                Stepper("people \(tracker.rosterSize)", value: Binding(get: { tracker.rosterSize },
                                                                    set: { tracker.resetRoster(size: $0) }), in: 1...8)
                    .font(.caption).fixedSize()
                Button("reset IDs") { tracker.resetRoster(size: tracker.rosterSize) }.font(.caption)
                Text(tracker.status).font(.caption.monospaced())
                Text(String(format: "%.1f Hz", tracker.rate)).font(.caption.monospaced()).frame(width: 60)
            }
            .padding(.horizontal, 16).padding(.vertical, 8)
            HStack(spacing: 0) {
                GeometryReader { g in
                    ZStack(alignment: .topLeading) {
                        CameraView(session: tracker.session)
                        ForEach(Array(tracker.detections.enumerated()), id: \.offset) { _, d in
                            let r = CGRect(x: d.box.minX * g.size.width, y: d.box.minY * g.size.height,
                                           width: d.box.width * g.size.width, height: d.box.height * g.size.height)
                            Rectangle().stroke(d.depth == nil ? Color.orange : Color.green, lineWidth: 2)
                                .frame(width: r.width, height: r.height).position(x: r.midX, y: r.midY)
                            Text(d.depth.map { String(format: "%.2f m", $0) } ?? "no depth")
                                .font(.caption.bold()).padding(3).background(.black.opacity(0.6)).foregroundColor(.white)
                                .position(x: r.midX, y: max(10, r.minY - 10))
                        }
                    }
                    .onAppear { tracker.viewportSize = g.size }
                    .onChange(of: g.size) { _, s in tracker.viewportSize = s }
                }
                FloorMap(dots: tracker.people.map { MapDot(id: $0.id, label: "P\($0.id)", right: $0.local.x, fwd: $0.local.y, visible: $0.visible) },
                         fovDeg: tracker.fovDeg)
                    .frame(width: 300)
                    .background(Color(white: 0.08))
            }
        }
        .background(Color.black).foregroundColor(.white)
        .onAppear {
            tracker.onUpdate = { [weak link] ps in
                link?.sendPositions(ps.map { PosPerson(id: $0.id, x: $0.floor.x, z: $0.floor.y, right: $0.local.x, fwd: $0.local.y, vis: $0.visible) }, fov: tracker.fovDeg)
            }
            tracker.raw = session.raw
            session.sendStatus = { [weak link] t in link?.sendStatus(t) }
            link.onCommand = { m in
                DispatchQueue.main.async {
                    switch m.kind {
                    case "rec_start": session.begin(m.s ?? "unnamed")
                    case "rec_stop": session.end()
                    case "mark": session.mark(m.s ?? "")
                    case "send_session": session.sendSession(m.s ?? "", link)
                    default: break
                    }
                }
            }
            tracker.start(); link.start()
            UIApplication.shared.isIdleTimerDisabled = true
        }
        .persistentSystemOverlays(.hidden)
        .statusBarHidden()
    }
}

struct CameraView: UIViewRepresentable {
    let session: ARSession
    func makeUIView(context: Context) -> ARSCNView {
        let v = ARSCNView()
        v.session = session
        v.automaticallyUpdatesLighting = false
        v.scene = SCNScene()
        return v
    }
    func updateUIView(_ uiView: ARSCNView, context: Context) {}
}

// MARK: - floor map

/// One fixed colour per enrolled person (same on the map and in the lists); green / grey are kept for people without a name.
enum PersonColor {
    static let palette: [Color] = [
        Color(red: 1.00, green: 0.55, blue: 0.10),   // orange
        Color(red: 0.20, green: 0.80, blue: 1.00),   // cyan
        Color(red: 1.00, green: 0.40, blue: 0.70),   // pink
        Color(red: 0.65, green: 0.45, blue: 1.00),   // purple
        Color(red: 1.00, green: 0.30, blue: 0.30),   // red
        Color(red: 0.35, green: 0.50, blue: 1.00)]   // blue
    static func of(_ i: Int) -> Color { palette[((i % palette.count) + palette.count) % palette.count] }
    static let voice = Color.white                    // self-built voice that matches nobody
}

struct MapDot {
    var id: Int
    var label: String
    var right: Float      // metres, relative to the position sensor
    var fwd: Float
    var visible: Bool
    var lit: Bool = false
    var group: Int? = nil
    var color: Color? = nil   // set for an enrolled person: grey + this edge while silent, filled with it while speaking
}

/// Top-down view relative to the position sensor (bottom centre, looking up). Grid every 1 m.
/// Lines: pairwise distances (sensor view) or same-group links (hub view, when groups are given).
struct FloorMap: View {
    let dots: [MapDot]
    var showDistances = true
    var selected: Int? = nil
    var fovDeg: Float? = nil          // draws the camera / LiDAR coverage wedge when known
    var rangeM: Float = 5             // LiDAR depth range (nominal, about 5 m)
    var onTap: ((Int) -> Void)? = nil
    let spanX: Float = 8
    let spanY: Float = 7

    var body: some View {
        GeometryReader { g in
            let size = g.size
            let s = min(Float(size.width) / spanX, Float(size.height - 40) / spanY)
            let pt: (Float, Float) -> CGPoint = { x, y in
                CGPoint(x: CGFloat(Float(size.width) / 2 + x * s), y: CGFloat(Float(size.height) - 20 - y * s))
            }
            ZStack {
                Canvas { ctx, _ in
                    for i in 0...Int(spanY) {
                        var l = Path(); l.move(to: pt(-spanX / 2, Float(i))); l.addLine(to: pt(spanX / 2, Float(i)))
                        ctx.stroke(l, with: .color(.white.opacity(0.12)), lineWidth: 1)
                        ctx.draw(Text("\(i) m").font(.caption2).foregroundColor(.gray), at: CGPoint(x: 18, y: pt(0, Float(i)).y - 7))
                    }
                    for i in stride(from: -Int(spanX / 2), through: Int(spanX / 2), by: 1) {
                        var l = Path(); l.move(to: pt(Float(i), 0)); l.addLine(to: pt(Float(i), spanY))
                        ctx.stroke(l, with: .color(.white.opacity(0.12)), lineWidth: 1)
                    }
                    let o = pt(0, 0)
                    if let f = fovDeg, f > 0 {
                        let h = Double(f) / 2 * .pi / 180
                        var w = Path(); w.move(to: o)
                        for k in 0...40 {
                            let a = -h + 2 * h * Double(k) / 40
                            w.addLine(to: pt(rangeM * Float(sin(a)), rangeM * Float(cos(a))))
                        }
                        w.closeSubpath()
                        ctx.fill(w, with: .color(.cyan.opacity(0.07)))
                        ctx.stroke(w, with: .color(.cyan.opacity(0.6)), style: StrokeStyle(lineWidth: 1.5, dash: [6, 4]))
                        ctx.draw(Text(String(format: "LiDAR ≈ %.0f m, %.0f°", rangeM, f)).font(.caption2).foregroundColor(.cyan),
                                 at: CGPoint(x: pt(0, rangeM).x, y: pt(0, rangeM).y - 10))
                    }
                    ctx.fill(Path(CGRect(x: o.x - 8, y: o.y - 5, width: 16, height: 10)), with: .color(.blue))
                    for i in dots.indices {
                        for j in dots.indices where j > i {
                            let a = pt(dots[i].right, dots[i].fwd), b = pt(dots[j].right, dots[j].fwd)
                            let same = dots[i].group != nil && dots[i].group == dots[j].group
                            if showDistances || same {
                                var l = Path(); l.move(to: a); l.addLine(to: b)
                                ctx.stroke(l, with: .color(same ? .yellow.opacity(0.8) : .white.opacity(0.3)), lineWidth: same ? 3 : 1)
                            }
                            if showDistances {
                                let d = hypot(dots[i].right - dots[j].right, dots[i].fwd - dots[j].fwd)
                                ctx.draw(Text(String(format: "%.2f", d)).font(.caption2.monospaced()).foregroundColor(.white.opacity(0.8)),
                                         at: CGPoint(x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 - 8))
                            }
                        }
                    }
                    for d in dots {
                        let c = pt(d.right, d.fwd)
                        let r: CGFloat = d.lit ? 22 : 15
                        if d.lit {
                            ctx.fill(Path(ellipseIn: CGRect(x: c.x - 34, y: c.y - 34, width: 68, height: 68)), with: .color((d.color ?? .yellow).opacity(0.3)))
                        }
                        let col: Color = d.lit ? (d.color ?? .yellow) : (d.color != nil ? .gray : (d.visible ? .green : .gray))
                        let disc = Path(ellipseIn: CGRect(x: c.x - r, y: c.y - r, width: 2 * r, height: 2 * r))
                        ctx.fill(disc, with: .color(col))
                        if !d.lit, d.visible, let pc = d.color { ctx.stroke(disc, with: .color(pc), lineWidth: 4) }
                        if d.id == selected {
                            ctx.stroke(Path(ellipseIn: CGRect(x: c.x - r - 5, y: c.y - r - 5, width: 2 * r + 10, height: 2 * r + 10)), with: .color(.white), lineWidth: 2)
                        }
                        ctx.draw(Text(d.label).font(.caption.bold()).foregroundColor(.black), at: c)
                    }
                }
                Color.clear.contentShape(Rectangle())
                    .onTapGesture { loc in
                        guard let onTap = onTap else { return }
                        let best = dots.min { a, b in
                            let pa = pt(a.right, a.fwd), pb = pt(b.right, b.fwd)
                            return hypot(pa.x - loc.x, pa.y - loc.y) < hypot(pb.x - loc.x, pb.y - loc.y)
                        }
                        if let b = best {
                            let p = pt(b.right, b.fwd)
                            if hypot(p.x - loc.x, p.y - loc.y) < 50 { onTap(b.id) }
                        }
                    }
            }
        }
    }
}
