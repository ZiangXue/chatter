// iPad hub: microphone + Engine (both pipelines at once) + positions from the iPhone + positional G, drawn as one graph.
// Enrollment: select a person's dot (from the iPhone's positions), type a name, press "Enroll 5 s" while that person
// speaks alone; the 5 s sample becomes their voice reference and the name is bound to that position track.
// Log (Documents/hub_*.jsonl): step outputs, enrollments, groups, positions. No audio is stored.
import AVFoundation
import Combine
import QuartzCore
import SwiftUI

struct EnrolledPerson: Identifiable {
    let id: Int                 // index in the engine's enrollment
    var name: String
    var track: Int?             // position track id from the iPhone
    var lit = false
}

struct VoiceLane: Identifiable {
    let id: Int
    var lit = false
}

final class HubModel: ObservableObject {
    let link = Link(role: .hub)
    @Published var enrolled: [EnrolledPerson] = []
    @Published var voices: [VoiceLane] = []
    @Published var groups: [Int: Int] = [:]                // track id -> group label
    @Published var selected: Int? = nil
    @Published var enrollName = "Person 1"
    @Published var enrollCountdown: Int? = nil
    @Published var message = ""
    @Published var status = "starting"
    @Published var modelsOK = true

    private let mic = Mic()
    private var _engine: Engine?
    private let elock = NSLock()
    private var engine: Engine? {
        get { elock.lock(); defer { elock.unlock() }; return _engine }
        set { elock.lock(); _engine = newValue; elock.unlock() }
    }
    private var linkSub: AnyCancellable?
    private var models: SpeechModels?
    private let eq = DispatchQueue(label: "engine")
    private let g = PositionsG.load()
    private var timer: Timer?
    private var history: [(t: Double, p: [Int: SIMD2<Float>])] = []
    private let hlock = NSLock()
    private var lastPerson: [Int: Double] = [:]
    private var lastLane: [Int: Double] = [:]
    private var log: FileHandle?
    private let litWindow = 1.0                            // lit = spoke during the last second of output

    func start() {
        openLog()
        do { models = try SpeechModels(); engine = Engine(models: models!) } catch { modelsOK = false; status = "models failed: \(error)" }
        link.onPositions = { [weak self] ps, now in self?.addPositions(ps, now) }
        linkSub = link.objectWillChange.sink { [weak self] _ in self?.objectWillChange.send() }
        link.start()
        AVAudioApplication.requestRecordPermission { ok in
            DispatchQueue.main.async {
                guard ok else { self.status = "microphone permission denied"; return }
                self.mic.onSamples = { [weak self] s in self?.engine?.push(s) }
                do { try self.mic.start() } catch { self.status = "microphone failed: \(error)" }
            }
        }
        timer = Timer.scheduledTimer(withTimeInterval: 1.0, repeats: true) { [weak self] _ in self?.tick() }
        UIApplication.shared.isIdleTimerDisabled = true
    }

    func reset() {
        eq.async {
            guard let m = self.models else { return }
            self.engine = Engine(models: m); self.lastPerson = [:]; self.lastLane = [:]
            DispatchQueue.main.async { self.enrolled = []; self.voices = []; self.enrollName = "Person 1"; self.message = "reset" }
            self.write(["kind": "reset"])
        }
    }

    // MARK: positions and G

    private func addPositions(_ ps: [PosPerson], _ now: Double) {
        var d: [Int: SIMD2<Float>] = [:]
        for p in ps { d[p.id] = SIMD2(p.x, p.z) }
        hlock.lock(); history.append((now, d)); history.removeAll { now - $0.t > (g?.win_s ?? 10) }; hlock.unlock()
    }

    private func computeGroups() -> [Int: Int] {
        guard let g = g else { return [:] }
        hlock.lock(); let h = history; hlock.unlock()
        let ids = Array(Set(link.people.map { $0.id })).sorted()
        guard ids.count >= 2 else { return Dictionary(uniqueKeysWithValues: ids.map { ($0, 0) }) }
        var D = [[Double]](repeating: [Double](repeating: .nan, count: ids.count), count: ids.count)
        for i in ids.indices {
            D[i][i] = 0
            for j in ids.indices where j > i {
                var s = 0.0, n = 0.0
                for snap in h { if let a = snap.p[ids[i]], let b = snap.p[ids[j]] { s += Double(simd_distance(a, b)); n += 1 } }
                if n > 0 { D[i][j] = s / n; D[j][i] = s / n }
            }
        }
        let (_, lab) = g.groups(D)
        return Dictionary(uniqueKeysWithValues: zip(ids, lab))
    }

    // MARK: engine tick (1 s)

    private func tick() {
        let grp = computeGroups()
        groups = grp
        eq.async {
            guard let e = self.engine else { return }
            let avail = e.available()
            guard avail > 2 else { return }
            let r = e.stepTo(avail)
            for s in r.psegs { self.lastPerson[s.who] = max(self.lastPerson[s.who] ?? -1, s.b) }
            for s in r.segs where s.who >= 0 { self.lastLane[s.who] = max(self.lastLane[s.who] ?? -1, s.b) }
            let litP = Set(self.lastPerson.filter { $0.value > r.outEnd - self.litWindow }.map { $0.key })
            let litL = Set(self.lastLane.filter { $0.value > r.outEnd - self.litWindow }.map { $0.key })
            let lanes = Set(self.lastLane.keys).union(r.newLanes).sorted()
            self.write(["kind": "step", "t": r.t, "out_end": r.outEnd, "segs": r.segs.map { [$0.who, $0.a, $0.b] as [Any] },
                        "psegs": r.psegs.map { [$0.who, $0.a, $0.b] as [Any] }, "voices": r.voices, "units": r.units,
                        "ms_seg": r.msSeg, "ms_emb": r.msEmb,
                        "groups": grp.map { [$0.key, $0.value] }, "positions": self.link.people.map { [$0.id, $0.x, $0.z] as [Any] }])
            DispatchQueue.main.async {
                for i in self.enrolled.indices { self.enrolled[i].lit = litP.contains(self.enrolled[i].id) }
                self.voices = lanes.map { VoiceLane(id: $0, lit: litL.contains($0)) }
                self.status = String(format: "audio %.0f s · output lag %.1f s · step %.0f ms (seg %.0f, emb %.0f) · %d voices, %d units · mic %.0f dBFS",
                                     avail, avail - r.outEnd, r.msSeg + r.msEmb, r.msSeg, r.msEmb, r.voices, r.units, self.mic.level)
            }
        }
    }

    // MARK: enrollment

    func enroll() {
        guard enrollCountdown == nil, let e = engine else { return }
        let name = enrollName.trimmingCharacters(in: .whitespaces).isEmpty ? "Person \(enrolled.count + 1)" : enrollName
        let track = selected
        let t0 = e.available()
        enrollCountdown = 5; message = "\(name): speak alone for 5 s"
        for k in 1...5 {
            DispatchQueue.main.asyncAfter(deadline: .now() + Double(k)) { self.enrollCountdown = k < 5 ? 5 - k : nil }
        }
        DispatchQueue.main.asyncAfter(deadline: .now() + 5.3) {
            self.eq.async {
                guard let e = self.engine else { return }
                let a = e.audio(t0, t0 + 5)
                var en: Float = 0
                for v in a { en += v * v }
                let db = 10 * log10(en / Float(max(1, a.count)) + 1e-12)
                let idx = e.enrollAudio(name: name, audio: a)
                self.write(["kind": "enroll", "name": name, "t0": t0, "track": track ?? -1, "dbfs": db, "index": idx ?? -1])
                DispatchQueue.main.async {
                    guard let idx = idx else { self.message = "enrollment failed (no audio)"; return }
                    if let i = self.enrolled.firstIndex(where: { $0.id == idx }) { self.enrolled[i].track = track ?? self.enrolled[i].track }
                    else { self.enrolled.append(EnrolledPerson(id: idx, name: name, track: track)) }
                    if let t = track { for i in self.enrolled.indices where self.enrolled[i].id != idx && self.enrolled[i].track == t { self.enrolled[i].track = nil } }
                    self.message = String(format: "%@ enrolled (%.0f dBFS)%@", name, db, db < -50 ? " — very quiet, enroll again closer" : "")
                    self.enrollName = "Person \(self.enrolled.count + 1)"; self.selected = nil
                }
            }
        }
    }

    /// Bind an enrolled person to the selected position track (after their track was lost and found again).
    func bind(_ person: Int) {
        guard let t = selected else { return }
        for i in enrolled.indices where enrolled[i].track == t { enrolled[i].track = nil }
        if let i = enrolled.firstIndex(where: { $0.id == person }) { enrolled[i].track = t }
        write(["kind": "bind", "person": person, "track": t]); selected = nil
    }

    var dots: [MapDot] {
        link.people.map { p in
            let who = enrolled.first { $0.track == p.id }
            return MapDot(id: p.id, label: who?.name ?? "P\(p.id)", right: p.right, fwd: p.fwd, visible: p.vis,
                          lit: who?.lit ?? false, group: groups[p.id])
        }
    }

    // MARK: log

    private func openLog() {
        let dir = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        let f = DateFormatter(); f.dateFormat = "yyyyMMdd_HHmmss"
        let url = dir.appendingPathComponent("hub_\(f.string(from: Date())).jsonl")
        FileManager.default.createFile(atPath: url.path, contents: nil)
        log = try? FileHandle(forWritingTo: url)
    }

    private func write(_ d: [String: Any]) {
        var d = d; d["host"] = CACurrentMediaTime()
        guard let log = log, let data = try? JSONSerialization.data(withJSONObject: d) else { return }
        log.write(data); log.write("\n".data(using: .utf8)!)
    }
}

struct HubView: View {
    @StateObject private var hub = HubModel()
    private var link: Link { hub.link }

    var body: some View {
        VStack(spacing: 0) {
            HStack {
                Text("Who talks to whom, and where").font(.headline)
                Text(link.connected.map { "positions: \($0)" + (link.rttMs.map { String(format: ", rtt %.0f ms", $0) } ?? "") } ?? "positions: waiting for iPhone")
                    .font(.caption).foregroundColor(link.connected == nil ? .orange : .green)
                Spacer()
            }
            .padding(.horizontal, 16).padding(.vertical, 8)
            HStack(spacing: 0) {
                FloorMap(dots: hub.dots, showDistances: false, selected: hub.selected) { id in
                    hub.selected = hub.selected == id ? nil : id
                }
                .background(Color(white: 0.06))
                panel.frame(width: 360)
            }
            Text(hub.status).font(.caption.monospaced()).foregroundColor(.gray)
                .frame(maxWidth: .infinity, alignment: .leading).padding(.horizontal, 16).padding(.vertical, 6)
        }
        .background(Color.black).foregroundColor(.white)
        .onAppear { hub.start() }
        .persistentSystemOverlays(.hidden)
        .statusBarHidden()
    }

    private var panel: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                Text("Enroll").font(.subheadline.bold())
                Text(hub.selected.map { "Position: P\($0)" } ?? "Tap a person on the map to bind the name to their position (optional).")
                    .font(.caption).foregroundColor(.gray)
                HStack {
                    TextField("Name", text: $hub.enrollName).textFieldStyle(.roundedBorder).foregroundColor(.black)
                    Button(hub.enrollCountdown.map { "\($0)…" } ?? "Enroll 5 s") { hub.enroll() }
                        .buttonStyle(.borderedProminent).disabled(hub.enrollCountdown != nil)
                }
                if !hub.message.isEmpty { Text(hub.message).font(.caption).foregroundColor(.yellow) }

                Divider().background(Color.gray)
                Text("People (5 s enrollment)").font(.subheadline.bold())
                if hub.enrolled.isEmpty { Text("Nobody enrolled yet.").font(.caption).foregroundColor(.gray) }
                ForEach(hub.enrolled) { p in
                    HStack {
                        Circle().fill(p.lit ? Color.yellow : Color.gray.opacity(0.4)).frame(width: 16, height: 16)
                        Text(p.name).bold()
                        Text(p.track.map { "P\($0)" } ?? "no position").font(.caption).foregroundColor(.gray)
                        Spacer()
                        if hub.selected != nil { Button("bind here") { hub.bind(p.id) }.font(.caption) }
                    }
                }

                Divider().background(Color.gray)
                Text("Voices found without enrollment").font(.subheadline.bold())
                Text("Self-built profiles: anonymous, not linked to positions.").font(.caption).foregroundColor(.gray)
                LazyVGrid(columns: [GridItem(.adaptive(minimum: 70))], spacing: 8) {
                    ForEach(hub.voices) { v in
                        Text("Voice \(v.id + 1)").font(.caption.bold()).padding(6).frame(maxWidth: .infinity)
                            .background(v.lit ? Color.yellow : Color.gray.opacity(0.3)).foregroundColor(v.lit ? .black : .white)
                            .cornerRadius(6)
                    }
                }

                Divider().background(Color.gray)
                Text("Lines join people in the same conversation group (from positions, last 10 s). A node lights while its enrolled person speaks.")
                    .font(.caption).foregroundColor(.gray)
                Button("Reset session") { hub.reset() }.font(.caption)
            }
            .padding(16)
        }
        .background(Color(white: 0.1))
    }
}
