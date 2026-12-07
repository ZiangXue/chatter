// Playback of a recorded session: the hub microphone audio, the enrollment clips, the positions the hub received and the
// bindings are replayed in real time through a FRESH engine (same code and parameters as live). Nothing is written: the
// recording and its logged inference stay untouched, and the playback outputs are not saved.
import AVFoundation
import SwiftUI

final class Playback: ObservableObject {
    let id: String
    @Published var dots: [MapDot] = []
    @Published var enrolled: [EnrolledPerson] = []
    @Published var voices: [VoiceLane] = []
    @Published var status = "loading…"
    @Published var seconds = 0.0
    @Published var duration = 0.0
    @Published var playing = false
    @Published var fovDeg: Float? = nil
    @Published var sound = false { didSet { updateSound() } }

    private struct Person { var id: Int; var x: Float; var z: Float; var right: Float; var fwd: Float; var vis: Bool }
    private struct PosEv { var t: Double; var people: [Person] }
    private struct EnrollEv { var t: Double; var orig: Int; var name: String; var file: String; var track: Int? }
    private struct BindEv { var t: Double; var orig: Int; var track: Int }

    private let dir: URL
    private let models: SpeechModels
    private let g: PositionsG?
    private var audio: [Float] = []
    private var posEvents: [PosEv] = []
    private var enrollEvents: [EnrollEv] = []
    private var bindEvents: [BindEv] = []

    // state touched on q only
    private let q = DispatchQueue(label: "playback")
    private var engine: Engine
    private var pushed = 0, posIdx = 0, enrollIdx = 0, bindIdx = 0
    private var cur: [Person] = []
    private var history: [(t: Double, p: [Int: SIMD2<Float>])] = []
    private var lastPerson: [Int: Double] = [:], lastLane: [Int: Double] = [:]
    private var origToNew: [Int: Int] = [:]
    private var turn: TurnTaking? = TurnModel.load().map { TurnTaking(model: $0) }
    private var turnRatio: [Int: [Int: Double]] = [:]
    private var names: [Int: String] = [:], tracks: [Int: Int] = [:]
    private var gen = 0

    private var timer: Timer?
    private var wallStart = 0.0, base = 0.0
    private var player: AVAudioPlayer?
    private let litWindow = 1.0

    init?(dir: URL, models: SpeechModels, g: PositionsG?) {
        self.dir = dir; self.id = String(dir.lastPathComponent.dropFirst(8)); self.models = models; self.g = g
        engine = Engine(models: models)
        guard load() else { return nil }
        duration = Double(audio.count) / 16000
        status = "ready"
    }

    // MARK: loading (read-only)

    private func load() -> Bool {
        let fm = FileManager.default
        guard let d = try? Data(contentsOf: dir.appendingPathComponent("audio_hub.wav")), d.count > 44 else { return false }
        audio = d.withUnsafeBytes { raw -> [Float] in
            let p = raw.bindMemory(to: Int16.self)
            return (22..<p.count).map { Float(Int16(littleEndian: p[$0])) / 32768 }
        }
        var startHost = 0.0
        if let sd = try? Data(contentsOf: dir.appendingPathComponent("audio_hub.wav.json")),
           let o = try? JSONSerialization.jsonObject(with: sd) as? [String: Any], let h = o["start_host"] as? Double { startHost = h }
        if let cd = try? Data(contentsOf: dir.appendingPathComponent("iphone/camera.json")),
           let o = try? JSONSerialization.jsonObject(with: cd) as? [String: Any],
           let k = o["intrinsics_row_major_fx_0_cx_0_fy_cy_0_0_1"] as? [Double], let w = o["image_width"] as? Double, k.count == 9, k[0] > 0 {
            fovDeg = Float(2 * atan(w / (2 * k[0])) * 180 / .pi)
        }
        guard let text = try? String(contentsOf: dir.appendingPathComponent("events.jsonl"), encoding: .utf8) else { return false }
        var clips: [Int: String] = [:]
        var firstEnroll: [Int: (Double, String, Int?)] = [:]
        for line in text.split(separator: "\n") {
            guard let o = try? JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any], let kind = o["kind"] as? String,
                  let host = o["host"] as? Double else { continue }
            let t = host - startHost
            switch kind {
            case "pos_rx":
                let ps = (o["people"] as? [[Any]] ?? []).compactMap { a -> Person? in
                    guard a.count >= 6, let i = (a[0] as? NSNumber)?.intValue else { return nil }
                    return Person(id: i, x: (a[1] as? NSNumber)?.floatValue ?? 0, z: (a[2] as? NSNumber)?.floatValue ?? 0,
                                  right: (a[3] as? NSNumber)?.floatValue ?? 0, fwd: (a[4] as? NSNumber)?.floatValue ?? 0,
                                  vis: (a[5] as? NSNumber)?.boolValue ?? true)
                }
                posEvents.append(PosEv(t: t, people: ps))
            case "enroll_clip":
                if let f = o["file"] as? String, let i = (o["index"] as? NSNumber)?.intValue { clips[i] = f }
            case "enroll":
                if let i = (o["index"] as? NSNumber)?.intValue, firstEnroll[i] == nil {
                    let tr = (o["track"] as? NSNumber)?.intValue
                    firstEnroll[i] = (t, o["name"] as? String ?? "Person", tr.flatMap { $0 >= 0 ? $0 : nil })
                }
            case "bind":
                if let p = (o["person"] as? NSNumber)?.intValue, let tr = (o["track"] as? NSNumber)?.intValue { bindEvents.append(BindEv(t: t, orig: p, track: tr)) }
            default: break
            }
        }
        // a person enrolled before the recording started has a clip but no enroll event in this session: available from t = 0
        for (i, f) in clips.sorted(by: { $0.key < $1.key }) where fm.fileExists(atPath: dir.appendingPathComponent(f).path) {
            let e = firstEnroll[i]
            let nm = e?.1 ?? f.replacingOccurrences(of: ".wav", with: "").split(separator: "_").dropFirst(2).joined(separator: "_")
            enrollEvents.append(EnrollEv(t: e?.0 ?? 0, orig: i, name: nm, file: f, track: e?.2))
        }
        enrollEvents.sort { $0.t < $1.t }
        posEvents.sort { $0.t < $1.t }; bindEvents.sort { $0.t < $1.t }
        return true
    }

    // MARK: transport

    func toggle() {
        if playing { pause() } else { if seconds >= duration { restart() } else { resume() } }
    }

    func resume() {
        guard !playing else { return }
        base = seconds; wallStart = CACurrentMediaTime(); playing = true
        timer = Timer.scheduledTimer(withTimeInterval: 1, repeats: true) { [weak self] _ in self?.tick() }
        updateSound(); tick()
    }

    func pause() {
        timer?.invalidate(); timer = nil; playing = false; player?.pause()
    }

    /// New engine and clock from zero (the previous playback outputs are discarded, not saved).
    func restart() {
        pause(); gen += 1; let my = gen
        player?.stop(); player = nil
        seconds = 0; dots = []; enrolled = []; voices = []; status = "ready"
        q.async {
            guard my == self.gen else { return }
            self.engine = Engine(models: self.models)
            self.turn = TurnModel.load().map { TurnTaking(model: $0) }; self.turnRatio = [:]
            self.pushed = 0; self.posIdx = 0; self.enrollIdx = 0; self.bindIdx = 0; self.cur = []; self.history = []
            self.lastPerson = [:]; self.lastLane = [:]; self.origToNew = [:]; self.names = [:]; self.tracks = [:]
            DispatchQueue.main.async { if my == self.gen { self.resume() } }
        }
    }

    func close() { pause(); gen += 1; player?.stop(); player = nil }

    private func updateSound() {
        if sound, playing {
            if player == nil { player = try? AVAudioPlayer(contentsOf: dir.appendingPathComponent("audio_hub.wav")) }
            player?.currentTime = seconds; player?.volume = 1; player?.play()
        } else { player?.pause() }
    }

    // MARK: one second of playback

    private func tick() {
        let pos = min(duration, base + (CACurrentMediaTime() - wallStart))
        let my = gen
        q.async {
            guard my == self.gen else { return }
            // audio up to the playback clock
            let upto = min(self.audio.count, Int(pos * 16000))
            if upto > self.pushed { self.engine.push(Array(self.audio[self.pushed..<upto])); self.pushed = upto }
            // enrollments (from the saved clips) at the time they were made
            while self.enrollIdx < self.enrollEvents.count, self.enrollEvents[self.enrollIdx].t <= pos {
                let e = self.enrollEvents[self.enrollIdx]; self.enrollIdx += 1
                if let d = try? Data(contentsOf: self.dir.appendingPathComponent(e.file)), d.count > 44 {
                    let clip = d.withUnsafeBytes { raw -> [Float] in
                        let p = raw.bindMemory(to: Int16.self); return (22..<p.count).map { Float(Int16(littleEndian: p[$0])) / 32768 } }
                    if let idx = self.engine.enrollAudio(name: e.name, audio: clip) {
                        self.origToNew[e.orig] = idx; self.names[idx] = e.name
                        if let t = e.track { self.tracks = self.tracks.filter { $0.value != t }; self.tracks[idx] = t }
                    }
                }
            }
            while self.bindIdx < self.bindEvents.count, self.bindEvents[self.bindIdx].t <= pos {
                let b = self.bindEvents[self.bindIdx]; self.bindIdx += 1
                if let idx = self.origToNew[b.orig] { self.tracks = self.tracks.filter { $0.value != b.track }; self.tracks[idx] = b.track }
            }
            // positions the hub had received by now
            while self.posIdx < self.posEvents.count, self.posEvents[self.posIdx].t <= pos {
                let ev = self.posEvents[self.posIdx]; self.posIdx += 1
                self.cur = ev.people
                var d: [Int: SIMD2<Float>] = [:]
                for p in ev.people { d[p.id] = SIMD2(p.x, p.z) }
                self.history.append((ev.t, d))
                let w = self.g?.win_s ?? 10
                self.history.removeAll { ev.t - $0.t > w }
            }
            let grp = self.groups()

            var msStep = 0.0, lag = 0.0, nv = 0, nu = 0
            var litP = Set<Int>(), litL = Set<Int>(), lanes: [Int] = [], lm: [Int: (person: Int, sim: Float)] = [:]
            let avail = self.engine.available()
            if avail > 2 {
                let w0 = CACurrentMediaTime()
                let r = self.engine.stepTo(avail)
                msStep = (CACurrentMediaTime() - w0) * 1000; lag = avail - r.outEnd; nv = r.voices; nu = r.units
                for s in r.psegs { self.lastPerson[s.who] = max(self.lastPerson[s.who] ?? -1, s.b) }
                for s in r.segs where s.who >= 0 { self.lastLane[s.who] = max(self.lastLane[s.who] ?? -1, s.b) }
                litP = Set(self.lastPerson.filter { $0.value > r.outEnd - self.litWindow }.map { $0.key })
                litL = Set(self.lastLane.filter { $0.value > r.outEnd - self.litWindow }.map { $0.key })
                lanes = Set(self.lastLane.keys).union(r.newLanes).sorted()
                lm = self.engine.laneMatches()
                if let tt = self.turn {
                    tt.add(r.psegs.map { (who: $0.who, a: $0.a, b: $0.b) })
                    self.turnRatio = tt.ratios(self.engine.enrolledIndices, at: avail)
                }
            }
            let people = self.names.keys.sorted().map { EnrolledPerson(id: $0, name: self.names[$0] ?? "?", track: self.tracks[$0], lit: litP.contains($0)) }
            let dots: [MapDot] = self.cur.map { p in
                let who = people.first { $0.track == p.id }
                return MapDot(id: p.id, label: who?.name ?? "P\(p.id)", right: p.right, fwd: p.fwd, visible: p.vis,
                              lit: who?.lit ?? false, group: grp[p.id], color: who.map { PersonColor.of($0.id) })
            }
            let voices = lanes.map { l in
                VoiceLane(id: l, lit: litL.contains(l), like: lm[l].flatMap { $0.sim >= HubModel.likeThreshold ? $0.person : nil })
            }
            let st = String(format: "playback · audio %.0f s · output lag %.1f s · step %.0f ms · %d voices, %d units", avail, lag, msStep, nv, nu)
            DispatchQueue.main.async {
                guard my == self.gen else { return }
                self.seconds = pos; self.dots = dots; self.enrolled = people; self.voices = voices; self.status = st
                if pos >= self.duration { self.pause(); self.status += " · finished" }
            }
        }
    }

    private func groups() -> [Int: Int] {
        guard let g = g else { return [:] }
        let ids = Array(Set(cur.map { $0.id })).sorted()
        guard ids.count >= 2 else { return Dictionary(uniqueKeysWithValues: ids.map { ($0, 0) }) }
        var D = [[Double]](repeating: [Double](repeating: .nan, count: ids.count), count: ids.count)
        for i in ids.indices {
            D[i][i] = 0
            for j in ids.indices where j > i {
                var s = 0.0, n = 0.0
                for snap in history { if let a = snap.p[ids[i]], let b = snap.p[ids[j]] { s += Double(simd_distance(a, b)); n += 1 } }
                if n > 0 { D[i][j] = s / n; D[j][i] = s / n }
            }
        }
        let person = Dictionary(tracks.map { ($0.value, $0.key) }, uniquingKeysWith: { a, _ in a })   // track -> person index
        var R = [[Double]](repeating: [Double](repeating: 1, count: ids.count), count: ids.count)
        for i in ids.indices { for j in ids.indices where j != i {
            if let a = person[ids[i]], let b = person[ids[j]], let r = turnRatio[a]?[b] { R[i][j] = r }
        } }
        let (_, lab) = g.groups(D, ratio: R)
        return Dictionary(uniqueKeysWithValues: zip(ids, lab))
    }

    func hasPosition(_ p: EnrolledPerson) -> Bool {
        guard let t = p.track else { return false }
        return dots.contains { $0.id == t && $0.visible }
    }
}

struct PlaybackPanel: View {
    @ObservedObject var pb: Playback
    let close: () -> Void

    private func clock(_ s: Double) -> String { String(format: "%d:%02d", Int(s) / 60, Int(s) % 60) }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                Text("Playback").font(.subheadline.bold())
                Text(pb.id).font(.caption.monospaced()).foregroundColor(.gray)
                Text("The recorded audio, enrollments and positions are run through a fresh engine in real time. Nothing is saved and the recording is not changed.")
                    .font(.caption).foregroundColor(.gray)
                ProgressView(value: min(pb.seconds, max(pb.duration, 1)), total: max(pb.duration, 1))
                Text("\(clock(pb.seconds)) / \(clock(pb.duration))").font(.caption.monospaced())
                HStack {
                    Button(pb.playing ? "Pause" : (pb.seconds >= pb.duration && pb.duration > 0 ? "Replay" : "Play")) { pb.toggle() }
                        .buttonStyle(.borderedProminent)
                    Button("Restart") { pb.restart() }.buttonStyle(.bordered)
                    Toggle("Sound", isOn: $pb.sound).font(.caption)
                }

                Divider().background(Color.gray)
                Text("People (enrolled)").font(.subheadline.bold())
                if pb.enrolled.isEmpty { Text("Nobody enrolled yet in this playback.").font(.caption).foregroundColor(.gray) }
                ForEach(pb.enrolled) { p in
                    HStack {
                        let c = PersonColor.of(p.id)
                        Circle().fill(p.lit ? c : Color.gray)
                            .overlay(Circle().stroke(c, lineWidth: !p.lit && pb.hasPosition(p) ? 3 : 0))
                            .frame(width: 18, height: 18)
                        Text(p.name).bold()
                        Text(p.track.map { "P\($0)" } ?? "no position").font(.caption).foregroundColor(.gray)
                        Spacer()
                    }
                }

                Divider().background(Color.gray)
                Text("Voices found without enrollment").font(.subheadline.bold())
                LazyVGrid(columns: [GridItem(.adaptive(minimum: 120))], spacing: 8) {
                    ForEach(pb.voices) { v in
                        Text("Voice \(v.id + 1)" + (v.like.flatMap { i in pb.enrolled.first { $0.id == i }?.name }.map { " (~\($0))" } ?? ""))
                            .font(.caption.bold()).padding(6).frame(maxWidth: .infinity)
                            .background(v.lit ? (v.like.map { PersonColor.of($0) } ?? PersonColor.voice) : Color.gray.opacity(0.3))
                            .foregroundColor(v.lit ? .black : .white).cornerRadius(6)
                    }
                }

                Divider().background(Color.gray)
                Text(pb.status).font(.caption.monospaced()).foregroundColor(.gray)
                Button("Close playback") { close() }.font(.caption)
            }
            .padding(16)
        }
        .background(Color(white: 0.1))
    }
}
