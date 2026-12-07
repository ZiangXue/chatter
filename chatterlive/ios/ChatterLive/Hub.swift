// iPad hub: microphone + Engine (both pipelines at once) + positions from the iPhone + positional G, drawn as one graph.
// Enrollment: select a person's dot (from the iPhone's positions), type a name, press "Enroll 5 s" while that person
// speaks alone; the 5 s sample becomes their voice reference and the name is bound to that position track.
// Log (Documents/hub_*.jsonl): step outputs, enrollments, groups, positions. Audio is written to disk ONLY during an explicit
// recording session (Record button): Documents/session_<id>/ holds the hub microphone, every enrollment clip, all events and
// the positions received; the same button starts the iPhone's raw recording (video, LiDAR, audio) under the same id.
// Outside a session the enrollment clips live in memory only (waveform and playback) and vanish on reset or app exit.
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
    var like: Int? = nil          // enrolled person (engine index) this voice resembles, if close enough
}

final class HubModel: ObservableObject {
    let link = Link(role: .hub)
    @Published var enrolled: [EnrolledPerson] = []
    @Published var voices: [VoiceLane] = []
    @Published var groups: [Int: Int] = [:]                // track id -> group label
    @Published var selected: Int? = nil
    @Published var enrollName = "Person 1"
    @Published var enrollCountdown: Int? = nil
    @Published var enrollSeconds = 15                  // 5 / 10 / 15 / 30; the clip is saved whole, so it can be cut shorter offline
    @Published var message = ""
    @Published var status = "starting"
    @Published var modelsOK = true

    // Waveform (one bar per 50 ms, dB scaled) and in-memory enrollment playback.
    enum WaveMode { case live, recording, review }
    @Published var bars: [Float] = []
    @Published var waveMode: WaveMode = .live
    @Published var reviewIdx: Int? = nil
    @Published var playing: Int? = nil
    @Published var playStart: Date? = nil
    @Published var playDur = 1.0
    private var clips: [Int: [Float]] = [:]
    private var player: AVAudioPlayer?
    private var playToken = 0
    private let barSamples = 800, barCount = 100
    private var waveSum: Float = 0, waveN = 0
    private let mlock = NSLock()
    private var _muted = false
    private var muted: Bool {
        get { mlock.lock(); defer { mlock.unlock() }; return _muted }
        set { mlock.lock(); _muted = newValue; mlock.unlock() }
    }

    let recorder = SessionRecorder()
    // Recording session
    /// phase titles with the enrolled names filled in (first four people, in enrollment order)
    var phaseTitles: [String] {
        let n = enrolled.sorted { $0.id < $1.id }.map { $0.name }
        let a = n.count > 0 ? n[0] : "A", b = n.count > 1 ? n[1] : "B", c = n.count > 2 ? n[2] : "C", d = n.count > 3 ? n[3] : "D"
        return [
            "Sync beacon plays by itself (turn the iPad volume up); stay quiet and in place",
            "Enroll everyone: tap a dot, type the name, Enroll (one at a time, speak continuously)",
            "Solo round-robin: each person speaks alone for 15 s, in order (automatic)",
            "Two pairs talk at the same time: \(a)+\(b) | \(c)+\(d) (about 4 min)",
            "Swap partners: \(a)+\(c) | \(b)+\(d) (about 4 min)",
            "All four in one conversation (about 2 min)",
            "Press Stop: the end beacon plays, then both devices stop"]
    }
    static let phases = [
        "Sync beacon plays by itself (turn the iPad volume up); stay quiet and in place",
        "Enroll everyone: tap a dot, type the name, Enroll (one at a time, speak continuously)",
        "Solo round-robin: one person speaks alone, 15 s each, in order",
        "Two pairs: A+B talk, C+D talk at the same time (about 4 min)",
        "Swap partners: A+C talk, B+D talk (about 4 min)",
        "All four in one conversation (about 2 min)",
        "Press Stop: the end beacon plays, then both devices stop"]
    static let likeThreshold: Float = 0.4         // cosine: a self-built voice is labelled "~name" at or above this
    // Guided protocol: the iPad screen tells people what to do (no speech from the speaker) and every step is logged.
    static let turnS = 15.0, gapS = 2.0
    @Published var turnPerson: Int? = nil          // enrolled person whose solo turn is running
    @Published var turnSeconds = 0.0
    private var turnStartHost = 0.0
    private var rrToken = 0
    @Published var sessionActive = false
    @Published var sessionSeconds = 0.0
    @Published var phaseIdx = -1
    @Published var phaseSeconds = 0.0
    @Published var sensorStatus = ""
    struct SessionInfo: Identifiable { let id: String; let mb: Double; let hasIphone: Bool; let seconds: Double; let people: Int }
    @Published var playback: Playback? = nil
    @Published var sessions: [SessionInfo] = []
    @Published var exportID: String? = nil
    @Published var exportText = ""
    @Published var stopping = false
    private var pendingBeacon = false
    private var expected = -1, received = 0
    private var progresses: [String: Progress] = [:]
    private var exportTimer: Timer?
    private var sessionDir: URL?
    private var sessionLog: FileHandle?
    private var sessionStartHost = 0.0, phaseStartHost = 0.0
    private let wlock = NSLock()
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
    private let turnModel = TurnModel.load()
    private var turn: TurnTaking?                         // engine queue only
    private let tlock = NSLock()
    private var turnRatio: [Int: [Int: Double]] = [:]     // person index -> person index -> likelihood ratio (latest step)
    private var timer: Timer?
    private var history: [(t: Double, p: [Int: SIMD2<Float>])] = []
    private let hlock = NSLock()
    private var lastPerson: [Int: Double] = [:]
    private var lastLane: [Int: Double] = [:]
    private var log: FileHandle?
    private let litWindow = 1.0                            // lit = spoke during the last second of output

    func start() {
        UIDevice.current.isBatteryMonitoringEnabled = true
        openLog()
        do { models = try SpeechModels(); engine = Engine(models: models!); turn = turnModel.map { TurnTaking(model: $0) } } catch { modelsOK = false; status = "models failed: \(error)" }
        link.onPositions = { [weak self] ps, now, ts in self?.addPositions(ps, now, ts) }
        link.onSync = { [weak self] tSend, tRecv, tSensor in
            self?.write(["kind": "sync", "t_send": tSend, "t_recv": tRecv, "t_sensor": tSensor])
        }
        link.onStatus = { [weak self] t in DispatchQueue.main.async { self?.sensorStatus = t } }
        link.onManifest = { [weak self] j in DispatchQueue.main.async { self?.gotManifest(j) } }
        link.onResourceStart = { [weak self] name, pr in DispatchQueue.main.async { self?.progresses[name] = pr } }
        link.onResource = { [weak self] name, url, err in self?.gotResource(name, url, err) }
        refreshSessions()
        linkSub = link.objectWillChange.sink { [weak self] _ in self?.objectWillChange.send() }
        link.start()
        AVAudioApplication.requestRecordPermission { ok in
            DispatchQueue.main.async {
                guard ok else { self.status = "microphone permission denied"; return }
                self.mic.onSamples = { [weak self] s in
                    guard let self = self else { return }
                    self.feedWave(s)
                    self.recorder.append(s)
                    // While an enrollment is played back the speaker is heard by the mic: feed silence instead.
                    self.engine?.push(self.muted ? [Float](repeating: 0, count: s.count) : s)
                }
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
            self.turn = self.turnModel.map { TurnTaking(model: $0) }
            self.tlock.lock(); self.turnRatio = [:]; self.tlock.unlock()
            DispatchQueue.main.async {
                self.stopPlayback(); self.clips = [:]; self.bars = []; self.waveMode = .live; self.reviewIdx = nil
                self.enrolled = []; self.voices = []; self.enrollName = "Person 1"; self.message = "reset"
            }
            self.write(["kind": "reset"])
        }
    }

    // MARK: positions and G

    private func addPositions(_ ps: [PosPerson], _ now: Double, _ tSensor: Double) {
        if sessionActive {
            write(["kind": "pos_rx", "t_sensor": tSensor, "people": ps.map { [$0.id, $0.x, $0.z, $0.right, $0.fwd, $0.vis] as [Any] }])
        }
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
        // turn-taking: tracks bound to enrolled people get the audio likelihood ratio of their pair
        tlock.lock(); let tr = turnRatio; tlock.unlock()
        let person = Dictionary(enrolled.compactMap { p in p.track.map { ($0, p.id) } }, uniquingKeysWith: { a, _ in a })
        var R = [[Double]](repeating: [Double](repeating: 1, count: ids.count), count: ids.count)
        for i in ids.indices { for j in ids.indices where j != i {
            if let a = person[ids[i]], let b = person[ids[j]], let r = tr[a]?[b] { R[i][j] = r }
        } }
        let (_, lab) = g.groups(D, ratio: R)
        return Dictionary(uniqueKeysWithValues: zip(ids, lab))
    }

    // MARK: engine tick (1 s)

    private func tick() {
        let grp = computeGroups()
        groups = grp
        if sessionActive {
            let now = CACurrentMediaTime()
            sessionSeconds = now - sessionStartHost
            phaseSeconds = now - phaseStartHost
            if turnPerson != nil { turnSeconds = now - turnStartHost }
            if Int(sessionSeconds) % 10 == 0 {
                let d = UIDevice.current
                write(["kind": "power", "battery": d.batteryLevel, "state": d.batteryState.rawValue,
                       "thermal": ProcessInfo.processInfo.thermalState.rawValue, "low_power": ProcessInfo.processInfo.isLowPowerModeEnabled])
            }
            // the command is dropped if the iPhone was not connected yet: repeat until it reports that it records
            if pendingBeacon, !stopping, sensorStatus.hasPrefix("rec") || link.connected == nil || sessionSeconds > 6 {
                pendingBeacon = false; playBeacon("start")
            }
            if link.connected != nil, !sensorStatus.hasPrefix("rec"), let id = sessionDir?.lastPathComponent.dropFirst(8) {
                link.command("rec_start", String(id))
                if phaseIdx >= 0 { link.command("mark", phaseTitles[phaseIdx]) }
            }
        }
        eq.async {
            guard let e = self.engine else { return }
            let avail = e.available()
            guard avail > 2 else { return }
            let w0 = CACurrentMediaTime()
            let r = e.stepTo(avail)
            let msStep = (CACurrentMediaTime() - w0) * 1000
            for s in r.psegs { self.lastPerson[s.who] = max(self.lastPerson[s.who] ?? -1, s.b) }
            for s in r.segs where s.who >= 0 { self.lastLane[s.who] = max(self.lastLane[s.who] ?? -1, s.b) }
            let litP = Set(self.lastPerson.filter { $0.value > r.outEnd - self.litWindow }.map { $0.key })
            let litL = Set(self.lastLane.filter { $0.value > r.outEnd - self.litWindow }.map { $0.key })
            let lanes = Set(self.lastLane.keys).union(r.newLanes).sorted()
            let lm = e.laneMatches()
            var turnLog: [[Any]] = []
            if let tt = self.turn {
                let w1 = CACurrentMediaTime()
                tt.add(r.psegs.map { (who: $0.who, a: $0.a, b: $0.b) })
                let ratios = tt.ratios(e.enrolledIndices, at: avail)
                self.tlock.lock(); self.turnRatio = ratios; self.tlock.unlock()
                for (p, row) in tt.last { for (q, y) in row where q > p { turnLog.append([p, q, y, ratios[p]?[q] ?? 1]) } }
                turnLog.append(["ms", (CACurrentMediaTime() - w1) * 1000])
            }
            self.write(["kind": "step", "t": r.t, "out_end": r.outEnd, "segs": r.segs.map { [$0.who, $0.a, $0.b] as [Any] },
                        "psegs": r.psegs.map { [$0.who, $0.a, $0.b] as [Any] }, "voices": r.voices, "units": r.units,
                        "ms_seg": r.msSeg, "ms_emb": r.msEmb, "lane_match": lm.map { [$0.key, $0.value.person, $0.value.sim] as [Any] }, "ms_step": msStep, "lag": avail - r.outEnd,
                        "thermal": ProcessInfo.processInfo.thermalState.rawValue, "low_power": ProcessInfo.processInfo.isLowPowerModeEnabled,
                        "turn": turnLog, "groups": grp.map { [$0.key, $0.value] }, "positions": self.link.people.map { [$0.id, $0.x, $0.z] as [Any] }])
            DispatchQueue.main.async {
                for i in self.enrolled.indices { self.enrolled[i].lit = litP.contains(self.enrolled[i].id) }
                self.voices = lanes.map { l in
                    VoiceLane(id: l, lit: litL.contains(l), like: lm[l].flatMap { $0.sim >= HubModel.likeThreshold ? $0.person : nil })
                }
                self.status = String(format: "audio %.0f s · output lag %.1f s · step %.0f ms (seg %.0f, emb %.0f) · %d voices, %d units · mic %.0f dBFS · battery %.0f%%",
                                     avail, avail - r.outEnd, r.msSeg + r.msEmb, r.msSeg, r.msEmb, r.voices, r.units, self.mic.level, max(0, UIDevice.current.batteryLevel) * 100)
            }
        }
    }

    // MARK: enrollment

    func enroll() {
        guard enrollCountdown == nil, let e = engine else { return }
        let name = enrollName.trimmingCharacters(in: .whitespaces).isEmpty ? "Person \(enrolled.count + 1)" : enrollName
        let track = selected
        let t0 = e.available()
        stopPlayback(); bars = []; waveMode = .recording; reviewIdx = nil
        let N = enrollSeconds
        enrollCountdown = N; message = "\(name): speak alone for \(N) s"
        for k in 1...N {
            DispatchQueue.main.asyncAfter(deadline: .now() + Double(k)) { self.enrollCountdown = k < N ? N - k : nil }
        }
        DispatchQueue.main.asyncAfter(deadline: .now() + Double(N) + 0.3) {
            self.eq.async {
                guard let e = self.engine else { return }
                let a = e.audio(t0, t0 + Double(N))
                var en: Float = 0
                for v in a { en += v * v }
                let db = 10 * log10(en / Float(max(1, a.count)) + 1e-12)
                // Level of the speech itself: loudest half of the 50 ms chunks (the whole-clip average includes pauses).
                let pw = stride(from: 0, to: a.count, by: 800).map { i -> Float in
                    let c = a[i..<min(i + 800, a.count)]; return c.reduce(0) { $0 + $1 * $1 } / Float(c.count) }.sorted()
                let top = pw.suffix(max(1, pw.count / 2))
                let dbSpeech = 10 * log10(top.reduce(0, +) / Float(top.count) + 1e-12)
                let idx = e.enrollAudio(name: name, audio: a)
                self.write(["kind": "enroll", "name": name, "t0": t0, "track": track ?? -1, "dbfs": db, "dbfs_speech": dbSpeech, "index": idx ?? -1])
                DispatchQueue.main.async {
                    guard let idx = idx else { self.message = "enrollment failed (no audio)"; self.waveMode = .live; return }
                    if self.sessionActive { self.saveClip(idx, name, a, t0) }
                    self.clips[idx] = a; self.bars = self.barsFrom(a); self.waveMode = .review; self.reviewIdx = idx
                    if let i = self.enrolled.firstIndex(where: { $0.id == idx }) { self.enrolled[i].track = track ?? self.enrolled[i].track }
                    else { self.enrolled.append(EnrolledPerson(id: idx, name: name, track: track)) }
                    if let t = track { for i in self.enrolled.indices where self.enrolled[i].id != idx && self.enrolled[i].track == t { self.enrolled[i].track = nil } }
                    self.message = String(format: "%@ enrolled, %d s (speech %.0f dBFS, average %.0f)%@", name, N, dbSpeech, db,
                                          dbSpeech < -62 ? " — very quiet, enroll again closer" : "")
                    self.enrollName = "Person \(self.enrolled.count + 1)"; self.selected = nil
                }
            }
        }
    }

    // MARK: recording session

    private func saveClip(_ idx: Int, _ name: String, _ a: [Float], _ t0: Double) {
        guard let dir = sessionDir else { return }
        let safe = name.filter { $0.isLetter || $0.isNumber }
        let file = "enroll_\(idx)_\(safe.isEmpty ? "x" : safe).wav"
        try? wav(a).write(to: dir.appendingPathComponent(file))
        write(["kind": "enroll_clip", "file": file, "index": idx, "name": name, "engine_t0": t0, "seconds": Double(a.count) / 16000])
    }

    /// Record button: one explicit session. Starts the hub's own recording and tells the iPhone to start its raw recording
    /// (camera video, LiDAR depth, poses, detections, microphone) under the same session id.
    func startSession() {
        guard !sessionActive else { return }
        let f = DateFormatter(); f.dateFormat = "yyyyMMdd_HHmmss"
        let id = f.string(from: Date())
        let dir = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0].appendingPathComponent("session_\(id)")
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let logURL = dir.appendingPathComponent("events.jsonl")
        FileManager.default.createFile(atPath: logURL.path, contents: nil)
        wlock.lock(); sessionLog = try? FileHandle(forWritingTo: logURL); wlock.unlock()
        sessionDir = dir
        var sys = utsname(); uname(&sys)
        let machine = withUnsafeBytes(of: &sys.machine) { String(cString: $0.bindMemory(to: CChar.self).baseAddress!) }
        let meta: [String: Any] = ["session": id, "device": machine, "os": UIDevice.current.systemVersion,
                                   "wall_start": ISO8601DateFormatter().string(from: Date()), "phases": phaseTitles,
                                   "sensor_connected": link.connected ?? "no",
                                   "clock": "CACurrentMediaTime; engine_t = seconds of audio since the engine was created"]
        if let d = try? JSONSerialization.data(withJSONObject: meta, options: [.prettyPrinted]) { try? d.write(to: dir.appendingPathComponent("meta.json")) }
        recorder.start(in: dir, name: "audio_hub.wav")
        sessionStartHost = CACurrentMediaTime(); phaseStartHost = sessionStartHost
        sessionSeconds = 0; phaseSeconds = 0; phaseIdx = 0; sessionActive = true; sensorStatus = ""
        link.command("rec_start", id)
        link.command("mark", phaseTitles[0])
        pendingBeacon = true; stopping = false
        // the beacon template, for offline cross-correlation
        try? wav(HubModel.beacon).write(to: dir.appendingPathComponent("beacon_template.wav"))
        let title0 = phaseTitles[0]
        eq.async {
            self.write(["kind": "session_start", "session": id, "engine_t": self.engine?.available() ?? -1, "sensor": self.link.connected ?? "none"])
            self.write(["kind": "phase", "index": 0, "name": title0])
        }
        // enrollments made before the session started
        for p in enrolled { if let c = clips[p.id] { saveClip(p.id, p.name, c, -1) } }
        message = link.connected == nil ? "recording the iPad only: no iPhone connected" : "recording session \(id)"
    }

    func nextPhase() {
        guard sessionActive, phaseIdx + 1 < HubModel.phases.count else { return }
        endTurn(); rrToken += 1
        phaseIdx += 1; phaseStartHost = CACurrentMediaTime(); phaseSeconds = 0
        let title = phaseTitles[phaseIdx]
        link.command("mark", title)
        let people = enrolled.sorted { $0.id < $1.id }.prefix(4).map { ["index": $0.id, "name": $0.name] }
        write(["kind": "phase", "index": phaseIdx, "name": title, "people": people])
        if phaseIdx == 2 { startRoundRobin() }
    }

    /// Phase 2: each enrolled person speaks alone for turnS seconds, in enrollment order; the screen shows whose turn it is.
    private func startRoundRobin() {
        let people = enrolled.sorted { $0.id < $1.id }
        rrToken += 1; let tok = rrToken
        var t = 2.0
        for p in people {
            DispatchQueue.main.asyncAfter(deadline: .now() + t) {
                guard tok == self.rrToken, self.sessionActive else { return }
                self.turnPerson = p.id; self.turnStartHost = CACurrentMediaTime(); self.turnSeconds = 0
                self.write(["kind": "turn_start", "person": p.id, "name": p.name, "planned_s": HubModel.turnS])
            }
            t += HubModel.turnS
            DispatchQueue.main.asyncAfter(deadline: .now() + t) { if tok == self.rrToken { self.endTurn() } }
            t += HubModel.gapS
        }
        DispatchQueue.main.asyncAfter(deadline: .now() + t) {
            if tok == self.rrToken, self.sessionActive { self.message = "round-robin finished: press Next phase" }
        }
    }

    private func endTurn() {
        guard let p = turnPerson else { return }
        write(["kind": "turn_end", "person": p, "seconds": CACurrentMediaTime() - turnStartHost])
        turnPerson = nil
    }

    /// Sync beacon: three chirps (up, up, down; 0.4-7 kHz, 1.15 s) from the iPad speaker. Both microphones record it, so the
    /// two audio files (and through them the two clocks) can be aligned by cross-correlation. The engine hears silence meanwhile.
    static let beacon: [Float] = {
        let sr = 16000.0
        func chirp(_ f0: Double, _ f1: Double, _ dur: Double) -> [Float] {
            let n = Int(dur * sr)
            return (0..<n).map { i in
                let t = Double(i) / sr
                let w = 0.5 - 0.5 * cos(2 * Double.pi * Double(i) / Double(n - 1))
                return Float(0.9 * w * sin(2 * Double.pi * (f0 * t + (f1 - f0) * t * t / (2 * dur))))
            }
        }
        func gap(_ d: Double) -> [Float] { [Float](repeating: 0, count: Int(d * sr)) }
        return chirp(400, 7000, 0.25) + gap(0.15) + chirp(400, 7000, 0.25) + gap(0.25) + chirp(7000, 400, 0.25)
    }()

    @discardableResult
    private func playBeacon(_ tag: String) -> Double {
        let dur = Double(HubModel.beacon.count) / 16000
        guard let p = try? AVAudioPlayer(data: wav(HubModel.beacon)) else { write(["kind": "beacon_failed", "tag": tag]); return 0 }
        stopPlayback(); player = p; muted = true; p.volume = 1
        p.prepareToPlay()
        let h0 = CACurrentMediaTime(); p.play(); let h1 = CACurrentMediaTime()
        write(["kind": "beacon", "tag": tag, "host_before_play": h0, "host_after_play": h1, "seconds": dur,
               "engine_t": engine?.available() ?? -1])
        DispatchQueue.main.asyncAfter(deadline: .now() + dur + 0.4) { if self.player === p { self.player = nil; self.muted = false } }
        return dur
    }

    /// Stop button: the end beacon plays first, then both devices stop.
    func stopSession() {
        guard sessionActive, !stopping else { return }
        stopping = true; pendingBeacon = false; rrToken += 1; endTurn()
        let dur = playBeacon("end")
        message = "ending: end beacon…"
        DispatchQueue.main.asyncAfter(deadline: .now() + dur + 0.6) { self.finishStop() }
    }

    private func finishStop() {
        link.command("rec_stop")
        write(["kind": "session_stop", "seconds": CACurrentMediaTime() - sessionStartHost, "audio_start_host": recorder.startHost])
        recorder.stop()
        sessionActive = false; phaseIdx = -1; stopping = false
        wlock.lock(); try? sessionLog?.close(); sessionLog = nil; wlock.unlock()
        message = "session saved on the iPad; wait for the iPhone to say \"saved\", then Export below"
        refreshSessions()
    }

    // MARK: sessions list and export (iPad files + the iPhone's files over the link)

    func refreshSessions() {
        let fm = FileManager.default
        let docs = fm.urls(for: .documentDirectory, in: .userDomainMask)[0]
        let dirs = ((try? fm.contentsOfDirectory(atPath: docs.path)) ?? []).filter { $0.hasPrefix("session_") }.sorted(by: >)
        func size(_ u: URL) -> Double {
            var t = 0.0
            for f in (fm.enumerator(at: u, includingPropertiesForKeys: [.fileSizeKey])?.allObjects as? [URL]) ?? [] {
                t += Double((try? f.resourceValues(forKeys: [.fileSizeKey]))?.fileSize ?? 0)
            }
            return t / 1e6
        }
        sessions = dirs.map { d in
            let u = docs.appendingPathComponent(d)
            // length from the hub audio file (16 kHz mono 16-bit, 44-byte header); people = enrollment clips saved in the session
            let audioBytes = (try? fm.attributesOfItem(atPath: u.appendingPathComponent("audio_hub.wav").path)[.size] as? Int) ?? 0
            let people = ((try? fm.contentsOfDirectory(atPath: u.path)) ?? []).filter { $0.hasPrefix("enroll_") && $0.hasSuffix(".wav") }.count
            return SessionInfo(id: String(d.dropFirst(8)), mb: size(u), hasIphone: fm.fileExists(atPath: u.appendingPathComponent("iphone").path),
                               seconds: Double(max(0, audioBytes - 44)) / 32000, people: people)
        }
    }

    /// Replay a recorded session through a fresh engine (read-only; nothing is saved).
    func openPlayback(_ id: String) {
        guard !sessionActive, exportID == nil, let m = models else { return }
        playback?.close()
        let dir = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0].appendingPathComponent("session_\(id)")
        guard let pb = Playback(dir: dir, models: m, g: g) else { message = "cannot open this session for playback (no hub audio?)"; return }
        playback = pb; selected = nil
        pb.resume()
    }

    func closePlayback() { playback?.close(); playback = nil }

    func export(_ id: String) {
        guard exportID == nil, !sessionActive else { return }
        exportID = id; expected = -1; received = 0; progresses = [:]
        guard link.connected != nil else {
            exportText = "iPhone not connected: exporting the iPad files only"
            finishExport(id); return
        }
        exportText = "asking the iPhone for its files…"
        // tell the iPhone what is already here, so only missing files are transferred
        let fm = FileManager.default
        let idir = fm.urls(for: .documentDirectory, in: .userDomainMask)[0].appendingPathComponent("session_\(id)/iphone")
        var have: [String: Int] = [:]
        for n in (try? fm.contentsOfDirectory(atPath: idir.path)) ?? [] {
            have[n] = (try? fm.attributesOfItem(atPath: idir.appendingPathComponent(n).path)[.size] as? Int) ?? -1
        }
        let arg = (try? JSONSerialization.data(withJSONObject: ["id": id, "have": have] as [String: Any])).flatMap { String(data: $0, encoding: .utf8) } ?? id
        link.command("send_session", arg)
        DispatchQueue.main.asyncAfter(deadline: .now() + 8) {
            if self.exportID == id, self.expected < 0 {
                self.exportText = "iPhone did not answer (no such session on the phone?): exporting the iPad files only"
                self.finishExport(id)
            }
        }
    }

    private func gotManifest(_ json: String) {
        guard let id = exportID, expected < 0 else { return }
        if json == "uptodate" {
            exportText = "the iPhone files are already on the iPad"
            finishExport(id, reuseZip: true); return
        }
        guard json != "busy", json != "empty", let d = json.data(using: .utf8), let arr = try? JSONSerialization.jsonObject(with: d) as? [[String: Any]], !arr.isEmpty else {
            exportText = json == "busy" ? "iPhone is still recording: exporting the iPad files only" : "iPhone has no files for this session: exporting the iPad files only"
            finishExport(id); return
        }
        expected = arr.count
        let total = arr.reduce(0) { $0 + ($1["b"] as? Int ?? 0) }
        exportText = String(format: "receiving %d files from the iPhone (%.0f MB)…", expected, Double(total) / 1e6)
        exportTimer?.invalidate()
        exportTimer = Timer.scheduledTimer(withTimeInterval: 1, repeats: true) { [weak self] _ in
            guard let self = self, self.exportID != nil, self.expected > 0 else { return }
            let cur = self.progresses.filter { !$0.value.isFinished }.map { "\($0.key.split(separator: "/").last ?? "") \(Int($0.value.fractionCompleted * 100)) %" }.joined(separator: ", ")
            self.exportText = "iPhone files \(self.received)/\(self.expected)  \(cur)"
        }
    }

    private func gotResource(_ name: String, _ url: URL?, _ err: Error?) {
        let parts = name.split(separator: "/").map(String.init)
        if let url = url, err == nil, parts.count == 2 {
            let fm = FileManager.default
            let dir = fm.urls(for: .documentDirectory, in: .userDomainMask)[0].appendingPathComponent("session_\(parts[0])/iphone")
            try? fm.createDirectory(at: dir, withIntermediateDirectories: true)
            let dest = dir.appendingPathComponent(parts[1])
            try? fm.removeItem(at: dest); try? fm.moveItem(at: url, to: dest)
        }
        DispatchQueue.main.async {
            self.received += 1
            if let id = self.exportID, self.expected > 0, self.received >= self.expected { self.finishExport(id) }
        }
    }

    private func finishExport(_ id: String, reuseZip: Bool = false) {
        exportTimer?.invalidate(); exportTimer = nil
        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        let src = docs.appendingPathComponent("session_\(id)")
        let out = docs.appendingPathComponent("export_\(id).zip")
        if reuseZip, FileManager.default.fileExists(atPath: out.path) {      // nothing new: share the zip made before
            exportID = nil; exportText += " · zip already made: share sheet"; share(out); return
        }
        exportText += " · zipping…"
        DispatchQueue.global().async {
            var cerr: NSError?
            NSFileCoordinator().coordinate(readingItemAt: src, options: .forUploading, error: &cerr) { zip in
                try? FileManager.default.removeItem(at: out)
                try? FileManager.default.copyItem(at: zip, to: out)
            }
            DispatchQueue.main.async {
                self.exportID = nil; self.refreshSessions()
                self.exportText = FileManager.default.fileExists(atPath: out.path)
                    ? self.exportText.replacingOccurrences(of: " · zipping…", with: "") + " · ready: share sheet, or Files > On My iPad > Chatter"
                    : "zip failed; the files are still in Files > On My iPad > Chatter"
                if FileManager.default.fileExists(atPath: out.path) { self.share(out) }
            }
        }
    }

    private func share(_ url: URL) {
        guard let win = UIApplication.shared.connectedScenes.compactMap({ $0 as? UIWindowScene }).flatMap({ $0.windows }).first(where: { $0.isKeyWindow }),
              var top = win.rootViewController else { return }
        while let n = top.presentedViewController { top = n }
        let vc = UIActivityViewController(activityItems: [url], applicationActivities: nil)
        vc.popoverPresentationController?.sourceView = win
        vc.popoverPresentationController?.sourceRect = CGRect(x: win.bounds.midX, y: win.bounds.midY, width: 1, height: 1)
        top.present(vc, animated: true)
    }

    // MARK: waveform and playback

    /// Audio thread: one bar per 800 samples (RMS in dB, -80..-25 dBFS mapped to 0..1).
    private func feedWave(_ s: [Float]) {
        var out: [Float] = []
        for v in s {
            waveSum += v * v; waveN += 1
            if waveN == barSamples { out.append(barLevel(waveSum / Float(barSamples))); waveSum = 0; waveN = 0 }
        }
        guard !out.isEmpty else { return }
        DispatchQueue.main.async {
            switch self.waveMode {
            case .live: self.bars.append(contentsOf: out); if self.bars.count > self.barCount { self.bars.removeFirst(self.bars.count - self.barCount) }
            case .recording: self.bars.append(contentsOf: out.prefix(max(0, self.enrollSeconds * 20 - self.bars.count)))
            case .review: break
            }
        }
    }

    private func barLevel(_ meanSq: Float) -> Float { min(1, max(0, (10 * log10(meanSq + 1e-12) + 80) / 55)) }

    private func barsFrom(_ a: [Float]) -> [Float] {
        stride(from: 0, to: a.count, by: barSamples).map { i in
            let c = a[i..<min(i + barSamples, a.count)]
            return barLevel(c.reduce(0) { $0 + $1 * $1 } / Float(c.count))
        }
    }

    func backToLive() { stopPlayback(); bars = []; waveMode = .live; reviewIdx = nil }

    /// Play a person's enrollment clip (from memory, peak-normalised so content is audible).
    func play(_ idx: Int) {
        if playing == idx { stopPlayback(); return }
        guard let a = clips[idx], !a.isEmpty else { message = "no clip in memory for this person"; return }
        stopPlayback()
        let peak = a.reduce(0) { max($0, abs($1)) }
        let gain: Float = peak > 1e-4 ? min(0.8 / peak, 200) : 1
        guard let p = try? AVAudioPlayer(data: wav(a.map { $0 * gain })) else { message = "playback failed"; return }
        player = p; muted = true
        bars = barsFrom(a); waveMode = .review; reviewIdx = idx
        playToken += 1; let token = playToken
        playDur = p.duration; playStart = Date(); playing = idx
        p.play()
        DispatchQueue.main.asyncAfter(deadline: .now() + p.duration + 0.5) { if self.playToken == token { self.stopPlayback() } }
    }

    private func stopPlayback() {
        player?.stop(); player = nil; playing = nil; playStart = nil; playToken += 1
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.3) { if self.player == nil { self.muted = false } }
    }

    private func wav(_ x: [Float]) -> Data {
        var d = Data()
        func u32(_ v: UInt32) { withUnsafeBytes(of: v.littleEndian) { d.append(contentsOf: $0) } }
        func u16(_ v: UInt16) { withUnsafeBytes(of: v.littleEndian) { d.append(contentsOf: $0) } }
        let n = x.count * 2
        d.append("RIFF".data(using: .ascii)!); u32(UInt32(36 + n)); d.append("WAVE".data(using: .ascii)!)
        d.append("fmt ".data(using: .ascii)!); u32(16); u16(1); u16(1); u32(16000); u32(32000); u16(2); u16(16)
        d.append("data".data(using: .ascii)!); u32(UInt32(n))
        for v in x { u16(UInt16(bitPattern: Int16(max(-1, min(1, v)) * 32767))) }
        return d
    }

    /// Bind an enrolled person to the selected position track (after their track was lost and found again).
    func bind(_ person: Int) {
        guard let t = selected else { return }
        for i in enrolled.indices where enrolled[i].track == t { enrolled[i].track = nil }
        if let i = enrolled.firstIndex(where: { $0.id == person }) { enrolled[i].track = t }
        write(["kind": "bind", "person": person, "track": t]); selected = nil
    }

    /// the person is bound to a track that is currently seen by the iPhone
    func hasPosition(_ p: EnrolledPerson) -> Bool {
        guard let t = p.track else { return false }
        return link.people.contains { $0.id == t && $0.vis }
    }

    var dots: [MapDot] {
        link.people.map { p in
            let who = enrolled.first { $0.track == p.id }
            return MapDot(id: p.id, label: who?.name ?? "P\(p.id)", right: p.right, fwd: p.fwd, visible: p.vis,
                          lit: who?.lit ?? false, group: groups[p.id], color: who.map { PersonColor.of($0.id) })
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
        guard let data = try? JSONSerialization.data(withJSONObject: d) else { return }
        wlock.lock(); defer { wlock.unlock() }
        for h in [log, sessionLog] { h?.write(data); h?.write("\n".data(using: .utf8)!) }
    }
}

struct HubView: View {
    @StateObject private var hub = HubModel()
    @State private var confirmReset = false
    private var link: Link { hub.link }

    var body: some View {
        VStack(spacing: 0) {
            HStack {
                Text(hub.playback == nil ? "Who talks to whom, and where" : "PLAYBACK of a recorded session").font(.headline)
                    .foregroundColor(hub.playback == nil ? .white : .yellow)
                Text(link.connected.map { "positions: \($0)" + (link.rttMs.map { String(format: ", rtt %.0f ms", $0) } ?? "") } ?? "positions: waiting for iPhone")
                    .font(.caption).foregroundColor(link.connected == nil ? .orange : .green)
                Spacer()
            }
            .padding(.horizontal, 16).padding(.vertical, 8)
            HStack(spacing: 0) {
                FloorMap(dots: hub.playback?.dots ?? hub.dots, showDistances: false, selected: hub.playback == nil ? hub.selected : nil,
                         fovDeg: hub.playback?.fovDeg ?? link.fovDeg) { id in
                    if hub.playback == nil { hub.selected = hub.selected == id ? nil : id }
                }
                .background(Color(white: 0.06))
                Group {
                    if let pb = hub.playback { PlaybackPanel(pb: pb) { hub.closePlayback() } } else { panel }
                }
                .frame(width: 360)
            }
            Text(hub.status).font(.caption.monospaced()).foregroundColor(.gray)
                .frame(maxWidth: .infinity, alignment: .leading).padding(.horizontal, 16).padding(.vertical, 6)
        }
        .background(Color.black).foregroundColor(.white)
        .onAppear { hub.start() }
        .persistentSystemOverlays(.hidden)
        .statusBarHidden()
    }

    private func clock(_ s: Double) -> String { String(format: "%d:%02d", Int(s) / 60, Int(s) % 60) }

    private var waveCaption: String {
        switch hub.waveMode {
        case .live: return "microphone, last 5 s"
        case .recording: return "recording the enrollment…"
        case .review:
            let n = hub.enrolled.first { $0.id == hub.reviewIdx }?.name ?? "enrollment"
            return "\(n): the clip used for enrollment (played back normalised)"
        }
    }

    private var panel: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                Text("Recording session").font(.subheadline.bold())
                Button { hub.sessionActive ? hub.stopSession() : hub.startSession() } label: {
                    Text(hub.stopping ? "ending…" : hub.sessionActive ? "■ Stop  " + clock(hub.sessionSeconds) : "● Record session").frame(maxWidth: .infinity)
                }
                .buttonStyle(.borderedProminent).tint(.red).disabled(hub.stopping)
                if hub.sessionActive {
                    VStack(alignment: .leading, spacing: 6) {
                        ForEach(Array(hub.phaseTitles.enumerated()), id: \.offset) { i, name in
                            HStack(alignment: .top) {
                                Text(i == hub.phaseIdx ? "▶" : (i < hub.phaseIdx ? "✓" : "·")).foregroundColor(i == hub.phaseIdx ? .yellow : .gray)
                                Text(name).font(i == hub.phaseIdx ? .callout.bold() : .caption)
                                    .foregroundColor(i == hub.phaseIdx ? .white : .gray)
                                Spacer()
                                if i == hub.phaseIdx { Text(clock(hub.phaseSeconds)).font(.caption.monospaced()).foregroundColor(.yellow) }
                            }
                        }
                        if hub.phaseIdx + 1 < HubModel.phases.count { Button("Next phase ▶") { hub.nextPhase() }.buttonStyle(.bordered) }
                    }
                }
                Text(hub.sensorStatus.isEmpty ? "iPhone: no status yet" : "iPhone: " + hub.sensorStatus)
                    .font(.caption.monospaced()).foregroundColor(.gray)
                Divider().background(Color.gray)
                Text("Enroll").font(.subheadline.bold())
                Text(hub.selected.map { "Position: P\($0)" } ?? "Tap a person on the map to bind the name to their position (optional).")
                    .font(.caption).foregroundColor(.gray)
                HStack {
                    TextField("Name", text: $hub.enrollName).textFieldStyle(.roundedBorder).foregroundColor(.black)
                    Button(hub.enrollCountdown.map { "\($0)…" } ?? "Enroll \(hub.enrollSeconds) s") { hub.enroll() }
                        .buttonStyle(.borderedProminent).disabled(hub.enrollCountdown != nil)
                }
                if !hub.message.isEmpty { Text(hub.message).font(.caption).foregroundColor(.yellow) }
                Picker("Enrollment length", selection: $hub.enrollSeconds) {
                    ForEach([5, 10, 15, 30], id: \.self) { Text("\($0) s").tag($0) }
                }
                .pickerStyle(.segmented).disabled(hub.enrollCountdown != nil)
                WaveView(bars: hub.bars, mode: hub.waveMode, playStart: hub.playStart, dur: hub.playDur,
                         capacity: hub.waveMode == .live ? 100 : max(100, hub.waveMode == .recording ? hub.enrollSeconds * 20 : hub.bars.count))
                HStack {
                    Text(waveCaption).font(.caption).foregroundColor(.gray)
                    Spacer()
                    if hub.waveMode == .review { Button("back to live") { hub.backToLive() }.font(.caption) }
                }

                Divider().background(Color.gray)
                Text("People (enrolled)").font(.subheadline.bold())
                if hub.enrolled.isEmpty { Text("Nobody enrolled yet.").font(.caption).foregroundColor(.gray) }
                ForEach(hub.enrolled) { p in
                    HStack {
                        let c = PersonColor.of(p.id)
                        Circle().fill(p.lit ? c : Color.gray)
                            .overlay(Circle().stroke(c, lineWidth: !p.lit && hub.hasPosition(p) ? 3 : 0))
                            .frame(width: 18, height: 18)
                        Text(p.name).bold()
                        Text(p.track.map { "P\($0)" } ?? "no position").font(.caption).foregroundColor(.gray)
                        Spacer()
                        Button(hub.playing == p.id ? "stop" : "play") { hub.play(p.id) }.font(.caption)
                        if hub.selected != nil { Button("bind here") { hub.bind(p.id) }.font(.caption) }
                    }
                }

                Divider().background(Color.gray)
                Text("Voices found without enrollment").font(.subheadline.bold())
                Text("Self-built profiles: anonymous, not linked to positions.").font(.caption).foregroundColor(.gray)
                LazyVGrid(columns: [GridItem(.adaptive(minimum: 120))], spacing: 8) {
                    ForEach(hub.voices) { v in
                        Text("Voice \(v.id + 1)" + (v.like.flatMap { i in hub.enrolled.first { $0.id == i }?.name }.map { " (~\($0))" } ?? ""))
                            .font(.caption.bold()).padding(6).frame(maxWidth: .infinity)
                            .background(v.lit ? (v.like.map { PersonColor.of($0) } ?? PersonColor.voice) : Color.gray.opacity(0.3)).foregroundColor(v.lit ? .black : .white)
                            .cornerRadius(6)
                    }
                }

                Divider().background(Color.gray)
                Text("Sessions (export = iPad + iPhone files)").font(.subheadline.bold())
                if hub.sessions.isEmpty { Text("No recordings yet.").font(.caption).foregroundColor(.gray) }
                ForEach(hub.sessions) { x in
                    HStack {
                        VStack(alignment: .leading) {
                            Text(x.id).font(.caption.monospaced())
                            Text(String(format: "%.0f MB · %d:%02d · %d enrolled", x.mb, Int(x.seconds) / 60, Int(x.seconds) % 60, x.people)
                                 + (x.hasIphone ? " · with iPhone files" : " · iPad only")).font(.caption2).foregroundColor(.gray)
                        }
                        Spacer()
                        Button("Play") { hub.openPlayback(x.id) }.font(.caption)
                            .disabled(hub.sessionActive || hub.exportID != nil)
                        Button(hub.exportID == x.id ? "…" : "Export") { hub.export(x.id) }.font(.caption)
                            .disabled(hub.exportID != nil || hub.sessionActive)
                    }
                }
                if !hub.exportText.isEmpty { Text(hub.exportText).font(.caption).foregroundColor(.yellow) }
                Divider().background(Color.gray)
                Text("Lines join people in the same conversation group (from positions, last 10 s). A node lights while its enrolled person speaks.")
                    .font(.caption).foregroundColor(.gray)
                Button("Reset session") { confirmReset = true }.font(.caption)
                    .confirmationDialog("Reset the live session?", isPresented: $confirmReset, titleVisibility: .visible) {
                        Button("Reset: forget all enrollments and voices", role: .destructive) { hub.reset() }
                        Button("Cancel", role: .cancel) {}
                    } message: {
                        Text("Enrolled people and self-built voices are cleared. Saved recording sessions are not touched.")
                    }
            }
            .padding(16)
        }
        .background(Color(white: 0.1))
    }
}

/// Voice-Memos-style bars: live (scrolling), recording (filling left to right) or a finished clip with a play head.
struct WaveView: View {
    let bars: [Float]
    let mode: HubModel.WaveMode
    let playStart: Date?
    let dur: Double
    let capacity: Int

    var body: some View {
        TimelineView(.animation(paused: playStart == nil)) { tl in
            Canvas { ctx, size in
                let n = capacity
                let w = size.width / CGFloat(n)
                let prog = playStart.map { min(1, max(0, tl.date.timeIntervalSince($0) / max(dur, 0.1))) } ?? -1
                for (i, b) in bars.enumerated() {
                    let h = max(2, CGFloat(b) * size.height)
                    let x = CGFloat(mode == .live ? n - bars.count + i : i) * w
                    let r = CGRect(x: x + 0.5, y: (size.height - h) / 2, width: max(1, w - 1.5), height: h)
                    let c: Color = mode == .recording ? .red
                        : mode == .review ? (Double(i) / Double(max(bars.count, 1)) < prog ? .yellow : .white) : .gray
                    ctx.fill(Path(roundedRect: r, cornerRadius: 1), with: .color(c))
                }
            }
        }
        .frame(height: 72).background(Color.black.opacity(0.4)).cornerRadius(6)
    }
}
