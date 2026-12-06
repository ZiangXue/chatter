// iPhone (position sensor) <-> iPad (hub) over MultipeerConnectivity (Wi-Fi / Bluetooth, no internet needed).
// The sensor advertises and sends people positions at 5 Hz; the hub browses, connects to the first sensor it finds and
// stamps every message with its own clock on arrival. Latency is tens of ms, small against the 10 s G window and the
// 100 ms audio frames, so no clock sync is done; the round-trip time is measured with pings and shown.
import Foundation
import MultipeerConnectivity
import QuartzCore
import UIKit

struct PosPerson: Codable {
    var id: Int
    var x: Float          // sensor world floor coordinates (m)
    var z: Float
    var right: Float      // relative to the sensor: right, forward (m)
    var fwd: Float
    var vis: Bool
}

struct LinkMessage: Codable {
    var kind: String      // "pos", "ping", "pong", "rec_start", "rec_stop", "mark", "status"
    var t: Double         // sender clock (s)
    var people: [PosPerson]?
    var s: String? = nil  // rec_start: session id; mark: label; status: text
    var fov: Float? = nil // pos: horizontal field of view of the sensor's camera / LiDAR (degrees)
    var t2: Double? = nil // pong: the sensor's clock when it received the ping (for offline clock offset estimation)
}

final class Link: NSObject, ObservableObject, MCSessionDelegate, MCNearbyServiceAdvertiserDelegate, MCNearbyServiceBrowserDelegate {
    enum Role { case sensor, hub }
    static let service = "chatter-pos"

    let role: Role
    @Published var connected: String? = nil
    @Published var rttMs: Double? = nil
    @Published var received: Int = 0

    /// hub: latest positions and their arrival time on the hub clock (CACurrentMediaTime)
    @Published var people: [PosPerson] = []
    @Published var fovDeg: Float? = nil
    var lastArrival: Double = 0
    var onPositions: (([PosPerson], Double, Double) -> Void)?       // people, arrival (hub clock), sender clock
    var onSync: ((Double, Double, Double) -> Void)?                 // hub: ping sent, pong received (hub clock), sensor clock
    var onCommand: ((LinkMessage) -> Void)?                          // sensor: rec_start / rec_stop / mark from the hub
    var onStatus: ((String) -> Void)?                                // hub: status text from the sensor
    var onManifest: ((String) -> Void)?                              // hub: JSON file list of a session on the sensor
    var onResourceStart: ((String, Progress) -> Void)?               // hub: a file from the sensor starts arriving
    var onResource: ((String, URL?, Error?) -> Void)?                // hub: a file arrived (move it before returning)

    private let me: MCPeerID
    private let session: MCSession
    private var adv: MCNearbyServiceAdvertiser?
    private var browser: MCNearbyServiceBrowser?
    private var pingTimer: Timer?

    init(role: Role) {
        self.role = role
        me = MCPeerID(displayName: UIDevice.current.name + (role == .sensor ? " (sensor)" : " (hub)"))
        session = MCSession(peer: me, securityIdentity: nil, encryptionPreference: .none)
        super.init()
        session.delegate = self
    }

    func start() {
        switch role {
        case .sensor:
            adv = MCNearbyServiceAdvertiser(peer: me, discoveryInfo: nil, serviceType: Link.service)
            adv?.delegate = self; adv?.startAdvertisingPeer()
        case .hub:
            browser = MCNearbyServiceBrowser(peer: me, serviceType: Link.service)
            browser?.delegate = self; browser?.startBrowsingForPeers()
            pingTimer = Timer.scheduledTimer(withTimeInterval: 2, repeats: true) { [weak self] _ in
                self?.send(LinkMessage(kind: "ping", t: CACurrentMediaTime(), people: nil), reliable: true)
            }
        }
    }

    func sendPositions(_ ps: [PosPerson], fov: Float? = nil) {
        send(LinkMessage(kind: "pos", t: CACurrentMediaTime(), people: ps, fov: fov), reliable: false)
    }

    /// hub -> sensor: "rec_start" (s = session id), "rec_stop", "mark" (s = label)
    func command(_ kind: String, _ s: String? = nil) {
        send(LinkMessage(kind: kind, t: CACurrentMediaTime(), people: nil, s: s), reliable: true)
    }

    /// sensor -> hub: list of the files of a session, JSON [{"n": name, "b": bytes}] (or "busy")
    func sendManifest(_ json: String) {
        send(LinkMessage(kind: "manifest", t: CACurrentMediaTime(), people: nil, s: json), reliable: true)
    }

    /// sensor -> hub: one file as a resource transfer (large files are fine)
    func sendFile(_ url: URL, name: String, done: @escaping (Error?) -> Void) {
        guard let peer = session.connectedPeers.first else { done(NSError(domain: "link", code: 1)); return }
        session.sendResource(at: url, withName: name, toPeer: peer) { err in done(err) }
    }

    /// sensor -> hub
    func sendStatus(_ text: String) {
        send(LinkMessage(kind: "status", t: CACurrentMediaTime(), people: nil, s: text), reliable: true)
    }

    private func send(_ m: LinkMessage, reliable: Bool) {
        guard !session.connectedPeers.isEmpty, let d = try? JSONEncoder().encode(m) else { return }
        try? session.send(d, toPeers: session.connectedPeers, with: reliable ? .reliable : .unreliable)
    }

    // MARK: MCSessionDelegate

    func session(_ session: MCSession, peer peerID: MCPeerID, didChange state: MCSessionState) {
        DispatchQueue.main.async {
            // The truth is the session's list of connected peers. (A restarted sensor app has the same display name: the
            // late "not connected" of its old peer must not clear the status of the new, live connection.)
            self.connected = self.session.connectedPeers.first?.displayName
            if state == .notConnected, self.role == .hub { self.browser?.stopBrowsingForPeers(); self.browser?.startBrowsingForPeers() }
        }
    }

    func session(_ session: MCSession, didReceive data: Data, fromPeer peerID: MCPeerID) {
        let now = CACurrentMediaTime()
        guard let m = try? JSONDecoder().decode(LinkMessage.self, from: data) else { return }
        switch m.kind {
        case "ping":
            send(LinkMessage(kind: "pong", t: m.t, people: nil, t2: now), reliable: true)
        case "pong":
            onSync?(m.t, now, m.t2 ?? -1)
            DispatchQueue.main.async { self.rttMs = (now - m.t) * 1000 }
        case "rec_start", "rec_stop", "mark", "send_session":
            onCommand?(m)
        case "manifest":
            onManifest?(m.s ?? "")
        case "status":
            onStatus?(m.s ?? "")
        case "pos":
            let ps = m.people ?? []
            onPositions?(ps, now, m.t)
            DispatchQueue.main.async { self.people = ps; self.lastArrival = now; self.received += 1; if let f = m.fov, f > 0 { self.fovDeg = f } }
        default: break
        }
    }

    func session(_ session: MCSession, didReceive stream: InputStream, withName streamName: String, fromPeer peerID: MCPeerID) {}
    func session(_ session: MCSession, didStartReceivingResourceWithName resourceName: String, fromPeer peerID: MCPeerID, with progress: Progress) {
        onResourceStart?(resourceName, progress)
    }
    func session(_ session: MCSession, didFinishReceivingResourceWithName resourceName: String, fromPeer peerID: MCPeerID, at localURL: URL?, withError error: Error?) {
        onResource?(resourceName, localURL, error)
    }

    // MARK: advertiser (sensor): accept the hub

    func advertiser(_ advertiser: MCNearbyServiceAdvertiser, didReceiveInvitationFromPeer peerID: MCPeerID, withContext context: Data?, invitationHandler: @escaping (Bool, MCSession?) -> Void) {
        invitationHandler(true, session)
    }

    // MARK: browser (hub): invite the first sensor found

    func browser(_ browser: MCNearbyServiceBrowser, foundPeer peerID: MCPeerID, withDiscoveryInfo info: [String: String]?) {
        guard session.connectedPeers.isEmpty else { return }
        browser.invitePeer(peerID, to: session, withContext: nil, timeout: 10)
    }

    func browser(_ browser: MCNearbyServiceBrowser, lostPeer peerID: MCPeerID) {}
}
