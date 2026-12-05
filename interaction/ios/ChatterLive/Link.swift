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
    var kind: String      // "pos", "ping", "pong"
    var t: Double         // sender clock (s)
    var people: [PosPerson]?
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
    var lastArrival: Double = 0
    var onPositions: (([PosPerson], Double) -> Void)?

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

    func sendPositions(_ ps: [PosPerson]) {
        send(LinkMessage(kind: "pos", t: CACurrentMediaTime(), people: ps), reliable: false)
    }

    private func send(_ m: LinkMessage, reliable: Bool) {
        guard !session.connectedPeers.isEmpty, let d = try? JSONEncoder().encode(m) else { return }
        try? session.send(d, toPeers: session.connectedPeers, with: reliable ? .reliable : .unreliable)
    }

    // MARK: MCSessionDelegate

    func session(_ session: MCSession, peer peerID: MCPeerID, didChange state: MCSessionState) {
        DispatchQueue.main.async {
            switch state {
            case .connected: self.connected = peerID.displayName
            case .notConnected:
                if self.connected == peerID.displayName { self.connected = nil }
                if self.role == .hub { self.browser?.stopBrowsingForPeers(); self.browser?.startBrowsingForPeers() }
            default: break
            }
        }
    }

    func session(_ session: MCSession, didReceive data: Data, fromPeer peerID: MCPeerID) {
        let now = CACurrentMediaTime()
        guard let m = try? JSONDecoder().decode(LinkMessage.self, from: data) else { return }
        switch m.kind {
        case "ping":
            send(LinkMessage(kind: "pong", t: m.t, people: nil), reliable: true)
        case "pong":
            DispatchQueue.main.async { self.rttMs = (now - m.t) * 1000 }
        case "pos":
            let ps = m.people ?? []
            onPositions?(ps, now)
            DispatchQueue.main.async { self.people = ps; self.lastArrival = now; self.received += 1 }
        default: break
        }
    }

    func session(_ session: MCSession, didReceive stream: InputStream, withName streamName: String, fromPeer peerID: MCPeerID) {}
    func session(_ session: MCSession, didStartReceivingResourceWithName resourceName: String, fromPeer peerID: MCPeerID, with progress: Progress) {}
    func session(_ session: MCSession, didFinishReceivingResourceWithName resourceName: String, fromPeer peerID: MCPeerID, at localURL: URL?, withError error: Error?) {}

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
