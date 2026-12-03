import Foundation

/// The line to MOSS-Live: what it says comes out as it is said, and it ends when the line does.
public final class Socket: Sendable {
    public let heard: AsyncStream<Heard>
    private let task: URLSessionWebSocketTask
    /// Told everything that crosses the line, when someone wants to read it.
    private let log: (@Sendable (String) -> Void)?

    public static let moss = URL(string: "wss://api.mosi.cn/v1/realtime?model=moss-live-1.0")!

    public init(_ url: URL = Socket.moss, key: String, log: (@Sendable (String) -> Void)? = nil) {
        var request = URLRequest(url: url)
        request.setValue("Bearer \(key)", forHTTPHeaderField: "Authorization")
        let task = URLSession.shared.webSocketTask(with: request)
        task.maximumMessageSize = 16 << 20
        self.task = task
        self.log = log
        let (stream, put) = AsyncStream.makeStream(of: Heard.self)
        heard = stream
        task.resume()
        Task {
            while let message = try? await task.receive() {
                switch message {
                case .data(let sound): put.yield(.sound(sound))
                case .string(let text):
                    let event = Heard(text: text)
                    if case .piece = event {} else { log?("<< " + text.prefix(400)) }
                    if let event { put.yield(event) }
                @unknown default: break
                }
            }
            log?("<< the line closed: \(task.closeCode.rawValue) \(task.error?.localizedDescription ?? "")")
            put.finish()
        }
    }

    public func say(_ say: Say) {
        if case .played = say {} else { log?(">> " + say.text.prefix(300)) }
        task.send(.string(say.text)) { _ in }
    }

    /// What the microphone hears: PCM16, 16 kHz, a frame of 20 ms at a time.
    public func send(_ sound: Data) {
        task.send(.data(sound)) { _ in }
    }

    public func close() {
        task.cancel(with: .normalClosure, reason: nil)
    }

    /// Whether the line was closed to the key it was dialled with: MOSS-Live answers such a key
    /// with a refusal before there is a line at all.
    public var barred: Bool {
        [401, 403].contains((task.response as? HTTPURLResponse)?.statusCode ?? 0)
    }

    /// Whether MOSS-Live takes `key`: it does, it does not, or (nil) it could not be asked.
    public static func takes(_ key: String, within seconds: Double = 8) async -> Bool? {
        let socket = Socket(key: key)
        let patience = Task {
            try? await Task.sleep(for: .seconds(seconds))
            socket.close()
        }
        defer {
            patience.cancel()
            socket.close()
        }
        socket.say(.attach)
        for await heard in socket.heard {
            if case .attached = heard { return true }
            if case .refused = heard { return false }
        }
        return socket.barred ? false : nil
    }
}
