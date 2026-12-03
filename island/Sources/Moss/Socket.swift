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

    /// Why MOSS-Live would not open the line, where it said: it answers before there is a line
    /// at all, to a key it does not know, and to an account with nothing left to spend.
    public var refused: Refusal? {
        switch (task.response as? HTTPURLResponse)?.statusCode {
        case 401?, 403?: .key
        case 402?: .credit
        default: nil
        }
    }

    /// How long a message takes to cross the line and come back, in seconds; nil where it did
    /// not come back within `seconds`.
    public func ping(within seconds: Double = 4) async -> Double? {
        let start = ContinuousClock.now
        let answered: Bool = await withCheckedContinuation { done in
            let once = Once(done)
            task.sendPing { error in once.resume(error == nil) }
            DispatchQueue.global().asyncAfter(deadline: .now() + seconds) { once.resume(false) }
        }
        guard answered else { return nil }
        let took = ContinuousClock.now - start
        return Double(took.components.seconds) + Double(took.components.attoseconds) / 1e18
    }

    /// What MOSS-Live says to `key`: it takes it, it refuses it and why, or (nil) it could not be
    /// asked.
    public static func takes(_ key: String, within seconds: Double = 8) async -> Result<Void, Refusal>? {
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
            if case .attached = heard { return .success(()) }
            if case .refused = heard { return .failure(.key) }
        }
        return socket.refused.map { .failure($0) }
    }
}

/// A continuation resumed by whichever of two answers comes first.
private final class Once: @unchecked Sendable {
    private let lock = NSLock()
    private var done: CheckedContinuation<Bool, Never>?

    init(_ done: CheckedContinuation<Bool, Never>) { self.done = done }

    func resume(_ value: Bool) {
        let done = lock.withLock { () -> CheckedContinuation<Bool, Never>? in
            defer { self.done = nil }
            return self.done
        }
        done?.resume(returning: value)
    }
}
