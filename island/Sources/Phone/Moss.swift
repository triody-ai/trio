import Foundation

#if canImport(FoundationNetworking)
    import FoundationNetworking
#endif

/// The line to MOSS-Live: what it says comes out as it is said, and it ends when the line does.
public final class Moss: Party {
    public let heard: AsyncStream<Heard>
    private let task: URLSessionWebSocketTask
    /// Told everything that crosses the line, when someone wants to read it.
    private let log: (@Sendable (String) -> Void)?

    public static let url = URL(string: "wss://api.mosi.cn/v1/realtime?model=moss-live-1.0")!

    public init(_ url: URL = Moss.url, key: String, log: (@Sendable (String) -> Void)? = nil) {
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
                    let event = Heard(moss: text)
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
        if case .played = say {} else { log?(">> " + say.moss.prefix(300)) }
        task.post(.string(say.moss))
    }

    /// What the microphone hears: PCM16, 16 kHz, a frame of 20 ms at a time.
    public func send(_ sound: Data) {
        task.post(.data(sound))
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
        let socket = Moss(key: key)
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
final class Once: @unchecked Sendable {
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

extension URLSessionWebSocketTask {
    /// Sent in the order it is given, and not waited for.
    func post(_ message: Message) {
        #if canImport(FoundationNetworking)
            Task { try? await send(message) }
        #else
            send(message) { _ in }
        #endif
    }
}

extension Reply {
    init?(moss data: [String: Any]) {
        guard let run = ID(data["run_id"]), let turn = ID(data["turn_id"]) else { return nil }
        self.init(run: run, turn: turn)
    }
}

/// What MOSS-Live says, as `Heard`.  Anything else it says is not an event.
extension Heard {
    init?(moss text: String) {
        guard let object = try? JSONSerialization.jsonObject(with: Data(text.utf8)) as? [String: Any],
            let action = object["action"] as? String
        else { return nil }
        let data = object["data"] as? [String: Any] ?? [:]
        let reply = Reply(moss: data)
        switch (action, reply) {
        case ("session_attached", _): self = .attached
        case ("session.updated", _):
            let error = data["error"] as? String ?? ""
            self = error.isEmpty ? .updated : .refused(error)
        case ("input.speech.started", _): self = .speech
        case ("input.transcript.updated", _): self = .hearing(data["text"] as? String ?? "")
        case ("input.transcript.done", _): self = .transcript(data["text"] as? String ?? "")
        case ("response.audio.started", let reply?): self = .began(reply)
        case ("response.audio.context", let reply?):
            guard let piece = ID(data["chunk_id"]) else { return nil }
            self = .piece(reply, piece)
        case ("output.transcript.updated", let reply?), ("output.transcript.done", let reply?):
            self = .saying(reply, data["text"] as? String ?? "")
        case ("response.audio.done", let reply?): self = .spoken(reply)
        case ("response.audio.stop", let reply?): self = .cut(reply)
        case ("response.ended", let reply?): self = .ended(reply)
        case ("session.delegation.created", _):
            guard let job = (data["delegation"] as? [String: Any])?["id"] as? String, let objective = data["objective"] as? String else { return nil }
            let context = data["context"] as? [[String: Any]] ?? []
            self = .offered(job: job, objective: objective, said: context.filter { $0["role"] as? String == "user" }.compactMap { $0["content"] as? String })
        case ("session.delegation.cancelled", _):
            guard let job = data["delegation_id"] as? String else { return nil }
            self = .withdrawn(job: job)
        case ("error", _):
            self = .refused(data["message"] as? String ?? (object["message"] as? String ?? text))
        default: return nil
        }
    }
}

/// What taco says, as MOSS-Live is told it.
extension Say {
    var moss: String {
        let object: [String: Any]
        switch self {
        case .attach:
            // The model is to give away what it cannot do itself, to whoever is at this end of the line.
            object = ["action": "attach_session", "delegation": ["type": "client"]]
        case .session(let prompt, let names, let knows):
            let persona: [String: Any] = ["name": names.first ?? "taco", "aliases": Array(names.dropFirst()), "prompt": prompt]
            object = ["action": "session.update", "session": ["persona": persona, "instructions": knows] as [String: Any]]
        case .know(let more):
            object = ["action": "session.instructions.append", "content": more]
        case .note(let job, let fact):
            object = ["action": "session.thinking.append", "event_id": UUID().uuidString, "delegation_id": job ?? NSNull(), "content": fact, "status": "in_progress"]
        case .result(let job, let result, let done):
            object = [
                "action": "session.commentary.append", "event_id": UUID().uuidString, "delegation_id": job ?? NSNull(),
                "content": String(result.prefix(Say.most)), "status": done ? "completed" : "failed",
            ]
        case .cancel(let job):
            object = ["action": "session.delegation.cancel", "delegation_id": job]
        case .media:
            object = [
                "action": "media.configure", "input_audio": ["format": "pcm16"],
                "output_audio": ["format": "pcm16", "sample_rate": 24000] as [String: Any],
            ]
        case .microphone(let on):
            object = ["action": "mic_state", "enabled": on]
        case .played(let reply, let piece):
            object = ["action": "playback.chunk.completed", "run_id": reply.run.any, "turn_id": reply.turn.any, "chunk_id": piece.any]
        case .finished(let reply):
            object = ["action": "playback.completed", "run_id": reply.run.any, "turn_id": reply.turn.any]
        case .stopped(let reply, let milliseconds):
            object = ["action": "playback.stopped", "run_id": reply.run.any, "turn_id": reply.turn.any, "played_audio_ms": milliseconds]
        }
        let data = try? JSONSerialization.data(withJSONObject: object, options: [.sortedKeys, .withoutEscapingSlashes])
        return String(decoding: data ?? Data(), as: UTF8.self)
    }

    /// How much MOSS-Live takes of what is sent back to a job.
    static let most = 1900
}
