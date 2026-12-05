import Foundation

#if canImport(FoundationNetworking)
    import FoundationNetworking
#endif

/// The line to a cesium server: its `/v1/realtime`, OpenAI's Realtime events, on which a full-duplex
/// model that hands jobs off (Realtime-Venus) asks for each as a call of its `delegate` function,
/// and is told what came of it as the function's output, and speaks of it in the voice of the call.
///
/// What cesium does not say, taco does without it.  It says what the model says and not what it
/// heard: what you say is made into words on this Mac (`Words`), where there is a recogniser.  A
/// reply has no name there: the line names each, from its first sound to the end cesium marks
/// (`response.output_audio.done`).  The model hears nothing it is not to speak of, so what MOSS-Live
/// is told to go by and not say (`Say.note`, `Say.know`) is not told; nor is an offer put away,
/// which the model forgets as a person does.
public final class Cesium: Party, @unchecked Sendable {
    public let heard: AsyncStream<Heard>
    private let task: URLSessionWebSocketTask
    private let put: AsyncStream<Heard>.Continuation
    private let words: (any Words)?
    private let log: (@Sendable (String) -> Void)?
    private let lock = NSLock()
    private var wire = Wire()

    public init(_ url: URL, words: (any Words)? = nil, log: (@Sendable (String) -> Void)? = nil) {
        let task = URLSession.shared.webSocketTask(with: Cesium.realtime(url))
        task.maximumMessageSize = 16 << 20
        (self.task, self.words, self.log) = (task, words, log)
        (heard, put) = AsyncStream.makeStream(of: Heard.self)
        task.resume()
        Task { [weak self] in
            while let message = try? await task.receive() {
                guard let self, case .string(let text) = message else { continue }
                if !text.contains("output_audio.delta") { log?("<< " + text.prefix(400)) }
                let (events, replies) = self.lock.withLock { self.wire.take(text) }
                for reply in replies { self.post(reply) }
                for event in events { self.put.yield(event) }
            }
            log?("<< the line closed: \(task.closeCode.rawValue) \(task.error?.localizedDescription ?? "")")
            self?.words?.stop()
            self?.put.finish()
        }
    }

    /// The route a server's address names, whatever scheme it was typed with.
    static func realtime(_ url: URL) -> URL {
        var parts = URLComponents(url: url, resolvingAgainstBaseURL: false) ?? URLComponents()
        parts.scheme = ["https", "wss"].contains(parts.scheme?.lowercased() ?? "") ? "wss" : "ws"
        if !parts.path.hasSuffix("/v1/realtime") {
            parts.path = (parts.path.hasSuffix("/") ? String(parts.path.dropLast()) : parts.path) + "/v1/realtime"
        }
        return parts.url ?? url
    }

    public func say(_ say: Say) {
        let messages = lock.withLock { wire.say(say) }
        for message in messages { post(message) }
        // What you say is made into words once there is a call to hear it.
        if case .session = say, let words {
            words.start { [weak self] text, said in
                guard let self else { return }
                let events = self.lock.withLock { self.wire.words(text, said: said) }
                for event in events { self.put.yield(event) }
            }
        }
    }

    public func send(_ sound: Data) {
        words?.send(sound)
        guard let message = lock.withLock({ wire.send(sound) }) else { return }
        task.post(.string(message))
    }

    public func close() {
        words?.stop()
        task.cancel(with: .normalClosure, reason: nil)
    }

    /// A cesium server takes every line it can carry; one it cannot is told why and tried again.
    public var refused: Refusal? { nil }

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

    /// Whether a server answers at `url` with a line: it says what it is as soon as it is reached.
    public static func takes(_ url: URL, within seconds: Double = 8) async -> Result<Void, Refusal>? {
        let line = Cesium(url)
        let patience = Task {
            try? await Task.sleep(for: .seconds(seconds))
            line.close()
        }
        defer {
            patience.cancel()
            line.close()
        }
        for await heard in line.heard {
            if case .attached = heard { return .success(()) }
        }
        return nil
    }

    private func post(_ message: String) {
        if !message.contains("input_audio_buffer.append") { log?(">> " + message.prefix(300)) }
        task.post(.string(message))
    }

    /// The line as a value: what the server says in, what taco reads out; what taco says in, what
    /// the server is sent out.
    struct Wire {
        /// The rates the server hears and speaks at, and the session it began.
        var hears = 16000
        var speaks = 24000
        var session = ""
        var open = false
        /// The reply being said, its words so far, and its pieces.
        var reply: Reply?
        var replies = 0
        var text = ""
        var pieces = 0
        /// What you said, the last few things, for an offer to carry.
        var said: [String] = []
        var hearing = false
        /// The job on the card, until it goes or is put away: each task the model handed off for it, a
        /// line each, by the name of the last, and what you said from just before the first.
        var card: [String] = []
        var job: String?
        var asked: [String] = []
        /// A result being told, by the event that carries it, cut shorter each time the server
        /// says it is too long for it.
        var telling: [String: (job: String?, sentences: [String])] = [:]
        var told = 0

        /// Something the server said: what taco reads of it, and what is sent back at once.
        mutating func take(_ text: String) -> ([Heard], [String]) {
            guard let object = try? JSONSerialization.jsonObject(with: Data(text.utf8)) as? [String: Any], let type = object["type"] as? String else { return ([], []) }
            switch type {
            case "session.created":
                let session = object["session"] as? [String: Any] ?? [:]
                hears = (session["input_audio"] as? [String: Any])?["rate"] as? Int ?? hears
                speaks = (session["output_audio"] as? [String: Any])?["rate"] as? Int ?? speaks
                return ([.attached], [])
            case "session.updated":
                guard !open else { return ([], []) }
                open = true
                session = (object["session"] as? [String: Any])?["id"] as? String ?? ""
                return ([.updated], [])
            case "response.output_audio.delta":
                guard let sound = Data(base64Encoded: object["delta"] as? String ?? "") else { return ([], []) }
                var events = begin()
                guard let reply else { return (events, []) }
                pieces += 1
                events += [.piece(reply, .number(pieces)), .sound(Wire.resample(sound, from: speaks, to: Wire.played))]
                return (events, [])
            case "response.output_audio_transcript.delta":
                var events = begin()
                guard let reply else { return (events, []) }
                self.text += object["delta"] as? String ?? ""
                events.append(.saying(reply, self.text))
                return (events, [])
            case "response.output_audio.done":
                guard let done = reply else { return ([], []) }
                (reply, self.text, pieces) = (nil, "", 0)
                return ([.spoken(done), .ended(done)], [])
            case "response.output_item.done":
                guard let item = object["item"] as? [String: Any], item["type"] as? String == "function_call", item["name"] as? String == "delegate",
                    let job = item["call_id"] as? String,
                    let arguments = (item["arguments"] as? String).flatMap({ try? JSONSerialization.jsonObject(with: Data($0.utf8)) as? [String: Any] }),
                    let task = arguments["task"] as? String
                else { return ([], []) }
                // The model hands off each thing it is asked as a task of its own, and says the whole of
                // none of them: what is asked while a job waits is one more line of it.
                if card.isEmpty { asked = said }
                card.append(task.trimmingCharacters(in: .whitespacesAndNewlines))
                self.job = job
                return ([.offered(job: job, objective: card.joined(separator: "\n"), said: asked)], [])
            case "error":
                let error = object["error"] as? [String: Any] ?? [:]
                // A result longer than the model can be told at once is told again, shorter: the
                // end of what came of a job is what is to be said of it.
                if let event = error["event_id"] as? String, let result = telling.removeValue(forKey: event) {
                    guard error["code"] as? String == "invalid_event", result.sentences.count > 1 else { return ([], []) }
                    let shorter = Array(result.sentences.suffix(result.sentences.count / 2))
                    return ([], [tell(result.job, shorter)])
                }
                return ([.refused(error["message"] as? String ?? text)], [])
            default:
                return ([], [])
            }
        }

        /// A reply is begun by the first of it that comes.
        private mutating func begin() -> [Heard] {
            guard reply == nil, open else { return [] }
            replies += 1
            reply = Reply(run: .text(session), turn: .number(replies))
            return [.began(reply!)]
        }

        /// What taco says, as the server is told it: some of it, cesium has no word for.
        mutating func say(_ say: Say) -> [String] {
            switch say {
            case .session:
                // The model is who its checkpoint says it is: what it was trained to hand off and to
                // say is its own, and taco is told nothing a prompt of taco's would change.
                return [Wire.json(["type": "session.update", "session": [String: Any]()])]
            case .result(let job, let result, _):
                gone(job)
                return [tell(job, Wire.sentences(result))]
            case .note(let job, _):
                // The job went, or was put away: what is offered next is a job of its own.
                gone(job)
                return []
            case .cancel(let job):
                gone(job)
                return []
            case .attach, .know, .media, .microphone, .played, .finished, .stopped:
                return []
            }
        }

        private mutating func gone(_ job: String?) {
            guard job != nil, job == self.job else { return }
            (card, self.job, asked) = ([], nil, [])
        }

        private mutating func tell(_ job: String?, _ sentences: [String]) -> String {
            told += 1
            let event = "told_\(told)"
            telling[event] = (job, sentences)
            let item: [String: Any] = ["type": "function_call_output", "call_id": job ?? "", "output": sentences.joined()]
            return Wire.json(["type": "conversation.item.create", "event_id": event, "item": item])
        }

        /// What the microphone hears, as the server is sent it.
        func send(_ sound: Data) -> String? {
            guard open else { return nil }
            let heard = Wire.resample(sound, from: Wire.microphone, to: hears)
            return Wire.json(["type": "input_audio_buffer.append", "audio": heard.base64EncodedString()])
        }

        /// What the recogniser made of what you say.
        mutating func words(_ text: String, said over: Bool) -> [Heard] {
            let text = text.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !text.isEmpty else { return [] }
            var events: [Heard] = hearing ? [] : [.speech]
            hearing = !over
            guard over else { return events + [.hearing(text)] }
            said = Array((said + [text]).suffix(Wire.remembered))
            if !card.isEmpty { asked.append(text) }
            events.append(.transcript(text))
            return events
        }

        /// What a result is cut at: its sentences, each with what ends it.  A point ends one only before a
        /// space or the end, for a number has one too.
        static func sentences(_ text: String) -> [String] {
            var sentences: [String] = []
            var current = ""
            let characters = Array(text)
            for (k, character) in characters.enumerated() {
                current.append(character)
                let spaced = k + 1 == characters.count || characters[k + 1].isWhitespace
                if "。！？!?；;\n".contains(character) || (character == "." && current.count > 1 && spaced) {
                    sentences.append(current)
                    current = ""
                }
            }
            if !current.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty { sentences.append(current) }
            return sentences.filter { !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }
        }

        /// PCM16 at one rate as another, the nearest samples weighed.
        static func resample(_ pcm: Data, from: Int, to: Int) -> Data {
            guard from != to, from > 0, to > 0 else { return pcm }
            let samples = pcm.withUnsafeBytes { Array($0.bindMemory(to: Int16.self)) }
            guard !samples.isEmpty else { return pcm }
            let count = samples.count * to / from
            var out = [Int16](repeating: 0, count: count)
            for k in 0..<count {
                let x = Double(k) * Double(from) / Double(to)
                let i = min(Int(x), samples.count - 1)
                let j = min(i + 1, samples.count - 1)
                let w = x - Double(i)
                out[k] = Int16(clamping: Int((1 - w) * Double(samples[i]) + w * Double(samples[j])))
            }
            return out.withUnsafeBufferPointer { Data(buffer: $0) }
        }

        static func json(_ object: [String: Any]) -> String {
            let data = try? JSONSerialization.data(withJSONObject: object, options: [.sortedKeys, .withoutEscapingSlashes])
            return String(decoding: data ?? Data(), as: UTF8.self)
        }

        /// The rate taco's microphone gives, and the rate its speaker plays.
        static let microphone = 16000
        static let played = 24000
        /// How many of the last things said an offer carries.
        static let remembered = 3
    }
}
