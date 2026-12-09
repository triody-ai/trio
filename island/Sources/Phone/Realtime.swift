import Foundation

#if canImport(FoundationNetworking)
    import FoundationNetworking
#endif

/// The line to a server of OpenAI's Realtime API: OpenAI's own (GPT-Realtime), or a cesium
/// server's `/v1/realtime`, where a full-duplex model that hands jobs off (Realtime-Venus) asks for
/// each as a call of its `delegate` function.  Either way a job is a function call, what came of it
/// is the function's output, and the model speaks of it in the voice of the call.
///
/// Where the two differ is the `Server`'s, and said once there: whether the model takes taco's
/// instructions (GPT-Realtime does; Realtime-Venus hands off only with the instructions it was
/// trained with), and whether the server says what it heard.  Where it does not, what you say is
/// made into words on this Mac (`Words`).  A model that is not instructed is told nothing it is not
/// to speak of (`Say.note`, `Say.know`), and asks each thing as a task of its own, so what is asked
/// while a job waits is one more line of the job; an instructed one writes the whole job each time.
public final class Realtime: Party, @unchecked Sendable {
    public let heard: AsyncStream<Heard>
    private let task: URLSessionWebSocketTask
    private let put: AsyncStream<Heard>.Continuation
    private let words: (any Words)?
    private let log: (@Sendable (String) -> Void)?
    private let lock = NSLock()
    private var wire: Wire

    public init(_ server: Server, words: (any Words)? = nil, log: (@Sendable (String) -> Void)? = nil) {
        let task = URLSession.shared.webSocketTask(with: server.request)
        task.maximumMessageSize = 16 << 20
        (self.task, self.words, self.log) = (task, server.transcribes ? nil : words, log)
        wire = Wire(server)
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

    /// Where the line goes, and what is said there of its model.
    public struct Server: Equatable, Sendable {
        public enum Kind: Equatable, Sendable {
            case cesium, openai
        }

        public let kind: Kind
        /// The route of the line, and the key it is opened with, where one is asked.
        public let route: URL
        public let key: String?

        /// A cesium server, by its address, whatever scheme it was typed with.
        public static func cesium(_ url: URL) -> Server {
            var parts = URLComponents(url: url, resolvingAgainstBaseURL: false) ?? URLComponents()
            parts.scheme = ["https", "wss"].contains(parts.scheme?.lowercased() ?? "") ? "wss" : "ws"
            if !parts.path.hasSuffix("/v1/realtime") {
                parts.path = (parts.path.hasSuffix("/") ? String(parts.path.dropLast()) : parts.path) + "/v1/realtime"
            }
            return Server(kind: .cesium, route: parts.url ?? url, key: nil)
        }

        /// OpenAI's, with a key of its platform.
        public static func openai(key: String) -> Server {
            Server(kind: .openai, route: URL(string: "wss://api.openai.com/v1/realtime?model=\(Server.model)")!, key: key)
        }

        /// Whether the model takes taco's instructions, and is told what happens to its jobs.
        var instructed: Bool { kind == .openai }
        /// Whether the server says what it heard.
        var transcribes: Bool { kind == .openai }

        var request: URLRequest {
            var request = URLRequest(url: route)
            if let key { request.setValue("Bearer \(key)", forHTTPHeaderField: "Authorization") }
            return request
        }

        /// OpenAI's model, voice and recogniser.
        static let model = "gpt-realtime"
        static let voice = "marin"
        static let recogniser = "gpt-4o-mini-transcribe"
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

    /// Why the server would not have the line: it said its key is not taken, or its account is spent.
    public var refused: Refusal? { lock.withLock { wire.refusal } }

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

    /// Whether the server would have the line: a cesium server says what it is as soon as it is
    /// reached; OpenAI says of its key whether it takes it, and whether its account has anything left.
    public static func takes(_ server: Server, within seconds: Double = 8) async -> Result<Void, Refusal>? {
        if server.kind == .openai { return await openai(server, within: seconds) }
        let line = Realtime(server)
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

    private static func openai(_ server: Server, within seconds: Double) async -> Result<Void, Refusal>? {
        var request = URLRequest(url: URL(string: "https://api.openai.com/v1/models/\(Server.model)")!, timeoutInterval: seconds)
        request.setValue("Bearer \(server.key ?? "")", forHTTPHeaderField: "Authorization")
        guard let (data, response) = try? await URLSession.shared.data(for: request), let status = (response as? HTTPURLResponse)?.statusCode else { return nil }
        switch status {
        case 200: return .success(())
        case 401, 403: return .failure(.key)
        case 429 where String(decoding: data, as: UTF8.self).contains("insufficient_quota"): return .failure(.credit)
        default: return nil
        }
    }

    private func post(_ message: String) {
        if !message.contains("input_audio_buffer.append") { log?(">> " + message.prefix(300)) }
        task.post(.string(message))
    }

    /// The line as a value: what the server says in, what taco reads out; what taco says in, what
    /// the server is sent out.
    struct Wire {
        let server: Server
        /// The rates the server hears and speaks at, and the session it began.
        var hears = 24000
        var speaks = 24000
        var session = ""
        var open = false
        /// The server speaks of what it is told of a job by itself: it need not be asked to answer.
        var answers = false
        /// Why it would not have the line, where it said.
        var refusal: Refusal?
        /// The reply being said, its words so far, its pieces, and the item it is on the server.
        var reply: Reply?
        var replies = 0
        var text = ""
        var pieces = 0
        var item = ""
        /// What you said, the last few things, for an offer to carry, and what you are saying.
        var said: [String] = []
        var hearing = false
        var saying = ""
        /// The job on the card, until it goes or is put away: each task the model handed off for it
        /// (a line each, where it asks each thing as a task of its own), by the name of the last, and
        /// what you said from just before the first.
        var card: [String] = []
        var job: String?
        var asked: [String] = []
        /// A result being told, by the event that carries it, cut shorter each time the server
        /// says it is too long for it.
        var telling: [String: (job: String?, sentences: [String])] = [:]
        var told = 0

        init(_ server: Server) {
            self.server = server
        }

        /// Something the server said: what taco reads of it, and what is sent back at once.
        mutating func take(_ text: String) -> ([Heard], [String]) {
            guard let object = try? JSONSerialization.jsonObject(with: Data(text.utf8)) as? [String: Any], let type = object["type"] as? String else { return ([], []) }
            switch type {
            case "session.created":
                let session = object["session"] as? [String: Any] ?? [:]
                // cesium says its rates where it says what it is; OpenAI's are those taco asks for.
                hears = (session["input_audio"] as? [String: Any])?["rate"] as? Int ?? hears
                speaks = (session["output_audio"] as? [String: Any])?["rate"] as? Int ?? speaks
                answers = (session["capabilities"] as? [String: Any])?["auto_tool_reply_generation"] as? Bool ?? false
                return ([.attached], [])
            case "session.updated":
                guard !open else { return ([], []) }
                open = true
                session = (object["session"] as? [String: Any])?["id"] as? String ?? ""
                return ([.updated], [])
            case "response.output_audio.delta":
                guard let sound = Data(base64Encoded: object["delta"] as? String ?? "") else { return ([], []) }
                var events = begin(object)
                guard let reply else { return (events, []) }
                pieces += 1
                events += [.piece(reply, .number(pieces)), .sound(Wire.resample(sound, from: speaks, to: Wire.played))]
                return (events, [])
            case "response.output_audio_transcript.delta":
                var events = begin(object)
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
                if card.isEmpty || server.instructed { (card, asked) = ([], said) }
                card.append(task.trimmingCharacters(in: .whitespacesAndNewlines))
                self.job = job
                return ([.offered(job: job, objective: card.joined(separator: "\n"), said: asked)], [])
            case "input_audio_buffer.speech_started":
                // You spoke over the reply: the server stopped it, and what was not played is not.
                var events: [Heard] = hearing ? [] : [.speech]
                hearing = true
                if let cut = reply {
                    (reply, self.text, pieces) = (nil, "", 0)
                    events += [.cut(cut), .ended(cut)]
                }
                return (events, [])
            case "conversation.item.input_audio_transcription.delta":
                saying += object["delta"] as? String ?? ""
                return (words(saying, said: false), [])
            case "conversation.item.input_audio_transcription.completed":
                saying = ""
                return (words(object["transcript"] as? String ?? "", said: true), [])
            case "error":
                let error = object["error"] as? [String: Any] ?? [:]
                // A result longer than the model can be told at once is told again, shorter: the
                // end of what came of a job is what is to be said of it.
                if let event = error["event_id"] as? String, let result = telling.removeValue(forKey: event) {
                    guard error["code"] as? String == "invalid_event", result.sentences.count > 1 else { return ([], []) }
                    let shorter = Array(result.sentences.suffix(result.sentences.count / 2))
                    return ([], tell(result.job, shorter))
                }
                switch error["code"] as? String {
                case "invalid_api_key": refusal = .key
                case "insufficient_quota": refusal = .credit
                default: break
                }
                return ([.refused(error["message"] as? String ?? text)], [])
            default:
                return ([], [])
            }
        }

        /// A reply is begun by the first of it that comes.
        private mutating func begin(_ object: [String: Any]) -> [Heard] {
            guard reply == nil, open else { return [] }
            replies += 1
            reply = Reply(run: .text(session), turn: .number(replies))
            item = object["item_id"] as? String ?? ""
            return [.began(reply!)]
        }

        /// What taco says, as the server is told it: what the server has no word for is not said.
        mutating func say(_ say: Say) -> [String] {
            switch say {
            case .session(let prompt, let names, let knows):
                return [Wire.json(["type": "session.update", "session": session(prompt, names, knows)])]
            case .result(let job, let result, _):
                gone(job)
                return tell(job, Wire.sentences(result))
            case .know(let more):
                return server.instructed ? [note(more)] : []
            case .note(let job, let fact):
                // The job went, or was put away: what is offered next is a job of its own.
                gone(job)
                return server.instructed ? [note(fact)] : []
            case .cancel(let job):
                gone(job)
                return server.instructed ? [note("用户没有发出这张单子（\(job)），放下了。")] : []
            case .stopped(let reply, let milliseconds):
                guard server.kind == .openai, reply.turn == .number(replies), !item.isEmpty else { return [] }
                return [Wire.json(["type": "conversation.item.truncate", "item_id": item, "content_index": 0, "audio_end_ms": milliseconds])]
            case .attach, .media, .microphone, .played, .finished:
                return []
            }
        }

        /// Who the model is, as its server is told: a model that is not instructed is who its
        /// checkpoint says it is, and is told nothing a prompt of taco's would change.
        private func session(_ prompt: String, _ names: [String], _ knows: String) -> [String: Any] {
            guard server.instructed else { return [:] }
            var instructions = prompt + "\n你的名字是 \(names.first ?? "taco")；听写有时会把它写成：\(names.dropFirst().joined(separator: "、"))。"
            if !knows.isEmpty { instructions += "\n\n" + knows }
            let delegate: [String: Any] = [
                "type": "function", "name": "delegate",
                "description": "委派给后台（用户电脑上的 Claude Code）一件你自己做不了的事。task 是委派的目标，照规则写。",
                "parameters": ["type": "object", "properties": ["task": ["type": "string"]], "required": ["task"]] as [String: Any],
            ]
            let pcm: [String: Any] = ["type": "audio/pcm", "rate": 24000]
            let audio: [String: Any] = [
                "input": ["format": pcm, "transcription": ["model": Server.recogniser], "turn_detection": ["type": "server_vad"]] as [String: Any],
                "output": ["format": pcm, "voice": Server.voice] as [String: Any],
            ]
            return ["type": "realtime", "model": Server.model, "instructions": instructions, "audio": audio, "tools": [delegate], "tool_choice": "auto"]
        }

        /// Something for the model to go by and not to speak of.
        private func note(_ text: String) -> String {
            let content: [[String: Any]] = [["type": "input_text", "text": text]]
            let item: [String: Any] = ["type": "message", "role": "system", "content": content]
            return Wire.json(["type": "conversation.item.create", "item": item])
        }

        private mutating func gone(_ job: String?) {
            guard job != nil, job == self.job else { return }
            (card, self.job, asked) = ([], nil, [])
        }

        /// What came of a job, told to the function that asked for it; to a model that is to be asked
        /// to answer, asked.  A job of an earlier line is no function of this one's: an instructed
        /// model is told it as news.
        private mutating func tell(_ job: String?, _ sentences: [String]) -> [String] {
            told += 1
            let event = "told_\(told)"
            telling[event] = (job, sentences)
            let result = sentences.joined()
            let item: [String: Any] =
                job == nil && server.instructed
                ? ["type": "message", "role": "system", "content": [["type": "input_text", "text": "后台来的消息：" + result]]]
                : ["type": "function_call_output", "call_id": job ?? "", "output": result]
            let told = Wire.json(["type": "conversation.item.create", "event_id": event, "item": item])
            return answers ? [told] : [told, Wire.json(["type": "response.create"])]
        }

        /// What the microphone hears, as the server is sent it.
        func send(_ sound: Data) -> String? {
            guard open else { return nil }
            let heard = Wire.resample(sound, from: Wire.microphone, to: hears)
            return Wire.json(["type": "input_audio_buffer.append", "audio": heard.base64EncodedString()])
        }

        /// What was made of what you say, here or by the server.
        mutating func words(_ text: String, said over: Bool) -> [Heard] {
            let text = text.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !text.isEmpty else {
                if over { hearing = false }
                return []
            }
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
