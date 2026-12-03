import Foundation

/// An id as MOSS-Live writes it, given back as it came: a string or a number.
public enum ID: Hashable, Sendable {
    case text(String), number(Int)

    init?(_ any: Any?) {
        if let text = any as? String { self = .text(text) } else if let number = any as? Int { self = .number(number) } else { return nil }
    }

    var any: Any {
        switch self {
        case .text(let text): text
        case .number(let number): number
        }
    }
}

/// One reply of the model's.
public struct Reply: Hashable, Sendable {
    public let run: ID
    public let turn: ID

    public init(run: ID, turn: ID) {
        self.run = run
        self.turn = turn
    }

    init?(_ data: [String: Any]) {
        guard let run = ID(data["run_id"]), let turn = ID(data["turn_id"]) else { return nil }
        self.init(run: run, turn: turn)
    }
}

/// What MOSS-Live says of a call, of what taco reads.  Anything else it says is not an event.
public enum Heard: Equatable, Sendable {
    case attached
    /// The persona and the tools were taken.
    case updated
    /// You began to make a sound.
    case speech
    /// What you are saying, so far.
    case hearing(String)
    /// What you said, once you stopped.
    case transcript(String)
    case began(Reply)
    /// The sound that comes next is this piece of this reply.
    case piece(Reply, ID)
    case sound(Data)
    /// What the reply says so far, all of it.
    case saying(Reply, String)
    /// The reply's last sound was sent.
    case spoken(Reply)
    /// You spoke over the reply.
    case cut(Reply)
    case ended(Reply)
    /// The model has something it cannot do itself and gives it away: a job, by the name it
    /// gave it, as the model words it, with what was said before it.
    case offered(job: String, objective: String, said: [String])
    /// The model took a job back.
    case withdrawn(job: String)
    case refused(String)

    public init?(text: String) {
        guard let object = try? JSONSerialization.jsonObject(with: Data(text.utf8)) as? [String: Any],
            let action = object["action"] as? String
        else { return nil }
        let data = object["data"] as? [String: Any] ?? [:]
        let reply = Reply(data)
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

/// What taco says to MOSS-Live.
public enum Say: Equatable, Sendable {
    case attach
    /// Who taco is, and what it knows of the sessions.
    case session(prompt: String, names: [String], knows: String)
    /// Something more it is to know.
    case know(String)
    /// Something that happened to a job, for it to go by and not to speak of.  A job of an earlier
    /// line is none of this line's model's: what is said of it is said of the session (`nil`).
    case note(job: String?, String)
    /// What came of a job, for it to say: that Claude Code did it, or that it could not be given.
    case result(job: String?, String, done: Bool)
    /// A job it offered is not wanted.
    case cancel(job: String)
    case media
    case microphone(Bool)
    /// A piece of a reply came out of the speaker.
    case played(Reply, ID)
    /// All of a reply did.
    case finished(Reply)
    /// A reply was stopped, this much of it out.
    case stopped(Reply, milliseconds: Int)

    public var text: String {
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
