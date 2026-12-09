import Foundation
import Sessions
import Wire

/// What taco says to a session that asked leave, as Claude Code reads it off a PermissionRequest
/// hook.
public struct Answer: Equatable, Sendable {
    public let hook: Data

    public static let allow = Answer(["behavior": "allow"])

    public static func deny(_ why: String) -> Answer {
        Answer(["behavior": "deny", "message": why])
    }

    /// A person's reply to `ask`: a yes keeps what was offered with it, or carries the answers
    /// to its questions in the tool's input, which is how Claude Code hears them.
    public init(_ reply: Reply, to ask: Ask) {
        switch reply {
        case .yes: self = .allow
        case .always:
            let offers = ask.offers.flatMap { try? JSONSerialization.jsonObject(with: $0) } ?? []
            self.init(["behavior": "allow", "updatedPermissions": offers])
        case .no(let why): self = .deny(why ?? "The person said no, from taco.")
        case .answers(let answers):
            self.init(["behavior": "allow", "updatedInput": (try? JSONSerialization.jsonObject(with: ask.answered(answers))) ?? [:]])
        }
    }

    private init(_ decision: [String: Any]) {
        let said = ["hookSpecificOutput": ["hookEventName": "PermissionRequest", "decision": decision]]
        hook = try! JSONSerialization.data(withJSONObject: said, options: [.sortedKeys])
    }
}

/// Where Claude Code's hooks come in.  Each is an `Event`; one that asks leave waits on its
/// connection until it is answered (`answer`), which is how the answer reaches Claude Code.
public final class Door: @unchecked Sendable {
    public let events: AsyncStream<Event>

    private let path: String
    private let said: AsyncStream<Event>.Continuation
    private let queue = DispatchQueue(label: "taco.door")
    private let accepting: DispatchSourceRead
    private var waiting: [String: Int32] = [:]  // on `queue`: the hooks that asked, by `Event.id`

    public init(at path: String = Wire.path) throws {
        let listener = try Wire.listen(at: path)
        self.path = path
        (events, said) = AsyncStream.makeStream(of: Event.self)
        accepting = DispatchSource.makeReadSource(fileDescriptor: listener, queue: queue)
        accepting.setCancelHandler { Darwin.close(listener) }
        accepting.setEventHandler { [weak self] in self?.accept(on: listener) }
        accepting.resume()
    }

    /// The table after an event.  A session that asked and then went on was answered somewhere else
    /// (in its terminal), and the hook still waiting here is let go of.
    @discardableResult
    public func take(_ event: Event, into table: inout Table) -> Row? {
        let before = table[event.session]?.phase
        let row = table.take(event)
        if case .asking(let ask) = before, row?.phase != before { answer(ask.id, nil) }
        return row
    }

    /// The answer to what a session asked.  With none, the hook ends without one and Claude Code
    /// asks in its own way.
    public func answer(_ ask: String, _ answer: Answer?) {
        queue.async { [self] in
            guard let fd = waiting.removeValue(forKey: ask) else { return }
            if let answer { Wire.write(fd, answer.hook) }
            Darwin.close(fd)
        }
    }

    public func close() {
        accepting.cancel()
        queue.sync {
            waiting.values.forEach { Darwin.close($0) }
            waiting = [:]
        }
        unlink(path)
        said.finish()
    }

    private func accept(on listener: Int32) {
        let fd = Darwin.accept(listener, nil, nil)
        guard fd >= 0 else { return }
        Wire.quiet(fd)
        // A hook writes its JSON and closes its end at once; one that does not is not kept for ever.
        var patience = timeval(tv_sec: 5, tv_usec: 0)
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &patience, socklen_t(MemoryLayout<timeval>.size))
        DispatchQueue.global().async { [self] in
            let data = Wire.read(fd)
            queue.async { self.arrived(data, on: fd) }
        }
    }

    private func arrived(_ data: Data, on fd: Int32) {
        guard let event = Event(hook: data) else {
            Darwin.close(fd)
            return
        }
        if event.kind == .asked { waiting[event.id] = fd } else { Darwin.close(fd) }
        said.yield(event)
    }
}

/// The hooks Claude Code is to be given, as its settings say them: each runs `bridge` (taco-hook).
public func hookSettings(bridge: String) -> Data {
    let command = "'" + bridge.replacingOccurrences(of: "'", with: "'\\''") + "'"
    func hook(_ timeout: Int) -> [String: Any] { ["type": "command", "command": command, "timeout": timeout] }
    var hooks: [String: Any] = [:]
    for name in ["SessionStart", "UserPromptSubmit", "TaskCreated", "TaskCompleted", "Stop", "SessionEnd"] {
        hooks[name] = [["hooks": [hook(5)]]]
    }
    for name in ["PreToolUse", "PostToolUse"] {
        hooks[name] = [["matcher": "*", "hooks": [hook(5)]]]
    }
    // What a session asks may wait for its answer as long as a person may be away.
    hooks["PermissionRequest"] = [["matcher": "*", "hooks": [hook(86400)]]]
    return try! JSONSerialization.data(withJSONObject: ["hooks": hooks], options: [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes])
}
