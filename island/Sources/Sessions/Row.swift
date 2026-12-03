/// A session of Claude Code's, a row of the notch.  It is what Claude Code says it is: taco keeps
/// nothing of a session that Claude Code did not tell it.
public struct Row: Equatable, Identifiable, Sendable {
    public let id: String
    public var name: String
    public var cwd: String
    public var kind: Kind
    public var phase: Phase
    /// The tasks it set itself, and how many of them are done.
    public var step: Step?
    /// The tool it is using now, or used last, and how many it has used since it was last asked
    /// for something.
    public var doing: Doing?
    public var used: Int
    /// Its last words, once it has stopped.
    public var said: String?
    /// The process that runs it, where one does: what has the window a person finds it in.
    public var pid: Int32?

    public init(
        id: String, name: String, cwd: String, kind: Kind = .interactive, phase: Phase = .idle,
        step: Step? = nil, doing: Doing? = nil, used: Int = 0, said: String? = nil, pid: Int32? = nil
    ) {
        self.id = id
        self.name = name
        self.cwd = cwd
        self.kind = kind
        self.phase = phase
        self.step = step
        self.doing = doing
        self.used = used
        self.said = said
        self.pid = pid
    }
}

/// Where a session lives: open in a terminal, or in the background, where `claude attach` opens it.
public enum Kind: String, Sendable {
    case interactive, background
}

/// What a session is doing.  Every dot and every sound of the notch is one of these four.
public enum Phase: Equatable, Sendable {
    case working
    case asking(Ask)
    /// Stopped, and nobody has looked yet.
    case done
    case idle
}

/// What a session wants leave to do.
public struct Ask: Equatable, Sendable {
    /// The hook that is waiting for the answer (`Event.id`).
    public let id: String
    public let tool: String
    public let what: String

    public init(id: String, tool: String, what: String) {
        self.id = id
        self.tool = tool
        self.what = what
    }
}

/// A tool a session uses, and what it is to do, in a line: the command, the file.
public struct Doing: Equatable, Sendable {
    public let tool: String
    public let what: String

    public init(tool: String, what: String = "") {
        self.tool = tool
        self.what = what
    }
}

public struct Step: Equatable, Sendable {
    public var done: Int
    public var of: Int

    public init(done: Int = 0, of: Int = 0) {
        self.done = done
        self.of = of
    }
}
