import Sessions

/// A job handed to Claude Code: the sentence taco said back, what was said to taco for it, and
/// where it goes.
public struct Brief: Equatable, Sendable {
    public let task: String
    /// What the person said to taco, as it was heard.  The sentence is a voice model's, made in a
    /// hurry; whoever does the job reads better than it does, and is given the words themselves.
    public let said: [String]
    public let to: Destination
    /// It was typed, in taco's window, by someone reading the session: it is given as it was typed.
    public let typed: Bool

    public init(task: String, said: [String] = [], to: Destination, typed: Bool = false) {
        self.task = task
        self.said = said
        self.to = to
        self.typed = typed
    }

    /// The job as Claude Code is given it.
    public var text: String {
        if typed { return task }
        let heard = said.isEmpty ? [] : [Brief.preface] + said.map { "> " + $0 }
        return ([task, "", Brief.manner] + heard).joined(separator: "\n")
    }

    static let manner =
        Transcript.handed + ", by someone who is not looking at this session. "
        + "End your last message with a sentence or two that say plainly what came of it: they are said aloud."
    static let preface =
        "The first line is taco's wording of the job. Below is what was said, as a machine heard it: "
        + "a word of it may be wrong, and where the two differ, what was said is what was meant."
}

public enum Destination: Equatable, Sendable {
    /// What a session knows, gone on from.  Claude Code goes on in that session when nothing is
    /// running it, and in a copy of it when something is: a session with a person typing into it is
    /// never written to by anyone else.
    case after(String, in: String)
    case new(in: String)

    public init(_ row: Row) {
        self = .after(row.id, in: row.cwd)
    }

    public var cwd: String {
        switch self {
        case .after(_, let cwd), .new(let cwd): cwd
        }
    }
}
