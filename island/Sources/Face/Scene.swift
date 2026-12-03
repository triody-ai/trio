import CoreGraphics
import Foundation
import Sessions

/// The call, as the notch shows it.
public struct Line: Equatable, Sendable {
    /// Why taco does not hear; nil while the line to the model is open, and it does.
    public var silence: Silence? = .off
    /// You and taco are in a conversation.
    public var talking = false
    /// What you are saying, and what taco is.  One is empty while the other speaks.
    public var heard = ""
    public var said = ""
    /// How loud each is now, 0 to 1.
    public var you = 0.0
    public var taco = 0.0
    /// A job taco offers, until it has gone or what kept it has been read.
    public var order: Order?
    /// The sessions whose outcome taco can say, when asked.
    public var hears: Set<String> = []
    /// The Tab and Esc keys are taco's just now: the notch draws them where they do something.
    public var keyed = false
    /// The session taco was asked to say the outcome of, until it begins to.
    public var telling: String?
    /// What is being said of the offer, to change it, until it has been changed.
    public var amend = ""
    /// taco was turned on, or off, a moment ago: the notch says which.
    public var turned: Bool?
    /// A project a job could go to, for the notch to give as an example of what to say.
    public var place: String?

    public init() {}

    /// taco hears, or is about to: the line is open or being dialled.
    public var on: Bool { silence == nil || silence == .dialling }
}

/// Why there is no line.
public enum Silence: Equatable, Sendable {
    /// A person turned taco off, or nobody is at the Mac.
    case off
    /// There is no key to MOSS-Live yet.
    case unset
    /// taco may not use the microphone.
    case deaf
    /// The line is being dialled.
    case dialling
    /// MOSS-Live does not take the key.
    case barred
}

public struct Order: Equatable, Sendable {
    public var task: String
    /// Who is to do it, in which project, and from which session it goes on: with no session
    /// named, one is begun for it.
    public var agent: String
    public var project: String
    public var session: String?
    public var fate: Fate

    public init(task: String, project: String, session: String? = nil, agent: String = "Claude Code", fate: Fate = .offered) {
        (self.task, self.agent, self.project, self.session, self.fate) = (task, agent, project, session, fate)
    }
}

/// What is becoming of a job, from taco's offering it to Claude Code's having it.
public enum Fate: Equatable, Sendable {
    /// It is on the notch, for a person to send or to put away.
    case offered
    /// A person sent it, this instant: the key is still down.
    case sent
    /// It is being handed over: Claude Code is starting a session for it.
    case going
    /// Claude Code has it, in the session the order names now: the card is about to close on it.
    case started
    /// It was not handed over, and why.
    case lost(String)
}

/// What the Tab key does now, when the notch offers something: nothing else is ever taken of
/// a keyboard that is somebody else's.
public enum Tab: Equatable, Sendable {
    /// The job that is offered goes.
    case send
    /// taco says what came of this session.
    case hear(String)
}

public enum Size: Equatable, Sendable {
    case closed, call, open
}

/// The voice on the line, as the notch shows it: nobody's, or whose and how loud (0 to 1).
public enum Voice: Equatable, Sendable {
    /// There is no line.
    case off
    /// There is none yet: it is being dialled.
    case waking
    /// The line is open and nobody is speaking on it.
    case listening
    case you(Double)
    case taco(Double)
}

public enum Sound: CaseIterable, Sendable {
    case pickup, handoff, asks, done, failed, on, off
}

/// What the notch is to show, of the sessions there are and the call there is.  Nothing of the
/// notch is decided anywhere else.
public struct Scene: Equatable, Sendable {
    public let size: Size
    /// The voice at the notch's left end.
    public let voice: Voice
    /// The sessions that are not idle, each as the dot it is.
    public let dots: [Phase]
    /// The sessions under the notch.  Under a mouse, all of them: what wants you first, then what
    /// works, then what stopped, then the rest.  With no mouse there, only those that open the
    /// notch by themselves: one that asks, one that has just stopped, and one taco has just
    /// begun, which is seen to start on its job.
    public let listed: [Row]
    /// Those of them whose last words show: a session that stopped, until someone has looked.
    public let unfolded: Set<String>
    /// The job taco offers, or why one did not go: it is shown, whatever else is.
    public let order: Order?
    /// What the Tab key does now; nil when the notch offers nothing.
    public let tab: Tab?
    /// The session that has just stopped: the notch lights up for it once.
    public let pulse: String?
    /// Under the notch are your words and taco's to them, both; and the offer is being changed.
    public let answered: Bool
    public let amending: Bool
    /// Under the sessions, when a person opened the notch: why taco hears or does not, and the way
    /// to its settings.
    public let footed: Bool

    public static let most = 8

    /// `fresh` is the session that has just stopped, or that taco has just begun.
    public init(rows: [Row], line: Line, hovering: Bool, fresh: String? = nil) {
        // A job on its way is a session already, as far as a person can tell.
        let going = line.order.map { $0.fate == .sent || $0.fate == .going } ?? false
        dots = rows.map(\.phase).filter { $0 != .idle } + (going ? [.working] : [])
        // The card stays while the job goes: it is what a person is waiting on.
        order = line.order
        (answered, amending) = (order == nil && !line.heard.isEmpty && !line.said.isEmpty, order?.fate == .offered && !line.amend.isEmpty)
        if line.talking, line.taco > 0.04 {
            voice = .taco(line.taco)
        } else if line.talking, line.you > 0.04 {
            voice = .you(line.you)
        } else if line.silence == nil || line.talking {
            voice = .listening
        } else {
            voice = line.silence == .dialling ? .waking : .off
        }
        // An offer is not put away by a mouse: its buttons are under the notch.
        footed = hovering && order == nil

        // What can be answered here opens the notch; what Claude Code only lists as waiting cannot.
        let calling = rows.filter { row in
            if case .asking(let ask) = row.phase { return !ask.id.isEmpty }
            return row.id == fresh && (row.phase == .done || row.phase == .working)
        }
        pulse = rows.contains { $0.id == fresh && $0.phase == .done } ? fresh : nil
        // A session that has just stopped and that taco can tell of is not kept off the notch by
        // a word said in the room: only by taco's speaking.
        let hearable = calling.contains { $0.id == fresh && $0.phase == .done && line.hears.contains($0.id) }
        if order != nil {
            (size, listed, unfolded) = (.call, [], [])
        } else if hovering {
            let sorted = rows.enumerated().sorted { ($0.element.phase.rank, $0.offset) < ($1.element.phase.rank, $1.offset) }
            (size, listed) = (.open, Array(sorted.map(\.element).prefix(Scene.most)))
            // What stopped and was not looked at yet says what it did, without being asked.
            unfolded = Set(listed.filter { $0.phase == .done }.map(\.id))
        } else if (line.talking && !(hearable && line.said.isEmpty && line.telling == nil)) || line.turned != nil {
            (size, listed, unfolded) = (.call, [], [])
        } else if !calling.isEmpty {
            (size, listed) = (.open, Array(calling.prefix(3)))
            unfolded = Set([fresh].compactMap { $0 })
        } else {
            (size, listed, unfolded) = (.closed, [], [])
        }
        // The key is taken for what the notch shows and for nothing else: an offer; or what a
        // session came to, while that session is the one thing there that stopped.
        let heard = listed.filter { $0.phase == .done && line.hears.contains($0.id) }
        if let order {
            tab = order.fate == .offered ? .send : nil
        } else if line.telling != nil {
            // It was asked already, and is about to speak.
            tab = nil
        } else {
            tab = (heard.first { $0.id == fresh } ?? (heard.count == 1 ? heard.first : nil)).map { .hear($0.id) }
        }
    }

    /// How large the notch is drawn, around a physical notch of `notch`: as large as what it
    /// shows, and no larger.
    public func frame(notch: CGSize) -> CGSize {
        let closed = notch.width + 2 * Scene.wing
        switch size {
        case .closed: return CGSize(width: closed, height: notch.height)
        case .call:
            let under = order.map { Scene.card($0, amending: amending) } ?? Scene.caption + (answered ? Scene.reply : 0)
            return CGSize(width: max(closed, Scene.wide), height: notch.height + under)
        case .open:
            let rows = listed.map(height).reduce(0, +)
            let under = footed ? Scene.foot : Scene.below
            return CGSize(width: max(closed, Scene.wide), height: notch.height + Scene.above + max(rows, Scene.row) + under)
        }
    }

    func height(of row: Row) -> CGFloat {
        if case .asking = row.phase { return Scene.row + Scene.asked }
        if row.phase == .working, row.doing != nil { return Scene.row + Scene.doing }
        return unfolded.contains(row.id) && row.said != nil ? Scene.row + Scene.said : Scene.row
    }

    /// The width beside the notch that the voice has, and the dots.
    public static let wing: CGFloat = 44
    /// How wide the voice is drawn, and the dots.
    static let end: CGFloat = 30
    /// How wide the notch is when there is something under it, and how far from its sides that is.
    static let wide: CGFloat = 500
    static let margin: CGFloat = 20
    /// What is under the notch: a caption, a brief, a row, and what a row has under it.
    static let caption: CGFloat = 52
    /// What taco says to your words, under them.
    static let reply: CGFloat = 22
    /// A job: who is to do it and where, its words, what is being said to change it, and the two
    /// keys a person has for it.
    static let route: CGFloat = 30
    static let amend: CGFloat = 22
    static let waiting: CGFloat = 46
    static let line: CGFloat = 19
    /// How large a job's words are set: they are what the card is for.
    static let task: CGFloat = 14

    /// How high a job is drawn: as high as its words are long.  Whether it waits, goes or has
    /// gone, it is as high: what is under its words changes in their place.
    static func card(_ order: Order, amending: Bool = false) -> CGFloat {
        if case .lost(let why) = order.fate { return caption + (lines(of: why) > 1 ? line : 0) + 4 }
        let words = CGFloat(lines(of: order.task, size: task, most: most(of: order.task))) * line
        return 6 + route + 10 + words + (amending ? amend : 0) + waiting
    }

    /// How many lines a job may take: a line a thing to do, as the model writes it, and a little
    /// more for one that is long.
    static func most(of task: String) -> Int {
        min(6, task.split(separator: "\n").count + 1)
    }

    /// How many lines words take under the notch, of the `most` they may: a letter of Chinese is
    /// about as wide as the type is high, and one of Latin about half that.  Each line of the
    /// words begins a line of its own.
    static func lines(of words: String, size: CGFloat = 13, most: Int = 2) -> Int {
        let room = wide - 2 * margin
        let each = words.split(separator: "\n", omittingEmptySubsequences: false).map { part in
            max(1, Int((part.reduce(0) { $0 + ($1.isASCII ? 0.54 : 1.0) * size } / room).rounded(.up)))
        }
        return min(most, each.reduce(0, +))
    }
    static let row: CGFloat = 38
    static let asked: CGFloat = 34
    /// What a session at work is doing, under its name.
    static let doing: CGFloat = 20
    static let said: CGFloat = 46
    static let above: CGFloat = 6
    static let below: CGFloat = 12
    static let foot: CGFloat = 48
}

extension Phase {
    fileprivate var rank: Int {
        switch self {
        case .asking: 0
        case .working: 1
        case .done: 2
        case .idle: 3
        }
    }
}

extension Sound {
    /// What a change to the sessions is to sound like: one sound, the most pressing.
    /// Of the sessions in `told`, a stop is no sound here.
    public init?(from old: [Row], to new: [Row], told: Set<String> = []) {
        let before = Dictionary(old.map { ($0.id, $0.phase) }, uniquingKeysWith: { a, _ in a })
        let changed = new.filter { before[$0.id] != $0.phase }
        if changed.contains(where: { if case .asking = $0.phase { true } else { false } }) {
            self = .asks
        } else if changed.contains(where: { $0.phase == .done && !told.contains($0.id) }) {
            self = .done
        } else {
            return nil
        }
    }
}

extension Doing {
    /// What a session is doing, as a person would say it.
    public var line: String {
        let name = (what as NSString).lastPathComponent
        let first = what.split(separator: "\n").first.map(String.init) ?? ""
        switch tool {
        case "": return what
        case "Read": return "Reading \(name)"
        case "Edit", "MultiEdit", "Write", "NotebookEdit": return "Editing \(name)"
        case "Bash": return "Running \(first)"
        case "Grep", "Glob": return "Searching for \(first)"
        case "WebSearch": return "Searching the web for \(first)"
        case "WebFetch": return "Reading \(URL(string: what)?.host ?? first)"
        case "Task", "Agent": return "Asking a subagent: \(first)"
        case "TodoWrite", "TaskCreate", "TaskUpdate": return "Planning its steps"
        default: return first.isEmpty ? tool : "\(tool): \(first)"
        }
    }
}
