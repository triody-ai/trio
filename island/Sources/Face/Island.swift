import Sessions
import SwiftUI

/// What the notch shows, and what a person does to it.  The sessions and the call are written here
/// by whoever knows of them; the views only read.
@MainActor
public final class Island: ObservableObject {
    @Published public private(set) var table = Sessions.Table()
    @Published public var line = Line()
    @Published public var hovering = false
    /// The session that has just stopped: the notch shows it by itself for a while.
    @Published public private(set) var fresh: String?
    /// The folded sessions were asked for, under the mouse that is there now.
    @Published public var all = false
    /// How many sessions are listed under a mouse before the rest are folded.
    @Published public var listing = Scene.shown
    /// Tab is down on a job that is done: the notch swells under it, as long as a press takes to
    /// be held, and a held Tab pours it out as the card.
    @Published public var pressed = false
    @Published public var theme = Theme.seal {
        didSet { Ink.theme = theme }
    }

    /// A person answered what a session asked.
    public var answer: (Ask, Reply) -> Void = { _, _ in }
    /// A person clicked a session: they want to be where it is.
    public var open: (Row) -> Void = { _ in }
    /// …or to be where Claude Code itself shows it.
    public var terminal: (Row) -> Void = { _ in }
    /// A person wants to hear what came of a session.
    public var hear: (Row) -> Void = { _ in }
    /// What came of a session, shown on the card, as holding Tab shows it.
    public var see: (Row) -> Void = { _ in }
    /// A person turned taco on or off; said that the job that waits is to go now, or is not to
    /// go; wants taco's window; wants it gone.
    public var turn: (Bool) -> Void = { _ in }
    public var decide: (Bool) -> Void = { _ in }
    /// A person turned writing ahead on or off.
    public var write: (Bool) -> Void = { _ in }
    public var home: () -> Void = {}
    public var quit: () -> Void = {}
    public var silent = false
    /// What is done to the sessions after every change to them, by whoever holds some at work.
    public var settle: (inout Sessions.Table) -> Void = { _ in }

    private lazy var speaker = Speaker()

    public init() {}

    /// The sessions, changed; and the change heard, when it is one to hear.
    public func change(_ body: (inout Sessions.Table) -> Void) {
        let before = table.rows
        var changed = table
        body(&changed)
        settle(&changed)
        guard changed != table else { return }
        table = changed
        if let stopped = table.rows.first(where: { row in row.phase == .done && before.first { $0.id == row.id }?.phase != .done }) {
            show(stopped.id)
        }
        // Nothing sounds over a conversation; and a session taco can tell of is sounded when Tab
        // can ask it to, by whoever knows when that is.
        if !line.talking, let sound = Sound(from: before, to: table.rows, told: line.hears) { play(sound) }
    }

    public func play(_ sound: Sound) {
        if !silent { speaker.play(sound) }
    }

    /// What the notch is to show now.
    public var scene: Scene {
        Scene(rows: table.rows, line: line, hovering: hovering, fresh: fresh, all: all, shown: listing)
    }

    /// A session taco has just begun is shown starting on its job, by itself, for a while.
    public func follow(_ id: String) {
        show(id, for: 9)
    }

    /// A session that has just stopped is shown long enough to be read, and then put away.
    private func show(_ id: String, for seconds: Double = 8) {
        fresh = id
        // A session that stops while it is being followed is shown from then: what was
        // counting for it before ends nothing.
        shown += 1
        let mine = shown
        Task {
            // A conversation is not broken into: the while begins when it is over.
            while line.talking || line.order != nil { try? await Task.sleep(for: .seconds(0.3)) }
            try? await Task.sleep(for: .seconds(seconds))
            if shown == mine { fresh = nil }
        }
    }

    private var shown = 0

    /// What the notch opened by itself is put away, by a person who has seen enough of it.
    public func dismiss() {
        fresh = nil
    }

    /// The list was looked at and put away: what had stopped has been seen.  A job taco can tell
    /// of has not, until it has been heard: it stays done, a dot and a row, however often the
    /// list is looked at.
    public func glanced() {
        all = false
        change { table in table.rows.filter { $0.phase == .done && !line.hears.contains($0.id) }.forEach { table.seen($0.id) } }
    }
}
