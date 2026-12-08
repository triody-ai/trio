import Foundation

/// The sessions there are, in the order Claude Code named them.
///
/// Two things write it and nothing else does: what Claude Code lists (`seed`), and what its hooks say
/// as it happens (`take`).  The listing alone is enough to see a session work and stop; the hooks
/// add what it asks, its steps and its last words.  A session that has stopped may yet be held at
/// work (`hold`) while taco makes something of what it did.
public struct Table: Equatable, Sendable {
    public private(set) var rows: [Row] = []

    public init() {}

    public subscript(id: String) -> Row? {
        rows.first { $0.id == id }
    }

    /// The sessions as Claude Code lists them now: which there are, and which are at work.  What a
    /// hook said of a session is kept where the listing cannot say it (what it asked, its steps, its
    /// last words), and a session the listing finds idle that was not is one that stopped unseen.
    public mutating func seed(_ listed: [Row], keeping other: [Row] = []) {
        rows = listed.map { new in
            guard let old = self[new.id] else { return new }
            var row = new
            (row.step, row.said, row.doing, row.used, row.at) = (old.step, old.said, old.doing, old.used, max(old.at, new.at))
            switch (old.phase, new.phase) {
            case (.asking(let ask), .working) where !ask.id.isEmpty, (.asking(let ask), .asking) where !ask.id.isEmpty:
                row.phase = .asking(ask)  // a hook is waiting for this answer; the listing knows of none
            case (.working, .idle), (.asking, .idle), (.done, .idle):
                row.phase = .done
            default:
                break
            }
            return row
        } + other
        if !other.isEmpty { rows.sort { $0.at > $1.at } }
    }

    /// A listing with its own progress and outcome, dated by the start of each turn.
    public mutating func replace(with snapshots: [Row], keeping other: [Row] = []) {
        rows = snapshots.map { snapshot in
            guard let old = self[snapshot.id], old.phase == .idle, old.at == snapshot.at, snapshot.phase == .done else { return snapshot }
            var seen = snapshot
            seen.phase = .idle
            return seen
        } + other
        if !other.isEmpty { rows.sort { $0.at > $1.at } }
    }

    /// One event of a session's.  The row after it, or nil when the session is over.
    @discardableResult
    public mutating func take(_ event: Event) -> Row? {
        let i = rows.firstIndex { $0.id == event.session } ?? open(event)
        if let title = event.title { rows[i].name = title }
        rows[i].at = max(rows[i].at, event.at)
        switch event.kind {
        case .started:
            break
        case .prompt:
            (rows[i].phase, rows[i].step, rows[i].said, rows[i].doing, rows[i].used) = (.working, nil, nil, nil, 0)
        case .using:
            // It may yet be asked whether this tool may be used, or be asking of another: what
            // is asked stays asked until it is answered.
            if case .asking = rows[i].phase {} else { rows[i].phase = .working }
            rows[i].doing = Doing(tool: event.tool ?? "", what: event.what ?? "")
        case .tool:
            // A session whose hooks tell only of what is done is doing what it did last.
            (rows[i].phase, rows[i].doing, rows[i].used) = (.working, Doing(tool: event.tool ?? "", what: event.what ?? ""), rows[i].used + 1)
        case .asked:
            rows[i].phase = .asking(Ask(id: event.id, tool: event.tool ?? "", what: event.what ?? "", input: event.input, offers: event.offers))
        case .taskCreated:
            rows[i].step = Step(done: rows[i].step?.done ?? 0, of: (rows[i].step?.of ?? 0) + 1)
        case .taskCompleted:
            rows[i].step = Step(done: (rows[i].step?.done ?? 0) + 1, of: rows[i].step?.of ?? 1)
        case .stopped:
            (rows[i].phase, rows[i].said, rows[i].doing) = (.done, event.said, nil)
        case .ended:
            rows.remove(at: i)
            return nil
        }
        return rows[i]
    }

    /// Sessions that have stopped, held at work, on what is being made of them, until it is made:
    /// a job is done when what came of it can be shown.  Held again after every change, they stay
    /// held whatever the listing or a hook says, and are done the first change they are not.
    public mutating func hold(_ ids: Set<String>, doing: Doing) {
        for i in rows.indices where ids.contains(rows[i].id) && rows[i].phase == .done {
            (rows[i].phase, rows[i].doing) = (.working, doing)
        }
    }

    /// A session held at work on `doing` is let stop.  One that has been given more to do since is
    /// at work on that, and goes on.
    public mutating func release(_ id: String, from doing: Doing) {
        guard let i = rows.firstIndex(where: { $0.id == id }), rows[i].phase == .working, rows[i].doing == doing else { return }
        (rows[i].phase, rows[i].doing) = (.done, nil)
    }

    /// What a session asked was answered, either way: it goes on.
    public mutating func answered(_ ask: String) {
        guard let i = rows.firstIndex(where: { if case .asking(let asked) = $0.phase { asked.id == ask } else { false } }) else { return }
        rows[i].phase = .working
    }

    /// Someone looked at what a session did.
    public mutating func seen(_ id: String) {
        guard let i = rows.firstIndex(where: { $0.id == id }), rows[i].phase == .done else { return }
        rows[i].phase = .idle
    }

    /// A session the listing has not named yet: its first hook names it.
    private mutating func open(_ event: Event) -> Int {
        let name = event.title ?? (event.cwd as NSString).lastPathComponent
        rows.append(Row(id: event.session, name: name, cwd: event.cwd))
        return rows.count - 1
    }
}
