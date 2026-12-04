import Foundation

/// A moment of a person's attention: what was in front of them somewhere and held them, what they
/// copied, what they wrote and sent.  What a person writes next is told best by what they were
/// doing just before, in whatever app, so moments are kept in the order they came and nowhere
/// else.
public struct Moment: Equatable, Sendable, Codable {
    public enum Kind: String, Equatable, Sendable, Codable {
        /// What the screen showed where a person stayed long enough to read it.
        case read
        case copied
        /// Their own words, sent: the surest sign of how they write.
        case wrote
    }

    public var at: Date
    public var kind: Kind
    /// The app, by the name a person knows it by, and where in it: its window's title.
    public var app: String
    public var place: String
    public var text: String

    public init(at: Date, kind: Kind, app: String, place: String, text: String) {
        (self.at, self.kind, self.app, self.place, self.text) = (at, kind, app, place, text)
    }
}

/// A person's attention over the last while: every moment of it, oldest first, until it is too
/// old or there is too much of it.  Nothing here is written down; it is gone with taco.
public struct Attention: Sendable {
    public private(set) var moments: [Moment] = []
    /// How long a moment is kept, and how many characters of all of them: past either, the
    /// oldest go first.
    public let span: TimeInterval
    public let most: Int

    public init(span: TimeInterval = 30 * 60, most: Int = 40_000) {
        (self.span, self.most) = (span, most)
    }

    public mutating func add(_ moment: Moment) {
        guard !moment.text.isEmpty else { return }
        switch moment.kind {
        // A place looked at again is what it shows now: a conversation has grown, a page has
        // scrolled.  Where it is now in the order is when it was last looked at.
        case .read: moments.removeAll { $0.kind == .read && $0.app == moment.app && $0.place == moment.place }
        // The same thing copied twice is copied once.
        case .copied: if moments.last.map({ $0.kind == .copied && $0.text == moment.text }) == true { return }
        case .wrote: break
        }
        moments.append(moment)
        forget(at: moment.at)
    }

    public mutating func forget(at now: Date) {
        moments.removeAll { now.timeIntervalSince($0.at) > span }
        var total = moments.reduce(0) { $0 + $1.text.count }
        while total > most, !moments.isEmpty { total -= moments.removeFirst().text.count }
    }

    /// The newest moments that fit in `budget` characters, oldest first, without those of the
    /// place a person is in: what is there is given whole, as it is now.
    public func recent(_ budget: Int, besides app: String, _ place: String) -> [Moment] {
        var left = budget
        var kept: [Moment] = []
        for moment in moments.reversed() where !(moment.kind == .read && moment.app == app && moment.place == place) {
            guard moment.text.count <= left else { break }
            left -= moment.text.count
            kept.append(moment)
        }
        return kept.reversed()
    }
}
