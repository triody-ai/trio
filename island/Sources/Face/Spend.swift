import Foundation

/// What taco's paid services have cost, a day at a time, in yuan.  What a service charged is
/// read from its account where it says (the balance going down), and reckoned from what taco
/// used of it where it does not (minutes on MOSS-Live's line); nothing here knows a price list,
/// so a price that changes changes nothing.
public struct Ledger: Codable, Equatable, Sendable {
    /// For each service, yuan by day (`2026-12-04`).
    public var days: [String: [String: Double]] = [:]
    /// For each service whose account says, its balance when last asked.
    public var balances: [String: Double] = [:]
    /// Tokens by day, for the services that count them.
    public var tokens: [String: [String: Int]] = [:]

    public init() {}

    public mutating func spent(_ yuan: Double, on service: String, day: String) {
        guard yuan > 0 else { return }
        days[service, default: [:]][day, default: 0] += yuan
    }

    public mutating func used(_ count: Int, on service: String, day: String) {
        tokens[service, default: [:]][day, default: 0] += count
    }

    /// The account said what is left.  What went since it was last asked is what was spent;
    /// more than before is a top-up, and is only where counting goes on from.
    public mutating func balance(_ left: Double, of service: String, day: String) {
        if let was = balances[service], left < was { spent(was - left, on: service, day: day) }
        balances[service] = left
    }

    /// How a service stands today, at the pace of its last days of use.
    public func spend(of service: String, today: String, week: Int = 7) -> Spend {
        let mine = days[service] ?? [:]
        let recent = mine.keys.sorted().suffix(week).filter { $0 <= today }
        let pace = recent.isEmpty ? nil : recent.map { mine[$0] ?? 0 }.reduce(0, +) / Double(recent.count)
        return Spend(left: balances[service], today: mine[today] ?? 0, pace: pace, tokens: tokens[service]?[today])
    }
}

/// A service's cost, as the window says it: what is left, what went today, what a day of use
/// costs lately, and so how long what is left lasts.
public struct Spend: Equatable, Sendable {
    public var left: Double?
    public var today: Double
    /// Yuan a day, over the last days it was used.
    public var pace: Double?
    public var tokens: Int?
    /// Yuan an hour, for a service charged by the time it is used.
    public var hourly: Double?

    public init(left: Double? = nil, today: Double = 0, pace: Double? = nil, tokens: Int? = nil, hourly: Double? = nil) {
        (self.left, self.today, self.pace, self.tokens, self.hourly) = (left, today, pace, tokens, hourly)
    }

    /// Days of use what is left pays for; nil where either is not known.
    public var days: Double? {
        guard let left, let pace, pace > 0 else { return nil }
        return left / pace
    }

    /// How long, in the words a person counts in.
    public static func lasting(_ days: Double) -> String {
        switch days {
        case ..<1: "Less than a day"
        case ..<2: "About a day"
        case ..<14: "About \(Int(days.rounded())) days"
        case ..<60: "About \(Int((days / 7).rounded())) weeks"
        case ..<730: "About \(Int((days / 30.4).rounded())) months"
        default: "Years"
        }
    }

    public static func yuan(_ amount: Double) -> String {
        amount == 0 ? "\u{00A5}0" : amount < 0.01 ? "under \u{00A5}0.01" : String(format: "\u{00A5}%.2f", amount)
    }
}
