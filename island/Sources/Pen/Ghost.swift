import Eye

/// Words a person has not written yet, drawn after their caret for Tab to make theirs.
public struct Ghost: Equatable, Sendable {
    /// The field they are for, and what was in it before the caret when they were made.
    public let field: Int
    public let before: String
    /// What is still ahead of what was typed.
    public let rest: String

    public init(field: Int, before: String, rest: String) {
        (self.field, self.before, self.rest) = (field, before, rest)
    }

    /// The words once the field has changed.  Typing what they say eats them, a character at a
    /// time, and nothing is asked again; typing anything else, or moving the caret off the end,
    /// and they are gone.
    public func after(_ field: Field) -> Ghost? {
        guard field.id == self.field, !field.composing, field.after.allSatisfy(\.isWhitespace) else { return nil }
        let now = field.before
        guard now.hasPrefix(before) else { return nil }
        let typed = now.dropFirst(before.count)
        guard rest.hasPrefix(typed), typed.count < rest.count else { return nil }
        return Ghost(field: self.field, before: now, rest: String(rest.dropFirst(typed.count)))
    }
}

/// Something a person wrote and sent, and what was in front of them when they did: how they
/// answer what.
public struct Example: Equatable, Sendable, Codable {
    public var app: String
    /// What they were answering: the end of what was around the field.
    public var to: String
    public var wrote: String

    public init(app: String, to: String, wrote: String) {
        (self.app, self.to, self.wrote) = (app, to, wrote)
    }
}
