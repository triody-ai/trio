import Eye
import Foundation

/// What the model is asked, in the order that changes least to most: how to write, how this
/// person writes, what they were doing, and the field.  Whatever stays the same from one request
/// to the next stays in front, where the model's provider keeps it already read.
public struct Prompt: Equatable, Sendable {
    public enum Kind: Equatable, Sendable {
        /// The field is empty: the whole of what they would send.
        case draft
        /// The rest of what they are in the middle of.
        case rest
    }

    public var kind: Kind
    public var system: String
    public var user: String
    /// How long an answer may be, in tokens.
    public var most: Int

    public init(_ field: Field, attention: [Moment], examples: [Example], at now: Date = Date()) {
        kind = field.before.allSatisfy(\.isWhitespace) ? .draft : .rest
        system = Prompt.rules
        most = kind == .draft ? 160 : 64
        var user = ""
        let mine = Prompt.chosen(examples, for: field.app)
        if !mine.isEmpty {
            user += "Things they wrote and sent before, newest last:\n"
            for example in mine {
                user += "\n[\(example.app)]\n"
                if !example.to.isEmpty { user += "in answer to: \(example.to)\n" }
                user += "they wrote: \(example.wrote)\n"
            }
            user += "\n"
        }
        if !attention.isEmpty {
            user += "What they looked at, copied and wrote in the last minutes, oldest first:\n"
            for moment in attention {
                let kind = switch moment.kind {
                case .read: "on the screen"
                case .copied: "copied"
                case .wrote: "wrote and sent"
                }
                user += "\n[\(Prompt.clock(moment.at)) · \(moment.app) · \(moment.place)] \(kind):\n\(moment.text)\n"
            }
            user += "\n"
        }
        user += "Now, at \(Prompt.clock(now)), they are writing in \(field.app)"
        user += field.place.isEmpty ? ".\n" : ", in \u{201C}\(field.place)\u{201D}.\n"
        if let around = field.around, !around.isEmpty { user += "On the screen around the field:\n<<<\n\(around)\n>>>\n" }
        switch kind {
        case .draft: user += "The field is empty. Write what they would send here."
        case .rest: user += "The field so far:\n<<<\n\(field.before)\n>>>\nWrite what comes next, from exactly where it stops."
        }
        self.user = user
    }

    static let rules = """
        You are a person's own hand, one step ahead of them. They are writing in a text field on their Mac. \
        Write exactly the words they would type next, in their voice, and nothing else: no quotes, no labels, no explanation.

        - Write as they write: their language and how they mix languages, their length, tone, punctuation and habits, \
        as their past messages show. What they send is mostly short.
        - What is on the screen around the field is what they are answering. What they looked at, copied and wrote \
        in the last minutes is what they have in mind: use it where it bears on that, and only there.
        - Write the reply they would most likely send, not a surprising one.
        - Never carry what one person said into a message to someone else.
        - When the field is empty, write the whole message they would send. When it is not, continue from exactly \
        where the text stops to the end of that sentence, and never repeat what is there.
        - Always write something. Where you cannot tell what they mean to say, write the few words they most         likely type next.
        """

    /// How they write, shown by what they sent: in this app first, then anywhere, newest last.
    static func chosen(_ examples: [Example], for app: String, budget: Int = 3000) -> [Example] {
        var left = budget
        var kept: [Example] = []
        let here = examples.reversed().filter { $0.app == app }.prefix(12)
        let elsewhere = examples.reversed().filter { $0.app != app }.prefix(4)
        for example in here + elsewhere {
            let cost = example.to.count + example.wrote.count
            guard cost <= left else { continue }
            left -= cost
            kept.append(example)
        }
        return kept.reversed()
    }

    static func clock(_ date: Date) -> String {
        let parts = Calendar.current.dateComponents([.hour, .minute], from: date)
        return String(format: "%02d:%02d", parts.hour ?? 0, parts.minute ?? 0)
    }

    /// What of an answer goes after the caret: what the model wrote, less what it repeated of
    /// what was there, and only as far as a continuation goes.  Nil for nothing worth showing.
    public func words(_ answer: String, after before: String) -> String? {
        var text = answer.trimmingCharacters(in: .newlines)
        for (open, close) in [("\u{201C}", "\u{201D}"), ("\"", "\""), ("\u{300C}", "\u{300D}"), ("```", "```")] where text.hasPrefix(open) && text.hasSuffix(close) && text.count > open.count + close.count {
            text = String(text.dropFirst(open.count).dropLast(close.count))
        }
        // Models often begin again from the end of what was there.
        let tail = before.suffix(80)
        for length in stride(from: tail.count, through: 2, by: -1) where text.hasPrefix(tail.suffix(length)) {
            text = String(text.dropFirst(length))
            break
        }
        if kind == .rest {
            if let line = text.firstIndex(of: "\n") { text = String(text[..<line]) }
            // A space after a space, or at the start of a line, is not wanted.
            if before.last?.isWhitespace ?? true { text = String(text.drop { $0 == " " }) }
        } else {
            text = text.trimmingCharacters(in: .whitespaces)
        }
        while text.last?.isWhitespace == true { text.removeLast() }
        guard !text.isEmpty, text.count <= 800 else { return nil }
        return text
    }
}
