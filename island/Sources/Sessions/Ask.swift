import Foundation

/// What a session wants leave to do: a tool, and all it was given, as Claude Code asked it.
public struct Ask: Equatable, Sendable {
    /// The hook that is waiting for the answer (`Event.id`).
    public let id: String
    public let tool: String
    /// What it is to do, in a line.
    public let what: String
    /// What the tool was given (JSON): the whole command, the edit, the plan, the questions.
    public let input: Data
    /// What Claude Code offers to remember with a yes (its `permission_suggestions`, JSON), so that
    /// it is not asked again; nil where it offers nothing.
    public let offers: Data?

    public init(id: String, tool: String, what: String, input: Data = Ask.none, offers: Data? = nil) {
        (self.id, self.tool, self.what, self.input, self.offers) = (id, tool, what, input, offers)
    }

    public static let none = Data("{}".utf8)

    private var given: [String: Any] {
        (try? JSONSerialization.jsonObject(with: input)) as? [String: Any] ?? [:]
    }

    /// Whether a person may answer it from here: one the listing says waits, and no hook asked,
    /// is answered where it runs.
    public var answerable: Bool { !id.isEmpty }

    /// Whether its answer is chosen of several, not a yes or a no.
    public var chooses: Bool {
        if case .questions = kind { true } else { false }
    }

    /// What it asks, as a person reads it before they say yes.
    public var kind: Kind {
        let given = given
        if tool == "AskUserQuestion", let asked = given["questions"] as? [[String: Any]] {
            return .questions(asked.compactMap(Question.init))
        }
        if tool == "ExitPlanMode", let plan = given["plan"] as? String { return .plan(plan) }
        switch tool {
        case "Bash": return .command(given["command"] as? String ?? what)
        case "Edit", "MultiEdit":
            let edits = (given["edits"] as? [[String: Any]]) ?? [given]
            let lines = edits.flatMap { edit -> [Line] in
                let old = (edit["old_string"] as? String ?? "").split(separator: "\n", omittingEmptySubsequences: false)
                let new = (edit["new_string"] as? String ?? "").split(separator: "\n", omittingEmptySubsequences: false)
                return old.map { .gone(String($0)) } + new.map { .added(String($0)) }
            }
            return .edit(file: given["file_path"] as? String ?? what, lines)
        case "Write":
            let text = given["content"] as? String ?? ""
            return .edit(file: given["file_path"] as? String ?? what, text.split(separator: "\n", omittingEmptySubsequences: false).map { .added(String($0)) })
        default: return .other(what)
        }
    }

    public enum Kind: Equatable, Sendable {
        case command(String)
        /// A file's lines, as they go and as they come.
        case edit(file: String, [Line])
        /// What it means to do, before it does any of it.
        case plan(String)
        case questions([Question])
        case other(String)
    }

    public enum Line: Equatable, Sendable {
        case gone(String)
        case added(String)
    }

    /// What a yes with what it offers keeps, in a few words: nil where it offers nothing a person
    /// could name.
    public var offer: String? {
        guard let offers, let all = (try? JSONSerialization.jsonObject(with: offers)) as? [[String: Any]] else { return nil }
        let words = all.compactMap { offer -> String? in
            switch offer["type"] as? String {
            case "addRules":
                let rules = (offer["rules"] as? [[String: Any]] ?? []).map { rule in
                    let tool = rule["toolName"] as? String ?? ""
                    return (rule["ruleContent"] as? String).map { "\(tool)(\($0))" } ?? tool
                }
                return rules.isEmpty ? nil : "don\u{2019}t ask again for " + rules.joined(separator: ", ")
            case "setMode":
                switch offer["mode"] as? String {
                case "acceptEdits": return "accept edits from now on"
                case "bypassPermissions": return nil
                case let mode?: return "switch to \(mode)"
                case nil: return nil
                }
            case "addDirectories":
                let dirs = (offer["directories"] as? [String] ?? []).map { ($0 as NSString).lastPathComponent }
                return dirs.isEmpty ? nil : "allow " + dirs.joined(separator: ", ") + " from now on"
            default: return nil
            }
        }
        return words.isEmpty ? nil : words.joined(separator: "; ")
    }

    /// The tool's input with a person's answers to its questions, as Claude Code reads them back:
    /// a question's own words, and the label or labels chosen, or what was typed instead.
    public func answered(_ answers: [String: String]) -> Data {
        var given = given
        given["answers"] = answers
        return (try? JSONSerialization.data(withJSONObject: given, options: [.sortedKeys])) ?? input
    }
}

/// A question Claude Code asks with a choice of answers (AskUserQuestion).
public struct Question: Equatable, Sendable {
    public let text: String
    /// A word or two the question is known by.
    public let header: String
    public let options: [Option]
    /// More than one may be chosen.
    public let many: Bool

    public struct Option: Equatable, Sendable {
        public let label: String
        public let about: String
    }

    public init(text: String, header: String = "", options: [Option], many: Bool = false) {
        (self.text, self.header, self.options, self.many) = (text, header, options, many)
    }

    init?(_ asked: [String: Any]) {
        guard let text = asked["question"] as? String else { return nil }
        let options = (asked["options"] as? [[String: Any]] ?? []).compactMap { option in
            (option["label"] as? String).map { Option(label: $0, about: option["description"] as? String ?? "") }
        }
        self.init(text: text, header: asked["header"] as? String ?? "", options: options, many: asked["multiSelect"] as? Bool ?? false)
    }
}

/// What a person says to what a session asked.
public enum Reply: Equatable, Sendable {
    case yes
    /// Yes, and what it offered to remember is kept.
    case always
    /// No, and what it is to do instead, said to it.
    case no(String?)
    /// Its questions answered, each by its own words.
    case answers([String: String])
}
