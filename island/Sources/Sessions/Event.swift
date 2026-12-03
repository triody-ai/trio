import Foundation

/// One hook of Claude Code's, as far as the table takes note of it.
public struct Event: Equatable, Sendable {
    public enum Kind: Equatable, Sendable {
        /// `using` is a tool about to be used, and `tool` one that has been.
        case started, prompt, using, tool, asked, taskCreated, taskCompleted, stopped, ended
    }

    /// This event's own, so that what it asks can be answered.
    public let id: String
    public let kind: Kind
    public let session: String
    public let cwd: String
    public let title: String?
    public let tool: String?
    /// What the tool is to do, in a line: the command, the file.
    public let what: String?
    /// The session's last words, when it stopped.
    public let said: String?
    /// What the tool was given, and what Claude Code offers to remember, of what it asks (`Ask`).
    public let input: Data
    public let offers: Data?
    /// When it happened, in seconds since 1970.
    public let at: Double

    public init(
        id: String = UUID().uuidString, kind: Kind, session: String, cwd: String = "",
        title: String? = nil, tool: String? = nil, what: String? = nil, said: String? = nil,
        input: Data = Ask.none, offers: Data? = nil, at: Double = Date().timeIntervalSince1970
    ) {
        self.id = id
        self.kind = kind
        self.session = session
        self.cwd = cwd
        self.title = title
        self.tool = tool
        self.what = what
        self.said = said
        (self.input, self.offers) = (input, offers)
        self.at = at
    }

    /// The JSON a hook is given on its stdin.  nil for a hook the table takes no note of.
    public init?(hook data: Data, id: String = UUID().uuidString, at: Double = Date().timeIntervalSince1970) {
        guard let hook = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
            let session = hook["session_id"] as? String,
            let kind = (hook["hook_event_name"] as? String).flatMap({ Event.kinds[$0] })
        else { return nil }
        let input = hook["tool_input"] as? [String: Any] ?? [:]
        self.init(
            id: id, kind: kind, session: session, cwd: hook["cwd"] as? String ?? "",
            title: hook["session_title"] as? String,
            tool: hook["tool_name"] as? String,
            what: Doing.told.lazy.compactMap({ input[$0] as? String }).first,
            said: hook["last_assistant_message"] as? String,
            input: (try? JSONSerialization.data(withJSONObject: input, options: [.sortedKeys])) ?? Ask.none,
            offers: (hook["permission_suggestions"] as? [Any]).flatMap { $0.isEmpty ? nil : try? JSONSerialization.data(withJSONObject: $0, options: [.sortedKeys]) },
            at: at
        )
    }

    private static let kinds: [String: Kind] = [
        "SessionStart": .started,
        "UserPromptSubmit": .prompt,
        "PreToolUse": .using,
        "PostToolUse": .tool,
        "PermissionRequest": .asked,
        "TaskCreated": .taskCreated,
        "TaskCompleted": .taskCompleted,
        "Stop": .stopped,
        "SessionEnd": .ended,
    ]
}
