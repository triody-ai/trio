import Foundation

/// What was said in a session, as a person reads it back: what they asked, what Claude Code said,
/// and between the two the tools it used, a run of them at a time.  It is read out of the file
/// Claude Code writes as it goes, which nobody promised taco: what cannot be read is left out.
public enum Said: Equatable, Sendable {
    case you(String)
    case claude(String)
    /// Tools used one after another, and how many of them failed.
    case tools([Doing], failed: Int)
    /// A command a person ran in it, not said to the model (`/compact`, `!git status`), and what
    /// it printed.
    case command(String, out: String)
    /// What Claude Code says befell the session: that it was compacted, or interrupted.
    case note(String)

    /// Whether this is `words` as they were sent: asked, or run.
    public func sends(_ words: String) -> Bool {
        switch self {
        case .you(let asked): asked == words
        case .command(let ran, _): ran == words
        default: false
        }
    }
}

public enum Transcript {
    /// Where Claude Code keeps a session: under its folder's path, written without what a file's
    /// name cannot have.
    public static func file(of session: String, in cwd: String, config: String) -> String {
        "\(config)/projects/\(folder(cwd))/\(session).jsonl"
    }

    public static func folder(_ cwd: String) -> String {
        String(cwd.map { $0.isASCII && ($0.isLetter || $0.isNumber) ? $0 : "-" })
    }

    /// The file, a line an entry.
    public static func read(_ data: Data) -> [Said] {
        var out: [Said] = []
        for line in data.split(separator: UInt8(ascii: "\n")) {
            guard let entry = try? JSONSerialization.jsonObject(with: line) as? [String: Any],
                let type = entry["type"] as? String,
                // A subagent's work is its own; what Claude Code told itself is not said to anyone.
                entry["isSidechain"] as? Bool != true, entry["isMeta"] as? Bool != true,
                // The summary a compacted session goes on from is the model's, not the person's.
                entry["isCompactSummary"] as? Bool != true
            else { continue }
            if type == "system" {
                switch entry["subtype"] as? String {
                case "compact_boundary": out.append(.note("Conversation compacted"))
                case "local_command": (entry["content"] as? String).map { ran($0, into: &out) }
                default: break
                }
                continue
            }
            guard type == "user" || type == "assistant", let message = entry["message"] as? [String: Any] else { continue }
            let blocks: [[String: Any]]
            if let text = message["content"] as? String {
                blocks = [["type": "text", "text": text]]
            } else {
                blocks = message["content"] as? [[String: Any]] ?? []
            }
            for block in blocks {
                switch (type, block["type"] as? String) {
                case ("user", "text"):
                    let text = block["text"] as? String ?? ""
                    if ran(text, into: &out) { break }
                    if text.hasPrefix("[Request interrupted") { out.append(.note("Interrupted")) } else if let text = asked(text) { out.append(.you(text)) }
                case ("assistant", "text"):
                    let text = (block["text"] as? String ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
                    if !text.isEmpty { out.append(.claude(text)) }
                case ("assistant", "tool_use"):
                    let doing = Doing(tool: block["name"] as? String ?? "", input: block["input"] as? [String: Any] ?? [:])
                    if case .tools(let run, let failed)? = out.last {
                        out[out.count - 1] = .tools(run + [doing], failed: failed)
                    } else {
                        out.append(.tools([doing], failed: 0))
                    }
                case ("user", "tool_result"):
                    if block["is_error"] as? Bool == true, case .tools(let run, let failed)? = out.last {
                        out[out.count - 1] = .tools(run, failed: failed + 1)
                    }
                default:
                    break
                }
            }
        }
        return out
    }

    /// A command, or what one printed, where `text` is either: it is what follows its run, or
    /// stands alone.
    @discardableResult
    static func ran(_ text: String, into out: inout [Said]) -> Bool {
        func tag(_ name: String) -> String? {
            guard let start = text.range(of: "<\(name)>"), let end = text.range(of: "</\(name)>", range: start.upperBound..<text.endIndex) else { return nil }
            // What a command printed is written as a page would write it, without the colours a
            // terminal would have given it.
            return String(text[start.upperBound..<end.lowerBound])
                .replacingOccurrences(of: "\u{1B}\\[[0-9;?]*[A-Za-z]", with: "", options: .regularExpression)
                .trimmingCharacters(in: .whitespacesAndNewlines)
                .replacingOccurrences(of: "&lt;", with: "<").replacingOccurrences(of: "&gt;", with: ">")
                .replacingOccurrences(of: "&quot;", with: "\"").replacingOccurrences(of: "&amp;", with: "&")
        }
        let printed = [tag("local-command-stdout"), tag("local-command-stderr"), tag("bash-stdout"), tag("bash-stderr")].compactMap { $0 }.filter { !$0.isEmpty }.joined(separator: "\n")
        if let name = tag("command-name") {
            let args = tag("command-args") ?? ""
            out.append(.command(args.isEmpty ? name : name + " " + args, out: printed))
            return true
        }
        if let typed = tag("bash-input") {
            out.append(.command("!" + typed, out: printed))
            return true
        }
        guard text.hasPrefix("<local-command-") || text.hasPrefix("<bash-std") else { return false }
        guard !printed.isEmpty else { return true }
        if case .command(let ran, let was)? = out.last, was.isEmpty {
            out[out.count - 1] = .command(ran, out: printed)
        } else {
            out.append(.command("", out: printed))
        }
        return true
    }

    /// What a person asked, of what Claude Code was given as theirs.  What a command or a hook put
    /// there is in angle brackets, and is not theirs; a job taco handed over is the words of the
    /// job, without what taco told Claude Code of how it came.
    public static func asked(_ text: String) -> String? {
        var text = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty, !text.hasPrefix("<") else { return nil }
        if let taco = text.range(of: "\n\n" + Transcript.handed) { text = String(text[..<taco.lowerBound]) }
        return text
    }

    /// How the words of a job taco hands over are followed.
    public static let handed = "Handed over by voice, through taco"
}

extension Doing {
    /// A tool and its input, as a hook or a transcript gives them: what it is to do is the first
    /// of the fields that say it.
    public init(tool: String, input: [String: Any]) {
        self.init(tool: tool, what: Doing.told.lazy.compactMap { input[$0] as? String }.first ?? "")
    }

    static let told = ["command", "file_path", "url", "pattern", "query", "description", "prompt"]
}
