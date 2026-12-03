import Foundation
import Sessions

extension Claude {
    /// The commands a session in `cwd` takes: Claude Code's own that work in a session nobody is
    /// typing into, then the person's, the project's and the enabled plugins', each with what it
    /// says it is for.  They are read out of Claude Code's own files, as `folders` is.
    public func commands(in cwd: String) -> [Command] {
        let environment = environment ?? ProcessInfo.processInfo.environment
        let config = environment["CLAUDE_CONFIG_DIR"] ?? FileManager.default.homeDirectoryForCurrentUser.path + "/.claude"
        var found: [Command] = []
        for root in [config, cwd + "/.claude"] {
            found += Claude.commands(at: root + "/commands") + Claude.skills(at: root + "/skills")
        }
        for (plugin, dir) in Claude.plugins(config: config) {
            found += (Claude.commands(at: dir + "/commands") + Claude.skills(at: dir + "/skills")).map {
                Command(name: plugin + ":" + $0.name, about: $0.about)
            }
        }
        var seen = Set(Claude.builtIn.map(\.name))
        let theirs = found.filter { seen.insert($0.name).inserted }.sorted { $0.name < $1.name }
        return Claude.builtIn + theirs
    }

    /// Claude Code's own commands that do something in a session run in the background: the ones
    /// that open a picker or a dialog have nobody to show it to.
    static let builtIn = [
        Command(name: "compact", about: "Free up context by summarizing the conversation so far"),
        Command(name: "context", about: "How much of the context is used, and by what"),
        Command(name: "model", about: "Set the model, as /model opus"),
        Command(name: "effort", about: "Set how hard it thinks, as /effort high"),
        Command(name: "goal", about: "Set a goal Claude checks before stopping"),
        Command(name: "recap", about: "A one-line recap of the session"),
        Command(name: "rename", about: "Rename the session"),
        Command(name: "usage", about: "What the session cost, and the plan\u{2019}s usage"),
        Command(name: "stop", about: "Stop this background session; its transcript is kept"),
    ]

    /// Markdown files, a command each, named by their path below `dir` with colons between.
    static func commands(at dir: String) -> [Command] {
        guard let walk = FileManager.default.enumerator(atPath: dir) else { return [] }
        return walk.compactMap { $0 as? String }.filter { $0.hasSuffix(".md") }.compactMap { path in
            guard let text = try? String(contentsOfFile: dir + "/" + path, encoding: .utf8) else { return nil }
            let name = String(path.dropLast(3)).replacingOccurrences(of: "/", with: ":")
            return Command(name: name, about: Claude.front(text)["description"] ?? "")
        }
    }

    /// A skill a folder, as its SKILL.md names it; one a person is not to call is left out.
    static func skills(at dir: String) -> [Command] {
        let folders = (try? FileManager.default.contentsOfDirectory(atPath: dir)) ?? []
        return folders.sorted().compactMap { folder in
            guard let text = try? String(contentsOfFile: "\(dir)/\(folder)/SKILL.md", encoding: .utf8) else { return nil }
            let front = Claude.front(text)
            guard front["user-invocable"] != "false" else { return nil }
            return Command(name: front["name"] ?? folder, about: front["description"] ?? "")
        }
    }

    /// The plugins Claude Code has enabled, by name, and where each is installed.
    static func plugins(config: String) -> [(String, String)] {
        struct Installed: Decodable {
            struct Copy: Decodable { let installPath: String }
            let plugins: [String: [Copy]]
        }
        struct Settings: Decodable { let enabledPlugins: [String: Bool]? }
        guard let data = FileManager.default.contents(atPath: config + "/plugins/installed_plugins.json"),
            let installed = try? JSONDecoder().decode(Installed.self, from: data)
        else { return [] }
        let enabled = FileManager.default.contents(atPath: config + "/settings.json").flatMap { try? JSONDecoder().decode(Settings.self, from: $0) }?.enabledPlugins ?? [:]
        return installed.plugins.compactMap { id, copies in
            guard enabled[id] == true, let dir = copies.last?.installPath else { return nil }
            return (String(id.split(separator: "@")[0]), dir)
        }
        .sorted { $0.0 < $1.0 }
    }

    /// The fields at the head of a Markdown file, between its two `---`: a value on its line, or
    /// folded onto the lines below it.
    static func front(_ text: String) -> [String: String] {
        let lines = text.split(separator: "\n", omittingEmptySubsequences: false).map(String.init)
        guard lines.first?.trimmingCharacters(in: .whitespaces) == "---", let end = lines.dropFirst().firstIndex(where: { $0.trimmingCharacters(in: .whitespaces) == "---" }) else { return [:] }
        var fields: [String: String] = [:]
        var i = 1
        while i < end {
            let line = lines[i]
            i += 1
            guard !line.hasPrefix(" "), let colon = line.firstIndex(of: ":") else { continue }
            let key = line[..<colon].trimmingCharacters(in: .whitespaces)
            var value = line[line.index(after: colon)...].trimmingCharacters(in: .whitespaces)
            if value.isEmpty || value == ">" || value == "|" || value == ">-" || value == "|-" {
                var folded: [String] = []
                while i < end, lines[i].hasPrefix(" ") {
                    folded.append(lines[i].trimmingCharacters(in: .whitespaces))
                    i += 1
                }
                value = folded.joined(separator: " ")
            }
            if value.count >= 2, let first = value.first, first == value.last, first == "\"" || first == "'" { value = String(value.dropFirst().dropLast()) }
            fields[key] = value
        }
        return fields
    }
}
