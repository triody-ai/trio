import Foundation
import Sessions

/// Claude Code, as taco asks things of it: its command line and nothing else.
public struct Claude: Sendable {
    public struct Refused: Error, Equatable, CustomStringConvertible {
        public let description: String
    }

    /// taco's plugin, as Claude Code names it: the plugin, and the marketplace it is of.
    public static let plugin = "taco@taco"

    public let executable: URL
    /// What `claude` is run in, and so what its sessions are: nil is what taco itself runs in.
    public var environment: [String: String]?
    /// taco's plugin, given to every session taco begins while Claude Code does not have it for
    /// all of them: the hooks that tell taco what a session does.
    public var plugin: String?

    public init(executable: URL, environment: [String: String]? = nil) {
        self.executable = executable
        self.environment = environment
    }

    /// The `claude` a shell would run, run as a shell would run it.  An app is not started from a
    /// shell: it has the system's PATH and not the user's, and a session begun with that would
    /// find neither `git` nor `node`.  So the shell is asked for its own.
    public init?(environment: [String: String] = ProcessInfo.processInfo.environment) {
        var environment = environment
        if environment["SHLVL"] == nil, let path = Claude.path(of: environment["SHELL"] ?? "/bin/zsh") {
            environment["PATH"] = path
        }
        let home = FileManager.default.homeDirectoryForCurrentUser.path
        let dirs = (environment["PATH"] ?? "").split(separator: ":").map(String.init)
            + ["\(home)/.local/bin", "\(home)/.claude/local", "/opt/homebrew/bin", "/usr/local/bin"]
        guard let found = dirs.map({ "\($0)/claude" }).first(where: FileManager.default.isExecutableFile) else { return nil }
        self.init(executable: URL(fileURLWithPath: found), environment: environment)
    }

    /// The PATH a login shell has, with what the user's own files add to it.
    static func path(of shell: String) -> String? {
        let process = Process()
        let out = Pipe()
        process.executableURL = URL(fileURLWithPath: shell)
        process.arguments = ["-l", "-i", "-c", "echo \(mark); /usr/bin/printenv PATH; echo \(mark)"]
        process.standardInput = FileHandle.nullDevice
        process.standardOutput = out
        process.standardError = FileHandle.nullDevice
        guard (try? process.run()) != nil else { return nil }
        // A shell whose files wait for something is not waited for.
        DispatchQueue.global().asyncAfter(deadline: .now() + 5) { if process.isRunning { process.terminate() } }
        let said = String(decoding: out.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
        process.waitUntilExit()
        return path(said: said)
    }

    /// The PATH in what the shell said: its files may have said things of their own around it.
    static func path(said: String) -> String? {
        let parts = said.components(separatedBy: mark)
        guard parts.count >= 3 else { return nil }
        let path = parts[parts.count - 2].trimmingCharacters(in: .whitespacesAndNewlines)
        return path.isEmpty ? nil : path
    }

    private static let mark = "-taco-path-"

    /// Whether Claude Code has taco's plugin: every session it runs then tells taco what it does.
    public func connected() -> Bool {
        struct Listed: Decodable {
            let id: String, enabled: Bool
        }
        guard let said = try? run(["plugin", "list", "--json"]) else { return false }
        let listed = (try? JSONDecoder().decode([Listed].self, from: Data(said.utf8))) ?? []
        return listed.contains { $0.id == Claude.plugin && $0.enabled }
    }

    /// Claude Code is given taco's plugin, from the marketplace at `marketplace`, or has it taken
    /// away.  Both are Claude Code's own commands, so what its settings say of it is written by
    /// Claude Code and by nothing of taco's; each can be done twice.
    public func connect(marketplace: String) throws {
        _ = try run(["plugin", "marketplace", "add", marketplace])
        _ = try run(["plugin", "install", Claude.plugin])
        guard connected() else { throw Refused(description: "Claude Code did not take the plugin") }
    }

    public func disconnect() throws {
        _ = try run(["plugin", "uninstall", Claude.plugin])
        _ = try run(["plugin", "marketplace", "remove", String(Claude.plugin.split(separator: "@")[1])])
        guard !connected() else { throw Refused(description: "Claude Code kept the plugin") }
    }

    /// The sessions there are (`claude agents --json --all`).
    public func rows() throws -> [Row] {
        try Claude.rows(listed: Data(run(["agents", "--json", "--all"]).utf8))
    }

    /// A brief, handed over: the session Claude Code began for it in the background, by the short
    /// id `claude attach` takes.
    public func hand(_ brief: Brief) throws -> String {
        let said = try run(Claude.arguments(brief, plugin: plugin), in: brief.to.cwd)
        // "backgrounded · 34885e0d · the name"
        let line = said.split(separator: "\n").first { $0.hasPrefix("backgrounded") }
        guard let id = line?.components(separatedBy: " · ").dropFirst().first else { throw Refused(description: said) }
        return id
    }

    /// What came of a session, drawn as a page (`Drawing`).  It is asked of Claude Code apart from
    /// the session, with no tools, no hooks and nothing kept: it reads and writes nothing, and no
    /// notch sees it asked.  It takes as long as the model takes to write a page, a minute or so.
    public func draw(_ row: Row, said: [Said], accent: String, tint: String) throws -> String {
        let answer = try run(Claude.drawing(accent: accent, tint: tint), input: Drawing.prompt(row: row, said: said), in: NSTemporaryDirectory(), within: 240)
        guard let page = Drawing.page(in: answer) else { throw Refused(description: "no page in what was answered: \(answer.prefix(200))") }
        return page
    }

    static func drawing(accent: String, tint: String) -> [String] {
        [
            "-p", "--model", "opus", "--effort", "low", "--tools", "", "--no-session-persistence", "--output-format", "text",
            "--settings", #"{"disableAllHooks":true}"#, "--system-prompt", Drawing.manner(accent: accent, tint: tint),
        ]
    }

    static func arguments(_ brief: Brief, plugin: String? = nil) -> [String] {
        var session: [String] = []
        if case .after(let id, _) = brief.to { session = ["--resume", id] }
        // What is typed into a session goes on with it, under the name it has.
        let name = brief.typed ? [] : ["--name", String(brief.task.prefix(40))]
        return session + ["--bg", brief.text] + name + (plugin.map { ["--plugin-dir", $0] } ?? [])
    }

    /// The folders Claude Code has worked in and trusts, the one worked in last first: where a
    /// session can be begun without a person there to say the folder is theirs.  They are read out
    /// of Claude Code's own files, which nobody promised taco: where they cannot be read, there
    /// are none, and a job goes only where a session already is.
    public func folders() -> [String] {
        let environment = environment ?? ProcessInfo.processInfo.environment
        let home = FileManager.default.homeDirectoryForCurrentUser.path
        let kept = environment["CLAUDE_CONFIG_DIR"]
        guard let config = FileManager.default.contents(atPath: (kept ?? home) + "/.claude.json") else { return [] }
        let sessions = (kept ?? home + "/.claude") + "/projects/"
        return Claude.folders(config: config, home: home) { folder in
            var isDirectory: ObjCBool = false
            guard FileManager.default.fileExists(atPath: folder, isDirectory: &isDirectory), isDirectory.boolValue else { return nil }
            return (try? FileManager.default.attributesOfItem(atPath: sessions + Transcript.folder(folder)))?[.modificationDate] as? Date ?? .distantPast
        }
    }

    /// `used` is when a folder was last worked in, and nil for one that is gone.  Such a folder,
    /// one Claude Code was not told to trust, a hidden one, a temporary one and one an app keeps
    /// for itself are no place for a job: nor is the home folder, which is every project at once.
    static func folders(config: Data, home: String, most: Int = 12, used: (String) -> Date?) -> [String] {
        struct Config: Decodable {
            struct Project: Decodable {
                let hasTrustDialogAccepted: Bool?
            }
            let projects: [String: Project]?
        }
        let trusted = ((try? JSONDecoder().decode(Config.self, from: config))?.projects ?? [:]).filter { $0.value.hasTrustDialogAccepted == true }.keys
        let dated = trusted.compactMap { folder -> (String, Date)? in
            let parts = folder.split(separator: "/")
            let kept = ["/Library/Application Support/", "/Library/Caches/", "/Library/Containers/"].contains { folder.hasPrefix(home + $0) }
            guard folder != home, !kept, !parts.contains(where: { $0.hasPrefix(".") }), !["tmp", "private", "var"].contains(parts.first ?? "") else { return nil }
            return used(folder).map { (folder, $0) }
        }
        return Array(dated.sorted { ($0.1, $1.0) > ($1.1, $0.0) }.map(\.0).prefix(most))
    }

    /// What was said in a session, as far as Claude Code has written it down.  Where a session
    /// goes on in a copy of itself, the copy is another file: a person reads the one the notch
    /// shows.
    public func said(in row: Row) -> [Said] {
        let environment = environment ?? ProcessInfo.processInfo.environment
        let config = environment["CLAUDE_CONFIG_DIR"] ?? FileManager.default.homeDirectoryForCurrentUser.path + "/.claude"
        guard let data = FileManager.default.contents(atPath: Transcript.file(of: row.id, in: row.cwd, config: config)) else { return [] }
        return Transcript.read(data)
    }

    static func rows(listed: Data) throws -> [Row] {
        struct Listed: Decodable {
            let sessionId: String, cwd: String, kind: String
            let name: String?, status: String?, waitingFor: String?, pid: Int32?
            /// When it began, in milliseconds since 1970.
            let startedAt: Double?
        }
        return try JSONDecoder().decode([Listed].self, from: listed).map { session in
            let phase: Phase
            switch session.status {
            case "busy": phase = .working
            case "waiting": phase = .asking(Ask(id: "", tool: "", what: session.waitingFor ?? ""))
            default: phase = .idle
            }
            return Row(
                id: session.sessionId,
                name: session.name ?? (session.cwd as NSString).lastPathComponent,
                cwd: session.cwd,
                kind: Kind(rawValue: session.kind) ?? .interactive,
                phase: phase,
                pid: session.pid,
                at: (session.startedAt ?? 0) / 1000
            )
        }
    }

    private func run(_ arguments: [String], input: String? = nil, in cwd: String? = nil, within seconds: Double? = nil) throws -> String {
        let process = Process()
        let (out, into) = (Pipe(), Pipe())
        process.executableURL = executable
        process.arguments = arguments
        process.environment = environment
        process.currentDirectoryURL = cwd.map { URL(fileURLWithPath: $0) }
        process.standardInput = input == nil ? FileHandle.nullDevice : into
        process.standardOutput = out
        process.standardError = out
        do { try process.run() } catch { throw Refused(description: "\(executable.path): \(error.localizedDescription)") }
        if let input {
            // A `claude` that ends before it has read it all is no reason for taco to end.
            _ = fcntl(into.fileHandleForWriting.fileDescriptor, F_SETNOSIGPIPE, 1)
            DispatchQueue.global().async {
                try? into.fileHandleForWriting.write(contentsOf: Data(input.utf8))
                try? into.fileHandleForWriting.close()
            }
        }
        if let seconds { DispatchQueue.global().asyncAfter(deadline: .now() + seconds) { if process.isRunning { process.terminate() } } }
        let said = String(decoding: out.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
        process.waitUntilExit()
        guard process.terminationStatus == 0 else { throw Refused(description: said.trimmingCharacters(in: .whitespacesAndNewlines)) }
        return said
    }
}
