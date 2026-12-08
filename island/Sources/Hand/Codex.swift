import Foundation
import Sessions

/// A background turn writes its event stream and exit status to disk, even when taco quits.
/// The directory's id belongs to taco. Codex names the resumable thread in the event stream.
public struct Codex: Sendable {
    public static let model = "gpt-6.2-sol"
    public let executable: URL
    private let environment: [String: String]?
    private let jobs: URL

    public init?(environment: [String: String] = ProcessInfo.processInfo.environment) {
        guard let (executable, environment) = CodingBackend.codex.locate(environment) else { return nil }
        self.init(executable: executable, environment: environment)
    }

    public init(executable: URL, environment: [String: String]? = nil, jobs: URL? = nil) {
        self.executable = executable
        self.environment = environment
        self.jobs = jobs ?? URL.applicationSupportDirectory.appending(path: "taco/codex")
    }

    private struct Job: Codable {
        let name: String
        let cwd: String
    }

    private struct Turn: Codable {
        let task: String
        let started: Double
        let pid: Int32
    }

    private static let runner = """
        trap '' HUP
        turn="$1"
        shift
        "$@" < "$turn/prompt" > "$turn/events" 2> "$turn/stderr"
        status=$?
        printf '%s\\n' "$status" > "$turn/exiting" && /bin/mv "$turn/exiting" "$turn/status"
        """

    static func arguments(resuming thread: String?) -> [String] {
        ["exec"]
            + (thread == nil ? [] : ["resume"])
            + ["--json", "--skip-git-repo-check", "-m", model, "-c", "model_reasoning_effort=\"low\"",
               "-c", "approval_policy=\"never\"", "-c", "sandbox_mode=\"workspace-write\""]
            + (thread.map { [$0] } ?? []) + ["-"]
    }

    public func hand(_ brief: Brief) throws -> String {
        let id: String
        switch brief.to {
        case .new: id = UUID().uuidString.lowercased()
        case .after(let session, _): id = session
        }
        guard let directory = directory(id) else { throw CodingError(description: "Invalid Codex job id.") }
        let fs = FileManager.default
        let permissions: [FileAttributeKey: Any] = [.posixPermissions: 0o700]
        let cwd: String
        switch brief.to {
        case .new(let folder):
            cwd = URL(fileURLWithPath: folder, isDirectory: true).standardizedFileURL.path
            try fs.createDirectory(at: directory, withIntermediateDirectories: true, attributes: permissions)
            let job = Job(name: String(brief.task.prefix(40)), cwd: cwd)
            try JSONEncoder().encode(job).write(to: directory.appending(path: "job.json"), options: .atomic)
        case .after:
            guard let job: Job = read(directory.appending(path: "job.json")) else {
                throw CodingError(description: "Codex job \(id) could not be found.")
            }
            cwd = job.cwd
        }

        let lock = open(directory.appending(path: "lock").path, O_CREAT | O_RDWR | O_CLOEXEC, 0o600)
        guard lock >= 0 else { throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
        defer { close(lock) }
        guard flock(lock, LOCK_EX | LOCK_NB) == 0 else {
            throw CodingError(description: "This Codex job is already being sent.")
        }

        let previous = turns(in: directory)
        if let (folder, turn) = previous.last, working(folder, turn) {
            throw CodingError(description: "This Codex job is still working.")
        }
        let thread = thread(in: previous)
        let folder = directory.appending(path: UUID().uuidString)
        try fs.createDirectory(at: folder, withIntermediateDirectories: false, attributes: permissions)
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/bin/sh")
        process.arguments = ["-c", Self.runner, "taco-codex", folder.path, executable.path] + Self.arguments(resuming: thread)
        process.currentDirectoryURL = URL(fileURLWithPath: cwd, isDirectory: true)
        process.environment = environment
        process.standardInput = FileHandle.nullDevice
        process.standardOutput = FileHandle.nullDevice
        process.standardError = FileHandle.nullDevice
        do {
            try Data(brief.text.utf8).write(to: folder.appending(path: "prompt"))
            let started = Date().timeIntervalSince1970
            try process.run()
            let turn = Turn(task: brief.task, started: started, pid: process.processIdentifier)
            try JSONEncoder().encode(turn).write(to: folder.appending(path: "turn.json"), options: .atomic)
        } catch {
            if process.isRunning { process.terminate() }
            try? fs.removeItem(at: folder)
            throw error
        }
        return id
    }

    public func rows() throws -> [Row] {
        let fs = FileManager.default
        guard fs.fileExists(atPath: jobs.path) else { return [] }
        let directories = try fs.contentsOfDirectory(at: jobs, includingPropertiesForKeys: nil)
        return directories.compactMap { directory -> Row? in
            let id = directory.lastPathComponent
            guard UUID(uuidString: id) != nil, let job: Job = read(directory.appending(path: "job.json")),
                let (folder, turn) = turns(in: directory).last else { return nil }
            let running = working(folder, turn)
            let events = events(in: folder)
            let result = running ? nil : outcome(in: folder, events: events)
            let read = fs.fileExists(atPath: folder.appending(path: "seen").path)
            let phase: Phase = running ? .working : (read ? .idle : .done)
            return Row(id: id, name: job.name, cwd: job.cwd, kind: .background,
                       phase: phase, doing: running ? events.doing ?? Doing(tool: "", what: "Running Codex") : nil,
                       used: events.used, said: result, at: turn.started)
        }.sorted { ($0.at, $0.id) > ($1.at, $1.id) }
    }

    public func said(in row: Row) -> [Said] {
        guard let directory = directory(row.id) else { return [] }
        return turns(in: directory).flatMap { folder, turn in
            let events = events(in: folder)
            let failure = working(folder, turn) ? nil : failure(in: folder, events: events)
            return [.you(turn.task)] + events.said + (failure.map { [.note($0)] } ?? [])
        }
    }

    public func seen(_ row: Row) throws {
        guard row.phase == .done, let directory = directory(row.id),
            let (folder, _) = turns(in: directory).first(where: { $0.1.started == row.at }) else { return }
        try Data().write(to: folder.appending(path: "seen"), options: .atomic)
    }

    public func terminal(_ row: Row) -> [String]? {
        guard row.phase != .working, let directory = directory(row.id),
            let thread = thread(in: turns(in: directory)) else { return nil }
        return ["resume", "--include-non-interactive", thread]
    }

    public func draw(_ row: Row, said: [Said], accent: String, tint: String) throws -> String {
        let input = Drawing.manner(accent: accent, tint: tint) + "\n\n" + Drawing.prompt(row: row, said: said)
        let answer = try CodingCLI(executable: executable, environment: environment).run(
            ["exec", "-c", "approval_policy=\"never\"", "-s", "read-only", "--ephemeral", "--skip-git-repo-check", "-m", Self.model, "-"],
            input: input, in: NSTemporaryDirectory(), within: 240
        )
        guard let page = Drawing.page(in: answer) else { throw CodingError(description: "Codex did not return a page.") }
        return page
    }

    private func directory(_ id: String) -> URL? {
        UUID(uuidString: id).map { _ in jobs.appending(path: id) }
    }

    private func read<T: Decodable>(_ file: URL) -> T? {
        guard let data = try? Data(contentsOf: file) else { return nil }
        return try? JSONDecoder().decode(T.self, from: data)
    }

    private func turns(in directory: URL) -> [(URL, Turn)] {
        let folders = (try? FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)) ?? []
        return folders.compactMap { folder -> (URL, Turn)? in
            guard let turn: Turn = read(folder.appending(path: "turn.json")) else { return nil }
            return (folder, turn)
        }.sorted { $0.1.started < $1.1.started }
    }

    private func working(_ folder: URL, _ turn: Turn) -> Bool {
        !FileManager.default.fileExists(atPath: folder.appending(path: "status").path) && kill(turn.pid, 0) == 0
    }

    private func thread(in turns: [(URL, Turn)]) -> String? {
        turns.reversed().lazy.compactMap { events(in: $0.0).thread }.first
    }

    private func events(in folder: URL) -> CodexEvents {
        CodexEvents((try? Data(contentsOf: folder.appending(path: "events"))) ?? Data())
    }

    private func outcome(in folder: URL, events: CodexEvents) -> String {
        failure(in: folder, events: events) ?? events.answer ?? "Codex finished without a final message."
    }

    private func failure(in folder: URL, events: CodexEvents) -> String? {
        let status = try? String(contentsOf: folder.appending(path: "status"), encoding: .utf8)
        if status?.trimmingCharacters(in: .whitespacesAndNewlines) == "0", events.finished { return nil }
        let stderr = try? String(contentsOf: folder.appending(path: "stderr"), encoding: .utf8)
        let detail = events.error ?? stderr?.split(separator: "\n").last.map(String.init)
        return detail.map { "Codex stopped: \($0)" } ?? "Codex stopped before completing the turn."
    }
}
