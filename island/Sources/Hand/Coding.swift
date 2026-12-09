import Foundation
import Sessions

public enum CodingBackend: String, CaseIterable, Sendable {
    case codex, claude, dsh

    public static func resolve(
        environment: [String: String], saved: String?
    ) -> (backend: CodingBackend, overridden: Bool) {
        if let override = environment["TACO_CODING_BACKEND"].flatMap(Self.init(rawValue:)) {
            return (override, true)
        }
        return (saved.flatMap(Self.init(rawValue:)) ?? .codex, false)
    }

    public var name: String {
        switch self {
        case .codex: "Codex"
        case .claude: "Claude Code"
        case .dsh: "dsh"
        }
    }

    public func open(environment: [String: String] = ProcessInfo.processInfo.environment) -> Coding? {
        switch self {
        case .codex: Background(kind: .codex, environment: environment).map(Coding.local)
        case .dsh: Background(kind: .dsh, environment: environment).map(Coding.local)
        case .claude: Claude(environment: environment).map(Coding.claude)
        }
    }

    func locate(_ environment: [String: String]) -> (URL, [String: String])? {
        var environment = environment
        if environment["SHLVL"] == nil, let path = Claude.path(of: environment["SHELL"] ?? "/bin/zsh") {
            environment["PATH"] = path
        }
        let home = FileManager.default.homeDirectoryForCurrentUser.path
        var dirs = (environment["PATH"] ?? "").split(separator: ":").map(String.init) + ["\(home)/.local/bin"]
        if self == .claude { dirs.append("\(home)/.claude/local") }
        if self == .dsh {
            if let pnpm = environment["PNPM_HOME"], !pnpm.isEmpty { dirs.append(pnpm) }
            dirs.append("\(home)/Library/pnpm")
        }
        dirs += ["/opt/homebrew/bin", "/usr/local/bin"]
        if self == .dsh { environment["PATH"] = (dirs + ["/usr/bin", "/bin"]).joined(separator: ":") }
        guard let found = dirs.map({ "\($0)/\(rawValue)" }).first(where: FileManager.default.isExecutableFile) else { return nil }
        return (URL(fileURLWithPath: found), environment)
    }
}

public enum Coding: Sendable {
    case local(Background), claude(Claude)

    public var backend: CodingBackend {
        switch self {
        case .local(let cli): cli.kind.backend
        case .claude: .claude
        }
    }

    public var executable: URL {
        switch self {
        case .local(let cli): cli.executable
        case .claude(let cli): cli.executable
        }
    }

    public func hand(_ brief: Brief) throws -> String {
        switch self {
        case .local(let cli): try cli.hand(brief)
        case .claude(let cli): try cli.hand(brief)
        }
    }

    public func rows() throws -> [Row] {
        switch self {
        case .local(let cli): try cli.rows()
        case .claude(let cli): try cli.rows()
        }
    }

    public func said(in row: Row) -> [Said] {
        switch self {
        case .local(let cli): cli.said(in: row)
        case .claude(let cli): cli.said(in: row)
        }
    }

    public func draw(_ row: Row, said: [Said], accent: String, tint: String) throws -> String {
        switch self {
        case .local(let cli): try cli.draw(row, said: said, accent: accent, tint: tint)
        case .claude(let cli): try cli.draw(row, said: said, accent: accent, tint: tint)
        }
    }

    public func terminal(_ row: Row) -> [String]? {
        switch self {
        case .local(let cli): cli.terminal(row)
        case .claude: row.kind == .background ? ["attach", String(row.id.prefix(8))] : ["--resume", row.id]
        }
    }
}

struct CodingError: Error, CustomStringConvertible {
    let description: String
}

struct CodingCLI {
    let executable: URL
    let environment: [String: String]?

    func run(_ arguments: [String], input: String? = nil, in cwd: String? = nil, within seconds: Double? = nil) throws -> String {
        let process = Process()
        let (out, into) = (Pipe(), Pipe())
        process.executableURL = executable
        process.arguments = arguments
        process.environment = environment
        process.currentDirectoryURL = cwd.map { URL(fileURLWithPath: $0) }
        process.standardInput = input == nil ? FileHandle.nullDevice : into
        process.standardOutput = out
        process.standardError = out
        do { try process.run() } catch { throw CodingError(description: "\(executable.path): \(error.localizedDescription)") }
        if let input {
            // A process that ends before it has read it all is no reason for taco to end.
            _ = fcntl(into.fileHandleForWriting.fileDescriptor, F_SETNOSIGPIPE, 1)
            DispatchQueue.global().async {
                try? into.fileHandleForWriting.write(contentsOf: Data(input.utf8))
                try? into.fileHandleForWriting.close()
            }
        }
        if let seconds { DispatchQueue.global().asyncAfter(deadline: .now() + seconds) { if process.isRunning { process.terminate() } } }
        let said = String(decoding: out.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
        process.waitUntilExit()
        guard process.terminationStatus == 0 else { throw CodingError(description: said.trimmingCharacters(in: .whitespacesAndNewlines)) }
        return said
    }
}
