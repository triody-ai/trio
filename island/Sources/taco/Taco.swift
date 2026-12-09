import Ear
import Face
import Foundation
import Hand
import Hooks
import Phone
import Sessions
import Wire

@main
enum Taco {
    /// What was asked for cannot be done, said in a line.
    struct Wrong: Error, CustomStringConvertible {
        let description: String
    }

    static let usage = """
        taco [--mute] [--dry] [--in <dir>] [--verbose]  the notch: the sessions, and the call
             [--mic <a.wav,b.wav>] [--gap <seconds>]    with files said in place of the microphone
             [--tab <seconds>]                          and Tab pressed that long after the notch offers
             [--off]                                    off to begin with: the sessions alone
             [--welcome]                                with the first run gone through again
        taco ear                                        what the microphone hears, as a meter, for five seconds
        taco demo [--mute] [--film <dir>]               the notch, playing the first run's lesson; filmed, once
                  [--card <page.html>]                  or a card coming out of it, with that page on it
                  [--hover]                             or a mouse coming to it and leaving
        taco shot <dir>                                 the notch and the window in every state, as pictures
        taco icon <dir>                                 the app's icon and the disk image's background, as pictures
        taco draw <session> <page.html>                 what came of a session, drawn as its card is
        taco watch                                      the selected backend’s sessions
        taco hand [--to <session>] [--in <dir>] <task>  a task for the selected coding backend
        taco connect | disconnect                       Claude Code is given taco's plugin, or has it taken away
        taco doctor                                     what taco needs of this Mac, and how each stands
        """

    @MainActor
    static func main() async {
        signal(SIGPIPE, SIG_IGN)
        var arguments = Array(CommandLine.arguments.dropFirst())
        func option(_ name: String) -> String? {
            guard let i = arguments.firstIndex(of: name), i + 1 < arguments.count else { return nil }
            defer { arguments.removeSubrange(i...i + 1) }
            return arguments[i + 1]
        }
        func flag(_ name: String) -> Bool {
            guard let i = arguments.firstIndex(of: name) else { return false }
            arguments.remove(at: i)
            return true
        }
        do {
            switch arguments.first {
            case nil, .some("--mic"), .some("--mute"), .some("--dry"), .some("--verbose"), .some("--in"), .some("--gap"), .some("--tab"), .some("--off"), .some("--welcome"):
                var options = App.Options()
                options.tape = option("--mic")?.split(separator: ",").map(String.init) ?? []
                options.gap = option("--gap").flatMap(Double.init) ?? options.gap
                options.tab = option("--tab").flatMap(Double.init)
                options.dir = option("--in") ?? options.dir
                (options.mute, options.dry, options.verbose, options.off) = (flag("--mute"), flag("--dry"), flag("--verbose"), flag("--off"))
                options.welcome = flag("--welcome")
                guard arguments.isEmpty else { throw Wrong(description: usage) }
                App(options).run()
            case "ear":
                try await ear()
            case "demo":
                let (film, card) = (option("--film"), option("--card"))
                if flag("--hover") {
                    Demo().hover(film: film)
                } else if let card {
                    Demo().unveil(page: try String(contentsOfFile: card, encoding: .utf8), film: film)
                } else {
                    Demo().run(silent: flag("--mute"), film: film)
                }
            case "watch":
                try await watch(coding())
            case "draw":
                guard arguments.count == 3 else { throw Wrong(description: usage) }
                let id = arguments[1]
                let (coding, row) = try session(id) { $0.id.hasPrefix(id) }
                let said = coding.said(in: row)
                let started = Date()
                let page = try coding.draw(row, said: said, accent: Theme.seal.hex.accent, tint: Theme.seal.hex.tint)
                try page.write(toFile: arguments[2], atomically: true, encoding: .utf8)
                print("drawn in \(Int(Date().timeIntervalSince(started))) seconds: \(arguments[2])")
            case "hand":
                let (to, dir) = (option("--to"), option("--in"))
                guard arguments.count == 2 else { throw Wrong(description: usage) }
                try hand(arguments[1], to: to, in: dir)
            case "connect":
                try claude().connect(marketplace: App.plugin().market)
                print("Claude Code has taco's plugin: every session it runs from now on shows in the notch")
            case "disconnect":
                try claude().disconnect()
                print("Claude Code has taco's plugin no more")
            case "doctor":
                await doctor()
            case "shot":
                guard arguments.count == 2 else { throw Wrong(description: usage) }
                try Shot.take(into: arguments[1])
            case "icon":
                guard arguments.count == 2 else { throw Wrong(description: usage) }
                try Shot.icon(into: arguments[1])
            default:
                print(usage)
            }
        } catch {
            FileHandle.standardError.write(Data("taco: \(error)\n".utf8))
            exit(1)
        }
    }

    /// The microphone as a call would hear it, and nothing of it leaving the machine.
    static func ear() async throws {
        let audio = Audio()
        let frames = Counter()
        try audio.start(silent: true) { _ in frames.add() }
        for _ in 0..<25 {
            try await Task.sleep(for: .milliseconds(200))
            print(String(repeating: "#", count: Int(audio.you * 40)).padding(toLength: 40, withPad: ".", startingAt: 0))
        }
        audio.stop()
        print("\(frames.count) frames of 20 ms in 5 s")
    }

    static func codingPreference(
        environment: [String: String] = ProcessInfo.processInfo.environment,
        defaults: UserDefaults = .standard
    ) -> (backend: CodingBackend, overridden: Bool) {
        CodingBackend.resolve(environment: environment, saved: Mac.savedCodingBackend(in: defaults))
    }

    static func coding() throws -> Coding {
        let backend = codingPreference().backend
        guard let coding = backend.open() else { throw Wrong(description: "there is no \(backend.rawValue) on PATH") }
        return coding
    }

    static func claude() throws -> Claude {
        guard let claude = Claude() else { throw Wrong(description: "there is no claude on PATH") }
        return claude
    }

    /// What the window's settings show, for a Mac whose window cannot be looked at.
    static func doctor() async {
        let microphone: String
        switch Mac.microphone {
        case .met: microphone = "allowed"
        case .unmet: microphone = "not asked for yet"
        default: microphone = "refused: System Settings, Privacy & Security, Microphone"
        }
        let key: String
        if let kept = Mac.key(.init(Mac.far)), let far = Far(Mac.far, kept) {
            switch await far.takes() {
            case .success?: key = "kept, and \(far.name) takes it"
            case .failure(.key)?: key = "kept, and \(far.name) does not take it"
            case .failure(.credit)?: key = "kept, and \(far.name) takes it; its account is out of credit"
            case nil: key = "kept; \(far.name) could not be asked"
            }
        } else {
            key = "none for \(Mac.far.name)"
        }
        let backend = codingPreference().backend
        let coding = backend.open()
        let path: String
        switch coding {
        case .local(let cli):
            let mode = cli.kind == .codex ? "model \(Background.codexModel)" : "headless profile"
            path = "\(cli.executable.path), \(mode)"
        case .claude(let cli): path = "\(cli.executable.path), \(cli.connected() ? "with" : "without") taco's plugin"
        case nil: path = "none"
        }
        let wake: String
        switch Mac.wake {
        case .met: wake = "taco hears its name on this Mac, and sleeps after \(Mac.sleep.map { "\(Int($0)) s" } ?? "never") with nothing said"
        case .unmet: wake = "not asked yet whether taco may hear its name; it does not sleep"
        case .absent: wake = Dictation.possible ? "this Mac cannot hear taco's name by itself; it does not sleep" : "taco is not run as an app"
        default: wake = "refused: System Settings, Privacy & Security, Speech Recognition"
        }
        let login = Mac.login.map { $0 ? "taco opens at login" : "taco does not open at login" } ?? "taco is not run as an app"
        let places: Places
        switch coding {
        case .claude(let cli): places = Places(folders: cli.folders())
        case .local(let cli): places = Places(sessions: (try? cli.rows()) ?? [], folders: [Mac.project(for: backend)].compactMap { $0 })
        case nil: places = Places()
        }
        let projects = places.folders.isEmpty ? "none" : places.folders.map(places.name).joined(separator: ", ")
        print("microphone   \(microphone)\nvoice        \(Mac.far.name)\nkey          \(key)\n\(backend.name)  \(path)\nprojects     \(projects)\nsleep        \(wake)\nlogin        \(login)\nlog          \(Log.path)")
    }

    static func session(_ name: String, matching matches: (Row) -> Bool) throws -> (Coding, Row) {
        var found: [(Coding, Row)] = []
        for backend in CodingBackend.allCases {
            guard let coding = backend.open(), let rows = try? coding.rows() else { continue }
            found += rows.filter(matches).map { (coding, $0) }
        }
        guard found.count == 1 else { throw Wrong(description: "\(found.count) sessions are \(name)") }
        return found[0]
    }

    static func hand(_ task: String, to name: String?, in dir: String?) throws {
        let cli: Coding
        let to: Destination
        if let name {
            let (coding, row) = try session(name) { $0.id.hasPrefix(name) || $0.name == name }
            (cli, to) = (coding, Destination(row))
        } else {
            (cli, to) = (try coding(), .new(in: dir ?? FileManager.default.currentDirectoryPath))
        }
        let id = try cli.hand(Brief(task: task, to: to))
        print(cli.backend == .claude ? "handed over: claude attach \(id)" : "handed to \(cli.backend.name): \(id)")
    }

    static func watch(_ coding: Coding) async throws {
        if case .claude(let cli) = coding {
            try await watchClaude(cli)
            return
        }
        var rows: [Row]?
        while !Task.isCancelled {
            let listed = try coding.rows()
            if rows != listed {
                rows = listed
                var table = Sessions.Table()
                table.replace(with: listed)
                show(table)
            }
            try await Task.sleep(for: .seconds(1))
        }
    }

    /// The table, printed as it changes.  A line of `y` or `n` answers the session that has asked longest.
    static func watchClaude(_ claude: Claude) async throws {
        enum Input: Sendable { case event(Event), line(String) }
        var table = Sessions.Table()
        table.seed(try claude.rows())
        let door = try Door()
        defer { door.close() }
        show(table)

        let (inputs, put) = AsyncStream.makeStream(of: Input.self)
        Task { for await event in door.events { put.yield(.event(event)) } }
        Task.detached { while let line = readLine() { put.yield(.line(line)) } }
        for await input in inputs {
            switch input {
            case .event(let event):
                door.take(event, into: &table)
                show(table)
            case .line(let line):
                let asks = table.rows.compactMap { row in if case .asking(let ask) = row.phase { ask } else { nil } }
                guard let ask = asks.first, let said = line.first else { continue }
                door.answer(ask.id, said == "y" ? .allow : .deny("denied from taco"))
            }
        }
    }

    static func show(_ table: Sessions.Table) {
        print("--")
        for row in table.rows {
            let phase: String
            switch row.phase {
            case .working: phase = "working"
            case .asking(let ask): phase = "asking   \(ask.tool) \(ask.what)"
            case .done: phase = "done     \(row.said ?? "")"
            case .idle: phase = "idle"
            }
            let step = row.step.map { "  \($0.done)/\($0.of)" } ?? ""
            print("\(row.id.prefix(8))  \(row.kind == .background ? "bg" : "  ")  \(row.name.prefix(28))\(step)  \(phase.prefix(90))")
        }
        fflush(stdout)
    }
}

final class Counter: @unchecked Sendable {
    private let lock = NSLock()
    private var n = 0
    var count: Int { lock.withLock { n } }
    func add() { lock.withLock { n += 1 } }
}
