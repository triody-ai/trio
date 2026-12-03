import Ear
import Face
import Foundation
import Hand
import Hooks
import Moss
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
        taco demo [--mute] [--film <dir>]               the notch, playing the minute taco is for; filmed, once
        taco shot <dir>                                 the notch and the window in every state, as pictures
        taco icon <dir>                                 the app's icon and the disk image's background, as pictures
        taco watch                                      the sessions, as Claude Code's hooks tell of them
        taco hand [--to <session>] [--in <dir>] <task>  a task, handed to Claude Code in the background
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
                Demo().run(silent: flag("--mute"), film: option("--film"))
            case "watch":
                try await watch(claude())
            case "hand":
                let (to, dir) = (option("--to"), option("--in"))
                guard arguments.count == 2 else { throw Wrong(description: usage) }
                try hand(arguments[1], to: to, in: dir, claude())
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
        if let kept = Mac.key() {
            switch await Socket.takes(kept) {
            case true?: key = "kept, and MOSS-Live takes it"
            case false?: key = "kept, and MOSS-Live does not take it"
            case nil: key = "kept; MOSS-Live could not be asked"
            }
        } else {
            key = "none"
        }
        let claude = Claude().map { "\($0.executable.path), \($0.connected() ? "with" : "without") taco's plugin" } ?? "none"
        let login = Mac.login.map { $0 ? "taco opens at login" : "taco does not open at login" } ?? "taco is not run as an app"
        let places = Claude().map { Places(folders: $0.folders()) }
        let projects = places.map { $0.folders.isEmpty ? "none Claude Code has worked in" : $0.folders.map($0.name).joined(separator: ", ") } ?? "none"
        print("microphone   \(microphone)\nkey          \(key)\nClaude Code  \(claude)\nprojects     \(projects)\nlogin        \(login)\nlog          \(Log.path)")
    }

    static func hand(_ task: String, to session: String?, in dir: String?, _ claude: Claude) throws {
        let to: Destination
        if let session {
            let rows = try claude.rows().filter { $0.id.hasPrefix(session) || $0.name == session }
            guard rows.count == 1 else { throw Wrong(description: "\(rows.count) sessions are \(session)") }
            to = Destination(rows[0])
        } else {
            to = .new(in: dir ?? FileManager.default.currentDirectoryPath)
        }
        let id = try claude.hand(Brief(task: task, to: to))
        print("handed over: claude attach \(id)")
    }

    /// The table, printed as it changes.  A line of `y` or `n` answers the session that has asked longest.
    static func watch(_ claude: Claude) async throws {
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
