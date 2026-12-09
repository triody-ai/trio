import AppKit
import Combine
import Ear
import Eye
import Face
import Hand
import Hooks
import Phone
import Pen
import Sessions
import Wire

/// taco, running: the notch, the sessions Claude Code has, the call, and the window.
@MainActor
final class App: NSObject, NSApplicationDelegate {
    struct Options {
        /// Files to say instead of a microphone, and how long to wait between them.
        var tape: [String] = []
        var gap = 2.5
        /// taco's voice and its sounds are played to nobody.
        var mute = false
        /// A task is said to be handed over, and is not: a session that is none is said to do
        /// it, and to be done a few seconds later.
        var dry = false
        /// The Tab key is pressed this long after the notch offers something: a tape has nobody
        /// at the keyboard.
        var tab: Double?
        var verbose = false
        /// taco begins off, however it was left.
        var off = false
        /// The first run is gone through again.
        var welcome = false
        /// A project a job can go to besides those Claude Code has worked in: where taco was begun,
        /// when that was in a shell.  An app is begun nowhere.
        var dir: String? = FileManager.default.currentDirectoryPath == "/" ? nil : FileManager.default.currentDirectoryPath
    }

    private let options: Options
    private let island = Island()
    let setup = Setup()
    private lazy var window = Window(setup: setup)
    /// The session a person is reading, and the window they read it in; when it was last read.
    private let reading = Reading()
    private lazy var pane = Pane(reading: reading)
    /// What came of a job, drawn, and the window it rises in; what each job taco can tell of has
    /// had drawn, by its session.
    private let card = Card()
    private lazy var stage = CardPane(card: card, reading: reading)
    private var motionTurns: [String: Double] = [:]
    private var drawn: [String: Card.Drawn] = [:]
    private var read = (at: -Double.infinity, busy: false)
    /// What was said in the session the one being read went on from, where its file does not
    /// have it; and what was sent to a session at work, to go when it is done.
    private var carried: [Said] = []
    private var queued: (row: Row, text: String)?
    /// Words being said into the window: what makes them, the microphone opened for it alone
    /// while taco is off, and when the last of them came.
    private var dictation: Dictation?
    private var listening: Audio?
    private var dictatedAt = 0.0
    private var notch: Notch?
    private let keys = Keys()
    /// Writing ahead, while a person wants it: what reads the apps they are in, what writes, the
    /// key it writes with, the field they are in, and whether words are drawn after its caret.
    private var reader: Reader?
    private var pen: Pen?
    private var penKey: String?
    private var writing: Field?
    private var ghosted = false
    /// The app taco is working out what comes next in, this moment; and why it is not writing
    /// ahead, as last said in the log.
    private var predicting: String?
    private var unwritten = ""
    private var sighting: Task<Void, Never>?
    private lazy var ahead = AheadPane()
    /// Where the measures of what was last drawn were written in the log: once for each place.
    private var measured: Int?

    private var door: Door?
    private let backendDefaults: UserDefaults
    private let environment: [String: String]
    private var backend: CodingBackend { setup.coding.backend }
    // Session I/O has to stay with the CLI that owns the session when the preference changes.
    private var codings: [CodingBackend: Coding] = [:]
    private var owners: [String: CodingBackend] = [:]
    private var codingStanding: [CodingBackend: Standing] = [:]

    private func coding(for row: Row) -> Coding? {
        owners[row.id].flatMap { codings[$0] }
    }
    /// taco as Claude Code is given it: the marketplace it installs from, and the plugin in it.
    private var plugin: (market: String, dir: String)?
    /// The folders Claude Code has worked in, and the places a job can go as the model was last
    /// told of them: what it names is looked for there.
    private var folders: [String] = []
    private var told = Places()
    /// The sessions taco began, by the short ids Claude Code gave them: the notch is of these.
    private var mine = Mac.began
    /// The last page of the first run is open: how many of taco's sessions there were when it
    /// opened, and whether taco has said what came of the first one since.
    private var welcome: (from: Int, told: Bool)?
    /// Claude Code was asked what there is, or is not there to ask: until then no line is
    /// dialled, for the model would be told there is nowhere a job can go.
    private var surveyed = false

    /// The far end taco's voice goes through, and what is kept for it: a key, or an address.
    private var kind = Mac.far
    private var key: String?
    /// A person turned taco off; the Mac is asleep; its screen is locked.
    private var off = false
    private var slept = false
    private var locked = false
    /// taco is asleep: nothing was said to it for a while, and it hung up.  The Mac alone listens,
    /// for its name, through a microphone of its own; when last something went on that taco is
    /// wanted for.
    private var dozing = false
    private var ears: (wake: Wake, audio: Audio)?
    private var stirred = 0.0
    /// Why MOSS-Live would not open the line; that the microphone would not start.
    private var refused: Refusal?
    private var broken = false
    /// How the line is, measured every few seconds while it is open, and who measures it.
    private var health = Health()
    private var pinging: Task<Void, Never>?
    /// The line, while there is one: what hears and speaks, where it goes, and who keeps dialling it.
    private var audio: Audio?
    private let uplink = Uplink()
    private var socket: (any Party)?
    private var dialling: Task<Void, Never>?
    private var call = Call()
    private var tape: Tape?
    /// The microphone heard by the window alone, while the first run tries it.
    private var meter: Audio?
    /// A job that did not go, while the notch says why; when the offer was sent, and since when
    /// the notch has offered something; that taco was turned on or off, while the notch says that.
    private var ended: Face.Order?
    private var sent: Double?
    private var offering: Double?
    /// Sessions that are none, in a dry run, still to be done.
    private var pretended = 0
    /// When the model was last told how each session's job is going.
    private var noted: [String: Double] = [:]
    /// The session taco was asked to say the outcome of, and when, until it begins to.
    private var telling: (row: Row, since: Double)?
    /// The session whose stopping was last sounded: it is sounded when Tab can hear it, once.
    private var chimed: String?
    /// taco was asked to tell, and has not been heard to begin yet.
    private var asked: Double?
    /// Since when a tape's run has had nothing going on.
    private var quiet: Double?
    /// When the Mac last heard someone speaking, and when the model last made more words of it.
    private var spoke = -Double.infinity
    private var worded = (heard: "", at: -Double.infinity)
    private var turned: Bool?
    private var greeted = false
    private var staging: AnyCancellable?

    private var now: Double { ProcessInfo.processInfo.systemUptime }

    init(
        _ options: Options,
        backendDefaults: UserDefaults = .standard,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) {
        self.options = options
        self.backendDefaults = backendDefaults
        self.environment = environment
        super.init()
        setup.coding = Taco.codingPreference(environment: environment, defaults: backendDefaults)
        setup.wish = { [weak self] in self?.grant($0) }
    }

    func run() {
        // There is one notch.  A person who opens taco while it runs is shown its window by the
        // taco that is running; one begun beside it has nothing to do.
        if let other = Wire.dial(Wire.path) {
            close(other)
            return log("taco is running already")
        }
        let app = NSApplication.shared
        app.delegate = self
        app.setActivationPolicy(.accessory)
        app.mainMenu = App.menu()

        off = options.off || Mac[.off]
        (setup.theme, island.theme) = (Mac.theme, Mac.theme)
        island.silent = options.mute || Mac[.quiet]
        island.turn = { [weak self] in self?.turn($0) }
        island.write = { [weak self] in self?.grant(.ahead($0)) }
        island.decide = { [weak self] in self?.decide($0) }
        island.open = { [weak self] in self?.read($0) }
        island.terminal = { [weak self] in self?.attach($0) }
        island.hear = { [weak self] in self?.hear($0) }
        island.see = { [weak self] row in
            guard let self else { return }
            self.ready(row)
            self.unveil(row)
            self.island.dismiss()
        }
        island.settle = { [weak self] table in self?.finishing(&table) }
        keys.tab = { [weak self] in self?.tab() }
        keys.hold = { [weak self] in self?.tab(held: true) }
        keys.esc = { [weak self] in self?.esc() }
        keys.press = { [weak self] down in
            guard let self else { return }
            guard !self.ghosted else { return self.island.pressed = false }
            // Only what is done swells: what is offered goes when Tab comes up.
            guard case .hear(let id) = self.island.scene.tab else { return self.island.pressed = false }
            self.island.pressed = down
            // The card is made ready while Tab is down, so that held, all it has to do is come out.
            if !down { self.stage.cancel() } else if let row = self.island.table[id] { self.ready(row) }
        }
        island.home = { [weak self] in self?.window.show() }
        island.quit = { NSApp.terminate(nil) }
        (setup.version, setup.sounds, setup.login) = (Mac.version, !Mac[.quiet], Mac.login)
        (setup.shown, island.listing, setup.sleep, setup.wake) = (Mac.shown, Mac.shown, Mac.sleep, Mac.wake)
        (setup.ahead, setup.sight) = (Mac[.ahead], Reader.trusted ? .met : .unmet)
        // Wanted and not allowed, it is asked for while a person is there to answer.
        if setup.ahead, !Reader.trusted, options.tape.isEmpty { Reader.ask() }
        reading.hear = { [weak self] in self?.hear($0) }
        reading.attach = { [weak self] in self?.attach($0) }
        reading.send = { [weak self] in self?.send($1, to: $0) }
        reading.dictate = { [weak self] in self?.dictate($0) }
        if !Dictation.possible { reading.unspeakable = "Saying it needs taco opened as an app." }

        notch = Notch(island: island)
        notch?.show()
        sessions()
        hear()
        reckon()
        Task {
            await penned()
            writeAhead()
            balance()
        }
        if options.tape.isEmpty, options.welcome || !Mac[.welcomed] {
            setup.stage = .hello
            window.show()
        }
        app.run()
    }

    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows: Bool) -> Bool {
        window.show()
        return false
    }

    /// A person may have been to System Settings and back.
    func applicationDidBecomeActive(_ notification: Notification) {
        if options.tape.isEmpty, setup.standing[.microphone] != .asking { setup.standing[.microphone] = Mac.microphone }
        (setup.login, setup.wake) = (Mac.login, Mac.wake)
        setup.sight = Reader.trusted ? .met : .unmet
        writeAhead()
        // Or to install the selected CLI.
        if setup.standing[.claude] == .absent { grant(.find) }
        settle()
    }

    func applicationWillTerminate(_ notification: Notification) {
        drop()
        door?.close()
    }

    // MARK: the sessions

    private func sessions() {
        sessionDoor()
        for backend in CodingBackend.allCases { find(backend) }
    }

    private func sessionDoor() {
        do {
            let door = try Door()
            self.door = door
            island.answer = { [island] ask, reply in
                door.answer(ask.id, Answer(reply, to: ask))
                island.change { $0.answered(ask.id) }
            }
            reading.answer = { [island] in island.answer($0, $1) }
            Task {
                for await event in door.events {
                    // What a session taco did not begin asks, it asks where it is.
                    guard began(event.session), owners[event.session].map({ $0 == .claude }) ?? true else {
                        if event.kind == .asked { door.answer(event.id, nil) }
                        continue
                    }
                    owners[event.session] = .claude
                    island.change { door.take(event, into: &$0) }
                    if event.kind == .tool { progress(event.session) }
                    if event.kind == .asked { asked(event.session) }
                    if event.kind == .stopped { finished(event.session) }
                    tell()
                }
            }
        } catch {
            log("hooks: \(error)")
        }
    }

    private func standing(_ standing: Standing, for backend: CodingBackend) {
        codingStanding[backend] = standing
        if backend == self.backend {
            setup.standing[.claude] = standing
            if standing == .met, setup.stage == .claude { setup.next() }
        }
    }

    private func find(_ backend: CodingBackend) {
        guard codings[backend] == nil, codingStanding[backend] != .asking else { return }
        standing(.asking, for: backend)
        Task {
            let environment = environment
            guard let found = await Task.detached(operation: { backend.open(environment: environment) }).value else {
                standing(.absent, for: backend)
                tell()
                settle()
                return log("there is no \(backend.rawValue) on PATH")
            }
            switch found {
            case .local:
                codings[backend] = found
                standing(.met, for: backend)
            case .claude(var claude):
                let cli = claude
                let connected = await Task.detached(operation: { cli.connected() }).value
                do { plugin = try App.plugin() } catch { log("hooks: \(error)") }
                claude.plugin = connected ? nil : plugin?.dir
                codings[backend] = .claude(claude)
                standing(connected ? .met : .unmet, for: backend)
            }
            // Keep watching all sets of sessions, including those started before this launch.
            for round in 0... {
                if round % 40 == 0, case .claude(let cli) = found { folders = await Task.detached(operation: { cli.folders() }).value }
                await list(backend)
                try? await Task.sleep(for: .seconds(3))
            }
        }
    }

    /// A person clicked a session: it is read, in a window of taco's, as it goes on.
    private func read(_ row: Row) {
        log("read: \(row.name)")
        reads(row)
        pane.show()
        reread(force: true)
    }

    /// The session that is read, in the window or beside the card, is `row`: what was read of
    /// another is let go, and the commands it takes are looked for, its project's as well as
    /// everyone's.
    private func reads(_ row: Row) {
        guard reading.row?.id != row.id else { return }
        (reading.row, reading.said, reading.pending, reading.refused, carried) = (row, [], nil, nil, [])
        (reading.draft, reading.commands) = ("", [])
        if reading.dictating { dictate(false) }
        guard case .claude(let claude) = coding(for: row) else { return }
        Task {
            let commands = await Task.detached(operation: { claude.commands(in: row.cwd) }).value
            if reading.row?.id == row.id { reading.commands = commands }
        }
    }

    /// What the session that is being read has said, read again: a second at most after it said it.
    private func reread(force: Bool = false) {
        guard let row = reading.row, let coding = coding(for: row), !read.busy, force || (pane.visible || stage.visible) && now - read.at > 1 else { return }
        read = (now, true)
        Task {
            var said = await Task.detached(operation: { coding.said(in: row) }).value
            read.busy = false
            guard reading.row?.id == row.id else { return }
            // A session gone on with in a copy may begin its file where the copy began.
            if let first = carried.first, !said.contains(first) { said = carried + said }
            if said != reading.said { reading.said = said }
            if let pending = reading.pending, said.contains(where: { $0.sends(pending) }) { reading.pending = nil }
        }
    }

    /// Something more for a session to do, from its window.  A session at work is not broken
    /// into: what was sent waits, seen, until it is done.
    private func send(_ text: String, to row: Row) {
        if dictation != nil { hush() }
        (reading.pending, reading.refused) = (text, nil)
        let now = island.table[row.id] ?? row
        if !App.free(now) {
            log("queued for \(row.name): \(text)")
            queued = (now, text)
        } else {
            deliver(text, to: now)
        }
    }

    /// A session that is not at work and asks nothing: what is sent to it goes on in it.
    private static func free(_ row: Row) -> Bool {
        row.phase == .done || row.phase == .idle
    }

    private func deliver(_ text: String, to row: Row) {
        guard let coding = coding(for: row) else {
            (reading.pending, reading.refused) = (nil, row.id.hasPrefix(App.dry)
                ? "Not sent: this session is a rehearsal."
                : "Not sent: the session’s backend isn’t available.")
            return
        }
        log("send: \(text)  →  \(row.name)")
        let brief = Brief(task: text, to: .after(row.id, in: row.cwd), typed: true)
        Task {
            switch await Task.detached(operation: { Result { try coding.hand(brief) } }).value {
            case .success(let id):
                log("sent: \(coding.backend.name) \(id)")
                if !began(id) { mine.append(App.short(id)) }
                Mac.began = mine
                await list(coding.backend)
                if coding.backend == .dsh { Task { await followDsh(id) } }
                // Where Claude Code went on in a copy, the copy is what is read from now on.
                if reading.row?.id == row.id, let copy = island.table.rows.first(where: { $0.id.hasPrefix(id) }), copy.id != row.id {
                    (carried, reading.row) = (reading.said, copy)
                }
                reread(force: true)
            case .failure(let error):
                log("not sent: \(error)")
                if reading.row?.id == row.id { (reading.pending, reading.refused) = (nil, "Not sent: \(error)") }
            }
        }
    }

    /// What is said into the window is made into words there, on this Mac, and taco hears none of
    /// it: it is said to the session, not to taco.
    private func dictate(_ on: Bool) {
        guard on else { return finish() }
        guard dictation == nil, let made = Dictation() else {
            reading.unspeakable = "This Mac can\u{2019}t make words of speech."
            return
        }
        Task {
            guard await Dictation.allowed() else {
                reading.unspeakable = "taco may not use Speech Recognition. Allow it in System Settings, Privacy & Security."
                return
            }
            guard Mac.microphone == .met else {
                reading.unspeakable = "taco may not use the microphone."
                return
            }
            var source = audio
            if source == nil {
                let own = Audio()
                do { try own.start(silent: true) { _ in } } catch { return log("audio: \(error)") }
                (listening, source) = (own, own)
            }
            uplink.held = true
            (dictation, dictatedAt) = (made, now)
            (reading.dictating, reading.dictated) = (true, "")
            log("dictating\(made.local ? "" : ", through Apple")")
            made.start { [weak self] words, final in
                DispatchQueue.main.async { MainActor.assumeIsolated { self?.dictated(words, final: final, by: made) } }
            }
            source?.also { made.append($0) }
        }
    }

    private func dictated(_ words: String, final: Bool, by made: Dictation) {
        guard dictation === made else { return }
        if !words.isEmpty { (reading.dictated, dictatedAt) = (words, now) }
        if final { hush() }
    }

    /// What was said is made into words to the end, and the microphone is the line's again.
    private func finish() {
        dictation?.stop()
        release()
    }

    /// The words stop where they are: nothing more of them is wanted.
    private func hush() {
        dictation?.cancel()
        dictation = nil
        release()
    }

    private func release() {
        (audio ?? listening)?.also(nil)
        listening?.stop()
        listening = nil
        uplink.held = false
        reading.dictating = false
    }

    /// A person wants to go on with a session in Claude Code itself.  One in the background is
    /// opened in a terminal; one a person has open is where its process is, and the app that has it
    /// is brought forward, with its tab where the app is a terminal; one nothing runs is gone on
    /// with in a terminal.
    private func attach(_ row: Row) {
        guard let coding = coding(for: row) else { return }
        if row.kind == .interactive, let pid = row.pid, let home = Mac.home(of: pid) {
            log("open: \(row.name)  →  \(home.app.localizedName ?? "its app")")
            return Mac.show(home)
        }
        guard let arguments = coding.terminal(island.table[row.id] ?? row) else {
            read(row)
            reading.refused = coding.backend == .dsh
                ? "dsh headless jobs are read here."
                : "Terminal is available after this turn finishes and Codex has saved a session."
            return
        }
        let command = ([coding.executable.path] + arguments).map(App.quote).joined(separator: " ")
        log("open: \(row.name)  →  \(command)")
        let file = NSTemporaryDirectory() + "taco-open.command"
        let script = "#!/bin/sh\ncd \(App.quote(row.cwd)) && exec \(command)\n"
        try? script.write(toFile: file, atomically: true, encoding: .utf8)
        chmod(file, 0o755)
        NSWorkspace.shared.open(URL(fileURLWithPath: file))
    }

    private static func quote(_ word: String) -> String {
        "'" + word.replacingOccurrences(of: "'", with: "'\\''") + "'"
    }

    /// taco as Claude Code is given it, written beside the socket its hooks find taco at, with the
    /// bridge that is beside this program.
    static func plugin() throws -> (market: String, dir: String) {
        let market = (Wire.path as NSString).deletingLastPathComponent + "/plugin"
        let bridge = (Bundle.main.executableURL ?? URL(fileURLWithPath: CommandLine.arguments[0])).deletingLastPathComponent().appendingPathComponent("taco-hook")
        return (market, try Plugin.write(at: market, bridge: bridge.path, version: Mac.version))
    }

    private var listing = 0
    private var listed: [CodingBackend: Int] = [:]

    private func list(_ backend: CodingBackend) async {
        guard let coding = codings[backend] else { return }
        listing += 1
        let revision = listing
        if let rows = await Task.detached(operation: { try? coding.rows() }).value, revision > (listed[backend] ?? 0) {
            listed[backend] = revision
            let before = island.table
            let other = before.rows.filter { owners[$0.id] != backend }
            let owned = backend == .claude ? rows.filter { began($0.id) } : rows
            for row in owned { owners[row.id] = backend }
            switch coding {
            case .claude:
                island.change { $0.seed(owned, keeping: other) }
            case .local:
                island.change { $0.replace(with: owned, keeping: other) }
                for row in island.table.rows where owners[row.id] == backend {
                    let old = before[row.id]
                    if row.phase == .done, old?.at != row.at || old?.phase == .working {
                        finished(row.id)
                        if call.owed.contains(App.short(row.id)) { woken(by: row) }
                    } else if row.phase == .working, old?.doing != row.doing || old?.used != row.used {
                        progress(row.id)
                    }
                }
            }
        }
        tell()
    }

    /// Poll recently handed dsh jobs while they run so the regular scan does not delay the result.
    private func followDsh(_ id: String) async {
        while !Task.isCancelled, island.table[id]?.phase == .working {
            try? await Task.sleep(for: .milliseconds(250))
            await list(.dsh)
        }
    }

    /// Whether a session is one taco began.
    private func began(_ session: String) -> Bool {
        mine.contains(App.short(session))
    }

    private static let dry = "dry-"

    /// A session as `claude --bg` names it, and `claude attach` takes it.
    private static func short(_ session: String) -> String {
        String(session.prefix(8))
    }

    /// The model is told where a job can go whenever that changes.
    private func tell() {
        guard surveyed || codingStanding[backend] != .asking else { return }
        let usual = Mac.project(for: backend)
        let chosen = backend != .claude ? usual.flatMap { folder in
            var directory: ObjCBool = false
            return FileManager.default.fileExists(atPath: folder, isDirectory: &directory) && directory.boolValue ? folder : nil
        } : nil
        let places = Places(sessions: island.table.rows, folders: [options.dir, chosen].compactMap { $0 } + (backend == .claude ? folders : []), usual: usual)
        guard places != told || !surveyed else { return }
        if !surveyed {
            surveyed = true
            DispatchQueue.main.async { MainActor.assumeIsolated { self.settle() } }
        }
        told = places
        setup.place = places.folders.first.map(places.name)
        (setup.projects, setup.usual) = (places.folders, places.usual)
        perform(call.know(places.told))
        show()
    }

    // MARK: the line

    /// Everything that says whether there is a line is found out or watched from here.
    private func hear() {
        setup.standing[.microphone] = options.tape.isEmpty ? Mac.microphone : .met
        Task {
            await fetch()
            settle()
        }
        Timer.scheduledTimer(withTimeInterval: 0.08, repeats: true) { [weak self] _ in
            MainActor.assumeIsolated { self?.tick() }
        }
        staging = setup.$stage.dropFirst().sink { [weak self] stage in
            DispatchQueue.main.async {
                MainActor.assumeIsolated {
                    guard let self else { return }
                    // The first job is the first session begun from here on.
                    if stage == .ready, self.welcome == nil { self.welcome = (self.mine.count, false) }
                    self.settle()
                }
            }
        }
        // What a Mac nobody is at hears is nobody's to send anywhere.  A tape is not heard by the
        // Mac at all, and is played whoever is there.
        guard options.tape.isEmpty else { return }
        locked = (CGSessionCopyCurrentDictionary() as? [String: Any])?["CGSSessionScreenIsLocked"] as? Bool ?? false
        let workspace = NSWorkspace.shared.notificationCenter
        for (name, gone) in [(NSWorkspace.willSleepNotification, true), (NSWorkspace.didWakeNotification, false)] {
            workspace.addObserver(forName: name, object: nil, queue: .main) { [weak self] _ in
                MainActor.assumeIsolated {
                    self?.slept = gone
                    self?.settle()
                }
            }
        }
        for (name, gone) in [("com.apple.screenIsLocked", true), ("com.apple.screenIsUnlocked", false)] {
            DistributedNotificationCenter.default().addObserver(forName: Notification.Name(name), object: nil, queue: .main) { [weak self] _ in
                MainActor.assumeIsolated {
                    self?.locked = gone
                    self?.settle()
                }
            }
        }
    }

    /// The key, looked for again.
    private func fetch() async {
        kind = Mac.far
        key = Mac.key(.init(kind))
        setup.far = App.site(kind)
        setup.standing[.voice] = far != nil ? .met : .unmet
        for each in Far.Kind.allCases {
            setup.keys[App.site(each)] = Mac.key(.init(each)).flatMap { Far(each, $0)?.shown }
        }
    }

    /// Where taco's voice goes: the far end chosen, dialled by what is kept for it.
    private var far: Far? { key.flatMap { Far(kind, $0) } }

    /// A far end as the window names it, and back.
    nonisolated static func site(_ kind: Far.Kind) -> Site {
        switch kind {
        case .moss: .moss
        case .openai: .openai
        case .cesium: .cesium
        }
    }

    nonisolated static func kind(_ site: Site) -> Far.Kind? {
        switch site {
        case .moss: .moss
        case .openai: .openai
        case .cesium: .cesium
        default: nil
        }
    }

    /// What of a key the window shows: its last four characters.
    nonisolated static func tail(_ key: String) -> String { "\u{2022}\u{2022}\u{2022}\u{2022}" + key.suffix(4) }

    /// A key tried with the service it is for: how quickly it answered, or why it would not do.
    nonisolated static func trial(_ site: Site, _ key: String) async -> Check {
        let start = ProcessInfo.processInfo.systemUptime
        let took = { Int((ProcessInfo.processInfo.systemUptime - start) * 1000) }
        switch site {
        case .moss, .openai, .cesium:
            guard let kind = App.kind(site), let far = Far(kind, key) else {
                return .refused("Type the server\u{2019}s address as it is reached, like http://gpu.local:8000.")
            }
            switch await far.takes() {
            case .success?: return .answered(took())
            case .failure(.credit)?: return .spent
            case .failure(.key)?: return .refused("\(far.name) doesn\u{2019}t take this key.")
            case nil: return .refused(far.unreached)
            }
        case .deepseek:
            switch await DeepSeek.takes(key) {
            case true?: return .answered(took())
            case false?: return .refused("DeepSeek doesn\u{2019}t take this key.")
            case nil: return .refused("DeepSeek can\u{2019}t be reached. Check your connection, then try again.")
            }
        case .claude, .codex: return .refused("")
        }
    }

    /// Why there is to be no line now; nil when there is to be one.
    private var silence: Silence? {
        if off || slept || locked { return .off }
        if dozing { return .asleep }
        // The first run opens the line at its last stage, when everything was said and agreed to.
        if let stage = setup.stage, stage != .ready { return .off }
        if far == nil { return .unset }
        if setup.standing[.microphone] != .met || broken { return .deaf }
        switch refused {
        case .key?: return .barred
        case .credit?: return .unpaid
        case nil: break
        }
        return surveyed ? nil : .dialling
    }

    /// The line, the window's meter and the notch are brought to what everything else says they
    /// are to be.  Whatever changes any of that calls this, and nothing else opens or closes a line.
    private func settle() {
        let metering = setup.stage == .microphone && setup.standing[.microphone] == .met
        if metering, meter == nil {
            let heard = Audio()
            do {
                try heard.start(silent: true) { _ in }
                meter = heard
            } catch {
                log("audio: \(error)")
            }
        } else if !metering, let heard = meter {
            heard.stop()
            meter = nil
        }
        if silence == nil, dialling == nil, let far { raise(far) }
        if silence != nil, dialling != nil { drop() }
        if silence == .asleep, ears == nil { ears = listenForName() }
        if silence != .asleep, let ears {
            ears.wake.stop()
            ears.audio.stop()
            self.ears = nil
        }
        show()
    }

    /// Asleep, the Mac listens for taco's name, and for nothing else; nil where it cannot.
    private func listenForName() -> (wake: Wake, audio: Audio)? {
        guard let wake = Wake() else { return nil }
        let audio = Audio()
        do { try audio.start(silent: true) { _ in } } catch {
            log("audio: \(error)")
            return nil
        }
        audio.also { wake.append($0) }
        wake.start { [weak self] in DispatchQueue.main.async { MainActor.assumeIsolated { self?.woken() } } }
        return (wake, audio)
    }

    /// Nothing was said to taco for as long as a person chose, nothing is on its way, and no job
    /// it is to tell of is still at work or unheard: taco hangs up.  A minute of a line nobody
    /// talks on is a minute MOSS-Live is paid for; but what came of a job can be said only on the
    /// line that took it (`Call.held`), and a job told on another is not told at all.
    private func doze() {
        guard let after = setup.sleep, setup.wake == .met, call.open, now - stirred > after, held.isEmpty else { return }
        log("asleep: nothing said for \(Int(after)) s")
        dozing = true
        settle()
    }

    /// taco is woken: by its name, and it says it is on; or by a job of its own that is done,
    /// and the job's chime says why, once the line is open and Tab can hear it.
    private func woken(by job: Row? = nil) {
        guard dozing else { return }
        log(job.map { "woken: \($0.name) is done" } ?? "woken by its name")
        (dozing, stirred) = (false, now)
        settle()
        guard job == nil else { return }
        island.play(.on)
        announce(true)
    }

    /// The jobs whose outcome taco is still to say, for the next line to carry: those whose
    /// sessions are still at work, or done and not yet looked at.
    private var owed: Set<String> {
        call.owed.intersection(unlooked)
    }

    /// Those of them this line is to say, and is kept for.
    private var held: Set<String> {
        call.held.intersection(unlooked)
    }

    private var unlooked: Set<String> {
        Set(island.table.rows.filter { $0.phase != .idle }.map { App.short($0.id) })
    }

    /// Whether taco is wanted now, whatever is said: a job it offers or is telling of, or a card
    /// or a session being read.  A job at work is not: taco sleeps through it, and is woken when
    /// it is done.
    private var wanted: Bool {
        call.talking || call.speaking || call.order != nil || telling != nil || reading.dictating || stage.visible
    }

    private func raise(_ far: Far) {
        let audio = Audio()
        do {
            if options.tape.isEmpty {
                try audio.start(silent: options.mute) { [uplink] in uplink.send($0) }
            } else {
                try audio.start(silent: options.mute)
                let tape = try Tape(files: options.tape, gap: options.gap)
                tape.start(hear: { [uplink] in uplink.send($0) }, began: { [weak self] n in Task { @MainActor in self?.log("tape: line \(n)") } })
                self.tape = tape
            }
        } catch {
            broken = true
            return log("audio: \(error)")
        }
        self.audio = audio
        dialling = Task { [weak self] in await self?.converse(far) }
    }

    private func drop() {
        dialling?.cancel()
        dialling = nil
        pinging?.cancel()
        pinging = nil
        health = Health()
        uplink.to(nil)
        socket?.close()
        socket = nil
        audio?.hush()
        audio?.stop()
        audio = nil
        call = Call(prompt: Call.prompt.replacingOccurrences(of: "Codex", with: backend.name), knows: told.told, carried: owed)
    }

    /// The line, dialled again whenever it closes: MOSS-Live keeps one an hour at most, and a cesium
    /// server goes away.
    private func converse(_ far: Far) async {
        let write: @Sendable (String) -> Void = { FileHandle.standardError.write(Data(($0 + "\n").utf8)) }
        while !Task.isCancelled {
            // A far end that does not say what it heard has it made into words here.
            let socket = far.dial(words: Listener(), log: options.verbose ? write : nil)
            self.socket = socket
            call = Call(prompt: Call.prompt.replacingOccurrences(of: "Codex", with: backend.name), knows: told.told, carried: owed)
            perform(call.dial())
            for await heard in socket.heard {
                // A line that was dropped belongs to nobody: what it still says is not listened to.
                guard !Task.isCancelled else { return }
                let was = call.open
                perform(call.take(heard, at: now))
                if case .offered = heard { name() }
                if call.open, !was {
                    uplink.to(socket)
                    log("the line is open")
                    health = Health()
                    measure(socket)
                    stirred = now
                    // What came of a job offered on a line before this one is known on this
                    // one, as it would have been on that.
                    for row in island.table.rows where row.phase == .done && call.carried.contains(App.short(row.id)) { finished(row.id) }
                    // taco sleeps only where its name wakes it: the Mac is asked, once, while a
                    // person is there to answer.
                    if setup.wake == .unmet, setup.sleep != nil {
                        Task {
                            _ = await Dictation.allowed()
                            setup.wake = Mac.wake
                        }
                    }
                    // A microphone that opens by itself, when the Mac starts, says so.
                    if !greeted, setup.stage == nil { announce(true) }
                    greeted = true
                }
                note(heard)
                if case .transcript(let text) = heard { answer(said: text) }
                check()
                show()
            }
            guard !Task.isCancelled else { return }
            uplink.to(nil)
            self.socket = nil
            pinging?.cancel()
            audio?.hush()
            let opened = call.open
            call = Call(prompt: Call.prompt.replacingOccurrences(of: "Codex", with: backend.name), knows: told.told, carried: owed)
            // A refusal is said before there is a line, and would be said again to every redial.
            if let why = socket.refused, !opened {
                refused = why
                let name = far.name
                switch why {
                case .key:
                    log("\(name) does not take the key")
                    setup.standing[.voice] = .refused("\(name) doesn\u{2019}t take this key.")
                case .credit:
                    log("\(name) takes the key, and its account is out of credit")
                }
                return settle()
            }
            health = Health(redialling: true)
            show()
            try? await Task.sleep(for: .seconds(3))
        }
    }

    /// The line is timed every few seconds while it is open: a message across and back.
    private func measure(_ socket: any Party) {
        pinging?.cancel()
        pinging = Task { [weak self] in
            while !Task.isCancelled {
                let took = await socket.ping(within: 4)
                guard !Task.isCancelled, let self else { return }
                self.health.ping = took.map { Int(($0 * 1000).rounded()) }
                self.show()
                try? await Task.sleep(for: .seconds(5))
            }
        }
    }

    /// What is written down of a call: what was said to taco and what it said, what it asked to
    /// hand over, and what MOSS-Live refused.  What was said near taco and not to it is not.
    private func note(_ heard: Heard) {
        switch heard {
        case .transcript(let text) where call.talking && call.heard == text: log("you:   \(text)")
        case .ended where !call.said.isEmpty: log("taco:  \(call.said)")
        case .offered(_, let objective, _): log("taco offers: \(objective.replacingOccurrences(of: "\n", with: " / "))")
        case .withdrawn(let job): log("taco takes back \(job)")
        case .refused(let why): log("\(far?.name ?? "the line"): \(why)")
        default: break
        }
    }

    /// An offer for a place there is not is not left to wait: the model says so now, while the
    /// person is still there to say where.
    private func check() {
        guard let order = call.order, call.wait(at: now) == .offered, told.find(folder: order.folder, session: order.session) == nil else { return }
        let named = order.folder.trimmingCharacters(in: .whitespaces)
        log("not offered: no project \"\(named)\"")
        island.play(.failed)
        perform(call.drop(saying: named.isEmpty ? "没发出去：还没选项目。请在 taco 的 Jobs 页面选择一个项目。" : "没发出去：项目表里没有「\(named)」。", at: now))
        end(order, .lost(named.isEmpty ? "Choose a project in taco’s Jobs page first." : "There\u{2019}s no project called \u{201C}\(named)\u{201D} in taco’s project list."), for: 8)
    }

    private func tick() {
        lined(at: now)
        perform(call.tick(at: now))
        if wanted { stirred = now }
        doze()
        listen()
        place()
        spoken()
        reread()
        // Words said into the window end with a pause, or with nothing said for a while.
        if reading.dictating, now - dictatedAt > (reading.dictated.isEmpty ? 8 : 1.8) { finish() }
        if let (row, text) = queued, let now = island.table[row.id], App.free(now) {
            queued = nil
            deliver(text, to: now)
        }
        show()
        // A tape has nobody at the keyboard: the key is pressed for it.
        offering = island.scene.tab == nil ? nil : offering ?? now
        if let after = options.tab, let since = offering, now - since >= after {
            offering = nil
            tab()
        }
        guard let tape else { return }
        tape.hold = call.speaking || !call.open
        // A tape that has been over a while, with nothing left to come of it, ends the run.
        let busy = call.speaking || call.order != nil || pretended > 0 || island.scene.tab != nil || telling != nil
        quiet = busy ? nil : quiet ?? now
        if let over = tape.over, over > 10, let quiet, now - quiet > 6 {
            log("tape: over")
            exit(0)
        }
    }

    /// Whether someone is speaking, as the Mac hears it (`Speech`: a voice, and not keys being
    /// struck).  The notch widens for it at once, long before the model has made a word of it.
    private func listen() {
        if call.open, !reading.dictating, tape.map(\.speaking) ?? audio?.speaking ?? false { spoke = now }
        if call.heard != worded.heard { worded = (call.heard, now) }
    }

    private var voiced: Bool {
        // The words come a moment after the voice: while they still come, it is still heard.
        call.open && (now - spoke < 0.8 || (!call.heard.isEmpty && now - worded.at < 2.5))
    }

    /// An offer that names no project goes to one its words name, where they name one.
    private func name() {
        guard let order = call.order, order.folder.isEmpty, let named = told.named(in: order.task) else { return }
        call.place(named)
    }

    /// A project named in a few words is where the offer goes at once: the model's own
    /// rewording of it comes seconds later, and says the same.
    private func place() {
        guard call.amend.count <= 24, let named = told.named(in: call.amend), call.order?.folder != named else { return }
        call.place(named)
        if call.order?.folder == named { log("you move it to \(named)") }
    }

    private func perform(_ effects: [Call.Effect]) {
        for effect in effects {
            switch effect {
            case .say(let say):
                socket?.say(say)
            case .play(let sound, let reply, let piece):
                if let since = asked {
                    asked = nil
                    log(String(format: "taco begins to tell, %.1f s after it was asked", now - since))
                }
                let milliseconds = sound.count / 48
                audio?.play(sound) {
                    DispatchQueue.main.async {
                        MainActor.assumeIsolated { self.perform(self.call.played(reply, piece, milliseconds: milliseconds, at: self.now)) }
                    }
                }
            case .hush:
                audio?.hush()
            case .hand(let order):
                hand(order)
            }
        }
    }

    /// What the notch shows of the call, and the window of the voice.
    private func show() {
        var line = Line()
        line.silence = call.open ? nil : silence ?? .dialling
        line.health = health
        line.through = kind.name
        (line.talking, line.heard, line.said) = (call.talking, call.heard, call.said)
        (line.turned, line.place) = (turned, setup.place)
        line.order = call.order.map { face($0, fate) } ?? ended
        line.telling = telling?.row.id
        line.amend = call.amend
        (line.predicting, line.ahead) = (predicting, setup.ahead)
        line.hears = Set(island.table.rows.filter { call.reports(App.short($0.id)) }.map(\.id))
        // The two keys are taco's for as long as the notch offers something, wherever the
        // keyboard is typing, and for no longer.
        let tab = Scene(rows: island.table.rows, line: line, hovering: island.hovering, fresh: island.fresh, all: island.all, shown: island.listing).tab
        keys.arm(tab != nil || ghosted)
        line.keyed = keys.armed
        // A session taco can tell of is sounded when, and only when, Tab can ask it to.
        if case .hear(let session)? = tab, session != chimed {
            chimed = session
            island.play(.done)
        }
        if call.open, let audio {
            // Keys being struck light nothing: only a voice does.
            let you = tape.map { $0.speaking ? 0.7 : 0 } ?? (audio.speaking ? audio.you : 0)
            (line.you, line.taco) = ((you * 10).rounded() / 10, (audio.taco * 10).rounded() / 10)
        }
        (line.voiced, line.replied) = (voiced, call.replied)
        // The window lists taco's jobs, the last begun first.
        let jobs = island.table.rows.sorted { (mine.lastIndex(of: App.short($0.id)) ?? -1) > (mine.lastIndex(of: App.short($1.id)) ?? -1) }
        if jobs != setup.jobs { setup.jobs = jobs }
        // The session being read is as the notch knows it.
        if let id = reading.row?.id {
            if let row = island.table[id], row != reading.row { reading.row = row }
            let hears = line.hears.contains(id) && line.telling == nil
            if hears != reading.hears { reading.hears = hears }
        }
        if line != island.line {
            if line.talking, !island.line.talking { island.play(.pickup) }
            island.line = line
        }

        var voice = meter.map { Voice.you(($0.you * 10).rounded() / 10) } ?? island.scene.voice
        // The first run has no line until its end, and is not off for that.
        if setup.stage != nil, voice == .off { voice = .listening }
        if voice != setup.voice { setup.voice = voice }
        if line.silence != setup.silence { setup.silence = line.silence }
        if health != setup.health { setup.health = health }
        if line.through != setup.through { (setup.through, setup.metered) = (line.through, kind == .moss) }
        if setup.stage == .ready, line.talking, !setup.heard { setup.heard = true }
        if setup.stage == .ready, first != setup.first { setup.first = first }
    }

    /// Where the first job has got to, while the last page of the first run follows it: the
    /// first session taco began since that page opened.
    private var first: First {
        guard let since = welcome else { return .asking }
        if since.told { return .told }
        if mine.count > since.from, let row = island.table.rows.first(where: { App.short($0.id) == mine[since.from] }) {
            switch row.phase {
            case .working, .asking: return .working(row.doing.map { "\($0.tool)  \($0.what)" } ?? "")
            case .done, .idle: return .done
            }
        }
        guard call.order != nil else { return .asking }
        return call.wait(at: now) == .going ? .working("") : .offered
    }

    /// The order as the notch shows it: where it goes, as a person would say it.
    private func face(_ order: Call.Order, _ fate: Fate, session: String? = nil, backend: CodingBackend? = nil) -> Face.Order {
        let found = told.find(folder: order.folder, session: order.session)
        let sessionBackend: CodingBackend?
        if case .after(let id, _) = found?.to { sessionBackend = owners[id] } else { sessionBackend = nil }
        return Face.Order(task: order.task, project: found?.project ?? order.folder, session: session ?? found?.session, agent: (backend ?? sessionBackend ?? self.backend).name, fate: fate)
    }

    private var fate: Fate {
        guard call.wait(at: now) == .going else { return .offered }
        // The key is down for an instant, and then the job is a dot among the sessions.
        return (sent.map { now - $0 < 0.2 } ?? false) ? .sent : .going
    }

    /// What came of a job is shown for a while after the call has let go of it.
    private func end(_ order: Call.Order, _ fate: Fate, session: String? = nil, backend: CodingBackend? = nil, for seconds: Double) {
        let shown = face(order, fate, session: session, backend: backend)
        ended = shown
        show()
        Task {
            try? await Task.sleep(for: .seconds(seconds))
            if ended == shown { ended = nil }
            show()
        }
    }

    // MARK: what a person does

    /// A person turned taco on, or off.  Turned on, it asks for what it lacks while they are there
    /// to answer; one that still cannot hear is not on for being turned on: its window says why.
    private func turn(_ on: Bool) {
        guard setup.stage == nil else { return window.show() }
        // What MOSS-Live refused it is asked again: a key may have been topped up since.
        (off, broken, refused, dozing, stirred) = (!on, false, nil, false, now)
        Mac[.off] = off
        NSHapticFeedbackManager.defaultPerformer.perform(.levelChange, performanceTime: .now)
        settle()
        guard on else { return flipped(false) }
        Task {
            await gather()
            settle()
            if let silence, silence != .dialling { return window.show() }
            flipped(true)
        }
    }

    private func flipped(_ on: Bool) {
        greeted = true
        log(on ? "turned on" : "turned off")
        island.play(on ? .on : .off)
        announce(on)
    }

    /// Everything taco needs that this Mac can be asked for, asked for in turn: the key of the
    /// key, the microphone, and the words of speech its name is listened for in.  A refusal
    /// already given is not asked again by macOS, so its place in System Settings is opened.
    private func gather() async {
        if key == nil { await fetch() }
        guard options.tape.isEmpty else { return }
        switch Mac.microphone {
        case .unmet:
            setup.standing[.microphone] = .asking
            _ = await Mac.askForMicrophone()
            setup.standing[.microphone] = Mac.microphone
        case .refused: Mac.openMicrophoneSettings()
        default: break
        }
        if setup.wake == .unmet, setup.sleep != nil {
            _ = await Dictation.allowed()
            setup.wake = Mac.wake
        }
    }

    /// The notch says for a moment that taco is on, or off.  Under a mouse it says so already.
    private func announce(_ on: Bool) {
        guard !island.hovering else { return }
        turned = on
        show()
        Task {
            try? await Task.sleep(for: .seconds(2.6))
            if turned == on { turned = nil }
            show()
        }
    }

    /// A person said, with a key or a button, that the offer is to go, or is not.
    private func decide(_ go: Bool) {
        log(go ? "sent by hand" : "put away by hand")
        NSHapticFeedbackManager.defaultPerformer.perform(.generic, performanceTime: .now)
        perform(go ? call.send(at: now) : call.drop())
        show()
    }

    /// The Tab key, while the notch offers something: the offer goes, or taco says what came of
    /// the session that stopped; held, that session is opened to be read instead.
    private func tab(held: Bool = false) {
        // Words drawn after the caret are nearer the keyboard than anything the notch offers.
        if ghosted, let words = pen?.take() {
            today { $0.taken += 1 }
            return reader?.put(words) ?? ()
        }
        switch island.scene.tab {
        case .send: decide(true)
        case .hear(let id):
            guard let row = island.table[id] else { return }
            if held {
                unveil(row)
                island.dismiss()
                island.pressed = false
            } else {
                hear(row)
            }
        case nil: break
        }
    }

    /// The Esc key, in the same while: what the notch offers is put away.
    private func esc() {
        if ghosted { return pen?.drop() ?? () }
        if island.scene.tab == .send { return decide(false) }
        island.dismiss()
        show()
    }

    /// A person asked to hear what came of a session: the model is told, and says it.  The
    /// session has been heard then, and is put away.
    private func hear(_ row: Row) {
        guard telling == nil else { return }
        log("hear: \(row.name)")
        NSHapticFeedbackManager.defaultPerformer.perform(.generic, performanceTime: .now)
        perform(call.report(App.short(row.id), "\u{300C}\(row.name)\u{300D}做完了。\((owners[row.id] ?? backend).name) 最后说：\n\(row.said ?? "（它没有留下话。）")", at: now))
        // The key is answered at once, by the notch: taco's voice takes a moment more.
        island.play(.pickup)
        (telling, asked) = ((row, now), now)
        show()
    }

    /// A job taco handed over is done when what came of it has been drawn: until then the notch
    /// shows it at work on that, and nobody is told it is done.  Drawing it is a minute's work of
    /// Claude Code's, and a card asked for the moment it is wanted would keep a person waiting.
    private func finishing(_ table: inout Sessions.Table) {
        for row in table.rows where row.phase == .done && drawn[row.id] == nil && owners[row.id] == .claude && codings[.claude] != nil && began(row.id) {
            draw(row)
        }
        table.hold(Set(drawn.filter { $0.value == .drawing && owners[$0.key] == .claude }.keys), doing: App.drawing)
    }

    private static let drawing = Doing(tool: "", what: "Drawing what came of it")

    /// What came of a job, drawn by Claude Code apart from the job, in taco's colour.
    private func draw(_ row: Row) {
        guard let coding = coding(for: row) else { return }
        drawn[row.id] = .drawing
        let hex = setup.theme.hex
        log("draw: \(row.name)")
        Task {
            let started = now
            let said = await Task.detached(operation: { coding.said(in: row) }).value
            let page = await Task.detached(operation: { () -> Result<String, Error> in
                Result { try coding.draw(row, said: said, accent: hex.accent, tint: hex.tint) }
            }).value
            guard owners[row.id] == .claude || motionTurns[row.id] == row.at else { return }
            switch page {
            case .success(let page):
                drawn[row.id] = .drawn(page)
                log("drawn in \(Int(now - started))s: \(row.name)")
            case .failure(let error):
                drawn[row.id] = .undrawn
                log("not drawn: \(row.name): \(error)")
            }
            if card.row?.id == row.id, card.row?.at == row.at { card.drawn = drawn[row.id] ?? .undrawn }
            if owners[row.id] == .claude {
                island.change { $0.release(row.id, from: App.drawing) }
                if call.owed.contains(App.short(row.id)) { woken(by: row) }
            }
            show()
        }
    }

    private func resultCard(for row: Row) -> Card.Drawn {
        if case .local = coding(for: row) {
            if motionTurns[row.id] == row.at, case .drawn(let page) = drawn[row.id] { return .drawn(page) }
            return .undrawn
        }
        return drawn[row.id] ?? .undrawn
    }

    /// Tab held on a job that is done: taco says what came of it, while the card it was drawn as
    /// rises out of the notch, with the session beside it to go on with.
    /// Before the card is asked for, while it may be: what is on it, and the session beside it, read.
    private func ready(_ row: Row) {
        guard !stage.visible else { return }
        (card.row, card.drawn) = (row, resultCard(for: row))
        // The window open on another session keeps it until the card is really wanted.
        if !pane.visible { reads(row) }
        reread(force: true)
        stage.ready(from: notch?.drawn)
    }

    private func unveil(_ row: Row) {
        (card.row, card.drawn) = (row, resultCard(for: row))
        if case .local = coding(for: row), row.phase != .working, motionTurns[row.id] != row.at {
            motionTurns[row.id] = row.at
            draw(row)
        }
        reads(row)
        hear(row)
        stage.show(from: notch?.drawn)
        reread(force: true)
    }

    /// The row that was asked about stays, saying so, until taco's voice takes its place.
    private func spoken() {
        guard let (row, since) = telling, call.talking || now - since > 6 else { return }
        telling = nil
        if let from = welcome?.from, mine.count > from, App.short(row.id) == mine[from] { welcome?.told = true }
        island.dismiss()
        if case .local(let cli) = coding(for: row) {
            do { try cli.seen(row) } catch { log("could not mark local job heard: \(error)") }
            guard island.table[row.id]?.at == row.at else { return }
        }
        island.change { $0.seen(row.id) }
    }

    private func grant(_ wish: Wish) {
        // What is being asked for already is not asked for twice.
        let asked: Need? = switch wish {
        case .microphone: .microphone
        case .key: .voice
        case .claude: .claude
        default: nil
        }
        if let asked, setup.standing[asked] == .asking { return }
        switch wish {
        case .microphone:
            guard Mac.microphone == .unmet else { return Mac.openMicrophoneSettings() }
            setup.standing[.microphone] = .asking
            Task {
                _ = await Mac.askForMicrophone()
                setup.standing[.microphone] = Mac.microphone
                settle()
            }
        case .key(let typed):
            setup.standing[.voice] = .asking
            let (kind, site) = (self.kind, setup.far)
            Task {
                let check = await App.trial(site, typed)
                switch check {
                // A key whose account is out of credit is the right key: it is kept, and the
                // notch says what it waits for.
                case .answered, .spent:
                    do {
                        try await Task.detached(operation: { try Mac.keep(typed, for: .init(kind)) }).value
                        (setup.keys[site], setup.checks[site]) = (Far(kind, typed)?.shown, check)
                        // Another was chosen meanwhile: what was kept is kept, and the voice is the other's.
                        guard kind == self.kind else { break }
                        (key, refused) = (typed, nil)
                        setup.standing[.voice] = .met
                        if setup.stage == .voice { setup.next() }
                    } catch {
                        setup.standing[.voice] = .refused("taco could not keep the key: \(error).")
                    }
                case .refused(let why) where kind == self.kind: setup.standing[.voice] = .refused(why)
                case .refused, .trying: break
                }
                settle()
            }
        case .far(let site):
            // The line goes to the far end chosen: the one open is hung up, and it is dialled again.
            guard let chosen = App.kind(site), chosen != kind else { return }
            Mac.far = chosen
            drop()
            (kind, refused) = (chosen, nil)
            key = Mac.key(.init(chosen))
            setup.far = site
            setup.standing[.voice] = far != nil ? .met : .unmet
            settle()
        case .forget(let site):
            Mac.forget(App.kind(site).map { Mac.Service($0) } ?? .deepseek)
            (setup.keys[site], setup.checks[site]) = (nil, nil)
            if let forgotten = App.kind(site) {
                guard forgotten == kind else { return }
                (key, refused) = (nil, nil)
                setup.standing[.voice] = .unmet
                settle()
            } else {
                (penKey, setup.pen) = (nil, .unmet)
                book { $0.balances["deepseek"] = nil }
                writeAhead()
            }
        case .test(let site):
            guard let held = App.kind(site).map({ Mac.key(.init($0)) }) ?? penKey else { return }
            setup.checks[site] = .trying
            Task { setup.checks[site] = await App.trial(site, held) }
        case .claude(let on):
            guard case .claude(let claude) = codings[.claude], let plugin else { return }
            standing(.asking, for: .claude)
            Task {
                let result = await Task.detached(operation: {
                    Result { on ? try claude.connect(marketplace: plugin.market) : try claude.disconnect() }
                }).value
                switch result {
                case .success:
                    var updated = claude
                    updated.plugin = on ? nil : plugin.dir
                    codings[.claude] = .claude(updated)
                    standing(on ? .met : .unmet, for: .claude)
                case .failure(let error):
                    log("claude: \(error)")
                    standing(.refused("Claude Code said no: \(error)"), for: .claude)
                }
            }
        case .find:
            find(backend)
        case .codingBackend(let choice):
            let preference = Taco.codingPreference(environment: environment, defaults: backendDefaults)
            guard !preference.overridden else { return }
            Mac.saveCodingBackend(choice, in: backendDefaults)
            setup.coding = Taco.codingPreference(environment: environment, defaults: backendDefaults)
            setup.standing[.claude] = codingStanding[backend] ?? .unmet
            tell()
        case .login(let on):
            Mac.login(on)
            setup.login = Mac.login
        case .turn(let on):
            turn(on)
        case .sounds(let on):
            Mac[.quiet] = !on
            (setup.sounds, island.silent) = (on, options.mute || !on)
        case .shown(let shown):
            Mac.shown = shown
            (setup.shown, island.listing) = (shown, shown)
        case .sleep(let after):
            Mac.sleep = after
            (setup.sleep, stirred) = (after, now)
        case .wake:
            Mac.openSpeechSettings()
        case .site(let site):
            NSWorkspace.shared.open(site.url)
        case .welcomed:
            Mac[.welcomed] = true
            window.close()
            setup.stage = nil
        case .open(let row):
            read(row)
        case .terminal(let row):
            attach(row)
        case .theme(let theme):
            Mac.theme = theme
            (setup.theme, island.theme) = (theme, theme)
        case .ahead(let on):
            (Mac[.ahead], setup.ahead) = (on, on)
            if on, !Reader.trusted {
                Reader.ask()
                watchSight()
            }
            writeAhead()
            show()
        case .sight:
            Mac.openAccessibilitySettings()
            watchSight()
        case .pen(let typed):
            setup.pen = .asking
            Task {
                let check = await App.trial(.deepseek, typed)
                if case .refused(let why) = check { return setup.pen = .refused(why) }
                do {
                    try await Task.detached(operation: { try Mac.keep(typed, for: .deepseek) }).value
                    (penKey, setup.pen) = (typed, .met)
                    (setup.keys[.deepseek], setup.checks[.deepseek]) = (App.tail(typed), check)
                    // Another key may be another account: what it has left is counted from anew.
                    book { $0.balances["deepseek"] = nil }
                    balance()
                    // What writes ahead was made with the key before: it is made again.
                    reader?.stop()
                    (reader, pen) = (nil, nil)
                    writeAhead()
                } catch {
                    setup.pen = .refused("taco could not keep the key: \(error).")
                }
            }
        case .usual(let folder):
            Mac.saveProject(folder, for: backend)
            tell()
        case .project:
            let picker = NSOpenPanel()
            picker.canChooseDirectories = true
            picker.canChooseFiles = false
            picker.prompt = "Choose Project"
            if picker.runModal() == .OK, let folder = picker.url?.path { grant(.usual(folder)) }
        case .log:
            NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: Log.path)])
        case .quit:
            NSApp.terminate(nil)
        }
    }

    // MARK: writing ahead

    // MARK: what it costs

    /// MOSS-Live charges for the time its line is open, ¥9 an hour for moss-live-1.0; DeepSeek's
    /// account says itself what it charged.
    static let hourly = 9.0
    nonisolated static let spent = NSHomeDirectory() + "/Library/Application Support/taco/spend.json"
    private var ledger = Ledger()
    /// Seconds on the line not yet written down, and when the line was last looked at.
    private var unbooked = 0.0
    private var looked: Double?
    /// When DeepSeek's account was last asked what is left.
    private var balanced = -Double.infinity

    /// A day as the ledger names it: this Mac's day, not Greenwich's.
    static func day(_ date: Date = Date()) -> String {
        date.formatted(Date.ISO8601FormatStyle(timeZone: .current).year().month().day())
    }

    /// What was spent before, read at launch.
    private func reckon() {
        ledger = (try? Data(contentsOf: URL(fileURLWithPath: App.spent))).flatMap { try? JSONDecoder().decode(Ledger.self, from: $0) } ?? Ledger()
        book { _ in }
    }

    /// The ledger, changed, kept, and shown.
    private func book(_ change: (inout Ledger) -> Void) {
        change(&ledger)
        let day = App.day()
        var moss = ledger.spend(of: "moss", today: day)
        moss.hourly = App.hourly
        (setup.spend[.moss], setup.spend[.deepseek]) = (moss, ledger.spend(of: "deepseek", today: day))
        try? JSONEncoder().encode(ledger).write(to: URL(fileURLWithPath: App.spent), options: .atomic)
    }

    /// The line's open time is counted as it goes, and written down every half minute: where it is
    /// paid for by the minute.
    private func lined(at now: Double) {
        if call.open, far?.paid == true, let looked { unbooked += now - looked }
        looked = now
        if unbooked >= 30 || (!call.open && unbooked > 0) {
            let seconds = unbooked
            unbooked = 0
            book { $0.spent(seconds / 3600 * App.hourly, on: "moss", day: App.day()) }
        }
    }

    private func balance() {
        guard let penKey else { return }
        balanced = now
        Task {
            guard let left = await DeepSeek.balance(penKey) else { return }
            book { $0.balance(left, of: "deepseek", day: App.day()) }
        }
    }

    /// The key DeepSeek is asked with.
    private func penned() async {
        penKey = Mac.key(.deepseek)
        setup.pen = penKey != nil ? .met : .unmet
        setup.keys[.deepseek] = penKey.map(App.tail)
    }

    /// Leave to read other apps is given in System Settings, which tells taco nothing: while a
    /// person wants taco to write ahead and it may not read, it looks every second.
    private func watchSight() {
        guard sighting == nil else { return }
        sighting = Task {
            while setup.ahead, !Reader.trusted {
                try? await Task.sleep(for: .seconds(1))
            }
            sighting = nil
            setup.sight = Reader.trusted ? .met : .unmet
            writeAhead()
        }
    }

    /// taco writes ahead while a person wants it to and it has what it needs, and not otherwise.
    private func writeAhead() {
        guard setup.ahead, Reader.trusted, let penKey, options.tape.isEmpty else {
            let why = !setup.ahead ? "off" : !Reader.trusted ? "waiting for Accessibility" : penKey == nil ? "waiting for a DeepSeek key" : "off while a tape plays"
            if setup.ahead, !Reader.trusted { watchSight() }
            if why != unwritten { log("ahead: \(why)") }
            unwritten = why
            reader?.stop()
            (reader, pen, writing, predicting) = (nil, nil, nil, nil)
            today { ($0.app, $0.field, $0.predicting) = (nil, false, false) }
            show()
            return shown(nil)
        }
        unwritten = ""
        guard reader == nil else { return }
        let reader = Reader()
        self.reader = reader
        let model = DeepSeek(key: penKey) { [weak self] tokens in
            Task { @MainActor in self?.book { $0.used(tokens, on: "deepseek", day: App.day()) } }
        }
        Task { [weak self] in
            let examples = await Task.detached(operation: { App.written() + App.spoken() }).value
            guard let self, self.reader === reader else { return }
            let pen = Pen(examples: examples, write: { try await model.write($0) }, warm: { await model.warm() })
            pen.shown = { [weak self] in self?.shown($0) }
            pen.told = { [weak self] in self?.log($0) }
            pen.busy = { [weak self] busy in
                guard let self else { return }
                self.predicting = busy ? self.writing?.app : nil
                self.today { $0.predicting = busy }
                self.show()
            }
            pen.answered = { [weak self] seconds, offered in
                guard let self else { return }
                self.today {
                    $0.took.append(seconds)
                    if offered { $0.offered += 1 }
                }
                // The account is asked what it has left while it is being spent from, and no
                // more often than every five minutes.
                if self.now - self.balanced > 300 { self.balance() }
            }
            pen.kept = { example in Task.detached { App.keep(example) } }
            self.pen = pen
            reader.field = { [weak self] field in
                guard let self else { return }
                // A field whose caret cannot be found is no field to write in: nothing could be
                // shown there, so nothing is asked.
                let field = field?.mark == nil ? nil : field
                self.writing = field
                self.pen?.saw(field)
                self.shown(self.pen?.ghost)
                if (field != nil) != self.setup.lately.field { self.today { $0.field = field != nil } }
            }
            reader.moment = { [weak self] in self?.pen?.noticed($0) }
            reader.watching = { [weak self] app in self?.today { ($0.app, $0.field) = (app, false) } }
            reader.told = { [weak self] in self?.log($0) }
            reader.start()
            self.log("ahead: on, with \(examples.count) things you sent to learn from")
        }
    }

    /// How writing ahead has gone today, changed: what is of another day is forgotten first.
    private func today(_ change: (inout Lately) -> Void) {
        var lately = setup.lately
        let day = App.day()
        if lately.day != day { (lately.day, lately.offered, lately.taken, lately.took) = (day, 0, 0, []) }
        change(&lately)
        if lately != setup.lately { setup.lately = lately }
    }

    /// Words are drawn only where the field says where its caret is; where it does not, they are
    /// not offered at all, and Tab stays the app's.
    private func shown(_ ghost: Ghost?) {
        if let ghost, let field = writing, field.id == ghost.field, let mark = field.mark, let margin = field.margin {
            ghosted = ahead.show(ghost.rest, mark: mark, margin: margin, field: field.frame, window: field.window, font: field.typeface?.name, size: field.typeface?.size)
            if ghosted, measured != field.caret {
                measured = field.caret
                let type = field.typeface.map { "\($0.name ?? "a font") at \($0.size) pt" } ?? "type unknown"
                log("ahead: drawn in \(field.app)\(field.before.last?.isNewline == true ? " on a new line" : ""): caret \(Int(mark.height)) pt tall at \(Int(mark.minX)),\(Int(mark.minY)), line from \(Int(margin)), field \(field.frame.map { "\(Int($0.width))×\(Int($0.height))" } ?? "unknown"), \(type)")
            }
        } else {
            ahead.hide()
            ghosted = false
        }
        keys.arm(ghosted || island.scene.tab != nil)
    }

    nonisolated private static let wrote = NSHomeDirectory() + "/Library/Application Support/taco/wrote.jsonl"

    /// What a person sent, as taco kept it.
    nonisolated private static func written() -> [Example] {
        guard let data = FileManager.default.contents(atPath: wrote) else { return [] }
        let decoder = JSONDecoder()
        return String(decoding: data, as: UTF8.self).split(separator: "\n").suffix(600).compactMap { try? decoder.decode(Example.self, from: Data($0.utf8)) }
    }

    nonisolated private static func keep(_ example: Example) {
        let folder = (wrote as NSString).deletingLastPathComponent
        try? FileManager.default.createDirectory(atPath: folder, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
        if !FileManager.default.fileExists(atPath: wrote) { FileManager.default.createFile(atPath: wrote, contents: nil, attributes: [.posixPermissions: 0o600]) }
        guard let line = try? JSONEncoder().encode(example), let file = FileHandle(forWritingAtPath: wrote) else { return }
        defer { try? file.close() }
        _ = try? file.seekToEnd()
        file.write(line + Data("\n".utf8))
    }

    /// What a person said to Claude Code, each time after it had said something: the sessions
    /// already on this Mac are how they write to it, from the first day.
    nonisolated private static func spoken(most: Int = 120) -> [Example] {
        let config = ProcessInfo.processInfo.environment["CLAUDE_CONFIG_DIR"] ?? NSHomeDirectory() + "/.claude"
        let projects = URL(fileURLWithPath: config + "/projects")
        let manager = FileManager.default
        let files = (manager.enumerator(at: projects, includingPropertiesForKeys: [.contentModificationDateKey])?.allObjects as? [URL] ?? [])
            .filter { $0.pathExtension == "jsonl" && !$0.path.contains("/subagents/") }
            .map { ($0, (try? $0.resourceValues(forKeys: [.contentModificationDateKey]))?.contentModificationDate ?? .distantPast) }
            .sorted { $0.1 > $1.1 }
            .prefix(40)
        var found: [Example] = []
        for (file, _) in files.reversed() {
            guard let data = manager.contents(atPath: file.path) else { continue }
            var claude: String?
            for said in Transcript.read(data) {
                switch said {
                case .claude(let text): claude = text
                case .you(let text):
                    if let to = claude, (2...600).contains(text.count) { found.append(Example(app: "Claude", to: String(to.suffix(400)), wrote: text)) }
                    claude = nil
                default: break
                }
            }
        }
        return Array(found.suffix(most))
    }

    // MARK: the hand

    /// The job goes to the place the model named, of those it was told of.
    private func hand(_ order: Call.Order) {
        sent = now
        guard let found = told.find(folder: order.folder, session: order.session) else { return lose(order, "There\u{2019}s no such project.") }
        log("hand: \(order.task)  →  \(found.name)\(options.dry ? "  (dry)" : "")")
        island.play(.handoff)
        let backend: CodingBackend
        switch found.to {
        case .after(let id, _):
            guard let owner = owners[id] ?? (id.hasPrefix(App.dry) ? self.backend : nil) else { return lose(order, "The session’s backend isn’t available.") }
            backend = owner
        case .new:
            backend = Taco.codingPreference(environment: environment, defaults: backendDefaults).backend
        }
        if options.dry { return pretend(order, found, backend: backend) }
        guard let coding = codings[backend] else { return lose(order, "\(backend.name) isn\u{2019}t on this Mac.") }
        let brief = Brief(task: order.task, said: order.said, to: found.to)
        Task {
            let result = await Task.detached(operation: { Result { try coding.hand(brief) } }).value
            switch result {
            case .success(let id):
                log("handed over: \(backend.name) \(id)")
                if !began(id) { mine.append(App.short(id)) }
                Mac.began = mine
                owners[id] = backend
                Mac.saveProject(found.to.cwd, for: backend)
                // The session is on the notch before the job stops being a dot of its own.
                await list(backend)
                gone(order, found.name, id, backend: backend)
                if backend != .claude, let row = island.table[id] {
                    if row.phase == .done { finished(id) } else { progress(id) }
                }
                if backend == .dsh { await followDsh(id) }
            case .failure(let error):
                lose(order, "\(error)".trimmingCharacters(in: .whitespacesAndNewlines))
                await list(backend)
            }
        }
    }

    private func gone(_ order: Call.Order, _ name: String, _ session: String, backend: CodingBackend) {
        perform(call.handed(order, session: App.short(session), "用户把单子发出去了，\(backend.name) 在「\(name)」里开始做。它的进度会记给你，用户问起再说；做完了、用户要听的时候，结果会回给你。", at: now))
        // The card says where the job got to, a moment, and closes on it; under the notch the
        // session is then seen to start on the job.
        end(order, .started, backend: backend, for: 1.2)
        if let row = island.table.rows.first(where: { $0.id.hasPrefix(session) }) { island.follow(row.id) }
    }

    /// What a session of taco's is doing is told to the model, a little at a time: it says
    /// nothing of it until it is asked how the job is going.
    private func progress(_ session: String) {
        let short = App.short(session)
        guard call.reports(short), let row = island.table[session], now - (noted[short] ?? -.infinity) > 10 else { return }
        noted[short] = now
        var note = "进度：已经用了 \(row.used) 次工具"
        if let doing = row.doing { note += "，刚才是 \(doing.tool)：\(doing.what.prefix(120))" }
        if let step = row.step { note += "；它自己列的 \(step.of) 步里做完了 \(step.done) 步" }
        log("taco is told: \(note)")
        perform(call.progress(short, note + "。"))
    }

    /// A session taco began asks leave: the model is told what for, so that it knows what the
    /// person is answering, and it is the person's yes or no, not the model's, that answers it.
    private func asked(_ session: String) {
        let short = App.short(session)
        guard call.reports(short), let row = island.table[session], case .asking(let ask) = row.phase else { return }
        perform(call.progress(short, "Claude Code 在等用户同意：\(ask.tool) \(ask.what.prefix(120))。用户说「可以」或「不行」，taco 会照他说的回答，你不用接话；他问起在等什么，再说。"))
    }

    /// A yes or a no said while the notch shows one session asking leave answers it, as Allow or
    /// Deny would.  With two asking it is not known which was meant, and nothing is answered.
    private func answer(said text: String) {
        guard call.order == nil, let yes = Call.answers(text) else { return }
        let asks = island.table.rows.compactMap { row -> Ask? in
            // A question with answers to choose is not answered with a yes.
            if case .asking(let ask) = row.phase, ask.answerable, !ask.chooses { ask } else { nil }
        }
        guard asks.count == 1, let ask = asks.first else { return }
        log("answered by voice: \(yes ? "allow" : "deny") \(ask.tool) \(ask.what.prefix(80))")
        NSHapticFeedbackManager.defaultPerformer.perform(.generic, performanceTime: .now)
        island.play(yes ? .handoff : .failed)
        island.answer(ask, yes ? .yes : .no(nil))
        show()
    }

    /// A job that is done is told to the model the moment it is, and not said: asked how it went,
    /// whenever that is, taco knows.  Tab, or HEAR IT, has it say so now.
    private func finished(_ session: String) {
        let short = App.short(session)
        guard call.reports(short), let row = island.table[session] else { return }
        log("taco is told it is done: \(row.name)")
        // The chime is a call to come and hear it: taco stays up a while for it.
        stirred = now
        perform(call.progress(short, "做完了，用户还没听结果。\((owners[row.id] ?? backend).name) 最后说：\n\(row.said ?? "（它没有留下话。）")\n用户问起这件事，就照这个说。"))
    }

    /// A job that was not handed over is not lost quietly: the notch says why for a while, and
    /// the model does.
    private func lose(_ order: Call.Order, _ why: String) {
        log("not handed over: \(why)")
        island.play(.failed)
        perform(call.handed(order, session: nil, "没发出去：\(why)", at: now))
        end(order, .lost(why), for: 8)
    }

    /// A dry run: a session that is none takes the job, and is done with it a few seconds later.
    private func pretend(_ order: Call.Order, _ found: Places.Found, backend: CodingBackend) {
        pretended += 1
        let id = App.dry + "\(1000 + mine.count)"
        mine.append(id)
        let event = { (kind: Event.Kind, said: String?) in
            Event(kind: kind, session: id, cwd: found.to.cwd, title: String(order.task.prefix(40)), said: said)
        }
        Task {
            // Give the rehearsal the same pause as a real handoff.
            try? await Task.sleep(for: .seconds(3))
            island.change { $0.take(event(.prompt, nil)) }
            gone(order, found.name, id, backend: backend)
            // What a session would do, a second a tool.
            for (tool, what) in [("Read", "core/src/sched/deadline.rs"), ("Grep", "fn deadline"), ("Bash", "cargo test -p cesium-core sched::"), ("Edit", "core/src/sched/deadline.rs"), ("Bash", "cargo test -p cesium-core sched::")] {
                island.change { $0.take(Event(kind: .using, session: id, tool: tool, what: what)) }
                try? await Task.sleep(for: .seconds(1.2))
                island.change { $0.take(Event(kind: .tool, session: id, tool: tool, what: what)) }
                progress(id)
            }
            island.change { $0.take(event(.stopped, "这是一次演练，什么都没有真的交出去。要是交了，这里就是 \(backend.name) 做完以后说的最后一段话。")) }
            pretended -= 1
            show()
        }
    }

    // MARK: what is around it

    /// What an app has to have for a person to paste a key into it, close its window and quit it.
    private static func menu() -> NSMenu {
        let app = NSMenu()
        app.addItem(withTitle: "Quit taco", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        let edit = NSMenu(title: "Edit")
        edit.addItem(withTitle: "Cut", action: #selector(NSText.cut(_:)), keyEquivalent: "x")
        edit.addItem(withTitle: "Copy", action: #selector(NSText.copy(_:)), keyEquivalent: "c")
        edit.addItem(withTitle: "Paste", action: #selector(NSText.paste(_:)), keyEquivalent: "v")
        edit.addItem(withTitle: "Select All", action: #selector(NSText.selectAll(_:)), keyEquivalent: "a")
        let window = NSMenu(title: "Window")
        window.addItem(withTitle: "Close", action: #selector(NSWindow.performClose(_:)), keyEquivalent: "w")
        let main = NSMenu()
        for menu in [app, edit, window] {
            let item = NSMenuItem()
            item.submenu = menu
            main.addItem(item)
        }
        return main
    }

    private func log(_ line: String) {
        Log.write(line)
    }
}

/// Where the microphone goes: the line there is now, when there is one.
final class Uplink: @unchecked Sendable {
    private let lock = NSLock()
    private var socket: (any Party)?
    private var hold = false

    func to(_ socket: (any Party)?) {
        lock.withLock { self.socket = socket }
    }

    /// What the microphone hears is not sent while it is held: it is being said to someone else.
    var held: Bool {
        get { lock.withLock { hold } }
        set { lock.withLock { hold = newValue } }
    }

    func send(_ sound: Data) {
        lock.withLock { hold ? nil : socket }?.send(sound)
    }
}

/// What is said to taco is made into words on this Mac for a far end that does not say what it heard.
extension Listener: Words {}
