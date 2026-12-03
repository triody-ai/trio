import AppKit
import Combine
import Ear
import Face
import Hand
import Hooks
import Moss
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
    private let setup = Setup()
    private lazy var window = Window(setup: setup)
    private var notch: Notch?
    private let keys = Keys()

    private var door: Door?
    private var claude: Claude?
    /// taco as Claude Code is given it: the marketplace it installs from, and the plugin in it.
    private var plugin: (market: String, dir: String)?
    /// The folders Claude Code has worked in, and the places a job can go as the model was last
    /// told of them: what it names is looked for there.
    private var folders: [String] = []
    private var told = Places()
    /// The sessions taco began, by the short ids Claude Code gave them: the notch is of these.
    private var mine = Mac.began
    /// Claude Code was asked what there is, or is not there to ask: until then no line is
    /// dialled, for the model would be told there is nowhere a job can go.
    private var surveyed = false

    private var key: String?
    /// A person turned taco off; the Mac is asleep; its screen is locked.
    private var off = false
    private var slept = false
    private var locked = false
    /// MOSS-Live does not take the key; the microphone would not start.
    private var barred = false
    private var broken = false
    /// The line, while there is one: what hears and speaks, where it goes, and who keeps dialling it.
    private var audio: Audio?
    private let uplink = Uplink()
    private var socket: Socket?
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
    private var telling: (session: String, since: Double)?
    /// The session whose stopping was last sounded: it is sounded when Tab can hear it, once.
    private var chimed: String?
    /// taco was asked to tell, and has not been heard to begin yet.
    private var asked: Double?
    /// Since when a tape's run has had nothing going on.
    private var quiet: Double?
    private var turned: Bool?
    private var greeted = false
    private var staging: AnyCancellable?

    private var now: Double { ProcessInfo.processInfo.systemUptime }

    init(_ options: Options) {
        self.options = options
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
        island.silent = options.mute || Mac[.quiet]
        island.turn = { [weak self] in self?.turn($0) }
        island.decide = { [weak self] in self?.decide($0) }
        island.open = { [weak self] in self?.open($0) }
        island.hear = { [weak self] in self?.hear($0) }
        keys.tab = { [weak self] in self?.tab() }
        keys.esc = { [weak self] in self?.esc() }
        island.home = { [weak self] in self?.window.show() }
        island.quit = { NSApp.terminate(nil) }
        (setup.version, setup.sounds, setup.login) = (Mac.version, !Mac[.quiet], Mac.login)
        setup.wish = { [weak self] in self?.grant($0) }

        notch = Notch(island: island)
        notch?.show()
        sessions()
        hear()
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
        setup.login = Mac.login
        settle()
    }

    func applicationWillTerminate(_ notification: Notification) {
        drop()
        door?.close()
    }

    // MARK: the sessions

    private func sessions() {
        do {
            let door = try Door()
            self.door = door
            island.answer = { [island] ask, yes in
                door.answer(ask.id, yes ? .allow : .deny("denied from taco"))
                island.change { $0.answered(ask.id) }
            }
            Task {
                for await event in door.events {
                    // What a session taco did not begin asks, it asks where it is.
                    guard began(event.session) else {
                        if event.kind == .asked { door.answer(event.id, nil) }
                        continue
                    }
                    island.change { door.take(event, into: &$0) }
                    if event.kind == .tool { progress(event.session) }
                    tell()
                }
            }
            plugin = try App.plugin()
        } catch {
            log("hooks: \(error)")
        }
        setup.standing[.claude] = .asking
        Task {
            // Finding Claude Code asks the shell for its PATH, and whether it has taco asks Claude Code.
            guard let found = await Task.detached(operation: { Claude() }).value else {
                setup.standing[.claude] = .absent
                surveyed = true
                settle()
                return log("there is no claude: the notch shows no sessions")
            }
            let connected = await Task.detached(operation: { found.connected() }).value
            var claude = found
            // A session taco begins is given the plugin only while Claude Code has it for none.
            claude.plugin = connected ? nil : plugin?.dir
            self.claude = claude
            setup.standing[.claude] = connected ? .met : .unmet
            // The sessions change by the second, and where Claude Code has worked by the hour.
            for round in 0... {
                if round % 40 == 0 { folders = await Task.detached(operation: { found.folders() }).value }
                await list()
                try? await Task.sleep(for: .seconds(3))
            }
        }
    }

    /// A person clicked a session: they are taken to it.  One in the background is opened in a
    /// terminal; one a person has open is where its process is, and the app that has it is brought
    /// forward, with its tab where the app is a terminal; one nothing runs is gone on with in a
    /// terminal.
    private func open(_ row: Row) {
        guard let claude else { return }
        if row.kind == .interactive, let pid = row.pid, let home = Mac.home(of: pid) {
            log("open: \(row.name)  →  \(home.app.localizedName ?? "its app")")
            return Mac.show(home)
        }
        let command = row.kind == .background ? "attach \(row.id.prefix(8))" : "--resume \(row.id)"
        log("open: \(row.name)  →  claude \(command)")
        let file = NSTemporaryDirectory() + "taco-open.command"
        let script = "#!/bin/sh\ncd '\(row.cwd)' && exec '\(claude.executable.path)' \(command)\n"
        try? script.write(toFile: file, atomically: true, encoding: .utf8)
        chmod(file, 0o755)
        NSWorkspace.shared.open(URL(fileURLWithPath: file))
    }

    /// taco as Claude Code is given it, written beside the socket its hooks find taco at, with the
    /// bridge that is beside this program.
    static func plugin() throws -> (market: String, dir: String) {
        let market = (Wire.path as NSString).deletingLastPathComponent + "/plugin"
        let bridge = (Bundle.main.executableURL ?? URL(fileURLWithPath: CommandLine.arguments[0])).deletingLastPathComponent().appendingPathComponent("taco-hook")
        return (market, try Plugin.write(at: market, bridge: bridge.path, version: Mac.version))
    }

    private func list() async {
        guard let claude else { return }
        if let rows = await Task.detached(operation: { try? claude.rows() }).value {
            // A session that is none, of a dry run, is in no listing.
            let pretended = island.table.rows.filter { $0.id.hasPrefix(App.dry) }
            island.change { $0.seed(rows.filter { began($0.id) } + pretended) }
        }
        tell()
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
        let places = Places(sessions: island.table.rows, folders: (options.dir.map { [$0] } ?? []) + folders, usual: Mac.usual)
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
            key = await Task.detached(operation: { Mac.key() }).value
            setup.standing[.voice] = key == nil ? .unmet : .met
            settle()
        }
        Timer.scheduledTimer(withTimeInterval: 0.08, repeats: true) { [weak self] _ in
            MainActor.assumeIsolated { self?.tick() }
        }
        staging = setup.$stage.dropFirst().sink { [weak self] _ in
            DispatchQueue.main.async { MainActor.assumeIsolated { self?.settle() } }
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

    /// Why there is to be no line now; nil when there is to be one.
    private var silence: Silence? {
        if off || slept || locked { return .off }
        // The first run opens the line at its last stage, when everything was said and agreed to.
        if let stage = setup.stage, stage != .ready { return .off }
        if key == nil { return .unset }
        if setup.standing[.microphone] != .met || broken { return .deaf }
        if barred { return .barred }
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
        if silence == nil, dialling == nil, let key { raise(key) }
        if silence != nil, dialling != nil { drop() }
        show()
    }

    private func raise(_ key: String) {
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
        dialling = Task { [weak self] in await self?.converse(key) }
    }

    private func drop() {
        dialling?.cancel()
        dialling = nil
        uplink.to(nil)
        socket?.close()
        socket = nil
        audio?.hush()
        audio?.stop()
        audio = nil
        call = Call(knows: told.told)
    }

    /// The line, dialled again whenever it closes: MOSS-Live keeps one an hour at most.
    private func converse(_ key: String) async {
        let write: @Sendable (String) -> Void = { FileHandle.standardError.write(Data(($0 + "\n").utf8)) }
        while !Task.isCancelled {
            let socket = Socket(key: key, log: options.verbose ? write : nil)
            self.socket = socket
            call = Call(knows: told.told)
            perform(call.dial())
            for await heard in socket.heard {
                // A line that was dropped belongs to nobody: what it still says is not listened to.
                guard !Task.isCancelled else { return }
                let was = call.open
                perform(call.take(heard, at: now))
                if call.open, !was {
                    uplink.to(socket)
                    log("the line is open")
                    // A microphone that opens by itself, when the Mac starts, says so.
                    if !greeted, setup.stage == nil { announce(true) }
                    greeted = true
                }
                note(heard)
                check()
                show()
            }
            guard !Task.isCancelled else { return }
            uplink.to(nil)
            self.socket = nil
            audio?.hush()
            let opened = call.open
            call = Call(knows: told.told)
            if socket.barred, !opened {
                log("MOSS-Live does not take the key")
                barred = true
                setup.standing[.voice] = .refused("MOSS-Live doesn\u{2019}t take this key.")
                return settle()
            }
            show()
            try? await Task.sleep(for: .seconds(3))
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
        case .refused(let why): log("MOSS-Live: \(why)")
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
        perform(call.drop(saying: named.isEmpty ? "没发出去：Claude Code 还没有在哪个项目里干过活。" : "没发出去：项目表里没有「\(named)」。", at: now))
        end(order, .lost(named.isEmpty ? "Claude Code hasn\u{2019}t worked in any project yet." : "There\u{2019}s no project called \u{201C}\(named)\u{201D} that Claude Code has worked in."), for: 8)
    }

    private func tick() {
        perform(call.tick(at: now))
        place()
        spoken()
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
        (line.talking, line.heard, line.said) = (call.talking, call.heard, call.said)
        (line.turned, line.place) = (turned, setup.place)
        line.order = call.order.map { face($0, fate) } ?? ended
        line.telling = telling?.session
        line.amend = call.amend
        line.hears = Set(island.table.rows.filter { call.reports(App.short($0.id)) }.map(\.id))
        // The two keys are taco's for as long as the notch offers something, wherever the
        // keyboard is typing, and for no longer.
        let tab = Scene(rows: island.table.rows, line: line, hovering: island.hovering, fresh: island.fresh).tab
        keys.arm(tab != nil)
        line.keyed = keys.armed
        // A session taco can tell of is sounded when, and only when, Tab can ask it to.
        if case .hear(let session)? = tab, session != chimed {
            chimed = session
            island.play(.done)
        }
        if line.talking, let audio {
            let you = tape.map { $0.speaking ? 0.7 : 0 } ?? audio.you
            (line.you, line.taco) = ((you * 10).rounded() / 10, (audio.taco * 10).rounded() / 10)
        }
        // The window lists taco's jobs, the last begun first.
        let jobs = island.table.rows.sorted { (mine.lastIndex(of: App.short($0.id)) ?? -1) > (mine.lastIndex(of: App.short($1.id)) ?? -1) }
        if jobs != setup.jobs { setup.jobs = jobs }
        if line != island.line {
            if line.talking, !island.line.talking { island.play(.pickup) }
            island.line = line
        }

        var voice = meter.map { Voice.you(($0.you * 10).rounded() / 10) } ?? island.scene.voice
        // The first run has no line until its end, and is not off for that.
        if setup.stage != nil, voice == .off { voice = .listening }
        if voice != setup.voice { setup.voice = voice }
        if line.silence != setup.silence { setup.silence = line.silence }
        if setup.stage == .ready, line.talking, !setup.heard { setup.heard = true }
    }

    /// The order as the notch shows it: where it goes, as a person would say it.
    private func face(_ order: Call.Order, _ fate: Fate, session: String? = nil) -> Face.Order {
        let found = told.find(folder: order.folder, session: order.session)
        return Face.Order(task: order.task, project: found?.project ?? order.folder, session: session ?? found?.session, fate: fate)
    }

    private var fate: Fate {
        guard call.wait(at: now) == .going else { return .offered }
        // The key is down for an instant, and then the job is a dot among the sessions.
        return (sent.map { now - $0 < 0.2 } ?? false) ? .sent : .going
    }

    /// What came of a job is shown for a while after the call has let go of it.
    private func end(_ order: Call.Order, _ fate: Fate, session: String? = nil, for seconds: Double) {
        let shown = face(order, fate, session: session)
        ended = shown
        show()
        Task {
            try? await Task.sleep(for: .seconds(seconds))
            if ended == shown { ended = nil }
            show()
        }
    }

    // MARK: what a person does

    /// A person turned taco on, or off.  One that cannot hear is not on for being turned on: its
    /// window says what it lacks.
    private func turn(_ on: Bool) {
        guard setup.stage == nil else { return window.show() }
        (off, broken) = (!on, false)
        Mac[.off] = off
        NSHapticFeedbackManager.defaultPerformer.perform(.levelChange, performanceTime: .now)
        settle()
        if on, let silence, silence != .dialling { return window.show() }
        greeted = true
        log(on ? "turned on" : "turned off")
        island.play(on ? .on : .off)
        announce(on)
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
    /// the session that stopped.
    private func tab() {
        switch island.scene.tab {
        case .send: decide(true)
        case .hear(let id): island.table[id].map(hear)
        case nil: break
        }
    }

    /// The Esc key, in the same while: what the notch offers is put away.
    private func esc() {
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
        perform(call.report(App.short(row.id), "\u{300C}\(row.name)\u{300D}做完了。Claude Code 最后说：\n\(row.said ?? "（它没有留下话。）")", at: now))
        // The key is answered at once, by the notch: taco's voice takes a moment more.
        island.play(.pickup)
        (telling, asked) = ((row.id, now), now)
        show()
    }

    /// The row that was asked about stays, saying so, until taco's voice takes its place.
    private func spoken() {
        guard let (session, since) = telling, call.talking || now - since > 6 else { return }
        telling = nil
        island.dismiss()
        island.change { $0.seen(session) }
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
            Task {
                switch await Socket.takes(typed) {
                case true?:
                    do {
                        try await Task.detached(operation: { try Mac.keep(typed) }).value
                        (key, barred) = (typed, false)
                        setup.standing[.voice] = .met
                        if setup.stage == .voice { setup.next() }
                    } catch {
                        setup.standing[.voice] = .refused("The keychain would not keep the key: \(error).")
                    }
                case false?:
                    setup.standing[.voice] = .refused("MOSS-Live doesn\u{2019}t take this key.")
                case nil:
                    setup.standing[.voice] = .refused("MOSS-Live can\u{2019}t be reached. Check your connection, then try again.")
                }
                settle()
            }
        case .forget:
            Mac.forget()
            (key, barred) = (nil, false)
            setup.standing[.voice] = .unmet
            settle()
        case .claude(let on):
            guard let claude, let plugin else { return }
            setup.standing[.claude] = .asking
            Task {
                let result = await Task.detached(operation: {
                    Result { on ? try claude.connect(marketplace: plugin.market) : try claude.disconnect() }
                }).value
                switch result {
                case .success:
                    self.claude?.plugin = on ? nil : plugin.dir
                    setup.standing[.claude] = on ? .met : .unmet
                    if on, setup.stage == .claude { setup.next() }
                case .failure(let error):
                    log("claude: \(error)")
                    setup.standing[.claude] = .refused("Claude Code said no: \(error)")
                }
            }
        case .login(let on):
            Mac.login(on)
            setup.login = Mac.login
        case .turn(let on):
            turn(on)
        case .sounds(let on):
            Mac[.quiet] = !on
            (setup.sounds, island.silent) = (on, options.mute || !on)
        case .site(let site):
            NSWorkspace.shared.open(site.url)
        case .welcomed:
            Mac[.welcomed] = true
            window.close()
            setup.stage = nil
        case .open(let row):
            open(row)
        case .usual(let folder):
            Mac.usual = folder
            tell()
        case .log:
            NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: Log.path)])
        case .quit:
            NSApp.terminate(nil)
        }
    }

    // MARK: the hand

    /// The job goes to the place the model named, of those it was told of.
    private func hand(_ order: Call.Order) {
        sent = now
        guard let found = told.find(folder: order.folder, session: order.session) else { return lose(order, "There\u{2019}s no such project.") }
        log("hand: \(order.task)  →  \(found.name)\(options.dry ? "  (dry)" : "")")
        island.play(.handoff)
        if options.dry { return pretend(order, found) }
        guard let claude else { return lose(order, "Claude Code isn\u{2019}t on this Mac.") }
        let brief = Brief(task: order.task, said: order.said, to: found.to)
        Task {
            let result = await Task.detached(operation: { Result { try claude.hand(brief) } }).value
            switch result {
            case .success(let id):
                log("handed over: claude attach \(id)")
                mine.append(id)
                (Mac.began, Mac.usual) = (mine, found.to.cwd)
                // The session is on the notch before the job stops being a dot of its own.
                await list()
                gone(order, found.name, id)
            case .failure(let error):
                lose(order, "\(error)".trimmingCharacters(in: .whitespacesAndNewlines))
                await list()
            }
        }
    }

    private func gone(_ order: Call.Order, _ name: String, _ session: String) {
        perform(call.handed(order, session: session, "用户把单子发出去了，Claude Code 在「\(name)」里开始做。它的进度会记给你，用户问起再说；做完了、用户要听的时候，结果会回给你。", at: now))
        // The card says where the job got to, a moment, and closes on it; under the notch the
        // session is then seen to start on the job.
        end(order, .started, for: 1.2)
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

    /// A job that was not handed over is not lost quietly: the notch says why for a while, and
    /// the model does.
    private func lose(_ order: Call.Order, _ why: String) {
        log("not handed over: \(why)")
        island.play(.failed)
        perform(call.handed(order, session: nil, "没发出去：\(why)", at: now))
        end(order, .lost(why), for: 8)
    }

    /// A dry run: a session that is none takes the job, and is done with it a few seconds later.
    private func pretend(_ order: Call.Order, _ found: Places.Found) {
        pretended += 1
        let id = App.dry + "\(1000 + mine.count)"
        mine.append(id)
        let event = { (kind: Event.Kind, said: String?) in
            Event(kind: kind, session: id, cwd: found.to.cwd, title: String(order.task.prefix(40)), said: said)
        }
        Task {
            // As long as Claude Code takes to begin a session, about.
            try? await Task.sleep(for: .seconds(3))
            island.change { $0.take(event(.prompt, nil)) }
            gone(order, found.name, id)
            // What a session would do, a second a tool.
            for (tool, what) in [("Read", "core/src/sched/deadline.rs"), ("Grep", "fn deadline"), ("Bash", "cargo test -p cesium-core sched::"), ("Edit", "core/src/sched/deadline.rs"), ("Bash", "cargo test -p cesium-core sched::")] {
                island.change { $0.take(Event(kind: .using, session: id, tool: tool, what: what)) }
                try? await Task.sleep(for: .seconds(1.2))
                island.change { $0.take(Event(kind: .tool, session: id, tool: tool, what: what)) }
                progress(id)
            }
            island.change { $0.take(event(.stopped, "这是一次演练，什么都没有真的交出去。要是交了，这里就是 Claude Code 做完以后说的最后一段话。")) }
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
    private var socket: Socket?

    func to(_ socket: Socket?) {
        lock.withLock { self.socket = socket }
    }

    func send(_ sound: Data) {
        lock.withLock { socket }?.send(sound)
    }
}
