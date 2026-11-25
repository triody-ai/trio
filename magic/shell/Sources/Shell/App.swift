import AVFoundation
import AppKit
import SwiftUI

/// The shell: the Mac's body, held out to the kernel.
///
/// It starts the kernel, does what the kernel asks of the body (open the microphone, play this, show that
/// on the island), and tells it what the body met (a key, a frame, a stream that closed).  It decides
/// nothing about what a key means or whom a call goes to: that is the plugins'.
public final class Shell: NSObject, NSApplicationDelegate, NSWindowDelegate {
    let audio = Audio()
    let screen = Screen()
    let selection = Selection()
    let keys = Keys()
    let island: IslandModel
    let glow: GlowModel
    let home: HomeModel
    var kernel: Kernel!

    private var ports: [UInt32: String] = [:]  // the streams open, and the part each is of
    private var islandPanel: IslandPanel?
    private var glowPanel: GlowPanel?
    private(set) var window: NSWindow?
    private var item: NSStatusItem?
    private var watching: Timer?
    private var selftest: Selftest?
    /// Whether the body is made up: a self-test's microphone that hums and speaker that counts.
    private var fake: Bool { selftest.map { !$0.real } ?? false }

    public override init() {
        island = IslandModel(levels: audio.levels)
        glow = GlowModel(levels: audio.levels)
        home = HomeModel(levels: audio.levels)
        super.init()
    }

    @MainActor
    public static func main() {
        let arguments = CommandLine.arguments
        if let at = arguments.firstIndex(of: "--snapshot"), arguments.count > at + 1 {
            return Pictures.write(to: URL(fileURLWithPath: arguments[at + 1]))
        }
        if arguments.contains("--permissions") {
            // What the Mac allows this app, said and done: for finding out why a call cannot hear.
            let microphone = ["not asked yet", "restricted", "denied", "allowed"][AVCaptureDevice.authorizationStatus(for: .audio).rawValue]
            let permissions = Permissions()
            print("microphone: \(microphone)\naccessibility: \(permissions.accessibility)\nscreen recording: \(permissions.screen)")
            return
        }
        if arguments.contains("--secrets") {
            // Which secrets the keychain gives this app back, by name and by nothing else: for finding out why
            // a key that was saved is asked for again.
            let kept = Keychain.all()
            print(kept.isEmpty ? "no secret is read back" : kept.keys.sorted().map { "\($0): read back, \(kept[$0]!.count) characters" }.joined(separator: "\n"))
            return
        }
        if arguments.contains("--keytest") {
            // The tap on the keyboard, tried without typing anything anywhere: fn with F19, a key this Mac's
            // keyboard has not got and nothing listens for, is sent as a keyboard would send it, and is to be
            // taken here and go no further.
            Keys.letters[80] = "f19"
            let keys = Keys()
            var took = 0
            keys.wanted = ["fn+f19"]
            keys.tapped = { key in if key == "fn+f19" { took += 1 } }
            keys.start()
            var passed = 0
            // Whatever gets past the tap is seen here, after it.
            let after = NSEvent.addGlobalMonitorForEvents(matching: .keyDown) { event in if event.keyCode == 80 { passed += 1 } }
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.3) {
                for flags in [CGEventFlags.maskSecondaryFn, []] {  // with fn, and once without: that one is not a feature's
                    for down in [true, false] {
                        let event = CGEvent(keyboardEventSource: nil, virtualKey: 80, keyDown: down)
                        event?.flags = flags
                        event?.post(tap: .cghidEventTap)
                    }
                }
            }
            DispatchQueue.main.asyncAfter(deadline: .now() + 1.2) {
                print("keyboard tapped: \(keys.taken); fn+F19 taken \(took) time(s); keys that went past: \(passed) (1 is right: the one without fn)")
                _ = after
                exit(keys.taken && took == 1 && passed == 1 ? 0 : 1)
            }
            return NSApplication.shared.run()
        }
        if arguments.contains("--screentest") {
            // The real screen as video for three seconds, with nothing else: what the encoder gave, said.  No
            // frame of it leaves this process.
            let screen = Screen()
            var frames: [Data] = []
            let lock = NSLock()
            let asked = Clock.now()
            var first = 0.0
            screen.send = { _, _, frame in
                lock.withLock {
                    if frames.isEmpty { first = Clock.now() - asked }
                    frames.append(frame)
                }
            }
            screen.closed = { _, reason in print("the screen closed: \(reason ?? "no reason")") }
            screen.open(1, video: true)
            DispatchQueue.main.asyncAfter(deadline: .now() + 3.2) {
                screen.close()
                let units = { (frame: Data) in frame.count > 4 ? frame[frame.startIndex + 4] & 0x1f : 0 }
                let sizes = frames.map { "\($0.count)" }.joined(separator: " ")
                print("the first frame \(Int(first * 1000)) ms after it was asked for")
                print("\(frames.count) frames in three seconds; the first begins with unit \(frames.first.map(units) ?? 0) (7 is a parameter set); bytes: \(sizes)")
                exit(frames.count >= 4 && frames.first.map(units) == 7 ? 0 : 1)
            }
            return NSApplication.shared.run()
        }
        if arguments.contains("--devicetest") {
            // The real microphone and the real speaker for three seconds, with nothing else: what the engine
            // gives, said.  The tone it plays is very quiet.
            let audio = Audio()
            var chunks = 0
            var loudest: Float = 0
            audio.send = { _, _, pcm in
                chunks += 1
                loudest = max(loudest, Audio.level(pcm))
            }
            audio.closed = { stream, reason in print("stream \(stream) closed: \(reason ?? "no reason")") }
            audio.openMic(1)
            audio.openSpeaker(2)
            var phase = 0.0
            var played = 0
            Timer.scheduledTimer(withTimeInterval: 0.02, repeats: true) { _ in
                var pcm = Data(capacity: 960)
                for _ in 0..<480 {
                    withUnsafeBytes(of: Int16(300 * sin(phase)).littleEndian) { pcm.append(contentsOf: $0) }
                    phase += 2 * .pi * 440 / 24_000
                }
                audio.play(2, pcm)
                played += 1
            }
            DispatchQueue.main.asyncAfter(deadline: .now() + 3) {
                print("microphone: \(chunks) chunks in 3 s (150 is all of them), loudest \(loudest)")
                print("speaker: \(played) pieces given, level played \(audio.levels.voice)")
                exit(0)
            }
            return RunLoop.main.run()
        }
        let app = NSApplication.shared
        let shell = Shell()
        if arguments.contains("--preview") {
            // The window alone, with nothing behind it, to be looked at: its number is said, for
            // whoever takes its picture.
            shell.home.plugins = Pictures.sample().plugins
            shell.home.permissions = Pictures.sample().permissions
            if let at = arguments.firstIndex(of: "--preview"), arguments.count > at + 1 { shell.home.page = arguments[at + 1] }
            app.setActivationPolicy(.accessory)
            shell.showHome(activate: false)
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.8) {
                let frame = shell.window?.frame ?? .zero
                let top = (NSScreen.screens.first?.frame.maxY ?? 0) - frame.maxY
                let rect = "\(Int(frame.minX)),\(Int(top)),\(Int(frame.width)),\(Int(frame.height))"
                FileHandle.standardError.write(Data("window \(shell.window?.windowNumber ?? 0) \(rect)\n".utf8))
            }
            return app.run()
        }
        if let at = arguments.firstIndex(of: "--selftest"), arguments.count > at + 1 {
            let feature = arguments.count > at + 2 && !arguments[at + 2].hasPrefix("--") ? arguments[at + 2] : "talk"
            let voice = arguments.firstIndex(of: "--voice").flatMap { try? Data(contentsOf: URL(fileURLWithPath: arguments[$0 + 1])) }
            shell.selftest = Selftest(server: arguments[at + 1], feature: feature, voice: voice)
            // `--with transcribe=scribe,speak=flash`: which model each ability is had from, when it is not the first that could.
            if let turns = arguments.firstIndex(of: "--turns"), arguments.count > turns + 1 { shell.selftest?.turns = Int(arguments[turns + 1]) ?? 1 }
            // `--wait 3`: seconds of quiet before the question, as when somebody presses the key and then thinks.
            if let wait = arguments.firstIndex(of: "--wait"), arguments.count > wait + 1 { shell.selftest?.wait(Double(arguments[wait + 1]) ?? 0) }
            if let with = arguments.firstIndex(of: "--with"), arguments.count > with + 1 {
                shell.selftest?.with = arguments[with + 1].split(separator: ",").map { $0.split(separator: "=").map(String.init) }.filter { $0.count == 2 }
            }
        }
        if let at = arguments.firstIndex(of: "--calltest"), arguments.count > at + 1 {
            // `--calltest URL screen-talk`: the Mac's own screen as well, to a server that is to be a stand-in on
            // this Mac, since what is shown is whatever is on the screen.
            let feature = arguments.count > at + 2 && !arguments[at + 2].hasPrefix("--") ? arguments[at + 2] : "talk"
            shell.selftest = Selftest(server: arguments[at + 1], feature: feature, real: true)
        }
        app.delegate = shell
        app.setActivationPolicy(.accessory)
        app.run()
    }

    public func applicationDidFinishLaunching(_ notification: Notification) {
        let folder = selftest?.home
            ?? FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0].appendingPathComponent("cesium-magic")
        home.home = folder
        // What the kernel says of itself is kept beside its config; a self-test's is said aloud instead.
        kernel = Kernel(node: Shell.node(), main: Shell.kernelMain(), home: folder, log: selftest == nil ? folder.appendingPathComponent("kernel.log") : nil)
        kernel.onMessage = { [weak self] in self?.handle($0) }
        kernel.onChunk = { [weak self] stream, _, data in
            guard let self, self.ports[stream] == "speaker" else { return }
            self.selftest?.heard += data.count
            if !self.fake { self.audio.play(stream, data) }
        }
        kernel.onState = { [weak self] trouble in self?.home.trouble = trouble }

        let send: (UInt32, Double, Data) -> Void = { [weak self] stream, at, data in
            self?.selftest?.gave(stream, data)
            self?.kernel.send(stream: stream, at: at, data: data)
        }
        let closed: (UInt32, String?) -> Void = { [weak self] stream, reason in
            DispatchQueue.main.async {
                guard let self, self.ports.removeValue(forKey: stream) != nil else { return }
                var message: Message = ["op": "close", "stream": Int(stream)]
                if let reason { message["reason"] = reason }
                self.kernel.send(message)
            }
        }
        (audio.send, audio.closed) = (send, closed)
        (screen.send, screen.closed) = (send, closed)
        (selection.send, selection.closed) = (send, closed)
        keys.tapped = { [weak self] key in self?.kernel.send(["op": "key", "key": key]) }
        island.end = { [weak self] in self?.kernel.send(["op": "key", "key": "escape"]) }
        island.press = { [weak self] key in self?.kernel.send(["op": "key", "key": key]) }
        island.settings = { [weak self] in self?.openHome() }
        home.talk = { [weak self] in self?.talk() }
        home.end = island.end
        home.send = { [weak self] in self?.kernel.send($0) }
        home.secret = { [weak self] name, value in
            Keychain.set(name, value)
            self?.kernel.send(["op": "secret", "name": name, "value": value])
        }

        kernel.start()
        if let selftest { return selftest.begin(self) }
        keys.start()
        islandPanel = IslandPanel(model: island)
        glowPanel = GlowPanel(model: glow)
        menu()
        keyboard()
        // Opened, it shows itself: Home says whether it is ready, and what to do when it is not.
        openHome()
    }

    /// Opened again while it runs (from Finder, from Spotlight): Home comes to the front.
    public func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows: Bool) -> Bool {
        openHome()
        return false
    }

    public func applicationWillTerminate(_ notification: Notification) {
        kernel?.stop()
    }

    // MARK: what the kernel says

    func handle(_ message: Message) {
        let stream = (message["stream"] as? Int).map(UInt32.init)
        switch message["op"] as? String {
        case "ready":
            // A self-test has no keys of its owner's, unless it is one that is told to use them.
            kernel.send(["op": "hello", "now": Clock.now(), "secrets": selftest.map(\.keys) ?? true ? Keychain.all() : [:]])
        case "open":
            guard let stream, let port = message["port"] as? String else { return }
            ports[stream] = port
            selftest?.opened(port, stream)
            let video = message["kind"] as? String == "video"
            if fake { return selftest!.open(port, stream, video: video, self) }
            switch port {
            case "mic": audio.openMic(stream)
            case "speaker": audio.openSpeaker(stream)
            case "screen": screen.open(stream, video: video)
            case "selection": selection.open(stream)
            default: kernel.send(["op": "close", "stream": Int(stream), "reason": "This Mac has no \(port)"])
            }
        case "close":
            guard let stream, let port = ports.removeValue(forKey: stream), !fake else { return }
            switch port {
            case "mic": audio.closeMic()
            case "speaker": audio.closeSpeaker()
            case "screen": screen.close()
            case "selection": selection.close()
            default: break
            }
        case "truncate":
            if let stream, !fake { audio.truncate(stream) }
        case "activity":
            guard let id = message["id"] as? Int, let state = (message["state"] as? String).flatMap(Activity.State.init) else { return }
            let activity = Activity(
                id: id, state: state, reason: message["reason"] as? String, label: message["label"] as? String,
                sees: message["sees"] != nil, thinking: message["thinking"] as? Bool ?? false)
            island.tell(activity)
            let presence: Double = island.activity == nil ? 0 : island.activity?.state == .live ? 1 : 0.5
            glowPanel?.follow(presence)
            keys.escapes = island.activity != nil
            home.call = island.activity
            glance()
            selftest?.told(activity, self)
        case "state":
            let status = message["status"] as? Message ?? [:]
            home.plugins = (message["plugins"] as? [Message] ?? []).map { PluginRow($0, status: status) }
            glance()
            selftest?.listed(home.plugins, self)
        default:
            break
        }
    }

    // MARK: the menu and the window

    private func menu() {
        let item = NSStatusBar.system.statusItem(withLength: NSStatusItem.squareLength)
        item.button?.image = NSImage(systemSymbolName: "sparkle", accessibilityDescription: "cesium-magic")
        let menu = NSMenu()
        menu.addItem(withTitle: "Talk", action: #selector(talk), keyEquivalent: "").target = self
        menu.addItem(.separator())
        menu.addItem(withTitle: "Open cesium-magic", action: #selector(openHome), keyEquivalent: ",").target = self
        menu.addItem(withTitle: "Quit cesium-magic", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        item.menu = menu
        self.item = item
    }

    /// An app with no menu bar still has a menu, or its windows have no keyboard: Paste is a menu's doing, and
    /// a key that cannot be pasted is a key typed by hand.
    private func keyboard() {
        let main = NSMenu()
        let app = NSMenu()
        app.addItem(withTitle: "Quit cesium-magic", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        let edit = NSMenu(title: "Edit")
        edit.addItem(withTitle: "Undo", action: Selector(("undo:")), keyEquivalent: "z")
        edit.addItem(withTitle: "Redo", action: Selector(("redo:")), keyEquivalent: "Z")
        edit.addItem(.separator())
        edit.addItem(withTitle: "Cut", action: #selector(NSText.cut(_:)), keyEquivalent: "x")
        edit.addItem(withTitle: "Copy", action: #selector(NSText.copy(_:)), keyEquivalent: "c")
        edit.addItem(withTitle: "Paste", action: #selector(NSText.paste(_:)), keyEquivalent: "v")
        edit.addItem(withTitle: "Select All", action: #selector(NSText.selectAll(_:)), keyEquivalent: "a")
        let window = NSMenu(title: "Window")
        window.addItem(withTitle: "Minimize", action: #selector(NSWindow.performMiniaturize(_:)), keyEquivalent: "m")
        window.addItem(withTitle: "Close", action: #selector(NSWindow.performClose(_:)), keyEquivalent: "w")
        for menu in [app, edit, window] {
            let item = NSMenuItem()
            item.submenu = menu
            main.addItem(item)
        }
        NSApp.mainMenu = main
    }

    /// What Home knows, as the island says it between calls; and the keys its features have, for the shell to take.
    private func glance() {
        var glance = Glance()
        let standing = home.standing
        glance.actions = home.features.filter(\.ready).map { Glance.Action(id: $0.row.id, title: $0.row.title, icon: $0.row.icon, key: $0.key) }
        glance.headline = glance.actions.isEmpty ? standing.headline : "Ready"
        glance.detail = standing.short
        glance.brief = home.plugins.lazy.compactMap(\.brief).first
        island.glance = glance
        keys.wanted = home.keys
    }

    /// What the key does, for a hand that is on the pointer: the key of the first feature that has one.
    @objc func talk() {
        kernel.send(["op": "key", "key": home.key])
    }

    @objc func openHome() {
        showHome(activate: true)
    }

    func showHome(activate: Bool) {
        if window == nil {
            // A window as any other is (its buttons, its edges to resize by, its bar to move it by), with the
            // bar showing nothing: the content runs under it to the edges, and is glass.
            let window = NSWindow(
                contentRect: CGRect(origin: .zero, size: HomeView.size),
                styleMask: [.titled, .closable, .miniaturizable, .resizable, .fullSizeContentView], backing: .buffered, defer: false)
            window.title = "cesium-magic"
            window.titleVisibility = .hidden
            window.titlebarAppearsTransparent = true
            // A bar the height of a toolbar: the buttons sit lower and further in, clear of the pane's corner.
            window.toolbar = NSToolbar()
            window.toolbarStyle = .unified
            window.isMovableByWindowBackground = true
            window.isOpaque = false
            window.backgroundColor = .clear
            let host = NSHostingView(rootView: HomeView(model: home))
            host.sizingOptions = []  // the window says how large it is, not its content
            window.contentView = host
            window.contentMinSize = HomeView.least
            window.setContentSize(HomeView.size)
            window.isReleasedWhenClosed = false
            window.delegate = self
            self.window = window
        }
        // In the middle of the screen the pointer is on, each time it is opened afresh.
        if let window, !window.isVisible {
            let screen = NSScreen.screens.first { $0.frame.contains(NSEvent.mouseLocation) } ?? NSScreen.main
            if let visible = screen?.visibleFrame {
                window.setFrame(
                    CGRect(x: visible.midX - HomeView.size.width / 2, y: visible.midY - HomeView.size.height / 2,
                           width: HomeView.size.width, height: HomeView.size.height), display: true)
            }
        }
        if activate {
            // With its window up it is an app like any other: in the Dock, in the switcher, with its menus.
            NSApp.setActivationPolicy(.regular)
            NSApp.activate(ignoringOtherApps: true)
            window?.makeKeyAndOrderFront(nil)
        } else {
            window?.orderFrontRegardless()
        }
        // What the Mac allows changes in another app; while the window is up it is looked at again.
        watching?.invalidate()
        watching = Timer.scheduledTimer(withTimeInterval: 1, repeats: true) { [weak self] _ in
            guard let self, self.kernel != nil else { return }
            let now = Permissions()
            if now.accessibility && !self.home.permissions.accessibility { self.keys.start() }
            if now != self.home.permissions {
                self.home.permissions = now
                self.glance()
            }
        }
    }

    public func windowWillClose(_ notification: Notification) {
        NSApp.setActivationPolicy(.accessory)  // and without it, it is the island and the key again
        watching?.invalidate()
        watching = nil
    }

    // MARK: where the kernel is

    /// A Node that runs TypeScript as it is: the app's own, one named, or the one on this Mac.
    static func node() -> URL? {
        let fm = FileManager.default
        var candidates = [Bundle.main.resourceURL?.appendingPathComponent("node").path, ProcessInfo.processInfo.environment["MAGIC_NODE"]]
        candidates += ["/opt/homebrew/bin/node", "/usr/local/bin/node"]
        candidates += (ProcessInfo.processInfo.environment["PATH"] ?? "").split(separator: ":").map { "\($0)/node" }
        return candidates.compactMap { $0 }.first { fm.isExecutableFile(atPath: $0) }.map(URL.init(fileURLWithPath:))
    }

    /// The kernel's entry: in the app, one named, or beside this source in a checkout.
    static func kernelMain() -> URL {
        if let named = ProcessInfo.processInfo.environment["MAGIC_KERNEL"] { return URL(fileURLWithPath: named) }
        if let inApp = Bundle.main.resourceURL?.appendingPathComponent("kernel/src/main.ts"), FileManager.default.fileExists(atPath: inApp.path) {
            return inApp
        }
        return URL(fileURLWithPath: #filePath).deletingLastPathComponent().appendingPathComponent("../../../kernel/src/main.ts").standardized
    }
}

/// The whole path with no Mac in it: a microphone that is made up and a speaker that counts, against servers
/// somebody runs.  `cesium-magic --selftest URL [feature]` starts the feature (talk, or screen-talk), says
/// whether it answered, and exits 0 if it did.  `--calltest URL` is talk with the Mac's own microphone and
/// speaker.  With `keys` for the URL nothing is configured: the models are reached where they really are, with
/// the keys in the keychain, and `--voice FILE` (PCM16 mono at 24 kHz) is what the microphone hears;
/// `--with transcribe=scribe,speak=flash` names the model an ability is had from.
final class Selftest {
    let server: String
    let feature: String
    /// With the Mac's own microphone and speaker, and not ones made up: `--calltest`.
    let real: Bool
    /// What the made-up microphone hears, when it is not a tone: something said.
    let voice: Data?
    /// Bytes of microphone given to the kernel.
    var given = 0
    /// Bytes of voice heard back; and when the first of them came.
    var heard = 0 { didSet { if oldValue == base { answered = Clock.now() } } }
    private var answered = 0.0
    /// The question is asked this many times in the one call (`--turns`): a first answer may be late in a way
    /// the ones after it are not.  What had been heard when it was last asked, where in it the microphone
    /// is, and how late each answer began.
    var turns = 1
    private var base = 0
    private var position = 0
    private var late: [Int] = []

    func wait(_ seconds: Double) { position = -Int(seconds * 50) }
    /// When the last sound of what was said was given: an answer is late by how long after this it begins.
    private var asked: Double?
    let home = FileManager.default.temporaryDirectory.appendingPathComponent("cesium-magic-selftest-\(getpid())")
    private var mic: UInt32?
    private var timers: [Timer] = []
    private var step = 0
    private weak var shell: Shell?

    /// The models are where they really are, and the keys are the keychain's.
    var keys: Bool { server == "keys" }
    private var looks: Bool { feature == "screen-talk" }
    /// Whether what the microphone hears is a question, with quiet after it, and not a sound without end.
    private var asks: Bool { looks || voice != nil }

    init(server: String, feature: String = "talk", real: Bool = false, voice: Data? = nil) {
        (self.server, self.feature, self.real, self.voice) = (server, feature, real, voice)
    }

    func opened(_ port: String, _ stream: UInt32) {
        if port == "mic" { mic = stream }
    }

    func gave(_ stream: UInt32, _ data: Data) {
        if stream == mic { given += data.count }
    }

    func begin(_ shell: Shell) {
        self.shell = shell
        DispatchQueue.main.asyncAfter(deadline: .now() + (keys ? 45 : 20) * Double(turns)) { self.finish("nothing was heard in time", 1) }
    }

    /// The plugins are listed: point the models at the server named, turn the feature on, and press its key
    /// when it is.
    func listed(_ rows: [PluginRow], _ shell: Shell) {
        if step == 0 {
            step = 1
            if !keys {
                for model in looks ? ["moss", "moss-asr", "moss-vl", "moss-tts"] : ["cesium"] {
                    shell.kernel.send(["op": "configure", "id": model, "config": ["server": server]])
                }
                if looks { shell.kernel.send(["op": "secret", "name": "mosi.key", "value": "sk-moss"]) }  // the stand-in's
            }
            if looks { shell.kernel.send(["op": "enable", "id": feature, "on": true]) }
            for choice in with { shell.kernel.send(["op": "choose", "capability": choice[0], "id": choice[1]]) }
        } else if step == 1, let row = rows.first(where: { $0.id == feature }), row.state == "on",
            with.allSatisfy({ choice in rows.contains { $0.needs.contains { $0.capability == choice[0] && $0.from == choice[1] } } }),
            let key = row.fields.first(where: { $0.id == "key" })?.value
        {
            step = 2
            self.key = key
            shell.kernel.send(["op": "key", "key": key])
        }
    }

    private var key = ""
    /// The models asked for by name: an ability, and the model it is had from.
    var with: [[String]] = []

    func open(_ port: String, _ stream: UInt32, video: Bool, _ shell: Shell) {
        switch port {
        case "mic":
            // 20 ms every 20 ms: a tone without end for a call, which is answered as it goes; for a question,
            // what was said (or half a second of tone) and then quiet, which is what ends a question.
            var phase = 0.0
            let said = voice ?? Data()
            timers.append(Timer.scheduledTimer(withTimeInterval: 0.02, repeats: true) { [asks] _ in
                var pcm = Data(capacity: 960)
                let at = self.position * 960
                let sent = self.position + 1
                self.position = sent
                if at >= 0, at + 960 <= said.count {
                    pcm = said.subdata(in: at..<(at + 960))
                    let loud = pcm.withUnsafeBytes { $0.bindMemory(to: Int16.self).contains { abs(Int($0)) > 1500 } }
                    if loud { self.asked = Clock.now() }
                } else if !asks || (said.isEmpty && sent <= 30) {
                    for _ in 0..<480 {
                        withUnsafeBytes(of: Int16(8000 * sin(phase)).littleEndian) { pcm.append(contentsOf: $0) }
                        phase += 2 * .pi * 440 / 24_000
                    }
                } else {
                    pcm = Data(count: 960)
                }
                shell.kernel.send(stream: stream, at: Clock.now(), data: pcm)
            })
        case "selection":
            shell.kernel.send(stream: stream, at: Clock.now(), data: Data("a self-test".utf8))
        case "screen":
            // A call is not shown a screen.  What looks is shown one that is made up, and says what it is.
            guard looks, let picture = Selftest.picture() else { return shell.kernel.send(["op": "close", "stream": Int(stream)]) }
            guard video else { return shell.kernel.send(stream: stream, at: Clock.now(), data: picture) }
            // As video: the same page, a frame of it on the beat.
            let fps = Screen.film.fps
            guard let pixels = Selftest.pixels(picture), let film = Film(width: 960, height: 540, fps: fps, alone: Screen.film.alone, kbps: Screen.film.kbps)
            else { return shell.kernel.send(["op": "close", "stream": Int(stream)]) }
            film.send = { frame in shell.kernel.send(stream: stream, at: Clock.now(), data: frame) }
            self.film = film
            timers.append(Timer.scheduledTimer(withTimeInterval: 1 / Double(fps), repeats: true) { _ in film.encode(pixels) })
        default:
            break
        }
    }

    private var film: Film?

    /// A picture as the pixels an encoder takes.
    static func pixels(_ jpeg: Data) -> CVPixelBuffer? {
        guard let image = NSBitmapImageRep(data: jpeg)?.cgImage else { return nil }
        var made: CVPixelBuffer?
        let attributes = [kCVPixelBufferCGImageCompatibilityKey: true, kCVPixelBufferCGBitmapContextCompatibilityKey: true] as CFDictionary
        CVPixelBufferCreate(nil, 960, 540, kCVPixelFormatType_32BGRA, attributes, &made)
        guard let made else { return nil }
        CVPixelBufferLockBaseAddress(made, [])
        defer { CVPixelBufferUnlockBaseAddress(made, []) }
        let context = CGContext(
            data: CVPixelBufferGetBaseAddress(made), width: 960, height: 540, bitsPerComponent: 8,
            bytesPerRow: CVPixelBufferGetBytesPerRow(made), space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue)
        context?.draw(image, in: CGRect(x: 0, y: 0, width: 960, height: 540))
        return made
    }

    /// A screen to look at: a white page with a sum on it, as a JPEG.
    static func picture() -> Data? {
        let size = NSSize(width: 960, height: 540)
        let image = NSImage(size: size, flipped: false) { rect in
            NSColor.white.setFill()
            rect.fill()
            let text = "cesium-magic self-test\n17 + 25 = 42" as NSString
            text.draw(at: NSPoint(x: 80, y: 220), withAttributes: [.font: NSFont.systemFont(ofSize: 56, weight: .semibold), .foregroundColor: NSColor.black])
            return true
        }
        guard let tiff = image.tiffRepresentation, let bitmap = NSBitmapImageRep(data: tiff) else { return nil }
        return bitmap.representation(using: .jpeg, properties: [.compressionFactor: 0.8])
    }

    func told(_ activity: Activity, _ shell: Shell) {
        if activity.state == .live, step == 2 {
            step = 3
            if asks {
                // Until it has answered and said all it had to say; then the question again, or that is all.
                var (last, still) = (0, 0.0)
                timers.append(Timer.scheduledTimer(withTimeInterval: 0.2, repeats: true) { [weak self] timer in
                    guard let self, self.heard > self.base else { return }
                    still = self.heard == last ? still + 0.2 : 0
                    last = self.heard
                    guard still >= 1.5 else { return }
                    if let asked = self.asked { self.late.append(Int((self.answered - asked) * 1000)) }
                    if self.late.count < self.turns, self.voice != nil {
                        (self.base, self.asked, self.position, still) = (self.heard, nil, 0, 0)
                    } else {
                        timer.invalidate()
                        shell.kernel.send(["op": "key", "key": self.key])
                    }
                })
            } else {
                // A few seconds of call, then hang up.
                DispatchQueue.main.asyncAfter(deadline: .now() + (real ? 4 : 2)) { shell.kernel.send(["op": "key", "key": self.key]) }
            }
        } else if activity.state == .ended {
            if let reason = activity.reason { return finish("it ended: \(reason)", 1) }
            let line = real
                ? "\(given / 48) ms of microphone given, \(heard / 48) ms of voice heard"
                : "\(feature), \(heard / 48) ms of voice heard"
                    + (late.isEmpty ? "" : ", begun \(late.map(String.init).joined(separator: ", ")) ms after the question's last sound")
            finish(heard > 0 ? "ok: \(line)" : "it was live and nothing was said: \(line)", heard > 0 ? 0 : 1)
        }
    }

    func finish(_ line: String, _ code: Int32) {
        guard step < 9 else { return }
        step = 9
        timers.forEach { $0.invalidate() }
        FileHandle.standardError.write(Data("selftest: \(line)\n".utf8))
        shell?.kernel.stop()  // before its home goes: it may be writing there
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.3) {
            try? FileManager.default.removeItem(at: self.home)
            exit(code)
        }
    }
}
