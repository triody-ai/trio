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
            shell.selftest = Selftest(server: arguments[at + 1])
        }
        if let at = arguments.firstIndex(of: "--calltest"), arguments.count > at + 1 {
            shell.selftest = Selftest(server: arguments[at + 1], real: true)
        }
        app.delegate = shell
        app.setActivationPolicy(.accessory)
        app.run()
    }

    public func applicationDidFinishLaunching(_ notification: Notification) {
        let folder = selftest?.home
            ?? FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0].appendingPathComponent("cesium-magic")
        home.home = folder
        kernel = Kernel(node: Shell.node(), main: Shell.kernelMain(), home: folder)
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
            kernel.send(["op": "hello", "now": Clock.now(), "secrets": selftest == nil ? Keychain.all() : [:]])
        case "open":
            guard let stream, let port = message["port"] as? String else { return }
            ports[stream] = port
            selftest?.opened(port, stream)
            if fake { return selftest!.open(port, stream, self) }
            switch port {
            case "mic": audio.openMic(stream)
            case "speaker": audio.openSpeaker(stream)
            case "screen": screen.open(stream)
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
                sees: message["sees"] != nil)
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

/// The whole path with no Mac in it: a microphone that hums and a speaker that counts, against a server
/// somebody runs.  `cesium-magic --selftest http://127.0.0.1:8000` says whether a call can be made, and
/// exits 0 if it was.
final class Selftest {
    let server: String
    /// With the Mac's own microphone and speaker, and not ones made up: `--calltest`.
    let real: Bool
    /// Bytes of microphone given to the kernel.
    var given = 0
    private var mic: UInt32?
    let home = FileManager.default.temporaryDirectory.appendingPathComponent("cesium-magic-selftest-\(getpid())")
    var heard = 0
    private var hum: Timer?
    private var step = 0

    init(server: String, real: Bool = false) {
        self.server = server
        self.real = real
    }

    func opened(_ port: String, _ stream: UInt32) {
        if port == "mic" { mic = stream }
    }

    func gave(_ stream: UInt32, _ data: Data) {
        if stream == mic { given += data.count }
    }

    private weak var shell: Shell?

    func begin(_ shell: Shell) {
        self.shell = shell
        DispatchQueue.main.asyncAfter(deadline: .now() + 20) { self.finish("no call in 20 s", 1) }
    }

    /// The plugins are listed: point the server's at the one named, then tap the key when talk is on.
    func listed(_ rows: [PluginRow], _ shell: Shell) {
        if step == 0 {
            step = 1
            shell.kernel.send(["op": "configure", "id": "cesium", "config": ["server": server]])
        } else if step == 1, rows.first(where: { $0.id == "talk" })?.state == "on" {
            step = 2
            shell.kernel.send(["op": "key", "key": shell.home.key])
        }
    }

    func open(_ port: String, _ stream: UInt32, _ shell: Shell) {
        switch port {
        case "mic":
            // 20 ms of a 440 Hz tone, every 20 ms.
            var phase = 0.0
            hum = Timer.scheduledTimer(withTimeInterval: 0.02, repeats: true) { _ in
                var pcm = Data(capacity: 960)
                for _ in 0..<480 {
                    let sample = Int16(8000 * sin(phase)).littleEndian
                    withUnsafeBytes(of: sample) { pcm.append(contentsOf: $0) }
                    phase += 2 * .pi * 440 / 24_000
                }
                shell.kernel.send(stream: stream, at: Clock.now(), data: pcm)
            }
        case "selection":
            shell.kernel.send(stream: stream, at: Clock.now(), data: Data("a self-test".utf8))
        case "screen":
            shell.kernel.send(["op": "close", "stream": Int(stream)])
        default:
            break
        }
    }

    func told(_ activity: Activity, _ shell: Shell) {
        if activity.state == .live, step == 2 {
            step = 3
            // A few seconds of call, then hang up.
            DispatchQueue.main.asyncAfter(deadline: .now() + (real ? 4 : 2)) { shell.kernel.send(["op": "key", "key": shell.home.key]) }
        } else if activity.state == .ended {
            hum?.invalidate()
            if let reason = activity.reason { return finish("the call ended: \(reason)", 1) }
            let line = real
                ? "\(given / 48) ms of microphone given, \(heard / 48) ms of voice heard, loudest mic \(shell.audio.levels.mic)"
                : "a call of 2 s, \(heard / 48) ms of voice heard"
            finish(heard > 0 ? "ok: \(line)" : "the call was live and nothing was said: \(line)", heard > 0 ? 0 : 1)
        }
    }

    func finish(_ line: String, _ code: Int32) {
        guard step < 9 else { return }
        step = 9
        FileHandle.standardError.write(Data("selftest: \(line)\n".utf8))
        shell?.kernel.stop()  // before its home goes: it may be writing there
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.3) {
            try? FileManager.default.removeItem(at: self.home)
            exit(code)
        }
    }
}
