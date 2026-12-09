import AVFoundation
import AppKit
import Carbon.HIToolbox
import Ear
import Face
import Hand
import Phone
import ServiceManagement

/// What taco asks of the Mac it is on, and of nobody else: a place to keep a key, leave to use the
/// microphone, a start at login, and what a person chose.
enum Mac {
    // MARK: the keys

    /// A service taco keeps a key for, and the variable that stands in for it.
    enum Service: String {
        case moss
        case openai
        case cesium
        case deepseek

        /// What is kept for the far end of a kind: a MOSS-Live key, an OpenAI key, a cesium address.
        init(_ far: Far.Kind) {
            self = Service(rawValue: far.rawValue)!
        }

        var variable: String {
            switch self {
            case .moss: "MOSS_API_KEY"
            case .openai: "OPENAI_API_KEY"
            case .cesium: "TRIO_URL"
            case .deepseek: "DEEPSEEK_API_KEY"
            }
        }
    }

    /// The keys, in a file of taco's that only its owner can read: the keychain asked a person for
    /// their password each time taco was a new build of itself, and a key is not worth that.
    static let keys = NSHomeDirectory() + "/Library/Application Support/taco/keys.json"

    private static func kept() -> [String: String] {
        guard let data = FileManager.default.contents(atPath: keys) else { return [:] }
        return (try? JSONDecoder().decode([String: String].self, from: data)) ?? [:]
    }

    private static func write(_ all: [String: String]) throws {
        let manager = FileManager.default
        try manager.createDirectory(atPath: (keys as NSString).deletingLastPathComponent, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
        let data = try JSONEncoder().encode(all)
        guard manager.createFile(atPath: keys, contents: data, attributes: [.posixPermissions: 0o600]) else {
            throw Taco.Wrong(description: "taco could not write \(keys)")
        }
        try manager.setAttributes([.posixPermissions: 0o600], ofItemAtPath: keys)
    }

    /// A key: the environment's, or the one taco keeps.
    static func key(_ service: Service) -> String? {
        let environment = ProcessInfo.processInfo.environment
        if let key = environment[service.variable], !key.isEmpty { return key }
        if service == .cesium, let address = environment["CESIUM_URL"], !address.isEmpty { return address }
        return kept()[service.rawValue].flatMap { $0.isEmpty ? nil : $0 }
    }

    static func keep(_ key: String, for service: Service) throws {
        var all = kept()
        all[service.rawValue] = key
        try write(all)
    }

    static func forget(_ service: Service) {
        var all = kept()
        all[service.rawValue] = nil
        try? write(all)
    }

    // MARK: the microphone

    static var microphone: Standing {
        switch AVCaptureDevice.authorizationStatus(for: .audio) {
        case .authorized: .met
        case .notDetermined: .unmet
        default: refusedMicrophone
        }
    }

    static let refusedMicrophone = Standing.refused("The microphone is off for taco. Turn it on in System Settings, under Privacy & Security.")

    static func askForMicrophone() async -> Bool {
        await AVCaptureDevice.requestAccess(for: .audio)
    }

    static func openMicrophoneSettings() {
        NSWorkspace.shared.open(URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone")!)
    }

    // MARK: where a session is

    /// The app a process is in, and the terminal it is on where it is on one.
    struct Home {
        let app: NSRunningApplication
        let tty: String?
    }

    /// The app that has a process: the nearest of its parents that is one a person can bring
    /// forward.
    static func home(of pid: pid_t) -> Home? {
        var (pid, tty) = (pid, String?.none)
        for _ in 0..<12 {
            var info = kinfo_proc()
            var size = MemoryLayout<kinfo_proc>.stride
            var name = [CTL_KERN, KERN_PROC, KERN_PROC_PID, pid]
            guard sysctl(&name, 4, &info, &size, nil, 0) == 0, size > 0 else { return nil }
            if tty == nil, info.kp_eproc.e_tdev != -1, let device = devname(info.kp_eproc.e_tdev, S_IFCHR) { tty = "/dev/" + String(cString: device) }
            if let app = NSRunningApplication(processIdentifier: pid), app.activationPolicy == .regular { return Home(app: app, tty: tty) }
            pid = info.kp_eproc.e_ppid
            if pid <= 1 { return nil }
        }
        return nil
    }

    /// The app is brought forward; a terminal is asked for the tab the session is in as well,
    /// which the Mac lets taco ask only once a person has said it may.
    static func show(_ home: Home) {
        home.app.activate()
        guard let tty = home.tty, let script = tab(of: home.app.bundleIdentifier ?? "", tty: tty) else { return }
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/osascript")
        process.arguments = ["-e", script]
        (process.standardOutput, process.standardError) = (FileHandle.nullDevice, FileHandle.nullDevice)
        try? process.run()
    }

    /// What a terminal is asked for it to show the tab on a tty; nil for an app taco does not
    /// know how to ask.
    static func tab(of bundle: String, tty: String) -> String? {
        switch bundle {
        case "com.apple.Terminal":
            """
            tell application "Terminal"
                repeat with w in windows
                    repeat with t in tabs of w
                        if tty of t is "\(tty)" then
                            set selected of t to true
                            set index of w to 1
                        end if
                    end repeat
                end repeat
            end tell
            """
        case "com.googlecode.iterm2":
            """
            tell application "iTerm2"
                repeat with w in windows
                    repeat with t in tabs of w
                        repeat with s in sessions of t
                            if tty of s is "\(tty)" then
                                select w
                                select t
                                select s
                            end if
                        end repeat
                    end repeat
                end repeat
            end tell
            """
        default: nil
        }
    }

    // MARK: login

    /// Whether taco opens at login; nil where there is no app to open, only a program.
    static var login: Bool? {
        guard Bundle.main.bundleIdentifier != nil else { return nil }
        return SMAppService.mainApp.status == .enabled
    }

    static func login(_ on: Bool) {
        guard Bundle.main.bundleIdentifier != nil else { return }
        do { on ? try SMAppService.mainApp.register() : try SMAppService.mainApp.unregister() } catch {
            FileHandle.standardError.write(Data("taco: login: \(error.localizedDescription)\n".utf8))
        }
    }

    // MARK: what a person chose

    static var version: String {
        Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String ?? "dev"
    }

    /// Something a person chose once and taco remembers.
    enum Choice: String {
        /// The first run is over.
        case welcomed
        /// taco was turned off.
        case off
        /// The notch makes no sound.
        case quiet
        /// taco writes ahead of a person in other apps.
        case ahead
    }

    static subscript(_ choice: Choice) -> Bool {
        get { UserDefaults.standard.bool(forKey: choice.rawValue) }
        set { UserDefaults.standard.set(newValue, forKey: choice.rawValue) }
    }

    /// The sessions taco began, by the short ids Claude Code gave them: the notch shows these and
    /// no others.  The latest are kept; Claude Code forgets a session long before taco does.
    static var began: [String] {
        get { UserDefaults.standard.stringArray(forKey: "began") ?? [] }
        set { UserDefaults.standard.set(Array(newValue.suffix(80)), forKey: "began") }
    }

    /// The far end taco's voice goes through: MOSS-Live unless another was chosen, or the
    /// environment says (`TACO_VOICE`: moss, openai or trio).
    static var far: Far.Kind {
        get {
            let named = ProcessInfo.processInfo.environment["TACO_VOICE"] ?? UserDefaults.standard.string(forKey: "voice")
            let voice = named?.lowercased()
            if voice == "trio" { return .cesium }
            return voice.flatMap(Far.Kind.init(rawValue:)) ?? .moss
        }
        set { UserDefaults.standard.set(newValue.rawValue, forKey: "voice") }
    }

    /// The colour taco is drawn in.
    static var theme: Theme {
        get { UserDefaults.standard.string(forKey: "theme").flatMap(Theme.init(rawValue:)) ?? .seal }
        set { UserDefaults.standard.set(newValue.rawValue, forKey: "theme") }
    }

    /// How many sessions the notch lists under a mouse before it folds the rest.
    static var shown: Int {
        get { UserDefaults.standard.object(forKey: "shown") as? Int ?? Scene.shown }
        set { UserDefaults.standard.set(newValue, forKey: "shown") }
    }

    /// How long taco waits, with nothing said to it, before it sleeps; nil for never.
    static var sleep: Double? {
        get { (UserDefaults.standard.object(forKey: "sleep") as? Double ?? 180).nonzero }
        set { UserDefaults.standard.set(newValue ?? 0, forKey: "sleep") }
    }

    /// Whether taco can be woken by its name: this Mac makes words of speech by itself, and lets
    /// taco have them.
    static var wake: Standing {
        guard Dictation.possible, Wake() != nil else { return .absent }
        switch Wake.allowed {
        case true?: return .met
        case nil: return .unmet
        case false?: return .refused("taco can\u{2019}t hear its name: it may not use Speech Recognition. Allow it in System Settings, Privacy & Security, and taco sleeps when nobody talks to it.")
        }
    }

    static func openAccessibilitySettings() {
        NSWorkspace.shared.open(URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility")!)
    }

    static func openSpeechSettings() {
        NSWorkspace.shared.open(URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_SpeechRecognition")!)
    }

    static func savedCodingBackend(in defaults: UserDefaults = .standard) -> String? {
        defaults.string(forKey: "codingBackend")
    }

    static func saveCodingBackend(_ backend: CodingBackend, in defaults: UserDefaults = .standard) {
        defaults.set(backend.rawValue, forKey: "codingBackend")
    }

    private static func projectKey(for backend: CodingBackend) -> String {
        switch backend {
        case .codex: "codexProject"
        case .dsh: "dshProject"
        case .claude: "usual"
        }
    }

    static func project(for backend: CodingBackend) -> String? {
        UserDefaults.standard.string(forKey: projectKey(for: backend))
    }

    static func saveProject(_ folder: String, for backend: CodingBackend) {
        UserDefaults.standard.set(folder, forKey: projectKey(for: backend))
    }
}

/// The two keys taco takes of the keyboard, Tab and Esc, while the notch offers something, and
/// gives back the moment it does not.  While they are taken no other app is given them, so they
/// are taken for as short a time as an offer lasts.  Tab is two keys: let go at once, and held.
@MainActor
final class Keys {
    var tab: () -> Void = {}
    /// Tab was held down: it is answered while it is still down.
    var hold: () -> Void = {}
    var esc: () -> Void = {}
    /// Tab went down, or came up.
    var press: (Bool) -> Void = { _ in }

    private var taken: [EventHotKeyRef] = []
    private var handler: EventHandlerRef?
    /// Tab is down, and whether it has been held long enough to be held.
    private var down: Task<Void, Never>?
    private var held = false

    /// How long Tab is down before it is held.
    static let long = 0.4

    init() {
        let kinds = [kEventHotKeyPressed, kEventHotKeyReleased].map { EventTypeSpec(eventClass: OSType(kEventClassKeyboard), eventKind: UInt32($0)) }
        InstallEventHandler(GetApplicationEventTarget(), { _, event, keys in
            var key = EventHotKeyID()
            GetEventParameter(event, EventParamName(kEventParamDirectObject), EventParamType(typeEventHotKeyID), nil, MemoryLayout<EventHotKeyID>.size, nil, &key)
            guard let keys, let event else { return noErr }
            let (which, pressed) = (key.id, GetEventKind(event) == UInt32(kEventHotKeyPressed))
            MainActor.assumeIsolated {
                Unmanaged<Keys>.fromOpaque(keys).takeUnretainedValue().press(which, pressed)
            }
            return noErr
        }, 2, kinds, Unmanaged.passUnretained(self).toOpaque(), &handler)
    }

    private func press(_ which: UInt32, _ pressed: Bool) {
        guard which == 1 else { return pressed ? esc() : () }
        if pressed {
            // A key held down says so again and again: it was pressed once.
            guard down == nil else { return }
            held = false
            press(true)
            down = Task { [weak self] in
                try? await Task.sleep(for: .seconds(Keys.long))
                guard let self, !Task.isCancelled, self.down != nil else { return }
                self.held = true
                self.hold()
            }
        } else {
            down?.cancel()
            down = nil
            press(false)
            if !held { tab() }
        }
    }

    var armed: Bool { !taken.isEmpty }

    func arm(_ on: Bool) {
        guard on != armed else { return }
        guard on else {
            taken.forEach { UnregisterEventHotKey($0) }
            return taken = []
        }
        for (n, code) in [(1, kVK_Tab), (2, kVK_Escape)] {
            var key: EventHotKeyRef?
            let id = EventHotKeyID(signature: 0x7461_636F, id: UInt32(n))  // "taco"
            if RegisterEventHotKey(UInt32(code), 0, id, GetApplicationEventTarget(), 0, &key) == noErr, let key { taken.append(key) }
        }
    }
}

/// What taco did, a line at a time: on the terminal, and in a file, since an app has no terminal
/// and whoever asks why a job did not go asks afterwards.
enum Log {
    static let path = NSHomeDirectory() + "/Library/Logs/taco.log"

    private static let lock = NSLock()
    private static let file: FileHandle? = {
        // The file is begun again once it is long: it is for what happened lately.
        let size = (try? FileManager.default.attributesOfItem(atPath: path))?[.size] as? Int ?? 0
        if size > 1 << 20 || size == 0 { FileManager.default.createFile(atPath: path, contents: nil, attributes: [.posixPermissions: 0o600]) }
        let file = FileHandle(forWritingAtPath: path)
        _ = try? file?.seekToEnd()
        return file
    }()
    private static let clock: DateFormatter = {
        let clock = DateFormatter()
        clock.dateFormat = "MM-dd HH:mm:ss"
        return clock
    }()

    static func write(_ line: String) {
        lock.withLock {
            let data = Data("\(clock.string(from: Date()))  \(line)\n".utf8)
            FileHandle.standardError.write(data)
            file?.write(data)
        }
    }
}

extension Double {
    fileprivate var nonzero: Double? { self > 0 ? self : nil }
}
