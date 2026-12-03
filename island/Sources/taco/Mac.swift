import AVFoundation
import AppKit
import Carbon.HIToolbox
import Face
import Security
import ServiceManagement

/// What taco asks of the Mac it is on, and of nobody else: a place to keep a key, leave to use the
/// microphone, a start at login, and what a person chose.
enum Mac {
    // MARK: the key

    private static var item: [CFString: Any] {
        [kSecClass: kSecClassGenericPassword, kSecAttrService: "taco-moss", kSecAttrAccount: NSUserName()]
    }

    /// The key for MOSS-Live: the environment's, or the keychain's.  The keychain may ask a person
    /// whether taco may read it, and waits for the answer, so this is not asked on the main thread.
    static func key() -> String? {
        if let key = ProcessInfo.processInfo.environment["MOSS_API_KEY"], !key.isEmpty { return key }
        var found: CFTypeRef?
        let query = item.merging([kSecReturnData: true, kSecMatchLimit: kSecMatchLimitOne]) { $1 }
        guard SecItemCopyMatching(query as CFDictionary, &found) == errSecSuccess, let data = found as? Data else { return nil }
        let key = String(decoding: data, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
        return key.isEmpty ? nil : key
    }

    static func keep(_ key: String) throws {
        SecItemDelete(item as CFDictionary)
        let status = SecItemAdd(item.merging([kSecValueData: Data(key.utf8), kSecAttrLabel: "taco: MOSS-Live key"]) { $1 } as CFDictionary, nil)
        guard status == errSecSuccess else {
            throw Taco.Wrong(description: SecCopyErrorMessageString(status, nil) as String? ?? "the keychain said \(status)")
        }
    }

    static func forget() {
        SecItemDelete(item as CFDictionary)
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

    /// The folder the last job went to: where the next goes when nobody says.
    static var usual: String? {
        get { UserDefaults.standard.string(forKey: "usual") }
        set { UserDefaults.standard.set(newValue, forKey: "usual") }
    }
}

/// The two keys taco takes of the keyboard, Tab and Esc, while the notch offers something, and
/// gives back the moment it does not.  While they are taken no other app is given them, so they
/// are taken for as short a time as an offer lasts.
@MainActor
final class Keys {
    var tab: () -> Void = {}
    var esc: () -> Void = {}

    private var taken: [EventHotKeyRef] = []
    private var handler: EventHandlerRef?

    init() {
        var pressed = EventTypeSpec(eventClass: OSType(kEventClassKeyboard), eventKind: UInt32(kEventHotKeyPressed))
        InstallEventHandler(GetApplicationEventTarget(), { _, event, keys in
            var key = EventHotKeyID()
            GetEventParameter(event, EventParamName(kEventParamDirectObject), EventParamType(typeEventHotKeyID), nil, MemoryLayout<EventHotKeyID>.size, nil, &key)
            guard let keys else { return noErr }
            let which = key.id
            MainActor.assumeIsolated {
                let keys = Unmanaged<Keys>.fromOpaque(keys).takeUnretainedValue()
                which == 1 ? keys.tab() : keys.esc()
            }
            return noErr
        }, 1, &pressed, Unmanaged.passUnretained(self).toOpaque(), &handler)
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
