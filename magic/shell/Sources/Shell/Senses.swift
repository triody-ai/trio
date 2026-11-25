import AppKit
import ApplicationServices
import CoreImage
import ScreenCaptureKit

/// The screen, as a stream of JPEG frames: one when the picture changes, at most one a second, with the
/// pointer in it, so that what is pointed at is seen the way a person beside you would see it.
final class Screen: NSObject, SCStreamOutput, SCStreamDelegate {
    /// The longest side given, in pixels: enough to read text by, small enough to send every second.
    static let width = 1600.0
    /// As video: the longest side a model takes, frames a second, seconds from a frame that stands alone to
    /// the next, and kilobits a second.  A screen is mostly still, and is read, not watched move.
    static let film = (side: 960.0, fps: 2, alone: 10, kbps: 1200)

    var send: (UInt32, Double, Data) -> Void = { _, _, _ in }
    var closed: (UInt32, String?) -> Void = { _, _ in }

    private var capture: SCStream?
    private var open: UInt32?
    /// As video: the encoder, the screen as it last was, and what gives the encoder a frame of it on the beat.
    private var film: Film?
    private var latest: CVPixelBuffer?
    private var beat: DispatchSourceTimer?
    private var video = false
    private let context = CIContext()
    private let queue = DispatchQueue(label: "magic.screen")

    /// As pictures, a JPEG when the screen changes; or as video, a frame on the beat whether it changed or not,
    /// which is what video is.
    func open(_ stream: UInt32, video: Bool) {
        open = stream
        queue.sync { self.video = video }
        Task { @MainActor in
            do {
                let content = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: true)
                guard self.open == stream else { return }
                guard let display = content.displays.first(where: { $0.displayID == CGMainDisplayID() }) ?? content.displays.first
                else { throw CocoaError(.featureUnsupported) }
                // The island and the glow are the app's own, and are not what the screen shows.
                let own = content.applications.filter { $0.processID == getpid() }
                let filter = SCContentFilter(display: display, excludingApplications: own, exceptingWindows: [])
                let scale = min(2, (video ? Screen.film.side : Screen.width) / Double(max(display.width, display.height)))
                let config = SCStreamConfiguration()
                config.width = Int(Double(display.width) * scale) & ~1  // even, as video must be
                config.height = Int(Double(display.height) * scale) & ~1
                config.minimumFrameInterval = CMTime(value: 1, timescale: video ? CMTimeScale(Screen.film.fps) : 1)
                config.showsCursor = true
                config.queueDepth = 3
                let capture = SCStream(filter: filter, configuration: config, delegate: self)
                try capture.addStreamOutput(self, type: .screen, sampleHandlerQueue: self.queue)
                try await capture.startCapture()
                guard self.open == stream else { return try await capture.stopCapture() }
                self.capture = capture
                if video { self.roll(stream) }
            } catch {
                guard self.open == stream else { return }
                self.open = nil
                self.closed(stream, "Allow screen recording to let it see your screen")
            }
        }
    }

    /// Video: every beat, the screen as it last was is a frame.
    private func roll(_ stream: UInt32) {
        let beat = DispatchSource.makeTimerSource(queue: queue)
        let every = 1 / Double(Screen.film.fps)
        beat.schedule(deadline: .now() + every, repeating: every)
        beat.setEventHandler { [weak self] in self?.frame() }
        beat.resume()
        queue.sync { self.beat = beat }
    }

    /// The screen as it last was, as a frame of video.  On the screen's own queue.
    private func frame() {
        guard let latest, let stream = open else { return }
        if film == nil {
            let (width, height) = (CVPixelBufferGetWidth(latest), CVPixelBufferGetHeight(latest))
            film = Film(width: width, height: height, fps: Screen.film.fps, alone: Screen.film.alone, kbps: Screen.film.kbps)
            film?.send = { [weak self] frame in self?.send(stream, Clock.now(), frame) }
        }
        film?.encode(latest)
    }

    func close() {
        open = nil
        queue.sync {
            beat?.cancel()
            (beat, film, latest) = (nil, nil, nil)
        }
        let capture = self.capture
        self.capture = nil
        Task { try? await capture?.stopCapture() }
    }

    func stream(_ stream: SCStream, didOutputSampleBuffer sample: CMSampleBuffer, of type: SCStreamOutputType) {
        // A frame is given when the picture changed; an idle screen gives none.
        guard type == .screen, let id = open,
            let info = (CMSampleBufferGetSampleAttachmentsArray(sample, createIfNecessary: false) as? [[SCStreamFrameInfo: Any]])?.first,
            let status = (info[.status] as? Int).flatMap(SCFrameStatus.init(rawValue:)), status == .complete,
            let pixels = sample.imageBuffer
        else { return }
        if video {
            // The first sight of the screen is a frame at once, and not at the next beat: whoever asked is
            // waiting to see.
            let first = latest == nil
            latest = pixels
            return first ? frame() : ()
        }
        guard
            let jpeg = context.jpegRepresentation(
                of: CIImage(cvPixelBuffer: pixels),
                colorSpace: CGColorSpace(name: CGColorSpace.sRGB)!,
                options: [CIImageRepresentationOption(rawValue: kCGImageDestinationLossyCompressionQuality as String): 0.6])
        else { return }
        send(id, Clock.now(), jpeg)
    }

    func stream(_ stream: SCStream, didStopWithError error: Error) {
        DispatchQueue.main.async {
            guard let id = self.open else { return }
            self.open = nil
            self.capture = nil
            self.closed(id, "The screen went away")
        }
    }
}

/// What is selected, as a stream of text: the selection when the stream opens, and again when it changes.
final class Selection {
    /// More than this is not a selection somebody is asking about.
    static let longest = 8000

    var send: (UInt32, Double, Data) -> Void = { _, _, _ in }
    var closed: (UInt32, String?) -> Void = { _, _ in }

    private var timer: Timer?
    private var last = ""

    func open(_ stream: UInt32) {
        guard AXIsProcessTrusted() else { return closed(stream, nil) }
        last = ""
        let look = { [weak self] in
            guard let self, let text = Selection.read(), text != self.last else { return }
            self.last = text
            self.send(stream, Clock.now(), Data(text.prefix(Selection.longest).utf8))
        }
        look()
        timer = Timer.scheduledTimer(withTimeInterval: 0.7, repeats: true) { _ in look() }
    }

    func close() {
        timer?.invalidate()
        timer = nil
    }

    /// The selected text of whatever has the keyboard, when it says.
    static func read() -> String? {
        var focused: CFTypeRef?
        let system = AXUIElementCreateSystemWide()
        guard AXUIElementCopyAttributeValue(system, kAXFocusedUIElementAttribute as CFString, &focused) == .success,
            let focused, CFGetTypeID(focused) == AXUIElementGetTypeID()
        else { return nil }
        var selected: CFTypeRef?
        guard AXUIElementCopyAttributeValue(focused as! AXUIElement, kAXSelectedTextAttribute as CFString, &selected) == .success,
            let text = selected as? String, !text.isEmpty
        else { return nil }
        return text
    }
}

/// A tap of a key that is otherwise only held: pressed alone and let go at once.
///
/// Right Option held with a letter types a character, as it always did; tapped by itself it is free, and
/// is what a call is opened and closed with.
public struct Taps {
    /// The keys watched, by their key codes.
    public static let keys: [UInt16: String] = [61: "right-option", 54: "right-command"]
    /// Longer than this is a hold.
    public static let longest = 0.4

    private var down: (code: UInt16, at: Double)?

    public init() {}

    /// A modifier went down or up.  `alone` is whether no other modifier is held.  The key tapped, if this
    /// completes a tap.
    public mutating func modifier(code: UInt16, isDown: Bool, alone: Bool, at: Double) -> String? {
        if isDown {
            down = alone && Taps.keys[code] != nil ? (code, at) : nil
            return nil
        }
        defer { down = nil }
        guard let down, down.code == code, at - down.at <= Taps.longest else { return nil }
        return Taps.keys[code]
    }

    /// Any other key went down: whatever was held was held for it.
    public mutating func key() {
        down = nil
    }
}

/// The keys, watched wherever the keyboard is.
///
/// A feature's key is fn with a letter, or a key tapped by itself.  fn with a letter is taken before whatever
/// has the keyboard sees it, or the letter would be typed there too; only the keys some feature has are taken,
/// and every other key goes by untouched.
final class Keys {
    /// The letters fn may be pressed with, by their key codes: the ones the system has no use for with fn.
    static var letters: [UInt16: String] = [17: "t", 1: "s", 5: "g", 38: "j", 40: "k", 37: "l"]

    var tapped: (String) -> Void = { _ in }
    /// Whether Escape is listened for: only while there is something for it to end.
    var escapes = false
    /// The keys some feature has: fn with any other letter is a letter, and is left alone.
    var wanted: Set<String> = []

    private var taps = Taps()
    private var monitors: [Any] = []
    private var tap: CFMachPort?

    /// Watch the keys.  Called again when the Mac comes to allow it: what was asked for before it did hears
    /// nothing.
    func start() {
        monitors.forEach(NSEvent.removeMonitor)
        monitors = []
        let handle: (NSEvent) -> Void = { [weak self] event in self?.handle(event) }
        if let global = NSEvent.addGlobalMonitorForEvents(matching: [.flagsChanged, .keyDown], handler: handle) {
            monitors.append(global)
        }
        if let local = NSEvent.addLocalMonitorForEvents(matching: [.flagsChanged, .keyDown], handler: { handle($0); return $0 }) {
            monitors.append(local)
        }
        guard tap == nil else { return }
        // A tap on the keyboard itself, which may keep a key from going further.  The Mac gives one only to
        // an app it trusts with Accessibility.
        let me = Unmanaged.passUnretained(self).toOpaque()
        tap = CGEvent.tapCreate(
            tap: .cgSessionEventTap, place: .headInsertEventTap, options: .defaultTap,
            eventsOfInterest: CGEventMask(1 << CGEventType.keyDown.rawValue),
            callback: { _, type, event, me in
                let keys = Unmanaged<Keys>.fromOpaque(me!).takeUnretainedValue()
                if type == .tapDisabledByTimeout || type == .tapDisabledByUserInput {
                    if let tap = keys.tap { CGEvent.tapEnable(tap: tap, enable: true) }  // the system turned it off: on again
                    return Unmanaged.passUnretained(event)
                }
                return keys.takes(event) ? nil : Unmanaged.passUnretained(event)
            }, userInfo: me)
        guard let tap else { return }
        CFRunLoopAddSource(CFRunLoopGetMain(), CFMachPortCreateRunLoopSource(nil, tap, 0), .commonModes)
        CGEvent.tapEnable(tap: tap, enable: true)
    }

    /// Whether a key that went down is a feature's, and is kept from whatever has the keyboard.
    private func takes(_ event: CGEvent) -> Bool {
        let flags = event.flags
        guard flags.contains(.maskSecondaryFn), flags.isDisjoint(with: [.maskCommand, .maskControl, .maskAlternate, .maskShift]),
            let letter = Keys.letters[UInt16(event.getIntegerValueField(.keyboardEventKeycode))], wanted.contains("fn+\(letter)")
        else { return false }
        // Held down, it says so again and again: it is pressed once.
        if event.getIntegerValueField(.keyboardEventAutorepeat) == 0 {
            DispatchQueue.main.async { self.tapped("fn+\(letter)") }
        }
        return true
    }

    private func handle(_ event: NSEvent) {
        if event.type == .keyDown {
            taps.key()
            if event.keyCode == 53, escapes { tapped("escape") }
            return
        }
        // Which side's key it was is in the device's own bits of the flags.
        let bit: UInt = event.keyCode == 61 ? 0x40 : event.keyCode == 54 ? 0x10 : 0
        let isDown = bit != 0 && event.modifierFlags.rawValue & bit != 0
        let held = event.modifierFlags.intersection([.command, .option, .control, .shift, .function])
        let alone = held == (event.keyCode == 61 ? .option : .command)
        if let key = taps.modifier(code: event.keyCode, isDown: isDown, alone: alone, at: event.timestamp), wanted.contains(key) {
            tapped(key)
        }
    }

    /// Whether the keyboard itself is tapped: the Mac gave the tap, which it does for an app it trusts.
    var taken: Bool { tap != nil }

    /// A key as it is written on a keyboard: "fn T", "Right Option".
    static func label(_ key: String) -> String {
        if key.hasPrefix("fn+") { return "fn " + key.dropFirst(3).uppercased() }
        return key.replacingOccurrences(of: "-", with: " ").capitalized
    }
}

/// The secrets a plugin is told and the config never holds: an API key, kept in the keychain.
enum Keychain {
    static let service = "cesium-magic"

    /// Every secret kept, by its name.  The names are asked for together and each secret by itself: a keychain
    /// gives the contents of one item at a time, and asked for all of them at once gives none.
    static func all() -> [String: String] {
        let names: [CFString: Any] = [
            kSecClass: kSecClassGenericPassword, kSecAttrService: service,
            kSecMatchLimit: kSecMatchLimitAll, kSecReturnAttributes: true,
        ]
        var found: CFTypeRef?
        guard SecItemCopyMatching(names as CFDictionary, &found) == errSecSuccess, let items = found as? [[CFString: Any]] else { return [:] }
        var secrets: [String: String] = [:]
        for name in items.compactMap({ $0[kSecAttrAccount] as? String }) {
            let one: [CFString: Any] = [
                kSecClass: kSecClassGenericPassword, kSecAttrService: service, kSecAttrAccount: name,
                kSecMatchLimit: kSecMatchLimitOne, kSecReturnData: true,
            ]
            var kept: CFTypeRef?
            if SecItemCopyMatching(one as CFDictionary, &kept) == errSecSuccess, let data = kept as? Data {
                secrets[name] = String(decoding: data, as: UTF8.self)
            }
        }
        return secrets
    }

    static func set(_ name: String, _ value: String) {
        let which: [CFString: Any] = [kSecClass: kSecClassGenericPassword, kSecAttrService: service, kSecAttrAccount: name]
        SecItemDelete(which as CFDictionary)
        guard !value.isEmpty else { return }
        SecItemAdd(which.merging([kSecValueData: Data(value.utf8)]) { $1 } as CFDictionary, nil)
    }
}
