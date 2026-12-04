import AppKit
import ApplicationServices
import Carbon.HIToolbox

/// What a person looks at and writes in, read the way assistive software reads it: each app says
/// what is in its windows, as text, in order, so nothing is made out of pixels and nothing is
/// guessed.  An app that will not say is an app taco does not write in.
@MainActor
public final class Reader {
    /// The field a person is writing in, each time it changes; nil when they are in none.
    public var field: (Field?) -> Void = { _ in }
    public var moment: (Moment) -> Void = { _ in }
    /// The app in front, where taco may read it; nil where it may not.
    public var watching: (String?) -> Void = { _ in }
    /// What was found where the focus went, for the log: whether it is a field taco writes in,
    /// and if not, why.
    public var told: (String) -> Void = { _ in }

    public static var trusted: Bool { AXIsProcessTrusted() }

    /// macOS asks a person, in a question of its own, whether taco may read other apps.
    public static func ask() {
        // The value of kAXTrustedCheckOptionPrompt, which Swift will not read as a constant.
        AXIsProcessTrustedWithOptions(["AXTrustedCheckOptionPrompt": true] as CFDictionary)
    }

    private struct Watched {
        let pid: pid_t
        let element: AXUIElement
        let name: String
        let observer: AXObserver
        /// The app would not say what has the focus, and the log has been told so once.
        var mute = false
    }

    private var watched: Watched?
    private var focused: AXUIElement?
    /// The field whose caret could not be found while it was written in, told to the log once.
    private var unplaced: Int?
    /// The element the focus was last found on, field or not: it is told of once.
    private var seen: AXUIElement?
    private var current: Field?
    private var place = ""
    private var fields = 0
    private var poked = false
    private var running = false
    /// Apps told to say what is in their pages, to be told to stop when taco stops.
    private var woken: Set<pid_t> = []
    private var activation: NSObjectProtocol?
    private var clock: Timer?
    private var ticks = 0
    private var dwell: Task<Void, Never>?
    private var copies = NSPasteboard.general.changeCount
    private var own = -1
    private let queue = DispatchQueue(label: "taco.reader", qos: .userInitiated)

    public init() {}

    public func start() {
        guard !running else { return }
        running = true
        activation = NSWorkspace.shared.notificationCenter.addObserver(forName: NSWorkspace.didActivateApplicationNotification, object: nil, queue: .main) { [weak self] note in
            let app = note.userInfo?[NSWorkspace.applicationUserInfoKey] as? NSRunningApplication
            MainActor.assumeIsolated { self?.watch(app) }
        }
        clock = Timer.scheduledTimer(withTimeInterval: 1, repeats: true) { [weak self] _ in
            MainActor.assumeIsolated { self?.tick() }
        }
        copies = NSPasteboard.general.changeCount
        watch(NSWorkspace.shared.frontmostApplication)
    }

    public func stop() {
        guard running else { return }
        running = false
        activation.map(NSWorkspace.shared.notificationCenter.removeObserver)
        clock?.invalidate()
        (activation, clock) = (nil, nil)
        dwell?.cancel()
        unwatch()
        for pid in woken { AXUIElementSetAttributeValue(AXUIElementCreateApplication(pid), "AXEnhancedUserInterface" as CFString, kCFBooleanFalse) }
        woken = []
        lost()
    }

    // MARK: the app in front

    private func watch(_ app: NSRunningApplication?) {
        unwatch()
        guard let app, app.processIdentifier != getpid(), !Reader.barred(app.bundleIdentifier) else {
            watching(nil)
            return lost()
        }
        let pid = app.processIdentifier
        let element = AXUIElementCreateApplication(pid)
        AXUIElementSetMessagingTimeout(element, 0.25)
        // Chromium, in a browser or in an app made of one, says what is in its pages only to
        // software that asks it to.
        if Reader.chromium(app.bundleURL), !woken.contains(pid) { wake(element, pid: pid, name: app.localizedName ?? "an app") }
        var observer: AXObserver?
        guard AXObserverCreate(pid, { _, _, _, me in
            guard let me else { return }
            let reader = Unmanaged<Reader>.fromOpaque(me).takeUnretainedValue()
            MainActor.assumeIsolated { reader.poke() }
        }, &observer) == .success, let observer else { return lost() }
        Reader.listen(observer, to: element, as: self)
        CFRunLoopAddSource(CFRunLoopGetMain(), AXObserverGetRunLoopSource(observer), .commonModes)
        watched = Watched(pid: pid, element: element, name: app.localizedName ?? "", observer: observer)
        place = ""
        watching(watched?.name)
        poke()
    }

    /// Chromium is asked to say what is in its pages; one that could not hear the asking yet, as
    /// it starts, is asked again once it answers.
    private func wake(_ element: AXUIElement, pid: pid_t, name: String) {
        let said = ["AXManualAccessibility", "AXEnhancedUserInterface"].map { AXUIElementSetAttributeValue(element, $0 as CFString, kCFBooleanTrue) }
        if !said.allSatisfy({ $0 == .cannotComplete || $0 == .apiDisabled }) { woken.insert(pid) }
        told("reader: asked \(name) to show its pages (\(said.map { String($0.rawValue) }.joined(separator: ", ")))")
    }

    private static func listen(_ observer: AXObserver, to element: AXUIElement, as reader: Reader) {
        let me = Unmanaged.passUnretained(reader).toOpaque()
        for name in [kAXFocusedUIElementChangedNotification, kAXFocusedWindowChangedNotification, kAXValueChangedNotification, kAXSelectedTextChangedNotification, kAXTitleChangedNotification] {
            AXObserverAddNotification(observer, element, name as CFString, me)
        }
    }

    private func unwatch() {
        if let watched { CFRunLoopRemoveSource(CFRunLoopGetMain(), AXObserverGetRunLoopSource(watched.observer), .commonModes) }
        (watched, focused) = (nil, nil)
    }

    private func lost() {
        guard current != nil else { return }
        current = nil
        field(nil)
    }

    /// Apps say what changed many times over in a keystroke: it is looked at once.
    private func poke() {
        guard !poked else { return }
        poked = true
        Task { @MainActor in
            self.poked = false
            self.look()
        }
    }

    private func look() {
        guard let watched else { return lost() }
        let window = Reader.element(watched.element, kAXFocusedWindowAttribute)
        let title = window.flatMap { Reader.string($0, kAXTitleAttribute) } ?? ""
        if title != place {
            place = title
            settle()
        }
        var asked: CFTypeRef?
        let error = AXUIElementCopyAttributeValue(watched.element, kAXFocusedUIElementAttribute as CFString, &asked)
        let element = asked.flatMap { CFGetTypeID($0) == AXUIElementGetTypeID() ? unsafeDowncast($0, to: AXUIElement.self) : nil }
        if element == nil, error == .cannotComplete || error == .apiDisabled {
            // An app starting up, or one that turned taco away a moment ago, may answer in a
            // second; and what it would not be told to send while it could not answer, it is
            // told again once it does.
            if !watched.mute {
                self.watched?.mute = true
                told("reader: \(watched.name) won\u{2019}t say what has the focus (\(error.rawValue)), asking again each second")
            }
            let pid = watched.pid
            Task { @MainActor in
                try? await Task.sleep(for: .seconds(1))
                if self.watched?.pid == pid { self.poke() }
            }
        } else if element != nil, watched.mute {
            self.watched?.mute = false
            Reader.listen(watched.observer, to: watched.element, as: self)
            if let app = NSRunningApplication(processIdentifier: watched.pid), Reader.chromium(app.bundleURL), !woken.contains(watched.pid) {
                wake(watched.element, pid: watched.pid, name: watched.name)
            }
            told("reader: \(watched.name) answers now")
        }
        if let element, !(seen.map { CFEqual($0, element) } ?? false) {
            seen = element
            told("reader: \(watched.name): \(Reader.described(element))")
        }
        let same = focused.flatMap { old in element.map { CFEqual(old, $0) } } ?? false
        if !same, let old = focused, let was = current, Reader.gone(old) { wrote(was) }
        guard let element, let window, Reader.writable(element), let text = Reader.string(element, kAXValueAttribute) else {
            focused = nil
            return lost()
        }
        let caret = Reader.range(element)?.location ?? text.utf16.count
        var field = Field(id: fields, app: watched.name, place: place, text: text, caret: caret, around: current?.around)
        field.typeface = current?.typeface
        if !same {
            focused = element
            fields += 1
            (field.id, field.around, field.typeface) = (fields, nil, nil)
            for name in [kAXValueChangedNotification, kAXSelectedTextChangedNotification] {
                AXObserverAddNotification(watched.observer, element, name as CFString, Unmanaged.passUnretained(self).toOpaque())
            }
            surround(element, in: window)
        } else if let was = current, !Reader.blank(was.text), Reader.blank(text) {
            // The field emptied itself: what was in it was sent, and what is around it has grown.
            wrote(was)
            surround(element, in: window)
        }
        if let last = field.before.last { field.composing = Reader.composing && last.isASCII && last.isLetter }
        Reader.locate(element, &field)
        if field.mark == nil, !Reader.blank(text), unplaced != field.id {
            unplaced = field.id
            told("reader: \(watched.name): writing, caret not found (\(Reader.unplaced(element, field)))")
        }
        field.frame = Reader.frame(element).map(Reader.flip)
        field.window = Reader.frame(window).map(Reader.flip)
        guard field != current else { return }
        current = field
        self.field(field)
    }

    private func wrote(_ field: Field) {
        guard !Reader.blank(field.text) else { return }
        moment(Moment(at: Date(), kind: .wrote, app: field.app, place: field.place, text: field.text.trimmingCharacters(in: .whitespacesAndNewlines)))
    }

    /// What is on the screen around the field is read away from the main thread: a page can be
    /// thousands of things to ask about.
    private func surround(_ element: AXUIElement, in window: AXUIElement) {
        let (id, node) = (fields, Node(field: element, window: window))
        queue.async {
            let around = Reader.around(node.field, in: node.window)
            Task { @MainActor in
                guard self.current?.id == id else { return }
                self.current?.around = around
                self.field(self.current)
            }
        }
    }

    /// A window that has held a person a moment is read, and again every while it holds them.
    private func settle() {
        dwell?.cancel()
        dwell = Task { @MainActor in
            try? await Task.sleep(for: .seconds(1.5))
            guard !Task.isCancelled else { return }
            self.read()
        }
    }

    private func read() {
        guard let watched, let window = Reader.element(watched.element, kAXFocusedWindowAttribute), !place.isEmpty else { return }
        let (app, place, node) = (watched.name, place, Node(field: window, window: window))
        queue.async {
            let text = Reader.shown(node.window)
            guard text.count >= 40 else { return }
            Task { @MainActor in self.moment(Moment(at: Date(), kind: .read, app: app, place: place, text: text)) }
        }
    }

    private func tick() {
        ticks += 1
        if ticks % 10 == 0 { read() }
        let board = NSPasteboard.general
        guard board.changeCount != copies else { return }
        copies = board.changeCount
        let types = Set(board.types ?? [])
        guard copies != own, !types.contains(Reader.transient), !types.contains(Reader.concealed),
              let text = board.string(forType: .string)?.trimmingCharacters(in: .whitespacesAndNewlines), !text.isEmpty
        else { return }
        moment(Moment(at: Date(), kind: .copied, app: watched?.name ?? "", place: place, text: String(text.prefix(2000))))
    }

    // MARK: writing

    /// Words go into the field a person is in as if they had pasted them, which every app takes,
    /// whatever input method is on; what was on the clipboard is put back after.
    public func put(_ text: String) {
        let board = NSPasteboard.general
        let saved = (board.pasteboardItems ?? []).map { item in
            let copy = NSPasteboardItem()
            for type in item.types { item.data(forType: type).map { copy.setData($0, forType: type) } }
            return copy
        }
        board.clearContents()
        board.setString(text, forType: .string)
        // Clipboard managers leave alone what says it is passing through.
        board.setData(Data(), forType: Reader.transient)
        own = board.changeCount
        let source = CGEventSource(stateID: .combinedSessionState)
        for down in [true, false] {
            let event = CGEvent(keyboardEventSource: source, virtualKey: CGKeyCode(kVK_ANSI_V), keyDown: down)
            event?.flags = .maskCommand
            event?.post(tap: .cghidEventTap)
        }
        Task { @MainActor in
            try? await Task.sleep(for: .milliseconds(400))
            board.clearContents()
            if !saved.isEmpty { board.writeObjects(saved) }
            (self.own, self.copies) = (board.changeCount, board.changeCount)
        }
    }

    // MARK: what apps say

    private static let transient = NSPasteboard.PasteboardType("org.nspasteboard.TransientType")
    private static let concealed = NSPasteboard.PasteboardType("org.nspasteboard.ConcealedType")

    /// Apps where Tab is already the person's (terminals, code editors), and where what is typed
    /// is nobody's business (password managers).
    static func barred(_ bundle: String?) -> Bool {
        guard let bundle else { return true }
        return barredApps.contains(bundle) || bundle.hasPrefix("com.jetbrains.")
    }

    private static let barredApps: Set<String> = [
        "com.apple.Terminal", "com.googlecode.iterm2", "dev.warp.Warp-Stable", "net.kovidgoyal.kitty", "com.mitchellh.ghostty", "org.alacritty",
        "com.microsoft.VSCode", "com.todesktop.230313mzl4w4u92", "com.exafunction.windsurf", "com.apple.dt.Xcode", "dev.zed.Zed",
        "com.1password.1password", "com.agilebits.onepassword7", "com.bitwarden.desktop", "com.apple.Passwords", "com.apple.keychainaccess",
    ]

    /// Chromium's apps carry it as a framework named for the app: "Google Chrome Framework",
    /// "Electron Framework".
    nonisolated static func chromium(_ bundle: URL?) -> Bool {
        guard let frameworks = bundle?.appendingPathComponent("Contents/Frameworks"),
              let names = try? FileManager.default.contentsOfDirectory(atPath: frameworks.path)
        else { return false }
        return names.contains { $0.hasSuffix(" Framework.framework") }
    }

    /// The input method in use makes words of letters: Chinese, Japanese, Korean.
    static var composing: Bool {
        guard let source = TISCopyCurrentKeyboardInputSource()?.takeRetainedValue(),
              let raw = TISGetInputSourceProperty(source, kTISPropertyInputSourceLanguages)
        else { return false }
        let languages = Unmanaged<CFArray>.fromOpaque(raw).takeUnretainedValue() as? [String] ?? []
        return languages.first.map { ["zh", "ja", "ko"].contains(where: $0.hasPrefix) } ?? false
    }

    nonisolated static func blank(_ text: String) -> Bool {
        text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    /// A field written in at length: an area of text that can be changed and is not a password.
    nonisolated static func writable(_ element: AXUIElement) -> Bool {
        guard string(element, kAXRoleAttribute) == kAXTextAreaRole as String,
              string(element, kAXSubroleAttribute) != kAXSecureTextFieldSubrole as String
        else { return false }
        var settable = DarwinBoolean(false)
        if AXUIElementIsAttributeSettable(element, kAXValueAttribute as CFString, &settable) == .success, settable.boolValue { return true }
        // Chromium's editable pages do not say their value can be set; they do have a caret.
        var line: CFTypeRef?
        return AXUIElementCopyAttributeValue(element, kAXInsertionPointLineNumberAttribute as CFString, &line) == .success
    }

    /// What an element is, as far as writing in it goes.
    static func described(_ element: AXUIElement) -> String {
        let role = [string(element, kAXRoleAttribute), string(element, kAXSubroleAttribute)].compactMap { $0 }.joined(separator: "/")
        guard writable(element) else { return "\(role), not a field taco writes in" }
        guard let text = string(element, kAXValueAttribute) else { return "\(role), a field taco writes in; text unreadable" }
        var field = Field(id: 0, app: "", place: "", text: text, caret: range(element)?.location ?? text.utf16.count)
        locate(element, &field)
        let type = field.typeface.map { "\($0.name ?? "a font") at \(Int($0.size)) pt" } ?? "type unknown"
        guard field.mark == nil else { return "\(role), a field taco writes in; text read, caret found, \(type)" }
        return "\(role), a field taco writes in; text read, caret not found (\(unplaced(element, field)))"
    }

    /// Why the caret could not be found: what each way of asking answered, and which ways the
    /// element says it knows.
    static func unplaced(_ element: AXUIElement, _ field: Field) -> String {
        func said(_ object: CFTypeRef?) -> String {
            guard let object else { return "no answer" }
            guard let rect = value(object, .cgRect, CGRect.zero) else { return "not a rectangle" }
            return "\(Int(rect.minX)),\(Int(rect.minY)) \(Int(rect.width))×\(Int(rect.height))"
        }
        let width = field.before.last?.utf16.count ?? 0
        let caret = said(parameterized(element, kAXBoundsForRangeParameterizedAttribute, range: CFRange(location: field.caret, length: 0)))
        let character = width == 0 ? "none" : said(parameterized(element, kAXBoundsForRangeParameterizedAttribute, range: CFRange(location: field.caret - width, length: width)))
        var out: CFTypeRef?
        let selection = AXUIElementCopyAttributeValue(element, "AXSelectedTextMarkerRange" as CFString, &out)
        var markers = "selection \(selection.rawValue)"
        if let selected = out {
            markers += ", its box \(said(parameterized(element, "AXBoundsForTextMarkerRange", selected)))"
            let start = parameterized(element, "AXStartTextMarkerForTextMarkerRange", selected)
            let previous = parameterized(element, "AXPreviousTextMarkerForTextMarker", start)
            let pair = previous.flatMap { previous in start.flatMap { parameterized(element, "AXTextMarkerRangeForUnorderedTextMarkers", [previous, $0] as CFArray) } }
            markers += ", start \(start == nil ? "none" : "found"), before it \(previous == nil ? "none" : "found"), that character \(said(parameterized(element, "AXBoundsForTextMarkerRange", pair)))"
            markers += ", its text \((parameterized(element, "AXStringForTextMarkerRange", pair) as? String)?.count ?? -1) characters"
        }
        return "\(field.text.utf16.count) units, caret at \(field.caret); by range: caret \(caret), character before \(character); by markers: \(markers)"
    }

    /// The element is no more: the field it was went with what was sent from it.
    nonisolated static func gone(_ element: AXUIElement) -> Bool {
        var role: CFTypeRef?
        return AXUIElementCopyAttributeValue(element, kAXRoleAttribute as CFString, &role) == .invalidUIElement
    }

    nonisolated static func element(_ element: AXUIElement, _ name: String) -> AXUIElement? {
        var out: CFTypeRef?
        guard AXUIElementCopyAttributeValue(element, name as CFString, &out) == .success, let out, CFGetTypeID(out) == AXUIElementGetTypeID() else { return nil }
        return unsafeDowncast(out, to: AXUIElement.self)
    }

    nonisolated static func string(_ element: AXUIElement, _ name: String) -> String? {
        var out: CFTypeRef?
        guard AXUIElementCopyAttributeValue(element, name as CFString, &out) == .success else { return nil }
        return out as? String
    }

    nonisolated static func range(_ element: AXUIElement) -> CFRange? {
        var out: CFTypeRef?
        guard AXUIElementCopyAttributeValue(element, kAXSelectedTextRangeAttribute as CFString, &out) == .success, let out else { return nil }
        return value(out, .cfRange, CFRange())
    }

    nonisolated static func frame(_ element: AXUIElement) -> CGRect? {
        var position: CFTypeRef?
        var size: CFTypeRef?
        guard AXUIElementCopyAttributeValue(element, kAXPositionAttribute as CFString, &position) == .success,
              AXUIElementCopyAttributeValue(element, kAXSizeAttribute as CFString, &size) == .success,
              let position, let size,
              let origin = value(position, .cgPoint, CGPoint.zero), let extent = value(size, .cgSize, CGSize.zero)
        else { return nil }
        return CGRect(origin: origin, size: extent)
    }

    nonisolated static func value<T>(_ object: CFTypeRef, _ type: AXValueType, _ empty: T) -> T? {
        guard CFGetTypeID(object) == AXValueGetTypeID() else { return nil }
        let value = unsafeDowncast(object, to: AXValue.self)
        var out = empty
        return AXValueGetType(value) == type && AXValueGetValue(value, type, &out) ? out : nil
    }

    nonisolated static func bounds(_ element: AXUIElement, _ location: Int, _ length: Int) -> CGRect? {
        var range = CFRange(location: location, length: length)
        guard let parameter = AXValueCreate(.cfRange, &range) else { return nil }
        var out: CFTypeRef?
        guard AXUIElementCopyParameterizedAttributeValue(element, kAXBoundsForRangeParameterizedAttribute as CFString, parameter, &out) == .success, let out,
              let rect = value(out, .cgRect, CGRect.zero), rect.height > 0
        else { return nil }
        return rect
    }

    /// Where the caret is, where the line it is on begins, and the type at it: the words ahead
    /// are drawn from the one, wrap back to the other, and are set in the third.  Apps that count
    /// in characters are asked in characters; Chromium's pages, which do not answer that, in the
    /// text markers it took from WebKit.
    static func locate(_ element: AXUIElement, _ field: inout Field) {
        guard let (mark, margin, type) = byCharacters(element, field) ?? byMarkers(element, field) else {
            (field.mark, field.margin) = (nil, nil)
            return
        }
        (field.mark, field.margin, field.typeface) = (flip(mark), margin, type ?? field.typeface)
    }

    private static func byCharacters(_ element: AXUIElement, _ field: Field) -> (CGRect, CGFloat, Field.Typeface?)? {
        let caret = field.caret
        let last = field.before.last
        let newline = last?.isNewline ?? true
        // The character before the caret says where it is.  A caret has no width, and apps
        // answer for it as they please: Notes, with where its line begins.
        var mark: CGRect?
        if !newline, let width = last?.utf16.count, let character = bounds(element, caret - width, width) {
            mark = CGRect(x: character.maxX, y: character.minY, width: 0, height: character.height)
        }
        if mark == nil, var caret = bounds(element, caret, 0) {
            // After a newline the caret begins the line below it, whatever the app says: Notes
            // answers with the line the newline ends.
            if last?.isNewline == true, let ended = bounds(element, field.caret - 1, 1), caret.minY < ended.maxY - 1 {
                caret = CGRect(x: caret.minX, y: ended.maxY, width: 0, height: ended.height)
            }
            mark = caret
        }
        guard let mark else { return nil }
        let before = field.before.utf16
        let start = before.lastIndex(of: 10).map { before.distance(from: before.startIndex, to: $0) + 1 } ?? 0
        let margin = start == caret ? mark.minX : bounds(element, start, 1)?.minX ?? mark.minX
        let at = newline ? caret : caret - (last?.utf16.count ?? 1)
        let type = at < field.text.utf16.count ? typeface(parameterized(element, kAXAttributedStringForRangeParameterizedAttribute, range: CFRange(location: at, length: 1))) : nil
        return (mark, margin, type)
    }

    private static func byMarkers(_ element: AXUIElement, _ field: Field) -> (CGRect, CGFloat, Field.Typeface?)? {
        var out: CFTypeRef?
        guard AXUIElementCopyAttributeValue(element, "AXSelectedTextMarkerRange" as CFString, &out) == .success, let selected = out else { return nil }
        // Chromium cannot say where a range starts: what is at the caret is asked of the
        // caret's own box instead, once it is known.
        let start = parameterized(element, "AXStartTextMarkerForTextMarkerRange", selected)
        var mark: CGRect?
        var character: CFTypeRef?
        // As by characters: the character before the caret first, unless it ends the line above.
        if !(field.before.last?.isNewline ?? true), let start,
           let previous = parameterized(element, "AXPreviousTextMarkerForTextMarker", start),
           let range = parameterized(element, "AXTextMarkerRangeForUnorderedTextMarkers", [previous, start] as CFArray) {
            character = range
            if let last = rect(parameterized(element, "AXBoundsForTextMarkerRange", range)) {
                mark = CGRect(x: last.maxX, y: last.minY, width: 0, height: last.height)
            }
        }
        // A caret's own box is as wide as its line where the line is empty: it stands at its left.
        guard let mark = mark ?? rect(parameterized(element, "AXBoundsForTextMarkerRange", selected)).map({ CGRect(x: $0.minX, y: $0.minY, width: 0, height: $0.height) }) else { return nil }
        // Where lines begin and what type they are set in, the field's own text says as a whole:
        // its box begins where its lines do.  The type is asked for once a field.
        let all = parameterized(element, "AXTextMarkerRangeForUIElement", element)
        let margin = Reader.blank(field.text) ? mark.minX : rect(parameterized(element, "AXBoundsForTextMarkerRange", all))?.minX ?? mark.minX
        let type = field.typeface ?? typeface(parameterized(element, "AXAttributedStringForTextMarkerRange", character ?? all))
        return (mark, min(margin, mark.minX), type)
    }

    private nonisolated static func parameterized(_ element: AXUIElement, _ name: String, range: CFRange) -> CFTypeRef? {
        var range = range
        return AXValueCreate(.cfRange, &range).flatMap { parameterized(element, name, $0) }
    }

    private nonisolated static func parameterized(_ element: AXUIElement, _ name: String, _ parameter: CFTypeRef?) -> CFTypeRef? {
        guard let parameter else { return nil }
        var out: CFTypeRef?
        guard AXUIElementCopyParameterizedAttributeValue(element, name as CFString, parameter, &out) == .success else { return nil }
        return out
    }

    private nonisolated static func rect(_ object: CFTypeRef?) -> CGRect? {
        object.flatMap { value($0, .cgRect, CGRect.zero) }.flatMap { $0.height > 0 ? $0 : nil }
    }

    /// The font an app says a run of its text is in.
    nonisolated static func typeface(_ object: CFTypeRef?) -> Field.Typeface? {
        guard let object, CFGetTypeID(object) == CFAttributedStringGetTypeID() else { return nil }
        let string = unsafeDowncast(object, to: CFAttributedString.self) as NSAttributedString
        guard string.length > 0,
              let font = string.attribute(NSAttributedString.Key("AXFont"), at: 0, effectiveRange: nil) as? [String: Any],
              let size = (font["AXFontSize"] as? NSNumber)?.doubleValue, size > 0
        else { return nil }
        return Field.Typeface(name: font["AXFontName"] as? String, size: size)
    }

    /// Apps measure from the top of the first screen; AppKit from its bottom.
    static func flip(_ rect: CGRect) -> CGRect {
        let height = NSScreen.screens.first?.frame.height ?? 0
        return CGRect(x: rect.minX, y: height - rect.maxY, width: rect.width, height: rect.height)
    }

    // MARK: what is on the screen

    private struct Node: @unchecked Sendable {
        let field: AXUIElement
        let window: AXUIElement
    }

    /// What one element says of itself, in one question.
    private struct Said {
        var role = ""
        var value: String?
        var frame: CGRect?
        var children: [AXUIElement] = []
    }

    private nonisolated static let asked = [kAXRoleAttribute, kAXValueAttribute, kAXPositionAttribute, kAXSizeAttribute, kAXChildrenAttribute]

    private nonisolated static func said(_ element: AXUIElement) -> Said {
        var out: CFArray?
        guard AXUIElementCopyMultipleAttributeValues(element, asked as CFArray, AXCopyMultipleAttributeOptions(rawValue: 0), &out) == .success,
              let values = out as? [AnyObject], values.count == 5
        else { return Said() }
        var said = Said()
        said.role = values[0] as? String ?? ""
        said.value = values[1] as? String
        if let origin = value(values[2], .cgPoint, CGPoint.zero), let size = value(values[3], .cgSize, CGSize.zero) {
            said.frame = CGRect(origin: origin, size: size)
        }
        said.children = (values[4] as? [AXUIElement]) ?? []
        return said
    }

    /// The text of what is on the screen under `root`, in the order the app keeps it, split at
    /// `field`: what comes before it, and what after.  What lies outside `screen` is not looked
    /// into: it was not in front of anybody.
    private nonisolated static func text(under root: AXUIElement, on screen: CGRect?, splitting field: AXUIElement?, most: Int) -> (before: [String], after: [String]) {
        var (before, after) = ([String](), [String]())
        var past = false
        var stack = [root]
        var asked = 0
        while let element = stack.popLast(), asked < most {
            if let field, CFEqual(element, field) {
                past = true
                continue
            }
            asked += 1
            let said = said(element)
            if let frame = said.frame, frame.width > 0, frame.height > 0, let screen, !frame.intersects(screen) { continue }
            if said.role == kAXStaticTextRole as String || said.role == kAXTextAreaRole as String || said.role == kAXTextFieldRole as String,
               let text = said.value?.trimmingCharacters(in: .whitespacesAndNewlines), !text.isEmpty {
                if past { after.append(text) } else { before.append(text) }
            }
            stack.append(contentsOf: said.children.reversed())
        }
        return (before, after)
    }

    private nonisolated static func joined(_ lines: [String]) -> String {
        var kept: [String] = []
        for line in lines where line != kept.last { kept.append(line) }
        return kept.joined(separator: "\n")
    }

    /// What is around a field: from the field up, the nearest thing that holds enough to read.
    /// What came before the field, nearest it last, is most of it; what comes after, a little.
    nonisolated static func around(_ field: AXUIElement, in window: AXUIElement) -> String {
        let screen = frame(window)
        var node = element(field, kAXParentAttribute)
        var found = ""
        for _ in 0..<14 {
            guard let holder = node else { break }
            let (before, after) = text(under: holder, on: screen, splitting: field, most: 3000)
            let (said, then) = (String(joined(before).suffix(3000)), String(joined(after).prefix(500)))
            found = then.isEmpty ? said : said + "\n[the field]\n" + then
            if found.count >= 1500 || string(holder, kAXRoleAttribute) == kAXWindowRole as String { break }
            node = element(holder, kAXParentAttribute)
        }
        return found
    }

    /// All a window shows, as text.
    nonisolated static func shown(_ window: AXUIElement) -> String {
        String(joined(text(under: window, on: frame(window), splitting: nil, most: 4000).before).prefix(4000))
    }
}
