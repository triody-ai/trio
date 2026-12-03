import AppKit
import Sessions
import SwiftUI

/// A session as a person reads it: what was asked, what Claude Code said and did, and how it
/// stands now.  Whoever knows the session writes it here; the window only reads.
@MainActor
public final class Reading: ObservableObject {
    @Published public var row: Row?
    @Published public var said: [Said] = []
    /// taco can say what came of it, when asked.
    @Published public var hears = false
    /// What was sent to it and is not in what it has said yet: shown, dim, where it will be.
    @Published public var pending: String?
    /// Why what was sent last did not go.
    @Published public var refused: String?
    /// The microphone is making words for the window, and what it has made of them so far.
    @Published public var dictating = false
    @Published public var dictated = ""
    /// Why words cannot be said into the window; nil where they can.
    @Published public var unspeakable: String?

    /// The commands the session takes after a slash, and what the person has chosen so far of the
    /// answers to what it asks.
    @Published public var commands: [Command] = []
    /// What is being typed to it, not sent yet.
    @Published public var draft = ""
    @Published public var picks: [String: [String]] = [:]

    public var answer: (Ask, Reply) -> Void = { _, _ in }
    /// Something more for the session to do, typed or said.
    public var send: (Row, String) -> Void = { _, _ in }
    /// The microphone is to make words for the window, or is to stop.
    public var dictate: (Bool) -> Void = { _ in }
    public var hear: (Row) -> Void = { _ in }
    /// The session is gone on with where Claude Code itself shows it: in a terminal.
    public var attach: (Row) -> Void = { _ in }

    public init() {}

    /// What was typed while the session asks: an answer of the person's own to the first of its
    /// questions not yet answered, or else what it is to do instead.
    public func reply(_ ask: Ask, _ words: String) {
        guard case .questions(let questions) = ask.kind else { return answer(ask, .no(words)) }
        let open = questions.first { (picks[$0.text] ?? []).isEmpty } ?? questions.last
        if let open { picks[open.text] = [words] }
        let answers = Reading.answers(questions, picks)
        if answers.count == questions.count { answer(ask, .answers(answers)) }
    }

    /// The questions answered so far, each by what was chosen of it, or typed.
    static func answers(_ questions: [Question], _ picks: [String: [String]]) -> [String: String] {
        Dictionary(uniqueKeysWithValues: questions.compactMap { question in
            picks[question.text].flatMap { $0.isEmpty ? nil : (question.text, $0.joined(separator: ", ")) }
        })
    }
}

/// The window a session is read in.  There is one: a session clicked takes the place of the one
/// that was there.
@MainActor
public final class Pane: NSObject, NSWindowDelegate {
    private let reading: Reading
    private var window: NSWindow?

    public init(reading: Reading) {
        self.reading = reading
    }

    public var visible: Bool { window?.isVisible ?? false }

    public func show() {
        let window = window ?? make()
        self.window = window
        NSApp.setActivationPolicy(.regular)
        if !window.isVisible { window.center() }
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
    }

    public func windowWillClose(_ notification: Notification) {
        Pane.closing(notification.object as? NSWindow)
    }

    /// taco is in the Dock while one of its windows is open, and is the notch alone when none is.
    static func closing(_ window: NSWindow?) {
        let open = NSApp.windows.contains { $0 !== window && $0.isVisible && $0.styleMask.contains(.titled) }
        if !open { NSApp.setActivationPolicy(.accessory) }
    }

    private func make() -> NSWindow {
        let host = NSHostingController(rootView: Conversation(reading: reading))
        host.safeAreaRegions = []
        let window = NSWindow(contentViewController: host)
        window.styleMask = [.titled, .closable, .resizable, .miniaturizable, .fullSizeContentView]
        window.titlebarAppearsTransparent = true
        window.titleVisibility = .hidden
        window.title = "taco"
        window.backgroundColor = NSColor(Ink.night)
        window.appearance = NSAppearance(named: .darkAqua)
        window.setContentSize(Conversation.size)
        window.contentMinSize = CGSize(width: 460, height: 420)
        window.isReleasedWhenClosed = false
        window.setFrameAutosaveName("taco.conversation")
        window.delegate = self
        return window
    }
}
