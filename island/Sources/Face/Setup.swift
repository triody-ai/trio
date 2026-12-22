import Hand
import Sessions
import SwiftUI

/// Something taco needs of the Mac it is on before it is all there.
public enum Need: Hashable, Sendable, CaseIterable {
    /// Leave to use the microphone.
    case microphone
    /// A far end for taco's voice: a key MOSS-Live takes, or a cesium server that answers.
    case voice
    /// A place in Claude Code: every session it runs tells taco what it does.
    case claude
}

public enum Standing: Equatable, Sendable {
    case unmet
    /// It is being asked for.
    case asking
    case met
    /// Whoever was asked said no; why, in a line a person can act on.
    case refused(String)
    /// There is nobody to ask: no Claude Code on this Mac.
    case absent
}

/// The first run, a stage at a time: what taco needs, each of them had before the next is asked
/// for, so that taco works when it is over; then how it is used, shown; then used, once.
public enum Stage: Int, Sendable, CaseIterable {
    case hello, microphone, voice, claude, lesson, ready

    var need: Need? {
        switch self {
        case .hello, .lesson, .ready: nil
        case .microphone: .microphone
        case .voice: .voice
        case .claude: .claude
        }
    }

    /// The stage after this one: the next that has something to ask.  What the Mac has already is
    /// not asked for again.
    public func next(_ standing: [Need: Standing]) -> Stage {
        Stage.allCases.first { stage in stage.rawValue > rawValue && stage.need.map { standing[$0] != .met } ?? true } ?? .ready
    }
}

/// The first job, as the last page of the first run follows it: taco is learnt by using it once,
/// on something real, and the page says where that one job has got to.
public enum First: Equatable, Sendable {
    /// Nothing has been asked for yet.
    case asking
    /// It is on a card under the notch, for Tab.
    case offered
    /// Claude Code has it; what it is doing, in a line, once it says.
    case working(String)
    /// It is done, and Tab has taco say what came of it.
    case done
    case told
}

/// Somewhere a person is sent for what taco cannot give.
public enum Site: Hashable, Sendable {
    case moss, openai, cesium, claude, codex, deepseek

    /// The far ends taco's voice can go through, in the order they are offered.
    public static let voices: [Site] = [.moss, .openai, .cesium]

    public var name: String {
        switch self {
        case .moss: "MOSS-Live"
        case .openai: "OpenAI"
        case .cesium: "Trio"
        case .claude: "Claude Code"
        case .codex: "Codex"
        case .deepseek: "DeepSeek"
        }
    }

    /// What is typed for it: a server's address for Trio, a key for the rest.
    public var asks: String {
        self == .cesium ? "server address" : "API key"
    }

    public var url: URL {
        switch self {
        case .moss: URL(string: "https://platform.moss.cn")!
        case .codex: URL(string: "https://developers.openai.com/codex/cli")!
        case .openai: URL(string: "https://platform.openai.com/api-keys")!
        case .cesium: URL(string: "https://github.com/triody-ai/trio-engine/blob/main/docs/cookbook/realtime-venus.md")!
        case .claude: URL(string: "https://claude.com/claude-code")!
        case .deepseek: URL(string: "https://platform.deepseek.com/api_keys")!
        }
    }

    /// Where its account is topped up.
    public var topUp: URL {
        switch self {
        case .deepseek: URL(string: "https://platform.deepseek.com/top_up")!
        case .openai: URL(string: "https://platform.openai.com/settings/organization/billing/overview")!
        default: url
        }
    }
}

/// How a kept key last did when it was tried: being tried, answered in so many milliseconds,
/// good but of an account with nothing left to spend, or refused and why.
public enum Check: Equatable, Sendable {
    case trying
    case answered(Int)
    case spent
    case refused(String)
}

/// How writing ahead has gone today, and where it is now.
public struct Lately: Equatable, Sendable {
    /// The app in front, where taco may read it, and whether the focus there is on a field it
    /// writes in.
    public var app: String?
    public var field = false
    public var predicting = false
    public var offered = 0
    public var taken = 0
    /// How long the model took each time it was asked today, in seconds.
    public var took: [Double] = []
    /// The day these are of.
    public var day = ""

    public init() {}
}

/// What a person asks for in taco's window.
public enum Wish: Equatable, Sendable {
    /// Leave to use the microphone; where it was refused, the way to where it is given.
    case microphone
    case key(String)
    /// taco's voice goes through this far end from now on.
    case far(Site)
    /// The key kept for a service is let go of, or tried again.
    case forget(Site)
    case test(Site)
    case claude(Bool)
    /// Claude Code is looked for again: a person has installed it since.
    case find
    case login(Bool)
    case codingBackend(CodingBackend)
    case sounds(Bool)
    case shown(Int)
    case sleep(Double?)
    /// Where hearing taco's name on this Mac was refused, the way to where it is given.
    case wake
    /// taco is turned on, or off.
    case turn(Bool)
    case site(Site)
    /// The first run is over.
    case welcomed
    /// A person wants to be where a job of taco's is.
    case open(Row)
    /// Where Claude Code itself shows it: a terminal.
    case terminal(Row)
    /// Jobs no project is named for go to this folder from now on.
    case usual(String)
    case project
    /// What taco heard, said and did, as it wrote it down.
    case log
    /// taco is drawn in this colour from now on.
    case theme(Theme)
    /// taco writes ahead of a person in other apps, or stops.
    case ahead(Bool)
    /// Leave to read other apps: macOS is asked, or where it was asked, its settings are opened.
    case sight
    /// A key DeepSeek takes, for writing ahead.
    case pen(String)
    case quit
}

/// The pages of taco's window, after the first run.
public enum Room: String, CaseIterable, Sendable {
    case voice, jobs, ahead, settings

    var title: String {
        switch self {
        case .voice: "Voice"
        case .jobs: "Jobs"
        case .ahead: "Write Ahead"
        case .settings: "Settings"
        }
    }
}

/// What taco's window shows, and what a person asks for in it.  Whoever knows the Mac writes how
/// each need stands; the views only read, and say what was wished.
@MainActor
public final class Setup: ObservableObject {
    @Published public var coding = CodingBackend.resolve(environment: [:], saved: nil)
    public var codingName: String { coding.backend.name }
    @Published public var standing: [Need: Standing] = [.microphone: .unmet, .voice: .unmet, .claude: .unmet]
    /// The stage of the first run a person is at; nil once it is over, and the window is settings.
    @Published public var stage: Stage?
    /// The voice the window shows: yours while the microphone is tried, the line's after.
    @Published public var voice: Voice = .listening
    /// taco heard something: the first run has shown that it does.
    @Published public var heard = false
    @Published public var first = First.asking
    /// Why taco does not hear; nil while it does.  And how the line to the model is.
    @Published public var silence: Silence? = .off
    @Published public var health = Health()
    /// The far end taco's voice goes through, as it was chosen; what the line's far end is called,
    /// and whether it is paid for by the minute.
    @Published public var far = Site.moss
    @Published public var through = "MOSS-Live"
    @Published public var metered = true
    /// A project a job could go to, for an example of what to say.
    @Published public var place: String?
    /// Whether taco opens at login; nil where it cannot, because it is not run as an app.
    @Published public var login: Bool?
    @Published public var sounds = true
    /// How many sessions the notch lists under a mouse before it folds the rest.
    @Published public var shown = Scene.shown
    /// How long taco waits, with nothing said to it, before it sleeps; nil for never.  And whether
    /// it can be woken by its name: it sleeps only where it can.
    @Published public var sleep: Double? = 180
    @Published public var wake = Standing.unmet
    /// The sessions taco began for its jobs, newest first.
    @Published public var jobs: [Row] = []
    /// Where a job can go, and where one that names no project goes.
    @Published public var projects: [String] = []
    @Published public var usual: String?
    /// The page the window is at.
    @Published public var room: Room = .voice
    /// Whether a person wants taco to write ahead of them; whether taco may read other apps, and
    /// has a key for the model that writes.
    @Published public var ahead = false
    @Published public var sight = Standing.unmet
    @Published public var pen = Standing.unmet
    /// The keys kept, as the window shows them: their last four characters, and how each did
    /// when it was last tried.
    @Published public var keys: [Site: String] = [:]
    @Published public var checks: [Site: Check] = [:]
    /// What each paid service has cost, and how long what is left lasts.
    @Published public var spend: [Site: Spend] = [:]
    @Published public var lately = Lately()
    @Published public var theme = Theme.seal {
        didSet { Ink.theme = theme }
    }
    public var version = ""
    public var wish: (Wish) -> Void = { _ in }

    public init() {}

    public func next() {
        if let stage { self.stage = stage.next(standing) }
    }
}

/// A stage of the first run as it reads now: its words, and what its buttons do.
struct Page: Equatable {
    struct Act: Equatable {
        let label: String
        let deed: Deed
    }

    enum Deed: Equatable {
        case next
        case wish(Wish)
        /// What was typed is dialled: a MOSS-Live key, or a cesium server's address.
        case key
        /// The first run ends, with what was chosen on its last page.
        case done
    }

    var title: String
    var words: String
    /// What went wrong, where something did.
    var trouble: String?
    var small: String?
    /// The key is typed here, for the far end chosen above it.
    var field = false
    /// Whether taco opens at login is chosen here.
    var login = false
    /// How a job is handed over, a step a line.
    var steps: [Step] = []

    struct Step: Equatable {
        let label: String
        let words: String
        var state = State.now

        enum State: Equatable {
            case past, now, later
        }
    }
    /// Nil while what was asked for is awaited.
    var main: Act?
    var waiting: String?
    var other: [Act] = []

    init(_ stage: Stage, standing: [Need: Standing], heard: Bool = false, first: First = .asking, login: Bool = false, place: String? = nil, codingName: String = "Codex", far: Site = .moss) {
        switch (stage, stage.need.flatMap { standing[$0] } ?? .unmet) {
        case (.hello, _):
            title = "taco"
            words = "A voice in your Mac\u{2019}s notch. Say what you want done. What it can\u{2019}t do itself, it hands to \(codingName)."
            main = Act(label: "Get Started", deed: .next)

        case (.microphone, .met):
            title = "That\u{2019}s you"
            words = "The ring lights up with your voice. While taco is on, it hears what you say; click the ring in the notch, and it stops."
            main = Act(label: "Continue", deed: .next)
        case (.microphone, .refused(let why)):
            title = "It listens while it\u{2019}s on"
            words = "taco hears through your Mac\u{2019}s microphone. Click the ring in the notch, and the microphone closes."
            trouble = why
            main = Act(label: "Open System Settings", deed: .wish(.microphone))
        case (.microphone, let standing):
            title = "It listens while it\u{2019}s on"
            words = "taco hears through your Mac\u{2019}s microphone. Click the ring in the notch, and the microphone closes."
            main = standing == .asking ? nil : Act(label: "Allow Microphone", deed: .wish(.microphone))
            waiting = "Waiting for your answer\u{2026}"

        case (.voice, let standing):
            title = "Give it a voice"
            words = "taco speaks through MOSS-Live, OpenAI, or a cesium server of your own. Choose one and paste its \(far.asks): it is kept on this Mac for you alone to read, and goes nowhere but there."
            small = "While taco is on, what your microphone hears is sent there. MOSS-Live bills by the minute, OpenAI by what is said. Turn taco off in the notch, and the microphone closes."
            field = true
            if case .refused(let why) = standing { trouble = why }
            main = standing == .asking ? nil : Act(label: "Continue", deed: .key)
            waiting = "Trying it\u{2026}"
            other = [Act(label: far == .cesium ? "How to Serve One" : "Get a Key", deed: .wish(.site(far)))]

        case (.claude, .absent) where codingName == "Codex":
            title = "Codex isn’t here yet"
            words = "Install the Codex CLI and sign in, then come back here."
            main = Act(label: "Check Again", deed: .wish(.find))
            other = [Act(label: "Get Codex", deed: .wish(.site(.codex)))]
        case (.claude, let standing) where codingName == "Codex":
            title = standing == .met ? "Codex is installed" : "Looking for Codex"
            words = "taco uses the Codex CLI on this Mac."
            main = switch standing {
            case .asking: nil
            case .met: Act(label: "Continue", deed: .next)
            default: Act(label: "Check Again", deed: .wish(.find))
            }
            waiting = "Checking for Codex…"

        case (.claude, let standing) where codingName == "dsh":
            title = standing == .met ? "dsh is installed" : "Checking for dsh"
            words = "taco uses the local dsh headless profile. Make sure dsh is on PATH and the profile can answer a task."
            main = switch standing {
            case .asking: nil
            case .met: Act(label: "Continue", deed: .next)
            default: Act(label: "Check Again", deed: .wish(.find))
            }
            waiting = "Checking for dsh…"

        case (.claude, .absent):
            title = "Claude Code isn\u{2019}t here yet"
            words = "taco hands its work to Claude Code. Install it, then come back here."
            main = Act(label: "Check Again", deed: .wish(.find))
            other = [Act(label: "Get Claude Code", deed: .wish(.site(.claude)))]
        case (.claude, let standing):
            title = "Bring in Claude Code"
            words = "See every Claude Code session in the notch, and answer what one asks without leaving what you\u{2019}re doing. taco adds itself to Claude Code as a plugin, and touches nothing else of your settings."
            if case .refused(let why) = standing { trouble = why }
            main = standing == .asking ? nil : Act(label: "Connect Claude Code", deed: .wish(.claude(true)))
            waiting = "Asking Claude Code\u{2026}"

        case (.lesson, _):
            // The lesson is drawn by itself (`Lesson`); the page is its buttons.
            title = "How it works"
            words = ""
            main = Act(label: "Continue", deed: .next)

        case (.ready, _):
            // What the lesson showed, done for real: the page follows a person's first job from
            // what is said to what came of it, and is over when taco has said so.
            let beat: Int
            var doing = ""
            switch first {
            case .asking:
                beat = 0
                title = heard ? "It heard you" : "Try it now"
                words = heard
                    ? "Now ask for something it can\u{2019}t do by itself."
                    : "There is no name to call and no key to hold. Say it out loud, as you would to a person."
            case .offered:
                beat = 1
                title = "Look up"
                words = "Your job is under the notch, with where it will go. Press Tab to send it. Say more, and it changes."
            case .working(let now):
                beat = 2
                doing = now
                title = "\(codingName) has it"
                words = "Go back to what you were doing. The notch lights up when it\u{2019}s done."
            case .done:
                beat = 2
                title = "It\u{2019}s done"
                words = "Press Tab, and taco tells you what came of it."
            case .told:
                beat = 3
                title = "That\u{2019}s taco"
                words = "Ask for anything, from anywhere, while it\u{2019}s on. Hover over the notch to see every session."
            }
            let state = { (at: Int) -> Step.State in at < beat ? .past : at == beat ? .now : .later }
            steps = [
                Step(label: "SAY", words: "\u{201C}What did I get done in \(place ?? "my project") this week?\u{201D}", state: state(0)),
                Step(label: "TAB", words: "Send it from the card under the notch.", state: state(1)),
                Step(label: "HEAR", words: doing.isEmpty ? "taco tells you what came of it." : doing, state: state(2)),
            ]
            self.login = login
            if beat == 3 {
                main = Act(label: "Done", deed: .done)
            } else {
                waiting = ""
                if codingName != "Claude Code", place == nil {
                    main = Act(label: "Choose Project", deed: .wish(.project))
                }
                other = [Act(label: "Skip", deed: .done)]
            }
        }
    }
}
