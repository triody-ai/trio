import Sessions
import SwiftUI

/// taco's window after the first run: what taco is doing and has done, where its jobs go, and its
/// settings.  The notch is taco; this is where it is looked at from a chair.
struct Home: View {
    @ObservedObject var setup: Setup

    static let size = CGSize(width: 820, height: 580)

    var body: some View {
        HStack(spacing: 0) {
            Side(setup: setup)
            Rectangle().fill(Ink.wash1.opacity(0.7)).frame(width: 1)
            ScrollView {
                Group {
                    switch setup.room {
                    case .home: Today(setup: setup)
                    case .jobs: Jobs(setup: setup)
                    case .projects: Projects(setup: setup)
                    case .settings: SettingsPage(setup: setup)
                    }
                }
                .padding(.horizontal, 40)
                .padding(.top, 48)
                .padding(.bottom, 36)
                .frame(maxWidth: .infinity, alignment: .topLeading)
                .id(setup.room)
                .transition(.opacity.combined(with: .offset(y: 6)))
            }
            .scrollIndicators(.never)
        }
        .frame(width: Home.size.width, height: Home.size.height)
        .animation(.easeOut(duration: 0.18), value: setup.room)
    }
}

/// The side of the window: the mark, how taco stands, and the pages.
private struct Side: View {
    @ObservedObject var setup: Setup

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack(spacing: 10) {
                Hole(voice: setup.voice, size: 26, cells: 24)
                VStack(alignment: .leading, spacing: 2) {
                    Text("taco").font(Ink.text(16, .semibold)).foregroundStyle(Ink.ink)
                    Text(Hearing.word(setup.silence)).font(Ink.label(8.5)).tracking(1.1).foregroundStyle(Hearing.tone(setup.silence))
                        .id(setup.silence).transition(.opacity)
                }
            }
            .padding(.top, 46)
            .padding(.bottom, 26)
            .padding(.horizontal, 6)
            ForEach(Room.allCases, id: \.self) { room in
                Button { setup.room = room } label: { Item(room: room, here: setup.room == room, count: count(room)) }
                    .buttonStyle(.plain)
            }
            Spacer()
            HStack {
                Text("taco \(setup.version)").font(Ink.mono(10)).foregroundStyle(Ink.wash3)
                Spacer()
                Button("Quit") { setup.wish(.quit) }.buttonStyle(Quiet())
            }
            .padding(.horizontal, 6)
            .padding(.bottom, 18)
        }
        .padding(.horizontal, 14)
        .frame(width: 212)
        .frame(maxHeight: .infinity)
        .background(Color.black.opacity(0.28))
        .animation(.easeOut(duration: 0.2), value: setup.silence)
    }

    private func count(_ room: Room) -> Int? {
        switch room {
        case .jobs: setup.jobs.filter { $0.phase != .idle }.count
        default: nil
        }
    }

    private struct Item: View {
        let room: Room
        let here: Bool
        let count: Int?
        @State private var hovered = false

        var body: some View {
            HStack(spacing: 11) {
                Pixels(rows: Item.glyph(room), palette: ["1": here ? Ink.seal : Ink.ink3], cell: 1.5)
                Text(room.title).font(Ink.text(13, here ? .semibold : .regular)).foregroundStyle(here ? Ink.ink : Ink.ink2)
                Spacer()
                if let count, count > 0 {
                    Text("\(count)").font(Ink.mono(10.5)).monospacedDigit().foregroundStyle(Ink.pine)
                }
            }
            .padding(.horizontal, 10)
            .frame(height: 32)
            .background(RoundedRectangle(cornerRadius: 8, style: .continuous).fill(Color.white.opacity(here ? 0.08 : hovered ? 0.04 : 0)))
            .contentShape(Rectangle())
            .onHover { hovered = $0 }
            .animation(.easeOut(duration: 0.12), value: hovered)
        }

        /// triody-web's seven-cell glyphs.
        static func glyph(_ room: Room) -> [String] {
            let rows: String
            switch room {
            case .home: rows = "0011100 0100010 1000001 1000001 1000001 0100010 0011100"
            case .jobs: rows = "1111111 0000000 1111111 0000000 1111111 0000000 1111111"
            case .projects: rows = "1111100 1000010 1011001 1000001 1011101 1000001 1111111"
            case .settings: rows = "0001000 0111110 0110110 1101011 0110110 0111110 0001000"
            }
            return rows.split(separator: " ").map(String.init)
        }
    }
}

/// How taco stands, said in the window's two ways: a word, and a sentence.
enum Hearing {
    static func word(_ silence: Silence?) -> String {
        switch silence {
        case nil: "LISTENING"
        case .dialling: "CALLING"
        case .off: "OFF"
        case .unset: "NO VOICE"
        case .deaf: "NO MICROPHONE"
        case .barred: "KEY REFUSED"
        }
    }

    static func tone(_ silence: Silence?) -> Color {
        switch silence {
        case nil: Ink.seal
        case .dialling, .off, .unset: Ink.ink3
        case .deaf, .barred: Ink.seal
        }
    }
}

// MARK: Home

/// The first page: taco itself, how it stands and the switch for it, what to say to it, and what
/// it has at work.
private struct Today: View {
    @ObservedObject var setup: Setup

    private var on: Bool { setup.silence == nil || setup.silence == .dialling }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack(alignment: .center, spacing: 30) {
                Hole(voice: setup.voice, size: 132, cells: 24)
                VStack(alignment: .leading, spacing: 0) {
                    Text(headline).font(Ink.text(26, .semibold)).foregroundStyle(Ink.ink)
                        .id(headline).transition(.opacity)
                    Text(sentence).font(Ink.text(13.5)).foregroundStyle(Ink.ink2).lineSpacing(4)
                        .fixedSize(horizontal: false, vertical: true).padding(.top, 8)
                    HStack(spacing: 14) {
                        Button(on ? "Turn Off" : "Turn On") { setup.wish(.turn(!on)) }
                            .buttonStyle(Pill(filled: !on))
                        Text("or click the ring in the notch").font(Ink.text(11.5)).foregroundStyle(Ink.ink3)
                    }
                    .padding(.top, 18)
                }
                Spacer(minLength: 0)
            }
            .padding(.bottom, 34)

            Heading("Try saying")
            VStack(alignment: .leading, spacing: 8) {
                ForEach(examples, id: \.self) { example in
                    HStack(spacing: 12) {
                        Text("\u{201C}\(example)\u{201D}").font(Ink.text(13.5)).foregroundStyle(Ink.ink)
                        Spacer()
                    }
                    .padding(.horizontal, 16).frame(height: 40)
                    .background(Card())
                }
                Text("Say more to change the job before it goes. Tab sends it, Esc drops it.")
                    .font(Ink.text(11.5)).foregroundStyle(Ink.ink3).padding(.top, 4)
            }
            .padding(.bottom, 32)

            Heading("At work")
            let working = setup.jobs.filter { $0.phase != .idle && $0.phase != .done }
            if working.isEmpty {
                Empty(words: "Nothing is at work. Whatever taco hands to Claude Code shows here while it is being done.")
            } else {
                VStack(spacing: 6) {
                    ForEach(working) { row in JobRow(row: row) { setup.wish(.open(row)) } }
                }
            }

            HStack(spacing: 10) {
                Figure(number: setup.jobs.count, label: "JOBS HANDED OVER")
                Figure(number: setup.jobs.filter { $0.phase == .done || $0.phase == .idle }.count, label: "FINISHED")
                Figure(number: setup.jobs.map(\.used).reduce(0, +), label: "TOOLS USED")
            }
            .padding(.top, 32)
        }
        .animation(.easeOut(duration: 0.2), value: setup.silence)
    }

    private var headline: String {
        switch setup.silence {
        case nil: "Listening"
        case .dialling: "Calling MOSS-Live\u{2026}"
        case .off: "taco is off"
        case .unset: "taco has no voice yet"
        case .deaf: "taco can\u{2019}t hear"
        case .barred: "MOSS-Live refused the key"
        }
    }

    private var sentence: String {
        switch setup.silence {
        case nil: "Say what you want done. What taco can\u{2019}t do itself, it hands to Claude Code, and tells you what came of it."
        case .dialling: "The microphone opens as soon as the line does."
        case .off: "The microphone is closed: nothing is heard, and nothing is sent. Your sessions still show in the notch."
        case .unset: "Add a MOSS-Live key in Settings, and taco can hear and speak."
        case .deaf: "Allow the microphone in Settings."
        case .barred: "Put another key in Settings."
        }
    }

    private var examples: [String] {
        let place = setup.place ?? "cesium"
        return ["The tests in \(place) are failing. Take a look.", "查一下南昌和上海今天的天气", "把今天产品会的笔记整理成纪要"]
    }
}

// MARK: Jobs

/// Every job taco handed over, newest first: what it was, where, how it stands, and what Claude
/// Code said at the end.  A click is being there.
private struct Jobs: View {
    @ObservedObject var setup: Setup

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            Title("Jobs", "Everything taco has handed to Claude Code. Click one to go to its session.")
            if setup.jobs.isEmpty {
                Empty(words: "No jobs yet. Say what you want done, and send it with Tab.")
            } else {
                VStack(spacing: 6) {
                    ForEach(setup.jobs) { row in JobRow(row: row, full: true) { setup.wish(.open(row)) } }
                }
            }
        }
    }
}

/// A job, as a row of the window: its phase, its words, where it is, and under it what it is doing
/// or, once it is done, what Claude Code said last.
private struct JobRow: View {
    let row: Row
    var full = false
    let open: () -> Void
    @State private var hovered = false

    var body: some View {
        Button(action: open) {
            VStack(alignment: .leading, spacing: 7) {
                HStack(alignment: .firstTextBaseline, spacing: 0) {
                    Ticking { Glyph(phase: row.phase, tick: $0) }
                        .alignmentGuide(.firstTextBaseline) { $0[.bottom] - 2 }
                        .padding(.trailing, 12)
                    Text(row.name).font(Ink.text(13.5, .medium)).foregroundStyle(Ink.ink).lineLimit(1)
                    Text((row.cwd as NSString).lastPathComponent).font(Ink.mono(11)).foregroundStyle(Ink.ink3).lineLimit(1).fixedSize().padding(.leading, 10)
                    Spacer(minLength: 12)
                    if row.used > 0 {
                        Text("\(row.used) \(row.used == 1 ? "TOOL" : "TOOLS")").font(Ink.label(8.5)).tracking(1.1).foregroundStyle(Ink.wash3).fixedSize().padding(.trailing, 12)
                    }
                    Text(state.0).font(Ink.label()).tracking(1.2).foregroundStyle(state.1).fixedSize()
                }
                if let under {
                    Text(under).font(row.phase == .working ? Ink.mono(11) : Ink.text(12)).foregroundStyle(Ink.ink2)
                        .lineSpacing(3).lineLimit(full ? 3 : 1).truncationMode(.tail)
                        .padding(.leading, 26)
                }
            }
            .padding(.horizontal, 16).padding(.vertical, 13)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(Card(lit: hovered))
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .onHover { hovered = $0 }
        .help("Go to this session")
        .animation(.easeOut(duration: 0.12), value: hovered)
    }

    private var under: String? {
        switch row.phase {
        case .working: row.doing.map(\.line)
        case .asking(let ask): "Asks to use \(ask.tool): \(ask.what)"
        case .done, .idle: row.said
        }
    }

    private var state: (String, Color) {
        switch row.phase {
        case .working: ("WORKING", Ink.pine)
        case .asking: ("NEEDS YOU", Ink.seal)
        case .done: ("DONE", Ink.ink)
        case .idle: ("FINISHED", Ink.wash3)
        }
    }
}

// MARK: Projects

/// Where jobs go: the folders Claude Code has worked in and trusts, and the one a job that names
/// none goes to.
private struct Projects: View {
    @ObservedObject var setup: Setup

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            Title("Projects", "Where taco sends jobs: the folders Claude Code has worked in and trusts. Say a project\u{2019}s name, and the job goes there.")
            if setup.projects.isEmpty {
                Empty(words: "Claude Code hasn\u{2019}t worked in a folder yet. Run claude in a project once, and it shows here.")
            } else {
                VStack(spacing: 6) {
                    ForEach(setup.projects, id: \.self) { folder in
                        Project(folder: folder, usual: folder == setup.usual) { setup.wish(.usual(folder)) }
                    }
                }
                Text("A job that names no project, like the weather, goes to the default: the project the last job went to, until you choose one.")
                    .font(Ink.text(11.5)).foregroundStyle(Ink.ink3).lineSpacing(3).fixedSize(horizontal: false, vertical: true)
                    .padding(.top, 14)
            }
        }
    }

    private struct Project: View {
        let folder: String
        let usual: Bool
        let choose: () -> Void
        @State private var hovered = false

        var body: some View {
            HStack(spacing: 14) {
                Pixels(rows: ["1111100", "1000010", "1011001", "1000001", "1011101", "1000001", "1111111"], palette: ["1": usual ? Ink.seal : Ink.ink3], cell: 1.5)
                VStack(alignment: .leading, spacing: 3) {
                    Text((folder as NSString).lastPathComponent).font(Ink.text(13.5, .medium)).foregroundStyle(Ink.ink)
                    Text((folder as NSString).abbreviatingWithTildeInPath).font(Ink.mono(10.5)).foregroundStyle(Ink.ink3).lineLimit(1).truncationMode(.middle)
                }
                Spacer(minLength: 12)
                if usual {
                    Text("DEFAULT").font(Ink.label()).tracking(1.2).foregroundStyle(Ink.seal)
                } else if hovered {
                    Button("Make Default", action: choose).buttonStyle(Key(filled: false)).transition(.opacity)
                }
            }
            .padding(.horizontal, 16).frame(height: 56)
            .background(Card(lit: hovered))
            .onHover { hovered = $0 }
            .animation(.easeOut(duration: 0.12), value: hovered)
        }
    }
}

// MARK: Settings

/// Each thing taco needs, how it stands, and the one thing to do about it; and how it behaves.
private struct SettingsPage: View {
    @ObservedObject var setup: Setup
    @State private var key = ""
    @State private var typing = false

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            Title("Settings", "What taco needs from this Mac, and how it behaves.")
            Heading("Needs")
            VStack(spacing: 0) {
                row("Voice", voice.0, voice.1) {
                    switch setup.standing[.voice] {
                    case .met: Button("Remove Key") { setup.wish(.forget) }.buttonStyle(Key(filled: false))
                    case .asking: EmptyView()
                    default: Button(typing ? "Cancel" : "Add Key\u{2026}") { typing.toggle() }.buttonStyle(Key(filled: false))
                    }
                }
                if typing, setup.standing[.voice] != .met {
                    HStack(spacing: 8) {
                        SecureField("", text: $key, prompt: Text("MOSS API key").foregroundStyle(Ink.wash3))
                            .textFieldStyle(.plain).font(Ink.mono(12)).foregroundStyle(Ink.ink)
                            .padding(.horizontal, 10).frame(height: 28)
                            .background(RoundedRectangle(cornerRadius: 7, style: .continuous).fill(Ink.wash1.opacity(0.7)))
                            .onSubmit(save)
                        Button("Save", action: save).buttonStyle(Key(filled: false))
                            .disabled(key.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                        Button("Get a Key") { setup.wish(.site(.moss)) }.buttonStyle(Quiet())
                    }
                    .padding(.horizontal, 16).padding(.bottom, 14)
                    .transition(.opacity)
                }
                line
                row("Microphone", microphone.0, microphone.1) {
                    if setup.standing[.microphone] != .met {
                        Button(setup.standing[.microphone] == .unmet ? "Allow" : "Open System Settings") { setup.wish(.microphone) }
                            .buttonStyle(Key(filled: false))
                    }
                }
                line
                row("Claude Code", claude.0, claude.1) {
                    switch setup.standing[.claude] {
                    case .absent: Button("Get Claude Code") { setup.wish(.site(.claude)) }.buttonStyle(Key(filled: false))
                    case .asking: EmptyView()
                    default: flip(setup.standing[.claude] == .met) { .claude($0) }
                    }
                }
            }
            .background(Card())
            .padding(.bottom, 28)

            Heading("Behaviour")
            VStack(spacing: 0) {
                if let login = setup.login {
                    row("Open at login", "taco is in the notch when your Mac starts", Ink.ink3) { flip(login) { .login($0) } }
                    line
                }
                row("Sounds", "A note when a job is ready to hear, and when a session asks", Ink.ink3) { flip(setup.sounds) { .sounds($0) } }
                line
                row("Keys", "While the notch offers something, Tab sends it and Esc drops it, whatever app you\u{2019}re in. The rest of the time they\u{2019}re your apps\u{2019}.", Ink.ink3) {
                    HStack(spacing: 5) { Keycap(name: "tab"); Keycap(name: "esc") }
                }
                line
                row("Log", "What taco heard, said and did, in ~/Library/Logs/taco.log", Ink.ink3) {
                    Button("Show") { setup.wish(.log) }.buttonStyle(Key(filled: false))
                }
            }
            .background(Card())
        }
        .animation(.easeOut(duration: 0.18), value: typing)
        .animation(.easeOut(duration: 0.18), value: setup.standing)
        .onChange(of: setup.standing[.voice]) { _, now in
            if now == .met { (typing, key) = (false, "") }
        }
    }

    private func save() {
        let typed = key.trimmingCharacters(in: .whitespacesAndNewlines)
        if !typed.isEmpty { setup.wish(.key(typed)) }
    }

    private var line: some View { Rectangle().fill(Ink.wash1).frame(height: 1).padding(.horizontal, 16) }

    /// A switch that says what was wished and shows how things stand: it holds nothing itself.
    private func flip(_ on: Bool, _ wish: @escaping @Sendable (Bool) -> Wish) -> some View {
        let binding = Binding(get: { on }, set: { [setup] to in MainActor.assumeIsolated { setup.wish(wish(to)) } })
        return Toggle("", isOn: binding).labelsHidden().toggleStyle(.switch).controlSize(.small).tint(Ink.pine2)
    }

    private func row(_ name: String, _ detail: String, _ tone: Color, @ViewBuilder control: () -> some View) -> some View {
        HStack(alignment: .center, spacing: 16) {
            VStack(alignment: .leading, spacing: 4) {
                Text(name).font(Ink.text(13, .medium)).foregroundStyle(Ink.ink)
                Text(detail).font(Ink.text(11.5)).foregroundStyle(tone).lineSpacing(2).fixedSize(horizontal: false, vertical: true)
            }
            Spacer(minLength: 12)
            control()
        }
        .padding(.horizontal, 16).padding(.vertical, 12)
        .frame(minHeight: 60)
    }

    private var voice: (String, Color) {
        switch setup.standing[.voice] {
        case .met: ("MOSS-Live, with the key in your keychain", Ink.ink3)
        case .asking: ("Asking MOSS-Live\u{2026}", Ink.ink3)
        case .refused(let why): (why, Ink.seal)
        default: ("No key yet: taco shows your sessions and says nothing", Ink.ink3)
        }
    }

    private var microphone: (String, Color) {
        switch setup.standing[.microphone] {
        case .met: ("Allowed. It is open only while taco is on.", Ink.ink3)
        case .refused(let why): (why, Ink.seal)
        default: ("taco hears through it while it is on", Ink.ink3)
        }
    }

    private var claude: (String, Color) {
        switch setup.standing[.claude] {
        case .met: ("Connected: every session shows in the notch", Ink.ink3)
        case .asking: ("Asking Claude Code\u{2026}", Ink.ink3)
        case .refused(let why): (why, Ink.seal)
        case .absent: ("It isn\u{2019}t on this Mac yet", Ink.ink3)
        default: ("Only the sessions taco begins show in the notch", Ink.ink3)
        }
    }
}

// MARK: what the pages are made of

/// A page's name, large, and what the page is for.
private struct Title: View {
    let name: String
    let words: String

    init(_ name: String, _ words: String) {
        (self.name, self.words) = (name, words)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(name).font(Ink.text(26, .semibold)).foregroundStyle(Ink.ink)
            Text(words).font(Ink.text(13)).foregroundStyle(Ink.ink2).lineSpacing(3).fixedSize(horizontal: false, vertical: true)
        }
        .padding(.bottom, 28)
    }
}

/// What a part of a page is, in the small capitals the notch speaks in.
private struct Heading: View {
    let name: String

    init(_ name: String) { self.name = name }

    var body: some View {
        Text(name.uppercased()).font(Ink.label()).tracking(1.4).foregroundStyle(Ink.wash3).padding(.bottom, 10)
    }
}

/// What a part of a page sits on: a shade above the window, lit under the mouse.
private struct Card: View {
    var lit = false

    var body: some View {
        RoundedRectangle(cornerRadius: 11, style: .continuous)
            .fill(Color.white.opacity(lit ? 0.065 : 0.035))
            .overlay(RoundedRectangle(cornerRadius: 11, style: .continuous).strokeBorder(Color.white.opacity(0.06), lineWidth: 1))
    }
}

/// Nothing to show, said plainly, with the mark unlit beside it.
private struct Empty: View {
    let words: String

    var body: some View {
        HStack(spacing: 14) {
            Hole(voice: .off, size: 22, cells: 22)
            Text(words).font(Ink.text(12.5)).foregroundStyle(Ink.ink3).lineSpacing(3).fixedSize(horizontal: false, vertical: true)
            Spacer(minLength: 0)
        }
        .padding(.horizontal, 16).padding(.vertical, 16)
        .background(Card())
    }
}

/// A number, large and of a fixed width, and what it counts.
private struct Figure: View {
    let number: Int
    let label: String

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("\(number)").font(.system(size: 26, weight: .medium, design: .monospaced)).monospacedDigit().foregroundStyle(Ink.ink)
                .contentTransition(.numericText())
            Text(label).font(Ink.label(8.5)).tracking(1.2).foregroundStyle(Ink.wash3)
        }
        .padding(.horizontal, 16).padding(.vertical, 14)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Card())
        .animation(.easeOut(duration: 0.3), value: number)
    }
}

/// A button of the window that is a word on a rounded plate: filled where it is the thing to do.
struct Pill: ButtonStyle {
    let filled: Bool

    func makeBody(configuration: Configuration) -> some View {
        Pressed(filled: filled, label: configuration.label, down: configuration.isPressed)
    }

    private struct Pressed<Label: View>: View {
        let filled: Bool
        let label: Label
        let down: Bool
        @State private var hovered = false

        var body: some View {
            label
                .font(Ink.text(13, .semibold))
                .foregroundStyle(filled ? Color.black : Ink.ink)
                .padding(.horizontal, 18).frame(height: 32)
                .background(Capsule().fill(filled ? Ink.seal : Color.white.opacity(hovered ? 0.14 : 0.09)).brightness(filled && hovered ? 0.06 : 0))
                .scaleEffect(down ? 0.96 : 1)
                .onHover { hovered = $0 }
                .animation(.spring(response: 0.22, dampingFraction: 0.7), value: down)
                .animation(.easeOut(duration: 0.12), value: hovered)
        }
    }
}
