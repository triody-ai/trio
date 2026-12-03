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
                    HStack(alignment: .lastTextBaseline, spacing: 7) {
                        Text(Hearing.word(setup.silence)).font(Ink.label(8.5)).tracking(1.1).foregroundStyle(Hearing.tone(setup.silence))
                            .id(setup.silence).transition(.opacity)
                        if setup.health.bars(setup.silence) != .none { Signal(bars: setup.health.bars(setup.silence)) }
                    }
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
                Pixels(rows: Item.glyph(room), palette: ["1": here ? Ink.accent : Ink.ink3], cell: 1.5)
                Text(room.title).font(Ink.text(13, here ? .semibold : .regular)).foregroundStyle(here ? Ink.ink : Ink.ink2)
                Spacer()
                if let count, count > 0 {
                    Text("\(count)").font(Ink.mono(10.5)).monospacedDigit().foregroundStyle(Ink.accent)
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
        case .asleep: "ASLEEP"
        case .off: "OFF"
        case .unset: "NO VOICE"
        case .sealed: "KEY LOCKED"
        case .deaf: "NO MICROPHONE"
        case .barred: "KEY REFUSED"
        case .unpaid: "OUT OF CREDIT"
        }
    }

    static func tone(_ silence: Silence?) -> Color {
        switch silence {
        case nil: Ink.accent
        case .dialling, .asleep, .off, .unset: Ink.ink3
        case .deaf, .barred, .sealed, .unpaid: Ink.seal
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
                        Button(on ? "Turn Off" : setup.silence == .asleep ? "Wake" : "Turn On") { setup.wish(.turn(!on)) }
                            .buttonStyle(Pill(filled: !on))
                        if setup.silence == .unpaid {
                            Button("Top Up") { setup.wish(.site(.moss)) }.buttonStyle(Quiet())
                        } else {
                            Text("or click the ring in the notch").font(Ink.text(11.5)).foregroundStyle(Ink.ink3)
                        }
                    }
                    .padding(.top, 18)
                    let bars = setup.health.bars(setup.silence)
                    if bars != .none {
                        // The model's line, as well as it can be known from here: how quickly it
                        // answers, measured every few seconds.
                        HStack(alignment: .center, spacing: 9) {
                            Signal(bars: bars)
                            Text(health.0).font(Ink.label(9)).tracking(1.1).foregroundStyle(health.1)
                                .contentTransition(.numericText()).animation(.snappy, value: health.0)
                        }
                        .padding(.top, 16)
                        .transition(.opacity)
                    }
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
                    .background(Tile())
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
                    ForEach(working) { row in JobRow(row: row, open: { setup.wish(.open(row)) }, terminal: { setup.wish(.terminal(row)) }) }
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

    private var health: (String, Color) {
        switch setup.health.bars(setup.silence) {
        case .lit(0): ("MOSS-LIVE  \u{00B7}  \(Hearing.word(setup.silence))", Ink.seal)
        case .lit(let n): ("MOSS-LIVE  \u{00B7}  \(setup.health.ping ?? 0) MS  \u{00B7}  \(n == 3 ? "QUICK" : n == 2 ? "SLOW" : "VERY SLOW")", n == 3 ? Ink.ink3 : Ink.ink2)
        case .sweep(true): ("MOSS-LIVE  \u{00B7}  THE LINE DROPPED, CALLING AGAIN", Ink.seal)
        case .sweep(false): ("MOSS-LIVE  \u{00B7}  CALLING", Ink.ink3)
        case .none: ("", Ink.ink3)
        }
    }

    private var headline: String {
        switch setup.silence {
        case nil: "Listening"
        case .dialling: "Calling MOSS-Live\u{2026}"
        case .asleep: "taco is asleep"
        case .off: "taco is off"
        case .unset: "taco has no voice yet"
        case .sealed: "taco can\u{2019}t reach its key"
        case .deaf: "taco can\u{2019}t hear"
        case .barred: "MOSS-Live refused the key"
        case .unpaid: "MOSS-Live is out of credit"
        }
    }

    private var sentence: String {
        switch setup.silence {
        case nil: "Say what you want done. What taco can\u{2019}t do itself, it hands to Claude Code, and tells you what came of it."
        case .dialling: "The microphone opens as soon as the line does."
        case .asleep: "Nobody spoke to it for a while, so it hung up. It listens on this Mac for \u{201C}taco taco\u{201D} alone, and nothing it hears leaves your Mac. Say it, or click the ring in the notch, and it wakes."
        case .off: "The microphone is closed: nothing is heard, and nothing is sent. Your sessions still show in the notch."
        case .unset: "Add a MOSS-Live key in Settings, and taco can hear and speak."
        case .sealed: "Your MOSS-Live key is in the keychain, and macOS asks again whether taco may read it each time taco is updated. Turn taco on and choose Always Allow."
        case .deaf: "Allow the microphone in Settings."
        case .barred: "Put another key in Settings."
        case .unpaid: "The key is good, and the account it belongs to has nothing left to spend. Top it up on the MOSS platform, then turn taco on."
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
            Title("Jobs", "Everything taco has handed to Claude Code. Click one to read it.")
            if setup.jobs.isEmpty {
                Empty(words: "No jobs yet. Say what you want done, and send it with Tab.")
            } else {
                VStack(spacing: 6) {
                    ForEach(setup.jobs) { row in JobRow(row: row, full: true, open: { setup.wish(.open(row)) }, terminal: { setup.wish(.terminal(row)) }) }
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
    var terminal: () -> Void = {}
    @State private var hovered = false

    var body: some View {
        VStack(alignment: .leading, spacing: 7) {
            HStack(alignment: .firstTextBaseline, spacing: 0) {
                Ticking { Glyph(phase: row.phase, tick: $0) }
                    .alignmentGuide(.firstTextBaseline) { $0[.bottom] - 2 }
                    .padding(.trailing, 12)
                Text(row.name).font(Ink.text(13.5, .medium)).foregroundStyle(Ink.ink).lineLimit(1)
                Text((row.cwd as NSString).lastPathComponent).font(Ink.mono(11)).foregroundStyle(Ink.ink3).lineLimit(1).fixedSize().padding(.leading, 10)
                Spacer(minLength: 12)
                // Where Claude Code itself shows it, a click away under the mouse.
                Button(action: terminal) { Image(systemName: "apple.terminal").font(.system(size: 11, weight: .medium)).foregroundStyle(Ink.ink2) }
                    .buttonStyle(Lit())
                    .help("Open in Terminal")
                    .opacity(hovered ? 1 : 0)
                    .padding(.trailing, 14)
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
        .background(Tile(lit: hovered))
        .contentShape(Rectangle())
        .onTapGesture(perform: open)
        .contextMenu {
            Button("Read in taco", action: open)
            Button("Open in Terminal", action: terminal)
        }
        .onHover { hovered = $0 }
        .help("Read this session")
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
        case .working: ("WORKING", Ink.accent)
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
                Pixels(rows: ["1111100", "1000010", "1011001", "1000001", "1011101", "1000001", "1111111"], palette: ["1": usual ? Ink.accent : Ink.ink3], cell: 1.5)
                VStack(alignment: .leading, spacing: 3) {
                    Text((folder as NSString).lastPathComponent).font(Ink.text(13.5, .medium)).foregroundStyle(Ink.ink)
                    Text((folder as NSString).abbreviatingWithTildeInPath).font(Ink.mono(10.5)).foregroundStyle(Ink.ink3).lineLimit(1).truncationMode(.middle)
                }
                Spacer(minLength: 12)
                if usual {
                    Text("DEFAULT").font(Ink.label()).tracking(1.2).foregroundStyle(Ink.accent)
                } else if hovered {
                    Button("Make Default", action: choose).buttonStyle(Key(filled: false)).transition(.opacity)
                }
            }
            .padding(.horizontal, 16).frame(height: 56)
            .background(Tile(lit: hovered))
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
            .background(Tile())
            .padding(.bottom, 28)

            Heading("Behaviour")
            VStack(spacing: 0) {
                row("Colour", "The ring, and everything that is taco\u{2019}s. What needs you is red either way.", Ink.ink3) {
                    HStack(spacing: 6) {
                        ForEach(Theme.allCases, id: \.self) { theme in
                            Swatch(theme: theme, chosen: setup.theme == theme) { setup.wish(.theme(theme)) }
                        }
                    }
                }
                line
                if let login = setup.login {
                    row("Open at login", "taco is in the notch when your Mac starts", Ink.ink3) { flip(login) { .login($0) } }
                    line
                }
                row("Sounds", "A note when a job is ready to hear, and when a session asks", Ink.ink3) { flip(setup.sounds) { .sounds($0) } }
                line
                row("In the notch", "Hover, and the newest sessions show; the rest fold under them. One that asks for you always shows.", Ink.ink3) {
                    Dial(values: Array(1...Scene.most), chosen: setup.shown, label: { "\($0)" }) { setup.wish(.shown($0)) }
                }
                line
                row("Sleep", asleep.0, asleep.1) {
                    if case .refused = setup.wake {
                        Button("Open System Settings") { setup.wish(.wake) }.buttonStyle(Key(filled: false))
                    } else if setup.wake != .absent {
                        Dial(values: Self.naps, chosen: setup.sleep, label: Self.nap) { setup.wish(.sleep($0)) }
                    }
                }
                line
                row("Keys", "While the notch offers something, Tab sends it and Esc drops it, whatever app you\u{2019}re in. On a job that is done, Tab has taco tell you, and Tab held shows you too. The rest of the time they\u{2019}re your apps\u{2019}.", Ink.ink3) {
                    HStack(spacing: 5) { Keycap(name: "tab"); Keycap(name: "esc") }
                }
                line
                row("Log", "What taco heard, said and did, in ~/Library/Logs/taco.log", Ink.ink3) {
                    Button("Show") { setup.wish(.log) }.buttonStyle(Key(filled: false))
                }
            }
            .background(Tile())
        }
        .animation(.easeOut(duration: 0.18), value: typing)
        .animation(.easeOut(duration: 0.18), value: setup.standing)
        .onChange(of: setup.standing[.voice]) { _, now in
            if now == .met { (typing, key) = (false, "") }
        }
    }

    /// How long taco waits, with nothing said to it, before it sleeps; nil for never.
    static let naps: [Double?] = [60, 180, 300, 600, 1800, nil]

    static func nap(_ seconds: Double?) -> String {
        seconds.map { "\(Int($0) / 60) MIN" } ?? "NEVER"
    }

    private var asleep: (String, Color) {
        switch setup.wake {
        case .refused(let why): (why, Ink.seal)
        case .absent: ("This Mac can\u{2019}t hear taco\u{2019}s name by itself, so taco doesn\u{2019}t sleep.", Ink.ink3)
        default: ("With nothing said to it for a while, taco hangs up and listens on this Mac for \u{201C}taco taco\u{201D} alone. Nothing it hears leaves your Mac while it sleeps.", Ink.ink3)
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
        return Toggle("", isOn: binding).labelsHidden().toggleStyle(.switch).controlSize(.small).tint(Ink.accent2)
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

/// A colour taco can be in: the ring in it, at rest, and its name.
/// One of a few, chosen by stepping: the one chosen, between the way to the one before it and
/// the way to the one after.
private struct Dial<Value: Equatable>: View {
    let values: [Value]
    let chosen: Value
    let label: (Value) -> String
    let choose: (Value) -> Void

    var body: some View {
        let at = values.firstIndex(of: chosen) ?? 0
        HStack(spacing: 0) {
            step("chevron.left", to: at - 1)
            Text(label(chosen))
                .font(Ink.text(11, .semibold)).monospacedDigit().foregroundStyle(Ink.ink)
                .frame(minWidth: 46)
                .contentTransition(.numericText(countsDown: false))
                .animation(.snappy(duration: 0.22), value: at)
            step("chevron.right", to: at + 1)
        }
        .frame(height: 22)
        .background(RoundedRectangle(cornerRadius: 7, style: .continuous).fill(Color.white.opacity(0.12)))
    }

    private func step(_ symbol: String, to index: Int) -> some View {
        let there = values.indices.contains(index)
        return Button { if there { choose(values[index]) } } label: {
            Image(systemName: symbol).font(.system(size: 8.5, weight: .bold))
                .frame(width: 22, height: 22).contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .foregroundStyle(there ? Ink.ink2 : Ink.wash2)
        .disabled(!there)
    }
}

private struct Swatch: View {
    let theme: Theme
    let chosen: Bool
    let choose: () -> Void
    @State private var hovered = false

    var body: some View {
        Button(action: choose) {
            HStack(spacing: 8) {
                Ring(voice: .listening, level: 0, time: 0, cells: 16, tones: [.clear] + Ink.ramp(theme)).frame(width: 18, height: 18)
                Text(theme == .seal ? "Red" : "Green").font(Ink.text(12, .medium)).foregroundStyle(chosen ? Ink.ink : Ink.ink2)
            }
            .padding(.leading, 7).padding(.trailing, 11).frame(height: 28)
            .background {
                RoundedRectangle(cornerRadius: 8, style: .continuous).fill(Color.white.opacity(chosen ? 0.1 : hovered ? 0.06 : 0.03))
            }
            .overlay {
                RoundedRectangle(cornerRadius: 8, style: .continuous).strokeBorder(chosen ? Ink.accent(theme).opacity(0.7) : Color.white.opacity(0.06), lineWidth: 1)
            }
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .onHover { hovered = $0 }
        .animation(.easeOut(duration: 0.12), value: hovered)
    }
}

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
private struct Tile: View {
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
        .background(Tile())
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
        .background(Tile())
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
                .background(Capsule().fill(filled ? Ink.accent : Color.white.opacity(hovered ? 0.14 : 0.09)).brightness(filled && hovered ? 0.06 : 0))
                .scaleEffect(down ? 0.96 : 1)
                .onHover { hovered = $0 }
                .animation(.spring(response: 0.22, dampingFraction: 0.7), value: down)
                .animation(.easeOut(duration: 0.12), value: hovered)
        }
    }
}
