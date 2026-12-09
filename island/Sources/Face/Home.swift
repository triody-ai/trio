import Hand
import Sessions
import SwiftUI

/// taco's window after the first run: a page for each thing taco does, and one for how it looks
/// and behaves.  The notch is taco; this is where it is looked at from a chair.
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
                    case .voice: VoicePage(setup: setup)
                    case .jobs: JobsPage(setup: setup)
                    case .ahead: AheadPage(setup: setup)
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
            case .voice: rows = "0011100 0100010 1000001 1000001 1000001 0100010 0011100"
            case .jobs: rows = "1111111 0000000 1111111 0000000 1111111 0000000 1111111"
            case .ahead: rows = "1110000 0100000 0100000 0101011 0100000 0100000 1110000"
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
        case .deaf: "NO MICROPHONE"
        case .barred: "KEY REFUSED"
        case .unpaid: "OUT OF CREDIT"
        }
    }

    static func tone(_ silence: Silence?) -> Color {
        switch silence {
        case nil: Ink.accent
        case .dialling, .asleep, .off, .unset: Ink.ink3
        case .deaf, .barred, .unpaid: Ink.seal
        }
    }
}

// MARK: Voice

/// taco's voice: how it stands and the switch for it, then the little it needs to hear and speak.
private struct VoicePage: View, Settings {
    @ObservedObject var setup: Setup

    private var on: Bool { setup.silence == nil || setup.silence == .dialling }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack(alignment: .center, spacing: 30) {
                Hole(voice: setup.voice, size: 132, cells: 24)
                VStack(alignment: .leading, spacing: 0) {
                    Text(headline).font(Ink.text(26, .semibold)).foregroundStyle(Ink.ink)
                        .id(headline).transition(.opacity)
                    if let hint {
                        Text(hint).font(Ink.text(13)).foregroundStyle(Ink.ink2)
                            .fixedSize(horizontal: false, vertical: true).padding(.top, 6)
                            .id(hint).transition(.opacity)
                    }
                    // With no key there is nothing to turn on: the one thing to do is below.
                    if setup.silence != .unset {
                        HStack(spacing: 14) {
                            Button(on ? "Turn Off" : setup.silence == .asleep ? "Wake" : "Turn On") { setup.wish(.turn(!on)) }
                                .buttonStyle(Pill(filled: !on))
                            if setup.silence == .unpaid {
                                Button("Top Up") { setup.wish(.site(setup.far)) }.buttonStyle(Quiet())
                            }
                        }
                        .padding(.top, 18)
                    }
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
            .padding(.bottom, 36)

            if setup.metered {
                Heading("Cost")
                Cost(site: .moss, spend: setup.spend[.moss]).padding(.bottom, 32)
            }

            Heading("Setup")
            VStack(spacing: 0) {
                // One setting: where the voice goes.  What is kept for each far end stays kept.
                row("Voice", nil) {
                    Picker("", selection: Binding(get: { setup.far }, set: { [setup] to in MainActor.assumeIsolated { setup.wish(.far(to)) } })) {
                        ForEach(Site.voices, id: \.self) { Text($0.name).tag($0) }
                    }
                    .pickerStyle(.segmented).labelsHidden().fixedSize()
                }
                line
                KeyRow(setup: setup, site: setup.far).id(setup.far)
                line
                row("Microphone", microphone.0, microphone.1) {
                    if setup.standing[.microphone] != .met {
                        Button(setup.standing[.microphone] == .unmet ? "Allow" : "Open Settings") { setup.wish(.microphone) }
                            .buttonStyle(Key(filled: false))
                    }
                }
                line
                row("Sleep after", asleep.0, asleep.1) {
                    if case .refused = setup.wake {
                        Button("Open Settings") { setup.wish(.wake) }.buttonStyle(Key(filled: false))
                    } else if setup.wake != .absent {
                        Dial(values: Self.naps, chosen: setup.sleep, label: Self.nap) { setup.wish(.sleep($0)) }
                    }
                }
            }
            .background(Tile())
        }
        .animation(.easeOut(duration: 0.2), value: setup.silence)
        .animation(.easeOut(duration: 0.18), value: setup.standing)
    }

    private var health: (String, Color) {
        let through = setup.through.uppercased()
        return switch setup.health.bars(setup.silence) {
        case .lit(0): ("\(through)  \u{00B7}  \(Hearing.word(setup.silence))", Ink.seal)
        case .lit(let n): ("\(through)  \u{00B7}  \(setup.health.ping ?? 0) MS  \u{00B7}  \(n == 3 ? "QUICK" : n == 2 ? "SLOW" : "VERY SLOW")", n == 3 ? Ink.ink3 : Ink.ink2)
        case .sweep(true): ("\(through)  \u{00B7}  RECONNECTING", Ink.seal)
        case .sweep(false): ("\(through)  \u{00B7}  CONNECTING", Ink.ink3)
        case .none: ("", Ink.ink3)
        }
    }

    private var headline: String {
        switch setup.silence {
        case nil: "Listening"
        case .dialling: "Connecting\u{2026}"
        case .asleep: "Asleep"
        case .off: "Off"
        case .unset: "No voice yet"
        case .deaf: "Can\u{2019}t hear"
        case .barred: "Key refused"
        case .unpaid: "Out of credit"
        }
    }

    /// The one thing to do, where there is one.
    private var hint: String? {
        switch setup.silence {
        case .asleep: "Say \u{201C}taco taco\u{201D} to wake it."
        case .unset: "Add \(setup.far == .cesium ? "a cesium server\u{2019}s address" : "an \(setup.far.name) key") below."
        case .deaf: "Allow the microphone below."
        case .barred: "Try another key below."
        case .unpaid: "Top up your \(setup.through) account, then turn it on."
        default: nil
        }
    }

    /// How long taco waits, with nothing said to it, before it sleeps; nil for never.
    static let naps: [Double?] = [60, 180, 300, 600, 1800, nil]

    static func nap(_ seconds: Double?) -> String {
        seconds.map { "\(Int($0) / 60) MIN" } ?? "NEVER"
    }

    private var microphone: (String?, Color) {
        switch setup.standing[.microphone] {
        case .met: ("Allowed", Ink.ink3)
        case .refused(let why): (why, Ink.seal)
        default: (nil, Ink.ink3)
        }
    }

    private var asleep: (String?, Color) {
        switch setup.wake {
        case .refused(let why): (why, Ink.seal)
        case .absent: ("This Mac can\u{2019}t listen for \u{201C}taco taco\u{201D}, so taco stays awake.", Ink.ink3)
        default: ("Wakes on \u{201C}taco taco\u{201D}", Ink.ink3)
        }
    }
}

// MARK: Jobs

/// What taco handed to Claude Code, newest first, then where jobs go and how taco reaches
/// Claude Code.  A click on a job is being there.
private struct JobsPage: View, Settings {
    @ObservedObject var setup: Setup

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            Title("Jobs")
            if setup.jobs.isEmpty {
                Empty(words: "Nothing handed over yet.")
            } else {
                VStack(spacing: 6) {
                    ForEach(setup.jobs) { row in JobRow(row: row, full: true, open: { setup.wish(.open(row)) }, terminal: { setup.wish(.terminal(row)) }) }
                }
            }

            if !setup.projects.isEmpty || setup.coding.backend != .claude {
                Heading("Projects").padding(.top, 32)
                VStack(spacing: 6) {
                    ForEach(setup.projects, id: \.self) { folder in
                        Project(folder: folder, usual: folder == setup.usual) { setup.wish(.usual(folder)) }
                    }
                }
                if setup.coding.backend != .claude {
                    Button("Choose Project") { setup.wish(.project) }.buttonStyle(Key(filled: false))
                }
            }

            Heading(setup.codingName).padding(.top, 32)
            if setup.coding.backend != .claude {
                row("Local CLI", setup.standing[.claude] == .met ? "Installed" : nil, Ink.ink3) {
                    if setup.standing[.claude] == .absent {
                        if setup.coding.backend == .codex {
                            Button("Get Codex") { setup.wish(.site(.codex)) }.buttonStyle(Key(filled: false))
                        } else {
                            Button("Check Again") { setup.wish(.find) }.buttonStyle(Key(filled: false))
                        }
                    }
                }
                .background(Tile())
            } else {
                row("Every session in the notch", claude.0, claude.1) {
                    switch setup.standing[.claude] {
                    case .absent: Button("Get Claude Code") { setup.wish(.site(.claude)) }.buttonStyle(Key(filled: false))
                    case .asking: EmptyView()
                    default: flip(setup.standing[.claude] == .met) { .claude($0) }
                    }
                }
                .background(Tile())
            }
        }
        .animation(.easeOut(duration: 0.18), value: setup.standing)
    }

    private var claude: (String?, Color) {
        switch setup.standing[.claude] {
        case .met: (nil, Ink.ink3)
        case .asking: ("Connecting\u{2026}", Ink.ink3)
        case .refused(let why): (why, Ink.seal)
        case .absent: ("Claude Code isn\u{2019}t on this Mac", Ink.ink3)
        default: ("Off: only the sessions taco starts show", Ink.ink3)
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

// MARK: Write Ahead

/// Writing ahead, a page of its own: the switch and where it is working, how today went, and
/// the two things it needs.
private struct AheadPage: View, Settings {
    @ObservedObject var setup: Setup

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack(alignment: .firstTextBaseline, spacing: 12) {
                Text("Write Ahead").font(Ink.text(26, .semibold)).foregroundStyle(Ink.ink)
                Text("PREVIEW").font(Ink.label(8.5)).tracking(1.3).foregroundStyle(Ink.accent)
                    .padding(.horizontal, 7).padding(.vertical, 3)
                    .background(Capsule().strokeBorder(Ink.accent.opacity(0.5), lineWidth: 1))
            }
            .padding(.bottom, 10)
            HStack(spacing: 7) {
                Text("Grey text after your caret.").foregroundStyle(Ink.ink2)
                Keycap(name: "tab")
                Text("takes it,").foregroundStyle(Ink.ink2)
                Keycap(name: "esc")
                Text("drops it.").foregroundStyle(Ink.ink2)
            }
            .font(Ink.text(13))
            .padding(.bottom, 28)

            HStack(alignment: .center, spacing: 16) {
                Circle().fill(state.1).frame(width: 8, height: 8)
                    .phaseAnimator([1.0, 0.25]) { dot, phase in dot.opacity(setup.lately.predicting ? phase : 1) } animation: { _ in .easeInOut(duration: 0.42) }
                VStack(alignment: .leading, spacing: 3) {
                    Text(state.0).font(Ink.text(15, .semibold)).foregroundStyle(Ink.ink)
                        .contentTransition(.opacity)
                    if let place = state.2 {
                        Text(place).font(Ink.text(12)).foregroundStyle(Ink.ink3)
                    }
                }
                Spacer(minLength: 12)
                flip(setup.ahead) { .ahead($0) }
            }
            .padding(.horizontal, 18).frame(minHeight: 64)
            .background(Tile())
            .padding(.bottom, 10)

            HStack(spacing: 10) {
                Figure(number: setup.lately.offered, label: "OFFERED TODAY")
                Figure(number: setup.lately.taken, label: "TAKEN")
                Figure(number: typical, label: "TYPICAL MS")
            }
            .padding(.bottom, 32)

            Heading("Cost")
            Cost(site: .deepseek, spend: setup.spend[.deepseek]).padding(.bottom, 32)

            Heading("Setup")
            VStack(spacing: 0) {
                row("Accessibility", sight.0, sight.1) {
                    if setup.sight != .met { Button("Allow") { setup.wish(.sight) }.buttonStyle(Key(filled: false)) }
                }
                line
                KeyRow(setup: setup, site: .deepseek)
            }
            .background(Tile())

            Text("Each time, the text around your caret and what you read, copied and sent in the last half hour go to DeepSeek. Passwords, terminals and code editors are skipped.")
                .font(Ink.text(11.5)).foregroundStyle(Ink.wash3).lineSpacing(3).fixedSize(horizontal: false, vertical: true)
                .padding(.top, 14).padding(.horizontal, 4)
        }
        .animation(.easeOut(duration: 0.18), value: setup.pen)
        .animation(.easeOut(duration: 0.18), value: setup.sight)
        .animation(.easeOut(duration: 0.18), value: state.0)
    }

    /// Where it stands: a word, its colour, and where, if anywhere.
    private var state: (String, Color, String?) {
        let lately = setup.lately
        guard setup.ahead else { return ("Off", Ink.ink3, nil) }
        guard setup.sight == .met else { return ("Needs Accessibility", Ink.seal, nil) }
        guard setup.pen == .met else { return ("Needs a DeepSeek key", Ink.seal, nil) }
        guard let app = lately.app else { return ("On", Ink.accent, nil) }
        if lately.predicting { return ("Predicting\u{2026}", Ink.accent, "In \(app)") }
        return lately.field ? ("On", Ink.accent, "Writing in \(app)") : ("On", Ink.accent, "In \(app), no caret to write after")
    }

    /// How long the model took, the middle of today's times.
    private var typical: Int {
        let took = setup.lately.took.sorted()
        return took.isEmpty ? 0 : Int(took[took.count / 2] * 1000)
    }

    private var sight: (String?, Color) {
        switch setup.sight {
        case .met: ("Allowed", Ink.ink3)
        case .refused(let why): (why, Ink.seal)
        default: ("Privacy & Security \u{203A} Accessibility", Ink.seal)
        }
    }

}

// MARK: Settings

/// How taco looks and behaves, whatever it is doing.
private struct SettingsPage: View, Settings {
    @ObservedObject var setup: Setup

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            Title("Settings")
            VStack(spacing: 0) {
                row("Colour", nil) {
                    HStack(spacing: 6) {
                        ForEach(Theme.allCases, id: \.self) { theme in
                            Swatch(theme: theme, chosen: setup.theme == theme) { setup.wish(.theme(theme)) }
                        }
                    }
                }
                line
                if let login = setup.login {
                    row("Open at login", nil) { flip(login) { .login($0) } }
                    line
                }
                row("Coding backend", setup.coding.overridden ? "已被 TACO_CODING_BACKEND 覆盖" : nil) {
                    Picker("Coding backend", selection: Binding(
                        get: { setup.coding.backend },
                        set: { setup.wish(.codingBackend($0)) }
                    )) {
                        ForEach(CodingBackend.allCases, id: \.self) { backend in
                            Text(backend.name).tag(backend)
                        }
                    }
                    .labelsHidden()
                    .disabled(setup.coding.overridden)
                }
                line
                row("Sounds", "When a job is ready, and when a session asks") { flip(setup.sounds) { .sounds($0) } }
                line
                row("Sessions in the notch", "One that asks for you always shows") {
                    Dial(values: Array(1...Scene.most), chosen: setup.shown, label: { "\($0)" }) { setup.wish(.shown($0)) }
                }
                line
                row("Log", "~/Library/Logs/taco.log") {
                    Button("Show") { setup.wish(.log) }.buttonStyle(Key(filled: false))
                }
            }
            .background(Tile())
        }
    }
}

// MARK: what the pages are made of

/// A page of things to set: rows of a name, what it does, and its control, between rules.
@MainActor
private protocol Settings {
    var setup: Setup { get }
}

extension Settings {
    var line: some View { Rectangle().fill(Ink.wash1).frame(height: 1).padding(.horizontal, 16) }

    /// A switch that says what was wished and shows how things stand: it holds nothing itself.
    func flip(_ on: Bool, _ wish: @escaping @Sendable (Bool) -> Wish) -> some View {
        let binding = Binding(get: { on }, set: { [setup] to in MainActor.assumeIsolated { setup.wish(wish(to)) } })
        return Toggle("", isOn: binding).labelsHidden().toggleStyle(.switch).controlSize(.small).tint(Ink.accent2)
    }

    /// A name, how it stands where there is anything to say, and its control.
    func row(_ name: String, _ detail: String?, _ tone: Color = Ink.ink3, @ViewBuilder control: () -> some View) -> some View {
        HStack(alignment: .center, spacing: 16) {
            VStack(alignment: .leading, spacing: 3) {
                Text(name).font(Ink.text(13, .medium)).foregroundStyle(Ink.ink)
                if let detail {
                    Text(detail).font(Ink.text(11.5)).foregroundStyle(tone).lineSpacing(2).fixedSize(horizontal: false, vertical: true)
                }
            }
            Spacer(minLength: 12)
            control()
        }
        .padding(.horizontal, 16).padding(.vertical, 10)
        .frame(minHeight: 52)
    }
}

/// A key taco keeps for a service: how it stands, its last four characters and how it did when
/// last tried; and the way to try it again, change it, let it go, or get one.  A key is tried
/// before it is kept.
private struct KeyRow: View, Settings {
    @ObservedObject var setup: Setup
    let site: Site
    @State private var changing = false
    @State private var key = ""

    var body: some View {
        VStack(spacing: 0) {
            row(name, said.0, said.1) {
                switch standing {
                case .asking: EmptyView()
                case .met where changing:
                    HStack(spacing: 6) {
                        Button("Remove") { setup.wish(.forget(site)) }.buttonStyle(Quiet())
                        Button("Cancel") { changing = false }.buttonStyle(Key(filled: false))
                    }
                case .met:
                    HStack(spacing: 6) {
                        Button("Test") { setup.wish(.test(site)) }.buttonStyle(Key(filled: false))
                            .disabled(setup.checks[site] == .trying)
                        Button("Change") { changing = true }.buttonStyle(Key(filled: false))
                    }
                default: Button(site == .cesium ? "How to Serve One" : "Get a Key") { setup.wish(.site(site)) }.buttonStyle(Quiet())
                }
            }
            if standing != .asking, standing != .met || changing {
                KeyField(prompt: "\(name) \(site.asks)", key: $key) { setup.wish(voice ? .key($0) : .pen($0)) }
            }
        }
        .animation(.easeOut(duration: 0.18), value: changing)
        .animation(.easeOut(duration: 0.18), value: standing)
        .onChange(of: standing) { _, now in
            if now == .met { changing = false }
        }
    }

    /// A far end of taco's voice, rather than the model that writes ahead.
    private var voice: Bool { Site.voices.contains(site) }
    private var name: String { site.name }
    private var standing: Standing { voice ? setup.standing[.voice] ?? .unmet : setup.pen }

    private var said: (String?, Color) {
        switch standing {
        case .asking: return ("Trying the key\u{2026}", Ink.ink3)
        case .refused(let why): return (why, Ink.seal)
        case .met:
            let tail = setup.keys[site] ?? "Saved"
            switch setup.checks[site] {
            case .trying?: return ("\(tail)  \u{00B7}  Testing\u{2026}", Ink.ink3)
            case .answered(let ms)?: return ("\(tail)  \u{00B7}  Works, \(ms) ms", Ink.ink3)
            case .spent?: return ("\(tail)  \u{00B7}  Out of credit", Ink.seal)
            case .refused(let why)?: return ("\(tail)  \u{00B7}  \(why)", Ink.seal)
            case nil: return (tail, Ink.ink3)
            }
        default: return (nil, Ink.ink3)
        }
    }
}

/// What a paid service costs, said so it can stop being worried about: how long what is left
/// lasts, first; under it what is left, what went today, and what a day of use costs lately.
private struct Cost: View {
    let site: Site
    let spend: Spend?
    @Environment(\.openURL) private var open

    var body: some View {
        let spend = spend ?? Spend()
        HStack(alignment: .center, spacing: 16) {
            VStack(alignment: .leading, spacing: 4) {
                Text(Cost.headline(spend)).font(Ink.text(15, .semibold))
                    .foregroundStyle((spend.days ?? .infinity) < 3 ? Ink.seal : Ink.ink)
                    .contentTransition(.numericText())
                Text(Cost.facts(spend)).font(Ink.text(12)).foregroundStyle(Ink.ink3)
                    .fixedSize(horizontal: false, vertical: true)
            }
            Spacer(minLength: 12)
            Button("Top Up") { open(site.topUp) }.buttonStyle(Quiet())
        }
        .padding(.horizontal, 16).padding(.vertical, 14)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Tile())
        .animation(.snappy, value: spend)
    }

    static func headline(_ spend: Spend) -> String {
        if let days = spend.days { return "\(Spend.lasting(days)) left" }
        if let left = spend.left { return "\(Spend.yuan(left)) left" }
        return "\(Spend.yuan(spend.today)) today"
    }

    static func facts(_ spend: Spend) -> String {
        var facts: [String] = []
        if spend.days != nil, let left = spend.left { facts.append("\(Spend.yuan(left)) in the account") }
        if spend.left != nil { facts.append("\(Spend.yuan(spend.today)) today") }
        if let hourly = spend.hourly {
            facts.append("\(Int((spend.today / hourly * 60).rounded())) min on the line")
            facts.append("\u{00A5}\(Int(hourly)) an hour, only while on")
        }
        if let tokens = spend.tokens, tokens > 0 { facts.append(tokens >= 1000 ? "\(tokens / 1000)k tokens" : "\(tokens) tokens") }
        // Where nothing says how long it lasts, what a month of it comes to is what is asked.
        if spend.days == nil, let pace = spend.pace { facts.append("about \(Spend.yuan(pace * 30).replacingOccurrences(of: ".00", with: "")) a month") }
        return facts.joined(separator: "  \u{00B7}  ")
    }
}

/// Where a key is pasted, and kept on Return or Save; empty again once it is given.
private struct KeyField: View {
    let prompt: String
    @Binding var key: String
    let keep: (String) -> Void

    var body: some View {
        HStack(spacing: 8) {
            SecureField("", text: $key, prompt: Text(prompt).foregroundStyle(Ink.wash3))
                .textFieldStyle(.plain).font(Ink.mono(12)).foregroundStyle(Ink.ink)
                .padding(.horizontal, 10).frame(height: 28)
                .background(RoundedRectangle(cornerRadius: 7, style: .continuous).fill(Ink.wash1.opacity(0.7)))
                .onSubmit(save)
            Button("Save", action: save).buttonStyle(Key(filled: false))
                .disabled(typed.isEmpty)
        }
        .padding(.horizontal, 16).padding(.bottom, 12)
        .transition(.opacity)
    }

    private var typed: String { key.trimmingCharacters(in: .whitespacesAndNewlines) }

    private func save() {
        if !typed.isEmpty { keep(typed) }
        key = ""
    }
}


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

/// A page's name, large.
private struct Title: View {
    let name: String

    init(_ name: String) { self.name = name }

    var body: some View {
        Text(name).font(Ink.text(26, .semibold)).foregroundStyle(Ink.ink).padding(.bottom, 24)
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
