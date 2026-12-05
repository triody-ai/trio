import Sessions
import SwiftUI

/// The notch, drawn: everything it draws is said by the scene.
struct IslandBody: View {
    let scene: Scene
    let line: Line
    let notch: CGSize
    var answer: (Ask, Reply) -> Void = { _, _ in }
    var open: (Row) -> Void = { _ in }
    var terminal: (Row) -> Void = { _ in }
    var hear: (Row) -> Void = { _ in }
    var see: (Row) -> Void = { _ in }
    /// Tab is down on a session that is done.
    var pressed = false
    var turn: (Bool) -> Void = { _ in }
    var decide: (Bool) -> Void = { _ in }
    var write: (Bool) -> Void = { _ in }
    var home: () -> Void = {}
    var quit: () -> Void = {}
    var unfold: () -> Void = {}

    var body: some View {
        let size = scene.frame(notch: notch)
        let closed = scene.size == .closed
        let level = scene.size == .wide || scene.size == .live
        let outline = Outline(top: closed ? 6 : 9, bottom: closed ? 10 : level ? 14 : 22)
        VStack(spacing: 0) {
            header(closed: closed)
            switch scene.size {
            case .closed, .wide, .live: EmptyView()
            case .call: CallBar(line: line, decide: decide).frame(width: size.width).transition(.reveal)
            case .open: list.frame(width: size.width).transition(.reveal)
            }
        }
        .frame(width: size.width, height: size.height, alignment: .top)
        .padding(.horizontal, outline.top)
        .background(Color.black)
        .clipShape(outline)
        .modifier(Flash(of: scene.pulse, outline: outline))
        .shadow(color: .black.opacity(closed ? 0 : level ? 0.3 : 0.45), radius: 14, y: 8)
        .contextMenu {
            Button(line.on ? "Turn taco Off" : "Turn taco On") { turn(!line.on) }
            Button(line.ahead ? "Turn Write Ahead Off" : "Turn Write Ahead On") { write(!line.ahead) }
            Button("Open taco…", action: home)
            Divider()
            Button("Quit taco", action: quit)
        }
        // It is centred under the notch here, inside the spring: centred by whatever holds it, it
        // would be put where its new width is centred at once, and grow from one side to there.
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
        // One spring for all of it: its width, its height, its corners, and where its two ends sit.
        .animation(closed ? .spring(response: 0.32, dampingFraction: 0.9) : .spring(response: 0.38, dampingFraction: 0.78), value: size)
    }

    /// Beside the notch: the voice at one end, the sessions at the other.  They are at the ends of
    /// whatever width the notch has, so what is under it lines up with them.
    private func header(closed: Bool) -> some View {
        HStack(spacing: 0) {
            // The ring is the switch: while taco is on it hears, so turning it off is one click.
            Button { turn(!line.on) } label: { Hole(voice: scene.voice).modifier(Beat(on: scene.predicting != nil)).frame(height: notch.height).contentShape(Rectangle().inset(by: -8)) }
                .buttonStyle(Lit())
                .help(line.on ? "taco is listening. Click to turn it off" : "Turn taco on")
            if let live = scene.live {
                Working(row: live, others: scene.others, side: (Scene.live - notch.width) / 2 - Scene.margin, notch: notch.width, open: open)
                    .transition(.opacity.combined(with: .scale(scale: 0.96)))
            } else {
                Spacer(minLength: notch.width)
            }
            if scene.live != nil {
                EmptyView()
            } else if scene.predicting != nil {
                Predicting()
                    .frame(width: (Scene.wide - notch.width) / 2 - Scene.margin - 10, alignment: .trailing)
                    .transition(.opacity.combined(with: .offset(x: 6)))
            } else if scene.size == .wide, !line.heard.isEmpty {
                // Beside the notch, as soon as there are words: the end of what is being heard.
                Flow(text: line.heard, font: Ink.text(12), color: Ink.ink2, cut: .head)
                    .frame(width: (Scene.wide - notch.width) / 2 - Scene.margin - 10, alignment: .trailing)
                    .transition(.opacity.combined(with: .offset(x: 6)))
            } else {
                HStack(spacing: Ink.cell) {
                    ForEach(Array(scene.dots.prefix(5).enumerated()), id: \.offset) { dot in
                        Ticking { Dot(phase: dot.element, tick: $0) }.transition(.scale.combined(with: .opacity))
                    }
                }
                .frame(width: Scene.end, alignment: closed ? .center : .trailing)
                .animation(.spring(response: 0.3, dampingFraction: 0.7), value: scene.dots.count)
                .transition(.opacity)
            }
        }
        .animation(.easeOut(duration: 0.2), value: scene.size == .wide && !line.heard.isEmpty)
        .animation(.easeOut(duration: 0.2), value: scene.predicting != nil)
        .animation(.easeOut(duration: 0.22), value: scene.live?.id)
        .padding(.horizontal, closed ? (Scene.wing - Scene.end) / 2 : Scene.margin)
        .frame(height: notch.height)
    }

    private var list: some View {
        VStack(spacing: 0) {
            if scene.listed.isEmpty { nothing.frame(height: Scene.row) }
            ForEach(scene.listed) { row in
                SessionRow(
                    row: row, unfolded: scene.unfolded.contains(row.id), hears: line.hears.contains(row.id), offered: scene.tab == .hear(row.id), keyed: line.keyed,
                    pressed: pressed, telling: line.telling == row.id,
                    spoken: line.silence == nil && scene.listed.filter(\.answerable).count == 1, answer: answer, open: open, hear: hear, see: see)
                    .frame(height: scene.height(of: row), alignment: .top)
                    .contextMenu {
                        Button("Read in taco") { open(row) }
                        Button("Open in Terminal") { terminal(row) }
                    }
            }
            if scene.folded > 0 { fold }
        }
        .padding(.top, Scene.above)
        .padding(.bottom, scene.footed ? 0 : Scene.below)
        .safeAreaInset(edge: .bottom, spacing: 0) { if scene.footed { foot } }
    }

    /// The rest of the sessions, folded into a line: they are there, and say nothing until asked.
    private var fold: some View {
        Button(action: unfold) {
            HStack(spacing: 8) {
                Text("\(scene.folded) MORE").font(Ink.label()).tracking(1.2)
                Image(systemName: "chevron.down").font(.system(size: 7.5, weight: .bold))
                Spacer(minLength: 0)
            }
            .foregroundStyle(Ink.wash3)
            .padding(.leading, Scene.margin + 1)
            .frame(height: Scene.fold)
            .contentShape(Rectangle())
        }
        .buttonStyle(Lit())
        .help("Show every session")
        .transition(.opacity)
    }

    /// Under a notch with no session in it: what to say for there to be one.
    @ViewBuilder private var nothing: some View {
        if line.silence == nil {
            (Text("Say  ").foregroundStyle(Ink.ink3) + Text("\u{201C}The tests in \(line.place ?? "my project") are failing.\u{201D}").foregroundStyle(Ink.ink2))
                .font(Ink.text(12.5)).lineLimit(1).truncationMode(.middle).padding(.horizontal, Scene.margin)
        } else {
            Text("NO SESSIONS").font(Ink.label()).tracking(1.2).foregroundStyle(Ink.ink3)
        }
    }

    /// The switch: whether taco hears, why not when it does not, and the way to its window.
    private var foot: some View {
        HStack(alignment: .center, spacing: 0) {
            Button { turn(!line.on) } label: {
                HStack(spacing: 8) {
                    Flip(on: line.on)
                    Text(line.on ? "ON" : line.silence == .asleep ? "ASLEEP" : "OFF").font(Ink.label()).tracking(1.2).foregroundStyle(line.on ? Ink.accent : Ink.ink2)
                }
                .contentShape(Rectangle().inset(by: -6))
            }
            .buttonStyle(.plain)
            .help(line.on ? "Turn taco off: the microphone closes" : line.silence == .asleep ? "Wake taco" : "Turn taco on")
            Text(hearing.0).font(Ink.label()).tracking(1.2).foregroundStyle(hearing.1).lineLimit(1).padding(.leading, 10)
                .id(hearing.0).transition(.words)
            Spacer(minLength: 10)
            // The model's line: how quickly it answers, beside the way to the window.
            if case let bars = line.health.bars(line.silence), bars != .none {
                HStack(alignment: .center, spacing: 6) {
                    Signal(bars: bars)
                    if let words = line.health.words(line.silence) {
                        Text(words).font(Ink.label(8)).tracking(1.1).monospacedDigit().foregroundStyle(Ink.wash3)
                            .contentTransition(.numericText())
                    }
                }
                .help("\(line.through), where the model taco speaks through runs: how long a word takes to reach it and come back")
                .padding(.trailing, 14)
                .transition(.opacity)
            }
            Button { write(!line.ahead) } label: {
                HStack(spacing: 7) {
                    Flip(on: line.ahead)
                    Text("AHEAD").font(Ink.label()).tracking(1.2).foregroundStyle(line.ahead ? Ink.accent : Ink.ink2)
                }
                .contentShape(Rectangle().inset(by: -6))
            }
            .buttonStyle(.plain)
            .help(line.ahead ? "Turn Write Ahead off" : "Turn Write Ahead on: grey text after your caret, in any app")
            .padding(.trailing, 16)
            Button("OPEN TACO", action: home).buttonStyle(Word())
        }
        .padding(.horizontal, Scene.margin)
        .frame(height: Scene.foot - 10)
        .overlay(alignment: .top) { Rectangle().fill(Ink.wash1).frame(height: 1).padding(.horizontal, Scene.margin) }
        .padding(.bottom, 10)
        .animation(.easeOut(duration: 0.16), value: line.silence)
    }

    private var hearing: (String, Color) {
        switch line.silence {
        case nil: ("SAY WHAT YOU WANT DONE", Ink.ink3)
        case .dialling: line.health.redialling ? ("THE LINE DROPPED  \u{00B7}  CALLING AGAIN", Ink.seal) : ("CALLING \(line.through.uppercased())", Ink.ink3)
        case .asleep: ("SAY \u{201C}TACO TACO\u{201D} TO WAKE IT", Ink.ink3)
        case .off: ("THE MICROPHONE IS CLOSED", Ink.ink3)
        case .unset: ("NO VOICE YET  \u{00B7}  ADD A KEY", Ink.ink3)
        case .deaf: ("NO MICROPHONE  \u{00B7}  ALLOW IT", Ink.seal)
        case .barred: ("\(line.through.uppercased()) DOES NOT TAKE THE KEY", Ink.seal)
        case .unpaid: ("\(line.through.uppercased()) IS OUT OF CREDIT  \u{00B7}  TOP UP", Ink.seal)
        }
    }
}

/// The notch lights up, twice and briefly, for a session that has just stopped: it is seen out of
/// the corner of an eye, and asks for nothing.
private struct Flash: ViewModifier {
    let of: String?
    let outline: Outline
    @Environment(\.still) private var still
    @State private var lit = 0.0

    func body(content: Content) -> some View {
        let light = still != nil && of != nil ? 1 : lit
        content
            .overlay { outline.stroke(Ink.accent, lineWidth: 1.5).opacity(light).allowsHitTesting(false) }
            .shadow(color: Ink.accent.opacity(0.6 * light), radius: 14)
            .onChange(of: of) { _, session in
                guard session != nil else { return }
                Task {
                    for _ in 0..<2 {
                        withAnimation(.easeOut(duration: 0.12)) { lit = 1 }
                        try? await Task.sleep(for: .milliseconds(150))
                        withAnimation(.easeIn(duration: 0.34)) { lit = 0 }
                        try? await Task.sleep(for: .milliseconds(360))
                    }
                }
            }
    }
}

/// A key of the keyboard, drawn: what the notch takes of it while it offers something.
struct Keycap: View {
    let name: String
    var dark = false
    /// How far a key that is to be held has been: it fills from its left, as long as holding takes.
    var fill: CGFloat?

    var body: some View {
        Text(name).font(Ink.mono(9.5)).fontWeight(.semibold)
            .foregroundStyle(dark ? Color.black.opacity(0.75) : Ink.ink2)
            .padding(.horizontal, 5)
            .frame(height: 15)
            .background {
                RoundedRectangle(cornerRadius: 4, style: .continuous).fill(dark ? Color.black.opacity(0.16) : Color.white.opacity(0.1))
            }
            .background(alignment: .leading) {
                if let fill {
                    // Drawn by its scale, not its width: the text over it is not laid out again
                    // each frame of the hold.
                    RoundedRectangle(cornerRadius: 4, style: .continuous).fill(Ink.accent.opacity(0.55))
                        .scaleEffect(x: max(fill, 0.001), y: 1, anchor: .leading)
                        .animation(fill > 0 ? .linear(duration: Ways.held) : .easeOut(duration: 0.18), value: fill)
                }
            }
            .overlay {
                RoundedRectangle(cornerRadius: 4, style: .continuous).strokeBorder(dark ? Color.black.opacity(0.22) : Color.white.opacity(0.16), lineWidth: 0.5)
            }
    }
}

/// A switch, as the Mac draws its own, in the notch's ink.
struct Flip: View {
    let on: Bool

    var body: some View {
        Capsule().fill(on ? Ink.accent2 : Ink.wash2)
            .frame(width: 26, height: 15)
            .overlay(alignment: on ? .trailing : .leading) {
                Circle().fill(on ? Ink.ink : Ink.ink3).frame(width: 11, height: 11).padding(2)
            }
            .animation(.spring(response: 0.26, dampingFraction: 0.72), value: on)
    }
}

/// What can be clicked and is not drawn as a button: it lights under the mouse and gives under a press.
struct Lit: ButtonStyle {
    func makeBody(configuration: Configuration) -> some View {
        Pressed(label: configuration.label, down: configuration.isPressed)
    }

    private struct Pressed<Label: View>: View {
        let label: Label
        let down: Bool
        @State private var hovered = false

        var body: some View {
            label
                .brightness(hovered ? 0.18 : 0)
                .scaleEffect(down ? 0.9 : 1)
                .onHover { hovered = $0 }
                .animation(.spring(response: 0.22, dampingFraction: 0.7), value: down)
                .animation(.easeOut(duration: 0.12), value: hovered)
        }
    }
}

/// A word that is a button.
struct Word: ButtonStyle {
    func makeBody(configuration: Configuration) -> some View {
        Pressed(label: configuration.label, down: configuration.isPressed)
    }

    private struct Pressed<Label: View>: View {
        let label: Label
        let down: Bool
        @State private var hovered = false

        var body: some View {
            label
                .font(Ink.label()).tracking(1.2)
                .foregroundStyle(hovered ? Ink.ink : Ink.ink3)
                .opacity(down ? 0.6 : 1)
                .contentShape(Rectangle().inset(by: -6))
                .onHover { hovered = $0 }
                .animation(.easeOut(duration: 0.12), value: hovered)
        }
    }
}

/// What is drawn a frame at a time is given the frame's number, twelve a second; a picture is
/// given one number and stands still.
struct Ticking<Content: View>: View {
    @Environment(\.still) private var still
    @ViewBuilder let content: (Int) -> Content

    var body: some View {
        if let still {
            content(still)
        } else {
            TimelineView(.periodic(from: Date(timeIntervalSinceReferenceDate: 0), by: 1.0 / 12)) { time in
                content(Int(time.date.timeIntervalSinceReferenceDate * 12))
            }
        }
    }
}

extension EnvironmentValues {
    @Entry var still: Int?
}

/// What is under the notch comes into focus once the notch is most of the way open, so that it
/// is never seen cut by edges still on their way out; and it goes at once.
private struct Veil: ViewModifier {
    let on: Bool

    func body(content: Content) -> some View {
        content.opacity(on ? 0 : 1).blur(radius: on ? 8 : 0).scaleEffect(on ? 0.96 : 1, anchor: .top)
    }
}

extension AnyTransition {
    static var reveal: AnyTransition {
        .asymmetric(
            insertion: .modifier(active: Veil(on: true), identity: Veil(on: false)).animation(.easeOut(duration: 0.24).delay(0.1)),
            removal: .modifier(active: Veil(on: true), identity: Veil(on: false)).animation(.easeIn(duration: 0.1)))
    }

    /// A word in a place, taking the place of another: the old one goes up and out, the new one
    /// comes up and in.
    static var roll: AnyTransition {
        .asymmetric(
            insertion: .opacity.combined(with: .offset(y: 9)),
            removal: .opacity.combined(with: .offset(y: -9)))
    }

    /// One line of words taking the place of another.
    static var words: AnyTransition {
        .asymmetric(
            insertion: .opacity.combined(with: .offset(y: 4)).animation(.easeOut(duration: 0.2)),
            removal: .opacity.animation(.easeIn(duration: 0.08)))
    }
}

/// The notch's outline, as the Mac draws its own: out of the top of the screen in a small curve
/// each side, and round below.
struct Outline: Shape {
    var top: CGFloat
    var bottom: CGFloat

    var animatableData: AnimatablePair<CGFloat, CGFloat> {
        get { AnimatablePair(top, bottom) }
        set { (top, bottom) = (newValue.first, newValue.second) }
    }

    func path(in rect: CGRect) -> Path {
        let (left, right) = (rect.minX + top, rect.maxX - top)
        var path = Path()
        path.move(to: CGPoint(x: rect.minX, y: rect.minY))
        path.addQuadCurve(to: CGPoint(x: left, y: rect.minY + top), control: CGPoint(x: left, y: rect.minY))
        path.addLine(to: CGPoint(x: left, y: rect.maxY - bottom))
        path.addQuadCurve(to: CGPoint(x: left + bottom, y: rect.maxY), control: CGPoint(x: left, y: rect.maxY))
        path.addLine(to: CGPoint(x: right - bottom, y: rect.maxY))
        path.addQuadCurve(to: CGPoint(x: right, y: rect.maxY - bottom), control: CGPoint(x: right, y: rect.maxY))
        path.addLine(to: CGPoint(x: right, y: rect.minY + top))
        path.addQuadCurve(to: CGPoint(x: rect.maxX, y: rect.minY), control: CGPoint(x: right, y: rect.minY))
        path.closeSubpath()
        return path
    }
}

/// Under the notch while a call is on.  It is one thing that changes where it stands: your
/// words as you say them, taco's to them under those, and, when what you asked for is a job,
/// those same words made into the job, with where it goes above them and the two keys under.
struct CallBar: View {
    let line: Line
    var decide: (Bool) -> Void = { _ in }

    @Environment(\.still) private var still
    /// When the job began to go.
    @State private var went: Date?

    /// The offer, or the job on its way, or why one did not go.
    private var order: Order? { line.order }
    private var offered: Order? { order.flatMap { if case .lost = $0.fate { nil } else { $0 } } }
    private var sent: Bool { order?.fate == .sent }
    /// The job is on its way, or has just got there.
    private var leaving: Bool { order?.fate == .going || order?.fate == .started }
    private var started: Bool { order?.fate == .started }
    private var amending: Bool { order?.fate == .offered && !line.amend.isEmpty }

    /// What stands over the words, where it is a word: whose they are.
    private var label: (String, Color) {
        if order != nil { return ("NOT SENT", Ink.seal) }
        if !line.talking, let on = line.turned { return on ? ("TACO IS ON", Ink.accent) : ("TACO IS OFF", Ink.ink3) }
        if !line.heard.isEmpty { return ("YOU", Ink.ink3) }
        return line.said.isEmpty ? ("LISTENING", Ink.accent) : ("TACO", Ink.accent)
    }

    /// The words, their weight and their colour, and how many lines of them there may be.
    private var words: (String, Font, Color, Int) {
        if let offered { return (offered.task, Ink.text(Scene.task, .medium), Ink.ink, Scene.most(of: offered.task)) }
        if case .lost(let why)? = order?.fate { return (why, Ink.text(13), Ink.ink2, 2) }
        if !line.talking, let on = line.turned {
            return on ? ("It hears you. Say what you want done.", Ink.text(13), Ink.ink, 1) : ("The microphone is closed.", Ink.text(13), Ink.ink2, 1)
        }
        if !line.heard.isEmpty { return (line.heard, Ink.text(Scene.task), Ink.ink2, 1) }
        return line.said.isEmpty ? ("What do you want done?", Ink.text(13), Ink.ink3, 1) : (line.said, Ink.text(Scene.task), Ink.ink, 1)
    }

    var body: some View {
        let (text, font, color, lines) = words
        VStack(alignment: .leading, spacing: 0) {
            ZStack(alignment: .topLeading) {
                if let offered {
                    route(offered).transition(.words)
                } else {
                    Text(label.0).font(Ink.label()).tracking(1.2).foregroundStyle(label.1).lineLimit(1).id(label.0).transition(.words)
                }
            }
            .frame(height: offered == nil ? 11 : Scene.route, alignment: .topLeading)
            // One line of words is the end of what is being said; a job is read from its start.
            // Your words become the job where they stand, and a job is edited where it stands:
            // what is taken out of it is seen struck out.
            Flow(
                text: text, font: font, color: color, lines: lines, cut: lines == 1 && offered == nil ? .head : .tail,
                live: offered == nil && line.talking && line.you > 0.04 && !line.heard.isEmpty,
                strikes: offered != nil, shimmer: leaving && !started ? went ?? Date() : nil,
                // What was heard was read beside the notch already: it comes down as it was.
                enters: false
            )
            .padding(.top, offered == nil ? 5 : 10)
            // What is being changed waits, dim, for what it is changed to.
            .opacity(amending ? 0.42 : 1)
            if order == nil, !line.heard.isEmpty, !line.said.isEmpty {
                said(line.said, Ink.ink).padding(.top, 6).transition(.words)
            }
            if amending {
                HStack(alignment: .firstTextBaseline, spacing: 7) {
                    Text("\u{203A}").font(Ink.text(13, .semibold)).foregroundStyle(Ink.accent)
                    Flow(text: line.amend, font: Ink.text(13), color: Ink.ink, cut: .head, live: true)
                }
                .padding(.top, 6)
                .transition(.words)
            }
            Spacer(minLength: 0)
            if let offered {
                ZStack(alignment: .leading) {
                    if leaving { going(offered).transition(.words) } else { keys.transition(.words) }
                }
                .frame(height: 22)
                .padding(.bottom, 12)
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .padding(.horizontal, Scene.margin)
        .padding(.top, 6)
        .animation(.easeOut(duration: 0.2), value: offered == nil)
        .animation(.easeOut(duration: 0.2), value: label.0)
        .animation(.easeOut(duration: 0.18), value: amending)
        .animation(.easeOut(duration: 0.22), value: leaving)
        .onChange(of: sent || leaving) { _, on in went = on ? Date() : nil }
    }

    /// taco's words to yours: one line, and of a line too long for it the end.
    private func said(_ text: String, _ color: Color) -> some View {
        HStack(alignment: .firstTextBaseline, spacing: 8) {
            Text("TACO").font(Ink.label()).tracking(1.2).foregroundStyle(Ink.accent).fixedSize()
            Flow(text: text, font: Ink.text(13), color: color, cut: .head)
        }
    }

    /// How far a job on its way has got, as a person is shown it: to Claude Code, into the
    /// project, into a session; and there.  The first two are as long as it takes a person to
    /// read them; the third is as long as Claude Code takes.
    private func stage(at now: Date) -> Int {
        if started { return 3 }
        guard leaving else { return -1 }
        let since = still != nil ? 2.4 : now.timeIntervalSince(went ?? now)
        return since < 0.7 ? 0 : since < 1.8 ? 1 : 2
    }

    private func since(_ now: Date) -> Double {
        still != nil ? 2.4 : now.timeIntervalSince(went ?? now)
    }

    /// Who is to do the job, in which project, in which session: three places, each with its
    /// name over it.  What is said differently changes in its place, and nothing else moves.
    /// While the job goes it goes along them, and the place it is at is lit.
    private func route(_ order: Order) -> some View {
        TimelineView(.animation(paused: !leaving || started || still != nil)) { time in
            let at = stage(at: time.date)
            let age = since(time.date)
            HStack(alignment: .bottom, spacing: 9) {
                place("AGENT", order.agent, Ink.ink, at: at, its: 0, age: age)
                arrow(lit: at > 0, travelling: at == 0, age: age)
                place("PROJECT", order.project, Ink.accent, at: at, its: 1, age: age)
                arrow(lit: at > 1, travelling: at == 1, age: age)
                place("SESSION", order.session ?? "New session", order.session == nil ? Ink.ink2 : Ink.ink, at: at, its: 2, age: age)
                    .layoutPriority(-1)
                Spacer(minLength: 0)
            }
        }
    }

    /// A chevron between two places: dim; lit once the job is past it; and, while the job is
    /// on its way along it, a light running through it.
    private func arrow(lit: Bool, travelling: Bool, age: Double) -> some View {
        let pulse = travelling ? 0.5 + 0.5 * sin(age * 9) : 0
        return Text("\u{203A}").font(Ink.text(12.5, lit || travelling ? .semibold : .regular))
            .foregroundStyle(lit ? Ink.accent : travelling ? Flow.blendColor(Ink.wash2, Ink.accent, pulse) : Ink.wash2)
            .animation(.easeOut(duration: 0.2), value: lit)
    }

    private func place(_ name: String, _ value: String, _ color: Color, at: Int, its: Int, age: Double) -> some View {
        // While a job goes: what it is past is as it was, where it is now is lit, what it has
        // not reached waits, dim.
        let here = at == its
        let ahead = at >= 0 && at < its
        return VStack(alignment: .leading, spacing: 3) {
            Text(name).font(Ink.label(8)).tracking(1.1).foregroundStyle(here ? Ink.accent : Ink.wash3).fixedSize()
            // One text however it is lit, so that a light coming or going is no new text rolling in.
            Text(value).foregroundStyle(here && still == nil && !started ? AnyShapeStyle(Flow.light(over: color, at: age)) : AnyShapeStyle(ahead ? Ink.ink3 : color))
            .font(Ink.text(12.5, .medium)).lineLimit(1).truncationMode(.middle)
            .id(value).transition(.roll)
        }
        .clipped()
        .animation(.spring(response: 0.32, dampingFraction: 0.8), value: value)
        .animation(.easeOut(duration: 0.25), value: at)
    }

    /// Where the keys were, while the job goes: what is happening to it, and a line filling
    /// with how far it has got, which slows as it goes and is filled when it is there.
    private func going(_ order: Order) -> some View {
        TimelineView(.animation(paused: started || still != nil)) { time in
            let at = stage(at: time.date)
            let age = since(time.date)
            let filled = started ? 1 : 0.92 * (1 - exp(-age / 3.2))
            let doing = ["HANDING TO \(order.agent.uppercased())", "OPENING \(order.project.uppercased())", "STARTING A SESSION", "\(order.agent.uppercased()) HAS IT"][max(0, min(3, at))]
            HStack(spacing: 10) {
                ZStack {
                    if started {
                        Image(systemName: "checkmark").font(.system(size: 8.5, weight: .bold)).foregroundStyle(Ink.accent).transition(.scale.combined(with: .opacity))
                    } else {
                        Circle().fill(Ink.accent).frame(width: 6, height: 6)
                            .opacity(0.45 + 0.55 * (0.5 + 0.5 * sin(age * 5)))
                            .scaleEffect(0.85 + 0.25 * (0.5 + 0.5 * sin(age * 5)))
                    }
                }
                .frame(width: 10)
                Text(doing).font(Ink.label()).tracking(1.2).foregroundStyle(started ? Ink.ink : Ink.accent).lineLimit(1)
                    .id(doing).transition(.roll)
                Spacer(minLength: 12)
                Hairline(filled: filled, age: age).frame(width: 128)
            }
            .animation(.spring(response: 0.3, dampingFraction: 0.8), value: doing)
        }
    }

    /// The two keys a person has for an offer.  One thing here is the thing to do; the way out
    /// is beside it, and quiet.
    private var keys: some View {
        HStack(alignment: .center, spacing: 14) {
            Text(amending ? "REWRITING" : "SAY IT TO CHANGE IT").font(Ink.label()).tracking(1.2).foregroundStyle(amending ? Ink.accent : Ink.wash2).lineLimit(1)
                .id(amending).transition(.words).opacity(sent ? 0 : 1)
            Spacer(minLength: 8)
            Button { decide(false) } label: {
                HStack(spacing: 6) {
                    if line.keyed { Keycap(name: "esc") }
                    Text("Cancel").font(Ink.text(12, .medium)).foregroundStyle(Ink.ink2)
                }
                .contentShape(Rectangle().inset(by: -6))
            }
            .buttonStyle(Lit()).opacity(sent ? 0 : 1)
            Button { decide(true) } label: {
                HStack(spacing: 6) {
                    if line.keyed { Keycap(name: "tab", dark: true) }
                    Text("Send")
                }
                .padding(.leading, line.keyed ? -6 : 0)
            }
            .buttonStyle(Key(filled: true, down: sent))
        }
    }
}

/// How far something has got, as a line that fills: a dim track, pine up to where it has got,
/// and a light at the head of it that breathes while it is still going.
struct Hairline: View {
    let filled: Double
    let age: Double

    var body: some View {
        GeometryReader { room in
            let width = room.size.width * filled
            ZStack(alignment: .leading) {
                Capsule().fill(Ink.wash1)
                Capsule().fill(LinearGradient(colors: [Ink.accent2, Ink.accent], startPoint: .leading, endPoint: .trailing)).frame(width: width)
                Circle().fill(Ink.accent).frame(width: 6, height: 6).blur(radius: 3)
                    .opacity(filled < 1 ? 0.55 + 0.45 * sin(age * 4) : 0)
                    .offset(x: width - 3)
            }
        }
        .frame(height: 2)
    }
}

/// The ring while taco works out what comes next where a person is typing: it beats, quickly,
/// as a thing thinking does.
struct Beat: ViewModifier {
    let on: Bool

    func body(content: Content) -> some View {
        if on {
            content.phaseAnimator([1.0, 0.3]) { ring, phase in
                ring.opacity(phase).scaleEffect(0.9 + 0.1 * phase)
            } animation: { _ in .easeInOut(duration: 0.42) }
        } else {
            content
        }
    }
}

/// Beside the notch while taco writes ahead: the word, and three dots that run after it.
struct Predicting: View {
    @Environment(\.still) private var still

    var body: some View {
        HStack(spacing: 6) {
            Text("PREDICTING").font(Ink.label(8.5)).tracking(1.4).foregroundStyle(Ink.ink2)
            if let still {
                dots(Double(still) / 12)
            } else {
                TimelineView(.animation(minimumInterval: 1 / 30)) { time in dots(time.date.timeIntervalSinceReferenceDate) }
            }
        }
    }

    private func dots(_ time: Double) -> some View {
        HStack(spacing: 3) {
            ForEach(0..<3, id: \.self) { at in
                Circle().fill(Ink.accent).frame(width: 3, height: 3)
                    .opacity(0.25 + 0.75 * max(0, sin(time * 2 * .pi / 1.1 - Double(at) * 0.8)))
            }
        }
    }
}

/// The session at work, either side of the notch: its name where the voice is, what it does on the
/// other side, so that a glance at the notch says how it is getting on.
struct Working: View {
    let row: Row
    let others: Int
    /// How wide each side is, and the notch between them.
    let side: CGFloat
    let notch: CGFloat
    let open: (Row) -> Void

    var body: some View {
        HStack(spacing: 0) {
            Button { open(row) } label: {
                HStack(alignment: .firstTextBaseline, spacing: 6) {
                    Text(row.name).font(Ink.text(12, .medium)).foregroundStyle(Ink.ink).lineLimit(1).truncationMode(.tail)
                    if others > 0 { Text("+\(others)").font(Ink.mono(9.5)).monospacedDigit().foregroundStyle(Ink.ink3).fixedSize() }
                }
                .frame(width: side - Working.ring, alignment: .leading)
                .contentShape(Rectangle())
            }
            .buttonStyle(Lit())
            .help(others > 0 ? "Read this session. \(others) more at work" : "Read this session")
            .padding(.leading, 10)
            Spacer(minLength: notch)
            HStack(spacing: 6) {
                if let doing = row.doing {
                    Image(systemName: Working.icon(doing.tool)).font(.system(size: 9.5, weight: .semibold)).foregroundStyle(Ink.accent)
                        .frame(width: 12)
                        .id(doing.tool).transition(.opacity.combined(with: .scale(scale: 0.6)))
                    Flow(text: Working.object(doing), font: Ink.mono(10.5), color: Ink.ink2, cut: .middle)
                } else {
                    Text("THINKING").font(Ink.label(8.5)).tracking(1.2).foregroundStyle(Ink.ink3)
                        .phaseAnimator([0.45, 1]) { label, phase in label.opacity(phase) } animation: { _ in .easeInOut(duration: 1.1) }
                }
                if let count = count {
                    Text(count).font(Ink.mono(9.5)).monospacedDigit().foregroundStyle(Ink.ink3).fixedSize()
                        .contentTransition(.numericText()).padding(.leading, 2)
                }
            }
            .frame(width: side, alignment: .trailing)
            .animation(.easeOut(duration: 0.2), value: row.doing?.tool)
            .animation(.easeOut(duration: 0.2), value: count)
        }
    }

    /// The ring at the edge and the gap after it.
    static let ring: CGFloat = 30

    /// How far along it is: its plan's steps when it has one, or the tools it has used.
    private var count: String? {
        if let step = row.step, step.of > 0 { return "\(step.done)/\(step.of)" }
        return row.used > 0 ? "\(row.used) \(row.used == 1 ? "tool" : "tools")" : nil
    }

    /// What a tool is used on: the icon beside it says what is done to it, so the words need not.
    static func object(_ doing: Doing) -> String {
        let first = doing.what.split(separator: "\n").first.map(String.init) ?? ""
        switch doing.tool {
        case "Read", "Edit", "MultiEdit", "Write", "NotebookEdit": return (doing.what as NSString).lastPathComponent
        case "Bash", "Grep", "Glob", "WebSearch", "Task", "Agent": return first
        case "WebFetch": return URL(string: doing.what)?.host ?? first
        default: return doing.line
        }
    }

    /// What each kind of tool looks like, at a glance.
    static func icon(_ tool: String) -> String {
        switch tool {
        case "Read": "doc.text"
        case "Edit", "MultiEdit", "Write", "NotebookEdit": "pencil"
        case "Bash": "terminal"
        case "Grep", "Glob": "magnifyingglass"
        case "WebSearch", "WebFetch": "globe"
        case "Task", "Agent": "person.2"
        case "TodoWrite", "TaskCreate", "TaskUpdate": "checklist"
        default: tool.hasPrefix("mcp__") ? "puzzlepiece.extension" : "wrench.and.screwdriver"
        }
    }
}

/// A session, as a row under the notch.
struct SessionRow: View {
    let row: Row
    let unfolded: Bool
    /// taco can say what came of it; Tab is for it, and is a key taco has, and is down.
    var hears = false
    var offered = false
    var keyed = false
    var pressed = false
    /// taco was asked, and is about to say it.
    var telling = false
    /// What it asks can be answered out loud: taco hears, and it is the only one asking.
    var spoken = false
    let answer: (Ask, Reply) -> Void
    let open: (Row) -> Void
    var hear: (Row) -> Void = { _ in }
    var see: (Row) -> Void = { _ in }

    @State private var hovered = false

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack(alignment: .firstTextBaseline, spacing: 0) {
                Ticking { Glyph(phase: row.phase, tick: $0) }
                    .alignmentGuide(.firstTextBaseline) { $0[.bottom] - 2 }
                    .padding(.trailing, 10)
                // Of a name too long for the row, the end is lost; where it is, never.
                Text(row.name).font(Ink.text(13, .medium)).foregroundStyle(row.phase == .idle ? Ink.ink3 : Ink.ink)
                    .lineLimit(1).truncationMode(.tail)
                Text((row.cwd as NSString).lastPathComponent).font(Ink.mono(10.5)).foregroundStyle(Ink.ink3)
                    .lineLimit(1).fixedSize().layoutPriority(1).padding(.leading, 8)
                Spacer(minLength: 12)
                if let step = row.step, row.phase == .working {
                    Text("\(step.done)/\(step.of)").font(Ink.mono(10.5)).monospacedDigit().foregroundStyle(Ink.ink2).padding(.trailing, 10)
                }
                if telling {
                    Text("TELLING YOU").font(Ink.label()).tracking(1.2).foregroundStyle(Ink.accent).fixedSize().layoutPriority(2)
                        .transition(.words)
                } else if row.phase == .done, offered {
                    Ways(row: row, keyed: keyed, pressed: pressed, hear: hear, see: see)
                        .alignmentGuide(.firstTextBaseline) { $0[VerticalAlignment.center] + 4 }
                        .fixedSize().layoutPriority(2)
                        .transition(.opacity.combined(with: .offset(x: 6)))
                } else if row.phase == .done, hears {
                    Button { hear(row) } label: {
                        Text("HEAR IT").font(Ink.label()).tracking(1.2).foregroundStyle(Ink.accent)
                        .contentShape(Rectangle().inset(by: -6))
                    }
                    .buttonStyle(Lit())
                    .alignmentGuide(.firstTextBaseline) { $0[.bottom] - 3.5 }
                    .fixedSize().layoutPriority(2)
                    .help("taco says what came of it")
                } else {
                    Text(state.0).font(Ink.label()).tracking(1.2).foregroundStyle(state.1).fixedSize().layoutPriority(2)
                }
            }
            .frame(height: Scene.row)
            if case .asking(let ask) = row.phase {
                HStack(alignment: .center, spacing: 8) {
                    Text(ask.tool).font(Ink.mono(11)).fontWeight(.semibold).foregroundStyle(Ink.seal).fixedSize()
                    Text(ask.what).font(Ink.mono(11)).foregroundStyle(Ink.ink2).lineLimit(1).truncationMode(.middle)
                    Spacer(minLength: 8)
                    if ask.chooses {
                        // A question with answers to choose is answered where they can be read.
                        Button("Answer") { open(row) }.buttonStyle(Key(filled: true))
                    } else if ask.answerable {
                        if spoken { Text("SAY YES OR NO").font(Ink.label(8)).tracking(1.1).foregroundStyle(Ink.wash3).fixedSize() }
                        Button("Deny") { answer(ask, .no(nil)) }.buttonStyle(Key(filled: false))
                        Button("Allow") { answer(ask, .yes) }.buttonStyle(Key(filled: true))
                    }
                }
                .padding(.leading, 24)
                .frame(height: 26)
                .transition(.words)
            } else if row.phase == .working, let doing = row.doing {
                // What it is doing now, as it does it.
                HStack(alignment: .firstTextBaseline, spacing: 8) {
                    // Opening the notch again is not the session doing something new: what it
                    // was doing is there, and only what it does next is written in.
                    Flow(text: doing.line, font: Ink.mono(10.5), color: Ink.ink2, cut: .middle, enters: false)
                    Spacer(minLength: 8)
                    if row.used > 0 {
                        Text("\(row.used) \(row.used == 1 ? "TOOL" : "TOOLS")").font(Ink.label(8)).tracking(1.1).monospacedDigit().foregroundStyle(Ink.ink3).fixedSize()
                    }
                }
                .padding(.leading, 24)
                .offset(y: -4)
                .transition(.words)
            } else if unfolded, let said = row.said {
                Text(said).font(Ink.text(12)).foregroundStyle(Ink.ink2).lineSpacing(3).lineLimit(2)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(.leading, 24)
                    .transition(.words)
            }
        }
        .padding(.horizontal, Scene.margin)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
        .background {
            RoundedRectangle(cornerRadius: 9, style: .continuous).fill(Color.white.opacity(hovered ? 0.07 : 0))
                .padding(.horizontal, 8)
        }
        .contentShape(Rectangle())
        .onHover { hovered = $0 }
        .onTapGesture { open(row) }
        .help("Read this session")
        .animation(.easeOut(duration: 0.12), value: hovered)
    }

    private var state: (String, Color) {
        switch row.phase {
        case .working: ("WORKING", Ink.accent)
        case .asking: ("NEEDS YOU", Ink.seal)
        case .done: ("DONE", Ink.ink)
        case .idle: ("IDLE", Ink.wash2)
        }
    }
}

/// What Tab does for a session that is done, beside it: pressed, taco says what came of it; held,
/// the card shows it.  While it is down, the second key fills for as long as holding takes, so
/// that letting go early is seen to be the first.
struct Ways: View {
    let row: Row
    let keyed: Bool
    let pressed: Bool
    let hear: (Row) -> Void
    let see: (Row) -> Void

    /// As long as Tab is down before it is held (`Keys.long`).
    static let held = 0.4

    var body: some View {
        HStack(spacing: 6) {
            way(key: "tab", icon: "speaker.wave.2.fill", words: "Hear it", lit: false) { hear(row) }
                .help("taco says what came of it")
            way(key: "hold", icon: "play.rectangle.fill", words: "See it", lit: pressed) { see(row) }
                .help("Show what came of it, with the session beside it")
        }
    }

    private func way(key: String, icon: String, words: String, lit: Bool, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            HStack(spacing: 6) {
                if keyed { Keycap(name: key, fill: key == "hold" ? (pressed ? 1 : 0) : nil) }
                Image(systemName: icon).font(.system(size: 9, weight: .semibold)).foregroundStyle(Ink.accent)
                Text(words).font(Ink.text(11.5, .medium)).foregroundStyle(Ink.ink)
            }
            .padding(.leading, keyed ? 4 : 9)
            .padding(.trailing, 10)
            .frame(height: 24)
            .background(Capsule().fill(Color.white.opacity(lit ? 0.12 : 0.07)))
            .overlay(Capsule().strokeBorder(lit ? Ink.accent.opacity(0.6) : Color.white.opacity(0.1), lineWidth: 0.75))
            .contentShape(Capsule())
        }
        .buttonStyle(Lit())
        .animation(lit ? .easeIn(duration: Ways.held) : .easeOut(duration: 0.2), value: lit)
    }
}

/// A button under the notch: it lights under the mouse and gives under a press.
struct Key: ButtonStyle {
    let filled: Bool
    /// The key of the keyboard that is this button is down.
    var down = false

    func makeBody(configuration: Configuration) -> some View {
        Pressed(filled: filled, label: configuration.label, down: configuration.isPressed || down)
    }

    private struct Pressed<Label: View>: View {
        let filled: Bool
        let label: Label
        let down: Bool
        @State private var hovered = false

        var body: some View {
            label
                .font(Ink.text(11, .semibold))
                .foregroundStyle(filled ? Color.black : Ink.ink)
                .padding(.horizontal, 11)
                .frame(height: 22)
                .background {
                    RoundedRectangle(cornerRadius: 7, style: .continuous)
                        .fill(filled ? Ink.accent : Color.white.opacity(hovered ? 0.2 : 0.12))
                        .brightness(filled && (hovered || down) ? 0.1 : 0)
                }
                .scaleEffect(down ? 0.92 : 1)
                .onHover { hovered = $0 }
                .animation(.spring(response: 0.22, dampingFraction: 0.7), value: down)
                .animation(.easeOut(duration: 0.12), value: hovered)
        }
    }
}

/// The notch as it lives: the model's.
public struct IslandView: View {
    @ObservedObject var island: Island
    let notch: CGSize

    public init(island: Island, notch: CGSize) {
        self.island = island
        self.notch = notch
    }

    public var body: some View {
        IslandBody(
            scene: island.scene, line: island.line, notch: notch,
            answer: { island.answer($0, $1) }, open: { island.open($0) }, terminal: { island.terminal($0) }, hear: { island.hear($0) },
            see: { island.see($0) }, pressed: island.pressed, turn: { island.turn($0) }, decide: { island.decide($0) }, write: { island.write($0) }, home: { island.home() }, quit: { island.quit() },
            unfold: { island.all = true }
        )
        .scaleEffect(island.pressed ? IslandView.swell : 1, anchor: .top)
        // Pressure builds for as long as a press takes to be held; let go, it springs back.
        .animation(island.pressed ? .timingCurve(0.5, 0, 0.9, 0.6, duration: 0.4) : .spring(duration: 0.35, bounce: 0.35), value: island.pressed)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
        // Every colour is drawn again in the colour chosen.
        .id(island.theme)
    }

    /// How much larger a notch pressed on grows.
    public static let swell: CGFloat = 1.08
}

extension IslandView {
    /// A frame of the notch as a picture, on something like a desktop: what the README shows, and
    /// what whoever changes a view looks at.
    @MainActor
    public static func picture(rows: [Row], line: Line, hovering: Bool, fresh: String? = nil, all: Bool = false, pressed: Bool = false, theme: Theme = .seal, tick: Int = 5) -> CGImage? {
        let was = Ink.theme
        Ink.theme = theme
        defer { Ink.theme = was }
        let scene = Scene(rows: rows, line: line, hovering: hovering, fresh: fresh, all: all)
        let body = IslandBody(scene: scene, line: line, notch: CGSize(width: 185, height: 34), pressed: pressed)
            .scaleEffect(pressed ? swell : 1, anchor: .top)
            .frame(width: 620, height: 380, alignment: .top)
            .background(LinearGradient(colors: [Color(hex: 0x6f8f8a), Color(hex: 0xd9d3c3)], startPoint: .top, endPoint: .bottom))
            .environment(\.still, tick)
        let renderer = ImageRenderer(content: body)
        renderer.scale = 3
        return renderer.cgImage
    }
}

extension Row {
    /// It asks leave, and the answer can be given from taco.
    var answerable: Bool {
        if case .asking(let ask) = phase { ask.answerable && !ask.chooses } else { false }
    }
}
