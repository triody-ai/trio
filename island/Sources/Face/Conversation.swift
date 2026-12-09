import Sessions
import SwiftUI

/// A session, read: what was asked of it on the right, what Claude Code said on the left, the
/// tools it used folded between, and at the foot what it is doing now.  It is read as it is
/// written: a session at work goes on under the eyes.
struct Conversation: View {
    @ObservedObject var reading: Reading
    /// Room above the head: a window's title bar is drawn there.
    var top: CGFloat = 46

    static let size = CGSize(width: 620, height: 740)

    var body: some View {
        VStack(spacing: 0) {
            if let row = reading.row {
                head(row)
                Rectangle().fill(Ink.wash1.opacity(0.8)).frame(height: 1)
                talk(row)
                foot(row)
                Composer(reading: reading, row: row)
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(Ink.night)
        .preferredColorScheme(.dark)
        .id(reading.row?.id)
    }

    // MARK: the head

    private func head(_ row: Row) -> some View {
        HStack(alignment: .top, spacing: 14) {
            Ticking { Glyph(phase: row.phase, tick: $0) }.padding(.top, 5)
            VStack(alignment: .leading, spacing: 6) {
                Text(row.name).font(Ink.text(17, .semibold)).foregroundStyle(Ink.ink).lineLimit(2)
                    .fixedSize(horizontal: false, vertical: true)
                HStack(spacing: 10) {
                    Text((row.cwd as NSString).lastPathComponent).font(Ink.mono(11)).foregroundStyle(Ink.ink3)
                    if row.used > 0 {
                        Text("\u{00B7}").foregroundStyle(Ink.wash2)
                        Text("\(row.used) \(row.used == 1 ? "tool" : "tools")").font(Ink.mono(11)).foregroundStyle(Ink.ink3).monospacedDigit()
                    }
                }
            }
            Spacer(minLength: 16)
            Text(state(row).0).font(Ink.label()).tracking(1.2).foregroundStyle(state(row).1).padding(.top, 6)
                .id(state(row).0).transition(.words)
            // Where Claude Code itself shows the session, always a click away: what taco can't
            // show, the terminal can.
            Button { reading.attach(row) } label: {
                HStack(spacing: 6) {
                    Image(systemName: "apple.terminal").font(.system(size: 10.5, weight: .medium))
                    Text("TERMINAL")
                }
            }
            .buttonStyle(Word())
            .keyboardShortcut("t", modifiers: .command)
            .help("Open this session in a terminal (\u{2318}T)")
            .padding(.top, 6).padding(.leading, 14)
            .overlay(alignment: .leading) { Rectangle().fill(Ink.wash1).frame(width: 1, height: 12).padding(.top, 6) }
        }
        .padding(.horizontal, 28)
        .padding(.top, top)
        .padding(.bottom, 18)
        .animation(.easeOut(duration: 0.2), value: state(row).0)
    }

    private func state(_ row: Row) -> (String, Color) {
        switch row.phase {
        case .working: ("WORKING", Ink.accent)
        case .asking: ("NEEDS YOU", Ink.seal)
        case .done: ("DONE", Ink.ink)
        case .idle: ("FINISHED", Ink.wash3)
        }
    }

    // MARK: what was said

    private func talk(_ row: Row) -> some View {
        ScrollViewReader { scroller in
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 16) {
                    if reading.said.isEmpty {
                        nothing(row)
                    }
                    ForEach(Array(reading.said.enumerated()), id: \.offset) { at, said in
                        switch said {
                        case .you(let words):
                            You(words: words)
                        case .claude(let words):
                            VStack(alignment: .leading, spacing: 7) {
                                // Whose words these are is said where they begin, and not again.
                                if at == 0 || !Conversation.isClaude(reading.said[at - 1]) {
                                    Text("CLAUDE CODE").font(Ink.label(8.5)).tracking(1.3).foregroundStyle(Ink.accent)
                                }
                                Prose(text: words)
                            }
                        case .tools(let run, let failed):
                            Tools(run: run, failed: failed, live: at == reading.said.count - 1 && row.phase == .working)
                        case .command(let ran, let out):
                            Ran(command: ran, out: out)
                        case .note(let words):
                            Note(words: words)
                        }
                    }
                    if let pending = reading.pending {
                        VStack(alignment: .trailing, spacing: 6) {
                            if pending.hasPrefix("/") { Ran(command: pending, out: "").opacity(0.55) } else { You(words: pending).opacity(0.55) }
                            Text(row.phase == .working ? "SENDS WHEN CLAUDE CODE IS DONE" : "SENDING").font(Ink.label(8)).tracking(1.2).foregroundStyle(Ink.wash3)
                        }
                        .frame(maxWidth: .infinity, alignment: .trailing)
                        .transition(.opacity.combined(with: .offset(y: 8)))
                    }
                    if case .asking(let ask) = row.phase {
                        Asked(reading: reading, row: row, ask: ask)
                            .id(ask.id)
                            .transition(.opacity.combined(with: .offset(y: 10)))
                    }
                    Color.clear.frame(height: 1).id(Conversation.end)
                }
                .padding(.horizontal, 28)
                .padding(.vertical, 22)
            }
            .scrollIndicators(.automatic)
            .onAppear { scroller.scrollTo(Conversation.end, anchor: .bottom) }
            .onChange(of: reading.said.count) { _, _ in
                withAnimation(.easeOut(duration: 0.25)) { scroller.scrollTo(Conversation.end, anchor: .bottom) }
            }
            .onChange(of: reading.pending) { _, _ in
                withAnimation(.easeOut(duration: 0.25)) { scroller.scrollTo(Conversation.end, anchor: .bottom) }
            }
            .onChange(of: row.phase) { _, _ in
                withAnimation(.easeOut(duration: 0.25)) { scroller.scrollTo(Conversation.end, anchor: .bottom) }
            }
            .animation(.spring(response: 0.32, dampingFraction: 0.86), value: row.phase)
        }
    }

    private static let end = "end"

    private static func isClaude(_ said: Said) -> Bool {
        switch said {
        case .claude, .tools: true
        case .you, .command, .note: false
        }
    }

    private func nothing(_ row: Row) -> some View {
        HStack(spacing: 14) {
            Hole(voice: .off, size: 22, cells: 22)
            Text(row.phase == .working ? "The session has only just begun. What it says shows here as it says it." : "Nothing of this session is written down where taco can read it.")
                .font(Ink.text(12.5)).foregroundStyle(Ink.ink3).lineSpacing(3)
            Spacer(minLength: 0)
        }
        .padding(.top, 8)
    }

    // MARK: the foot

    /// How the session stands now, and the one thing to do about it.
    private func foot(_ row: Row) -> some View {
        HStack(spacing: 12) {
            switch row.phase {
            case .working:
                Ticking { Glyph(phase: .working, tick: $0) }
                Flow(text: row.doing?.line ?? "Working", font: Ink.mono(11.5), color: Ink.ink2, cut: .middle, shimmer: Date())
            case .asking(let ask):
                Ticking { Glyph(phase: row.phase, tick: $0) }
                Text(ask.answerable ? "Waiting for your answer, above" : "Waiting for you in its terminal").font(Ink.text(12.5, .medium)).foregroundStyle(Ink.ink2)
            case .done, .idle:
                Text(row.phase == .done ? "Done" : "Finished").font(Ink.text(12.5, .medium)).foregroundStyle(Ink.ink2)
                if reading.hears {
                    Button { reading.hear(row) } label: {
                        Text("HEAR IT").font(Ink.label()).tracking(1.2).foregroundStyle(Ink.accent).contentShape(Rectangle().inset(by: -6))
                    }
                    .buttonStyle(Lit())
                    .help("taco says what came of it")
                }
            }
            Spacer(minLength: 12)
            // What came of a job is something to show someone: the Mac's own share menu takes
            // it, as a picture.
            if row.phase == .done || row.phase == .idle, let story = Story(row: row, said: reading.said) {
                Share(story: story)
            }
        }
        .padding(.horizontal, 28)
        .frame(height: 44)
        .overlay(alignment: .top) { Rectangle().fill(Ink.wash1.opacity(0.8)).frame(height: 1) }
        .animation(.easeOut(duration: 0.2), value: row.phase)
    }
}

/// Where a person says what the session is to do next: typed, or said into the microphone and
/// made into words there, to be read before it goes.  Return sends it.  A slash begins a command,
/// and the commands it could be are listed above it; while the session asks, what is typed is the
/// answer: what to do instead, or an answer of one's own to its question.
private struct Composer: View {
    @ObservedObject var reading: Reading
    let row: Row
    /// What was typed before the microphone was opened: what is said is put after it.
    @State private var before = ""
    /// The command of the list that Return or Tab takes; the list is put away with Esc.
    @State private var chosen = 0
    @State private var dismissed = false
    /// How tall the field is, that the commands stand on.
    @State private var tall: CGFloat = 40
    @FocusState private var focused: Bool

    private var ready: Bool { !reading.draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }

    private var ask: Ask? {
        if case .asking(let ask) = row.phase, ask.answerable { ask } else { nil }
    }

    private var listed: [Command] {
        dismissed || ask != nil ? [] : Command.matching(reading.draft, in: reading.commands)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            if let why = reading.refused {
                Text(why).font(Ink.text(11.5)).foregroundStyle(Ink.seal).lineLimit(2).transition(.opacity)
            }
            HStack(alignment: .bottom, spacing: 10) {
                microphone
                TextField("", text: $reading.draft, prompt: Text(prompt).foregroundStyle(Ink.wash3), axis: .vertical)
                    .textFieldStyle(.plain).font(Ink.text(13.5)).foregroundStyle(Ink.ink)
                    .lineLimit(1...6)
                    .focused($focused)
                    .onSubmit(send)
                    .onKeyPress(.upArrow) { move(-1) }
                    .onKeyPress(.downArrow) { move(1) }
                    .onKeyPress(.tab) {
                        guard let command = listed[safe: chosen] else { return .ignored }
                        complete(command, send: false)
                        return .handled
                    }
                    .onKeyPress(.return, phases: .down) { press in
                        guard !press.modifiers.contains(.shift), let command = listed[safe: chosen] else { return .ignored }
                        complete(command, send: true)
                        return .handled
                    }
                    .onKeyPress(.escape) {
                        guard !listed.isEmpty else { return .ignored }
                        dismissed = true
                        return .handled
                    }
                    .padding(.vertical, 7)
                Button(action: send) {
                    Image(systemName: ask == nil ? "arrow.up" : "arrow.turn.down.left").font(.system(size: 12, weight: .bold))
                        .foregroundStyle(ready ? Color.black : Ink.wash3)
                        .frame(width: 30, height: 30)
                        .background(Circle().fill(ready ? Ink.accent : Color.white.opacity(0.06)))
                }
                .buttonStyle(Lit())
                .disabled(!ready)
                .help(ask == nil ? "Send to this session (Return)" : "Answer with this (Return)")
            }
            .padding(.leading, 6).padding(.trailing, 6).padding(.vertical, 5)
            .background {
                RoundedRectangle(cornerRadius: 18, style: .continuous).fill(Color.white.opacity(0.045))
                    .overlay(RoundedRectangle(cornerRadius: 18, style: .continuous)
                        .strokeBorder(reading.dictating ? Ink.accent.opacity(0.6) : focused ? Color.white.opacity(0.16) : Color.white.opacity(0.07), lineWidth: 1))
            }
            .background { GeometryReader { box in Color.clear.onAppear { tall = box.size.height }.onChange(of: box.size.height) { _, now in tall = now } } }
            // The commands are laid over the conversation, which does not move for them.
            .overlay(alignment: .bottom) {
                if !listed.isEmpty {
                    Palette(commands: listed, chosen: min(chosen, listed.count - 1)) { complete($0, send: true) }
                        .fixedSize(horizontal: false, vertical: true)
                        .offset(y: -(tall + 8))
                        .transition(.opacity.combined(with: .offset(y: 6)))
                }
            }
        }
        // The microphone's edge is where the words above begin.
        .padding(.horizontal, 22).padding(.top, 4).padding(.bottom, 18)
        .animation(.easeOut(duration: 0.18), value: reading.dictating)
        .animation(.easeOut(duration: 0.18), value: reading.refused)
        .animation(.easeOut(duration: 0.14), value: listed.map(\.name))
        .onAppear { focused = true }
        .onChange(of: reading.draft) { _, _ in (chosen, dismissed) = (0, false) }
        .onChange(of: reading.dictated) { _, words in
            guard reading.dictating || !words.isEmpty else { return }
            reading.draft = before.isEmpty || words.isEmpty ? before + words : before + " " + words
        }
        .onChange(of: reading.dictating) { _, on in if !on { focused = true } }
    }

    private var prompt: String {
        if reading.dictating { return "Listening\u{2026}" }
        if let ask {
            if case .questions = ask.kind { return "Or type an answer of your own" }
            if case .plan = ask.kind { return "Or say what to change in the plan" }
            return "Or say what to do instead"
        }
        return row.phase == .working ? "Add to it. It goes when this turn is done." : (reading.commands.isEmpty ? "Say what\u{2019}s next" : "Say what\u{2019}s next, or / for a command")
    }

    /// The microphone: the ring, lit and turning, while it hears.
    private var microphone: some View {
        Button {
            if !reading.dictating { before = reading.draft }
            reading.dictate(!reading.dictating)
        } label: {
            ZStack {
                Circle().fill(reading.dictating ? Ink.accent.opacity(0.16) : Color.white.opacity(0.06))
                if reading.dictating {
                    Hole(voice: .you(0.6), size: 20, cells: 18)
                } else {
                    Image(systemName: "mic").font(.system(size: 13, weight: .medium)).foregroundStyle(reading.unspeakable == nil ? Ink.ink2 : Ink.wash2)
                }
            }
            .frame(width: 30, height: 30)
        }
        .buttonStyle(Lit())
        .disabled(reading.unspeakable != nil)
        .help(reading.unspeakable ?? (reading.dictating ? "Stop listening" : "Say it instead"))
    }

    private func move(_ by: Int) -> KeyPress.Result {
        guard !listed.isEmpty else { return .ignored }
        chosen = (min(chosen, listed.count - 1) + by + listed.count) % listed.count
        return .handled
    }

    /// A command of the list is written out: Return runs it as it is, Tab leaves room for what it
    /// is to be given.
    private func complete(_ command: Command, send now: Bool) {
        reading.draft = "/" + command.name + (now ? "" : " ")
        dismissed = true
        if now { send() }
    }

    private func send() {
        let words = reading.draft.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !words.isEmpty else { return }
        if reading.dictating { reading.dictate(false) }
        if let ask {
            reading.reply(ask, words)
        } else {
            reading.send(row, words)
        }
        (reading.draft, before) = ("", "")
    }
}

/// The commands a slash could begin, a line each: the one Return takes is lit.
private struct Palette: View {
    let commands: [Command]
    let chosen: Int
    let run: (Command) -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            ForEach(Array(commands.enumerated()), id: \.element.id) { at, command in
                Button { run(command) } label: {
                    HStack(alignment: .firstTextBaseline, spacing: 12) {
                        Text("/" + command.name).font(Ink.mono(12)).fontWeight(.medium)
                            .foregroundStyle(at == chosen ? Ink.accent : Ink.ink).lineLimit(1).fixedSize()
                        Text(command.about).font(Ink.text(11.5)).foregroundStyle(Ink.ink3).lineLimit(1).truncationMode(.tail)
                        Spacer(minLength: 0)
                    }
                    .padding(.horizontal, 12).frame(height: 28)
                    .background(RoundedRectangle(cornerRadius: 8, style: .continuous).fill(at == chosen ? Color.white.opacity(0.07) : .clear))
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
            }
            HStack(spacing: 10) {
                Keycap(name: "\u{21B5}")
                Text("RUN").font(Ink.label(8)).tracking(1.1).foregroundStyle(Ink.wash3)
                Keycap(name: "tab")
                Text("ADD TO IT").font(Ink.label(8)).tracking(1.1).foregroundStyle(Ink.wash3)
                Keycap(name: "esc")
                Text("CLOSE").font(Ink.label(8)).tracking(1.1).foregroundStyle(Ink.wash3)
            }
            .padding(.horizontal, 12).padding(.top, 6).padding(.bottom, 2)
        }
        .padding(6)
        .background {
            RoundedRectangle(cornerRadius: 14, style: .continuous).fill(Color(white: 0.09))
                .overlay(RoundedRectangle(cornerRadius: 14, style: .continuous).strokeBorder(Color.white.opacity(0.08), lineWidth: 1))
                .shadow(color: .black.opacity(0.45), radius: 18, y: 6)
        }
    }
}

/// What a session asks, where the conversation has got to, with all of it to read before the
/// answer: the whole command, the edit as lines that go and come, the plan, the questions and
/// their answers.  What it can be told is the answer; what it offers to remember is a second yes.
private struct Asked: View {
    @ObservedObject var reading: Reading
    let row: Row
    let ask: Ask

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack(spacing: 8) {
                Text(title).font(Ink.label(8.5)).tracking(1.3).foregroundStyle(Ink.seal)
                if !ask.tool.isEmpty, !Asked.own(ask) {
                    Text(ask.tool).font(Ink.mono(11)).fontWeight(.semibold).foregroundStyle(Ink.ink)
                }
            }
            if !ask.answerable {
                Text(ask.what.isEmpty ? "It waits for you where it runs." : ask.what).font(Ink.text(13)).foregroundStyle(Ink.ink2)
                Button("Open in Terminal") { reading.attach(row) }.buttonStyle(Key(filled: true))
            } else {
                switch ask.kind {
                case .command(let command):
                    Code(code: command, language: "shell")
                    yesOrNo(yes: "Yes", no: "No")
                case .edit(let file, let lines):
                    Text(file.hasPrefix(row.cwd + "/") ? String(file.dropFirst(row.cwd.count + 1)) : file)
                        .font(Ink.mono(11)).foregroundStyle(Ink.ink3).lineLimit(1).truncationMode(.head)
                    Code(code: Asked.diff(lines), language: "diff")
                    yesOrNo(yes: "Yes", no: "No")
                case .plan(let plan):
                    Prose(text: plan, size: 13)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding(14)
                        .background(RoundedRectangle(cornerRadius: 10, style: .continuous).fill(Color.black.opacity(0.25)))
                    yesOrNo(yes: "Yes, go ahead", no: "No, keep planning")
                case .questions(let questions):
                    ForEach(Array(questions.enumerated()), id: \.offset) { at, question in
                        Choice(question: question, number: at, picked: reading.picks[question.text] ?? []) { label in pick(label, for: question, of: questions) }
                    }
                    if questions.count > 1 || questions.contains(where: \.many) {
                        HStack(spacing: 10) {
                            Button("Answer") { reading.answer(ask, .answers(Reading.answers(questions, reading.picks))) }
                                .buttonStyle(Key(filled: true)).keyboardShortcut(.return, modifiers: .command)
                                .disabled(!questions.allSatisfy { !(reading.picks[$0.text] ?? []).isEmpty })
                            Button("Don\u{2019}t answer") { reading.answer(ask, .no(nil)) }.buttonStyle(Key(filled: false))
                        }
                    }
                case .other(let what):
                    if !what.isEmpty { Code(code: what) }
                    yesOrNo(yes: "Yes", no: "No")
                }
            }
        }
        .padding(16)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background {
            RoundedRectangle(cornerRadius: 14, style: .continuous).fill(Ink.seal.opacity(0.06))
                .overlay(RoundedRectangle(cornerRadius: 14, style: .continuous).strokeBorder(Ink.seal.opacity(0.32), lineWidth: 1))
        }
        .onAppear { reading.picks = [:] }
    }

    private var title: String {
        switch ask.kind {
        case .questions: "CLAUDE CODE ASKS"
        case .plan: "CLAUDE CODE\u{2019}S PLAN"
        default: "CLAUDE CODE WANTS TO USE"
        }
    }

    /// Tools that are a way of asking say so in the title, and are not named again.
    private static func own(_ ask: Ask) -> Bool {
        ask.tool == "AskUserQuestion" || ask.tool == "ExitPlanMode"
    }

    private func yesOrNo(yes: String, no: String) -> some View {
        HStack(spacing: 10) {
            Button { reading.answer(ask, .yes) } label: { HStack(spacing: 6) { Text(yes); Text("\u{2318}\u{21B5}").opacity(0.55) } }
                .buttonStyle(Key(filled: true)).keyboardShortcut(.return, modifiers: .command)
            if let offer = ask.offer {
                Button("Yes, and \(offer)") { reading.answer(ask, .always) }.buttonStyle(Key(filled: false))
                    .lineLimit(1).truncationMode(.middle)
            }
            // Esc, as Claude Code itself says no: \u{2318}\u{232B} is the field's, to clear a line.
            Button { reading.answer(ask, .no(nil)) } label: { HStack(spacing: 6) { Text(no); Text("esc").opacity(0.55) } }
                .buttonStyle(Key(filled: false)).keyboardShortcut(.escape, modifiers: [])
        }
    }

    /// One question with one answer is answered by choosing it; otherwise choices are gathered,
    /// and a question of many answers takes as many as are chosen.
    private func pick(_ label: String, for question: Question, of questions: [Question]) {
        var picked = reading.picks[question.text] ?? []
        if question.many {
            if let at = picked.firstIndex(of: label) { picked.remove(at: at) } else { picked.append(label) }
        } else {
            picked = [label]
        }
        reading.picks[question.text] = picked
        if questions.count == 1, !question.many { reading.answer(ask, .answers(Reading.answers(questions, reading.picks))) }
    }

    static func diff(_ lines: [Ask.Line]) -> String {
        lines.map { line in
            switch line {
            case .gone(let words): "- " + words
            case .added(let words): "+ " + words
            }
        }
        .joined(separator: "\n")
    }
}

/// A question, and the answers Claude Code offers to it, a plate each: chosen with a click or with
/// the number beside it.
private struct Choice: View {
    let question: Question
    let number: Int
    let picked: [String]
    let pick: (String) -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(alignment: .firstTextBaseline, spacing: 8) {
                if !question.header.isEmpty {
                    Text(question.header.uppercased()).font(Ink.label(8)).tracking(1.1).foregroundStyle(Ink.ink3)
                        .padding(.horizontal, 6).padding(.vertical, 3)
                        .background(RoundedRectangle(cornerRadius: 4).fill(Color.white.opacity(0.06)))
                }
                Text(question.text).font(Ink.text(13.5, .semibold)).foregroundStyle(Ink.ink).fixedSize(horizontal: false, vertical: true)
            }
            ForEach(Array(question.options.enumerated()), id: \.offset) { at, option in
                let on = picked.contains(option.label)
                Button { pick(option.label) } label: {
                    HStack(alignment: .firstTextBaseline, spacing: 10) {
                        if question.many {
                            Image(systemName: on ? "checkmark.square.fill" : "square").font(.system(size: 11)).foregroundStyle(on ? Ink.accent : Ink.ink3)
                        } else {
                            Text("\(at + 1)").font(Ink.mono(11)).foregroundStyle(on ? Ink.accent : Ink.ink3).frame(width: 12)
                        }
                        VStack(alignment: .leading, spacing: 2) {
                            Text(option.label).font(Ink.text(13, .medium)).foregroundStyle(on ? Ink.accent : Ink.ink)
                            if !option.about.isEmpty {
                                Text(option.about).font(Ink.text(11.5)).foregroundStyle(Ink.ink3).fixedSize(horizontal: false, vertical: true)
                            }
                        }
                        Spacer(minLength: 0)
                    }
                    .padding(.horizontal, 12).padding(.vertical, 9)
                    .background {
                        RoundedRectangle(cornerRadius: 10, style: .continuous).fill(Color.white.opacity(on ? 0.07 : 0.035))
                            .overlay(RoundedRectangle(cornerRadius: 10, style: .continuous).strokeBorder(on ? Ink.accent.opacity(0.6) : Color.white.opacity(0.06), lineWidth: 1))
                    }
                    .contentShape(Rectangle())
                }
                .buttonStyle(Lit())
                .modifier(Numbered(n: number == 0 && at < 9 ? at + 1 : nil))
            }
        }
    }
}

/// The first question's answers are chosen with \u{2318} and their number.
private struct Numbered: ViewModifier {
    let n: Int?

    func body(content: Content) -> some View {
        if let n { content.keyboardShortcut(KeyEquivalent(Character("\(n)")), modifiers: .command) } else { content }
    }
}

/// A command a person ran in the session, and what it printed.
private struct Ran: View {
    let command: String
    let out: String

    var body: some View {
        VStack(alignment: .trailing, spacing: 6) {
            if !command.isEmpty {
                Text(command).font(Ink.mono(12)).fontWeight(.medium).foregroundStyle(Ink.accent)
                    .textSelection(.enabled)
                    .padding(.horizontal, 12).padding(.vertical, 7)
                    .background(RoundedRectangle(cornerRadius: 10, style: .continuous).fill(Ink.accent.opacity(0.08)))
            }
            if !out.isEmpty {
                Text(out).font(Ink.mono(11)).foregroundStyle(Ink.ink3).lineSpacing(2.5).lineLimit(14)
                    .textSelection(.enabled)
                    .fixedSize(horizontal: false, vertical: true)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(.leading, 12)
                    .overlay(alignment: .leading) { Rectangle().fill(Ink.wash1).frame(width: 2) }
            }
        }
        .frame(maxWidth: .infinity, alignment: .trailing)
    }
}

/// What befell the session, across the conversation: a rule with the words in it.
private struct Note: View {
    let words: String

    var body: some View {
        HStack(spacing: 12) {
            Rectangle().fill(Ink.wash1).frame(height: 1)
            Text(words.uppercased()).font(Ink.label(8)).tracking(1.3).foregroundStyle(Ink.wash3).fixedSize()
            Rectangle().fill(Ink.wash1).frame(height: 1)
        }
        .padding(.vertical, 4)
    }
}

extension Array {
    subscript(safe at: Int) -> Element? { indices.contains(at) ? self[at] : nil }
}

/// What a person asked, on the right, on a plate of its own.
private struct You: View {
    let words: String

    var body: some View {
        HStack {
            Spacer(minLength: 90)
            Text(words).font(Ink.text(13.5)).foregroundStyle(Ink.ink).lineSpacing(4)
                .textSelection(.enabled)
                .padding(.horizontal, 14).padding(.vertical, 10)
                .background {
                    RoundedRectangle(cornerRadius: 14, style: .continuous).fill(Color.white.opacity(0.075))
                        .overlay(RoundedRectangle(cornerRadius: 14, style: .continuous).strokeBorder(Color.white.opacity(0.05), lineWidth: 1))
                }
        }
    }
}

/// The tools Claude Code used, one after another, folded into a line: how many, and the last.
/// Opened, a line each.
private struct Tools: View {
    let run: [Doing]
    let failed: Int
    /// The last of them is being used now.
    let live: Bool
    @State private var open = false
    @State private var hovered = false

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            Button { open.toggle() } label: {
                HStack(spacing: 9) {
                    Image(systemName: "chevron.right").font(.system(size: 8, weight: .bold)).foregroundStyle(Ink.wash3)
                        .rotationEffect(.degrees(open ? 90 : 0))
                    Text("\(run.count) \(run.count == 1 ? "TOOL" : "TOOLS")").font(Ink.label(8.5)).tracking(1.2).foregroundStyle(Ink.wash3).fixedSize()
                    if failed > 0 {
                        Text("\(failed) FAILED").font(Ink.label(8.5)).tracking(1.2).foregroundStyle(Ink.seal).fixedSize()
                    }
                    if !open, let last = run.last {
                        Text(last.line).font(Ink.mono(11)).foregroundStyle(hovered ? Ink.ink2 : Ink.ink3).lineLimit(1).truncationMode(.middle)
                    }
                    Spacer(minLength: 0)
                }
                .frame(height: 22)
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .onHover { hovered = $0 }
            if open {
                VStack(alignment: .leading, spacing: 5) {
                    ForEach(Array(run.enumerated()), id: \.offset) { _, doing in
                        HStack(alignment: .firstTextBaseline, spacing: 10) {
                            Rectangle().fill(Ink.wash2).frame(width: 2 * Ink.cell, height: 2 * Ink.cell)
                            Text(doing.line).font(Ink.mono(11)).foregroundStyle(Ink.ink3).lineLimit(2).truncationMode(.middle)
                                .textSelection(.enabled)
                        }
                    }
                }
                .padding(.leading, 18).padding(.top, 4).padding(.bottom, 2)
                .transition(.opacity.combined(with: .offset(y: -4)))
            }
        }
        .padding(.leading, 1)
        .animation(.spring(response: 0.28, dampingFraction: 0.85), value: open)
        .animation(.easeOut(duration: 0.12), value: hovered)
    }
}
