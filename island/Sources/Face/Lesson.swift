import Sessions
import SwiftUI

/// How taco is used, shown on a notch with nobody behind it: a job asked for out loud, changed,
/// sent, worked on, let through, and heard.  The first run shows it in its window, on a small
/// notch; `taco demo` plays it on the real one.  Each beat begins from where the one before left
/// the notch, so a person can go back to any of them.
@MainActor
public final class Lesson: ObservableObject {
    public struct Beat: Equatable, Sendable {
        public let title: String
        public let words: String
    }

    public let beats: [Beat]
    public let beatIndices: [Int]
    private let codingName: String

    private static func beats(_ codingName: String) -> [Beat] { [
        Beat(title: "Say it", words: "Out loud, as you would to a person. The notch listens while you speak, and taco answers."),
        Beat(title: "Tab sends it", words: "The job waits under the notch. Say more and it changes; Tab sends it to \(codingName)."),
        Beat(title: "Keep working", words: "\(codingName) works on its own. Ask taco how it\u{2019}s going, whenever you like."),
        Beat(title: "Say yes or no", words: "When Claude Code needs leave, answer out loud: \u{201C}yes\u{201D} lets it, \u{201C}no\u{201D} doesn\u{2019}t."),
        Beat(title: "Tab to hear it", words: "The notch lights up when it\u{2019}s done. Tab, and taco tells you; hold Tab, and you see it."),
    ] }

    public let island: Island
    @Published public private(set) var beat = 0
    /// A key pressed in the lesson, as the keyboard has it written on it; nil while none is.
    @Published public private(set) var key: String?
    @Published public private(set) var over = false
    /// The lesson begins again when it is over.
    public var looping = false

    private var playing: Task<Void, Never>?
    private let home = NSHomeDirectory()
    private let session = "tests"
    private let ask = "push"

    public init(island: Island = Island(), codingName: String = "Codex") {
        self.codingName = codingName
        beats = Self.beats(codingName)
        beatIndices = beats.indices.filter { codingName == "Claude Code" || $0 != 3 }
        self.island = island
        island.answer = { [island] ask, _ in island.change { $0.answered(ask.id) } }
        begin(0)
    }

    public func play(from start: Int = 0) {
        playing?.cancel()
        playing = Task { [weak self] in
            var start = start
            repeat {
                do { try await self?.run(from: start) } catch { return }
                start = 0
                try? await Task.sleep(for: .seconds(2))
            } while self?.looping == true && !Task.isCancelled
        }
    }

    public func stop() {
        playing?.cancel()
        playing = nil
    }

    /// The lesson, once, from a beat on.
    public func run(from start: Int = 0) async throws {
        over = false
        for at in beatIndices where at >= start {
            begin(at)
            try await perform(at)
        }
        over = true
    }

    /// The notch as the beat finds it.
    public func begin(_ at: Int) {
        (beat, key) = (at, nil)
        var line = Line()
        line.silence = nil
        line.place = "cesium"
        island.dismiss()
        island.change {
            $0 = Sessions.Table()
            guard at >= 2 else { return }
            $0.take(Event(kind: .prompt, session: session, cwd: home + "/cesium", title: "看看 cesium 的测试为什么挂了"))
            $0.take(Event(kind: .using, session: session, tool: "Bash", what: "cargo test -p cesium-core"))
        }
        if at == 1 {
            (line.talking, line.said, line.replied, line.keyed) = (true, "好，我来。", true, true)
            line.order = Order(task: "看看 cesium 的测试为什么挂了", project: "cesium", agent: codingName)
        }
        island.line = line
        if at >= 2 { island.follow(session) }
    }

    private func perform(_ at: Int) async throws {
        switch at {
        case 0:
            try await wait(1)
            try await you("cesium 的测试挂了，帮我看看。", for: 1.8)
            try await taco("好，我来。")
            island.line.keyed = true
            island.line.order = Order(task: "看看 cesium 的测试为什么挂了", project: "cesium", agent: codingName)
            (island.line.heard, island.line.said, island.line.taco) = ("", "", 0)
            try await wait(2.4)
        case 1:
            let pushes = codingName == "Claude Code"
            try await amend(pushes ? "修好了顺便推上去。" : "修好了顺便跑下测试。", for: 1.4)
            try await wait(0.8)
            var order = Order(task: pushes ? "看看 cesium 的测试为什么挂了\n修好了推上去" : "看看 cesium 的测试为什么挂了\n修好了跑下测试", project: "cesium", agent: codingName)
            (island.line.order, island.line.amend) = (order, "")
            try await wait(2)
            key = "tab"
            island.play(.handoff)
            order.fate = .sent
            island.line.order = order
            try await wait(0.25)
            order.fate = .going
            (island.line.order, island.line.talking, island.line.keyed) = (order, false, false)
            try await wait(0.6)
            key = nil
            try await wait(1.4)
            island.change { $0.take(Event(kind: .prompt, session: session, cwd: home + "/cesium", title: "看看 cesium 的测试为什么挂了")) }
            order.fate = .started
            island.line.order = order
            island.follow(session)
            try await wait(1.2)
            island.line.order = nil
            try await wait(1.4)
        case 2:
            try await tools([("Bash", "cargo test -p cesium-core"), ("Read", "core/src/sched/deadline.rs")])
            try await you("进展怎么样了？", for: 1.0)
            try await taco("挂了两个，在改 deadline 的取整。")
            try await wait(0.8)
            (island.line.talking, island.line.said, island.line.replied) = (false, "", false)
            try await tools([("Edit", "core/src/sched/deadline.rs"), ("Bash", "cargo test -p cesium-core")])
        case 3:
            island.change { $0.take(Event(id: ask, kind: .asked, session: session, tool: "Bash", what: "git push origin main")) }
            island.follow(session)
            try await wait(2.6)
            try await you("可以。", for: 0.5)
            island.change { $0.answered(ask) }
            island.play(.handoff)
            (island.line.talking, island.line.heard, island.line.voiced) = (false, "", false)
            try await tools([("Bash", "git push origin main")])
        default:
            island.line.hears = [session]
            let result = "修好了：deadline 取整差了一拍，改完四十一个测试全过" + (codingName == "Claude Code" ? "，已经推上去了。" : "。")
            island.change { $0.take(Event(kind: .stopped, session: session, said: result)) }
            try await wait(3)
            key = "tab"
            island.play(.pickup)
            try await wait(0.6)
            key = nil
            island.dismiss()
            island.change { $0.seen(session) }
            island.line.hears = []
            island.line.talking = true
            try await taco(result)
            try await wait(1.6)
            (island.line.talking, island.line.said, island.line.replied) = (false, "", false)
            try await wait(1.5)
        }
    }

    /// Tools used one after another, a second and a bit each.
    private func tools(_ run: [(String, String)]) async throws {
        for (tool, what) in run {
            island.change { $0.take(Event(kind: .using, session: session, tool: tool, what: what)) }
            try await wait(1.3)
            island.change { $0.take(Event(kind: .tool, session: session, tool: tool, what: what)) }
        }
    }

    /// You say a line: the Mac hears a voice at once, and the words come a few at a time.
    private func you(_ words: String, for seconds: Double) async throws {
        (island.line.voiced, island.line.you) = (true, 0.7)
        try await wait(0.6)
        (island.line.talking, island.line.said, island.line.heard, island.line.taco) = (true, "", "", 0)
        var heard = ""
        for (i, character) in words.enumerated() {
            heard.append(character)
            guard i % 3 == 2 || i == words.count - 1 else { continue }
            (island.line.heard, island.line.you) = (heard, [0.6, 0.9, 0.4, 0.8][i / 3 % 4])
            try await wait(seconds * 3 / Double(words.count))
        }
        island.line.you = 0
        try await wait(0.5)
    }

    /// You say what is to change of the job that waits.
    private func amend(_ words: String, for seconds: Double) async throws {
        var heard = ""
        for (i, character) in words.enumerated() {
            heard.append(character)
            guard i % 2 == 1 || i == words.count - 1 else { continue }
            (island.line.amend, island.line.you) = (heard, [0.6, 0.9, 0.4, 0.8][i / 2 % 4])
            try await wait(seconds * 2 / Double(words.count))
        }
        island.line.you = 0
    }

    /// taco says a line, a few characters at a time.
    private func taco(_ words: String) async throws {
        (island.line.you, island.line.voiced) = (0, false)
        var said = ""
        for (i, character) in words.enumerated() {
            said.append(character)
            guard i % 2 == 1 || i == words.count - 1 else { continue }
            (island.line.said, island.line.replied) = (said, true)
            island.line.taco = [0.5, 0.9, 0.3, 0.7][i / 2 % 4]
            try await wait(0.13)
        }
        island.line.taco = 0
        try await wait(0.5)
    }

    private func wait(_ seconds: Double) async throws {
        try await Task.sleep(for: .seconds(seconds))
    }
}

/// The lesson as the first run shows it: a small screen with the notch on it, the beats as bars a
/// person can go back along, and what the beat is about under it.
struct LessonView: View {
    @ObservedObject var lesson: Lesson

    static let screen = CGSize(width: 376, height: 206)
    /// The notch is drawn at its size and made small: the same notch, not a picture of one.
    private static let scale: CGFloat = 0.72

    var body: some View {
        VStack(spacing: 0) {
            ZStack(alignment: .top) {
                LinearGradient(colors: [Color(hex: 0x6f8f8a), Color(hex: 0xd9d3c3)], startPoint: .top, endPoint: .bottom)
                IslandView(island: lesson.island, notch: CGSize(width: 185, height: 32))
                    .frame(width: LessonView.screen.width / LessonView.scale, height: LessonView.screen.height / LessonView.scale, alignment: .top)
                    .scaleEffect(LessonView.scale, anchor: .top)
                    .frame(width: LessonView.screen.width, height: LessonView.screen.height, alignment: .top)
                    .allowsHitTesting(false)
                if let key = lesson.key {
                    Keycap(name: key)
                        .scaleEffect(1.9)
                        .shadow(color: .black.opacity(0.25), radius: 6, y: 2)
                        .frame(maxHeight: .infinity, alignment: .bottom)
                        .padding(.bottom, 22)
                        .transition(.scale(scale: 0.6).combined(with: .opacity))
                }
            }
            .frame(width: LessonView.screen.width, height: LessonView.screen.height)
            .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
            .overlay(RoundedRectangle(cornerRadius: 14, style: .continuous).strokeBorder(Ink.wash2, lineWidth: 1))
            .animation(.spring(response: 0.25, dampingFraction: 0.6), value: lesson.key)

            HStack(spacing: 6) {
                ForEach(lesson.beatIndices, id: \.self) { at in
                    Button { lesson.play(from: at) } label: {
                        Capsule().fill(at < lesson.beat ? Ink.ink3 : at == lesson.beat ? Ink.accent : Ink.wash2)
                            .frame(height: 3)
                            .contentShape(Rectangle().inset(by: -8))
                    }
                    .buttonStyle(.plain)
                    .help(lesson.beats[at].title)
                }
            }
            .frame(width: LessonView.screen.width)
            .padding(.top, 18)
            .animation(.easeOut(duration: 0.25), value: lesson.beat)

            VStack(spacing: 10) {
                Text(lesson.beats[lesson.beat].title).font(Ink.text(22, .semibold)).foregroundStyle(Ink.ink)
                Text(lesson.beats[lesson.beat].words).font(Ink.text(13.5)).foregroundStyle(Ink.ink2).lineSpacing(4)
                    .multilineTextAlignment(.center).fixedSize(horizontal: false, vertical: true)
            }
            .id(lesson.beat)
            .transition(.words)
            .animation(.easeOut(duration: 0.25), value: lesson.beat)
            .padding(.top, 22)
        }
        .frame(width: LessonView.screen.width)
    }
}
