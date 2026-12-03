import AppKit
import Face
import Sessions

/// The minute taco is for, played on the notch with nobody behind it: no call, no Claude Code.
/// What a recording is made of, and what is looked at while a view is changed.
@MainActor
final class Demo {
    private let island = Island()
    private var notch: Notch?

    /// With somewhere to film to, the minute is played once and kept, fifteen frames a second:
    /// motion is judged by looking at it, and this is how it is looked at.
    func run(silent: Bool, film: String? = nil) {
        let app = NSApplication.shared
        app.setActivationPolicy(.accessory)
        island.silent = silent
        island.answer = { [island] ask, _ in island.change { $0.answered(ask.id) } }
        notch = Notch(island: island)
        notch?.show()
        if let film {
            try? FileManager.default.createDirectory(atPath: film, withIntermediateDirectories: true)
            var frame = 0
            let camera = Timer.scheduledTimer(withTimeInterval: 1.0 / 15, repeats: true) { [weak self] _ in
                MainActor.assumeIsolated {
                    guard let image = self?.notch?.picture(),
                        let jpeg = NSBitmapImageRep(cgImage: image).representation(using: .jpeg, properties: [.compressionFactor: 0.8])
                    else { return }
                    try? jpeg.write(to: URL(fileURLWithPath: String(format: "%@/%04d.jpg", film, frame)))
                    frame += 1
                }
            }
            Task {
                await play()
                camera.invalidate()
                exit(0)
            }
        } else {
            Task { while true { await play() } }
        }
        app.run()
    }

    private let home = NSHomeDirectory()

    private func play() async {
        let old = [
            Row(id: "cesium", name: "island: the notch", cwd: home + "/cesium", phase: .working),
            Row(id: "research", name: "Cesium 实验计划", cwd: home + "/research"),
        ]
        island.change {
            $0 = Sessions.Table()
            $0.seed(old)
        }
        // It is turned on, and says so.
        island.line = Line()
        await wait(1.5)
        island.play(.on)
        (island.line.silence, island.line.place, island.line.turned) = (nil, "life-os", true)
        await wait(2.6)
        island.line.turned = nil
        await wait(1.5)

        // Something comes to mind, and is said aloud; nobody says who is to do it.
        island.play(.pickup)
        await you("帮我查一下南昌今天的天气。", for: 1.8)
        var order = Order(task: "查一下南昌今天的天气", project: "life-os")
        await taco("好，这就看。")
        await wait(0.4)
        // The words it heard become the job, where they are.
        island.line.keyed = true
        island.line.order = order
        (island.line.heard, island.line.said, island.line.taco) = ("", "", 0)
        await wait(2.4)

        // More is asked of it while it waits, and it is edited where it stands: what is added is
        // written in, and what stood stays.
        await amend("再查一下新加坡的吧。", for: 1.4)
        await wait(1.0)
        order.task = "查一下南昌和新加坡今天的天气"
        (island.line.order, island.line.amend) = (order, "")
        await wait(2.2)
        await amend("顺便看看明天会不会下雨。", for: 1.6)
        await wait(1.0)
        order.task = "查一下南昌和新加坡今天的天气\n看看明天会不会下雨"
        (island.line.order, island.line.amend) = (order, "")
        await wait(2.4)
        // What is taken out is seen struck out where it stood.
        await amend("新加坡的不要了，换成上海。", for: 1.6)
        await wait(1.0)
        order.task = "查一下南昌和上海今天的天气\n看看明天会不会下雨"
        (island.line.order, island.line.amend) = (order, "")
        await wait(2.6)

        // Tab: it goes to Claude Code, and is seen to go, as long as it takes.
        island.play(.handoff)
        order.fate = .sent
        island.line.order = order
        await wait(0.2)
        order.fate = .going
        island.line.order = order
        island.line.talking = false
        let session = "weather"
        await wait(3.6)
        island.change {
            $0.take(Event(kind: .prompt, session: session, cwd: home + "/life-os", title: "查一下南昌和上海的天气"))
        }
        order.fate = .started
        island.line.order = order
        island.follow(session)
        await wait(1.2)
        island.line.order = nil
        // What it is doing shows under its name, a tool at a time.
        for (tool, what) in [("WebSearch", "南昌 今天 天气"), ("WebFetch", "https://www.weather.com.cn/weather/101240101.shtml"), ("WebSearch", "上海 明天 降雨概率"), ("WebFetch", "https://www.weather.com.cn/weather/101020100.shtml")] {
            island.change { $0.take(Event(kind: .using, session: session, tool: tool, what: what)) }
            await wait(1.5)
            island.change { $0.take(Event(kind: .tool, session: session, tool: tool, what: what)) }
        }
        await wait(1.5)

        // Another session of taco's wants something meanwhile; if nobody answers, it is let go on.
        let ask = "push"
        island.change { $0.take(Event(id: ask, kind: .asked, session: "cesium", tool: "Bash", what: "git push origin island")) }
        await wait(6)
        island.change { $0.answered(ask) }
        await wait(1.5)

        // It stops: the notch lights up, and Tab has taco say what came of it.
        let came = "南昌今天多云，18 到 24 度；上海今天小雨，明天转阴，不会再下。"
        island.line.hears = [session]
        island.change { $0.take(Event(kind: .stopped, session: session, said: came)) }
        island.play(.done)
        await wait(4.5)
        island.dismiss()
        island.change { $0.seen(session) }
        island.line.hears = []
        island.line.talking = true
        await taco("南昌今天多云，十八到二十四度；上海今天小雨，明天转阴，不下了。")
        await wait(1.2)
        (island.line.talking, island.line.said, island.line.keyed) = (false, "", false)
        await wait(6)
    }

    /// You say a line: the words as they are heard, a few at a time.
    private func you(_ words: String, for seconds: Double) async {
        (island.line.talking, island.line.said, island.line.heard, island.line.taco) = (true, "", "", 0)
        var heard = ""
        for (i, character) in words.enumerated() {
            heard.append(character)
            guard i % 3 == 2 || i == words.count - 1 else { continue }
            (island.line.heard, island.line.you) = (heard, [0.6, 0.9, 0.4, 0.8][i / 3 % 4])
            await wait(seconds * 3 / Double(words.count))
        }
        island.line.you = 0
        await wait(0.7)
    }

    /// You say what is to change of the offer, and where the words name a place it goes there.
    private func amend(_ words: String, for seconds: Double, then: (() -> Void)? = nil) async {
        var heard = ""
        for (i, character) in words.enumerated() {
            heard.append(character)
            guard i % 2 == 1 || i == words.count - 1 else { continue }
            (island.line.amend, island.line.you) = (heard, [0.6, 0.9, 0.4, 0.8][i / 2 % 4])
            await wait(seconds * 2 / Double(words.count))
        }
        island.line.you = 0
        then?()
    }

    /// taco says a line, a few characters at a time, under what it was told.
    private func taco(_ words: String, order: Order? = nil) async {
        island.line.you = 0
        var said = ""
        for (i, character) in words.enumerated() {
            said.append(character)
            guard i % 2 == 1 || i == words.count - 1 else { continue }
            island.line.said = said
            island.line.taco = [0.5, 0.9, 0.3, 0.7][i / 2 % 4]
            if i >= 4, let order { island.line.order = order }
            await wait(0.14)
        }
        island.line.taco = 0
        await wait(0.6)
    }

    private func wait(_ seconds: Double) async {
        try? await Task.sleep(for: .seconds(seconds))
    }
}
