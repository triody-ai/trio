import AppKit
import Face
import Sessions

/// The notch in each state it has, as pictures: what whoever changes a view looks at.
@MainActor
enum Shot {
    static let ask = Ask(id: "e1", tool: "Bash", what: "git push origin island")

    static let rows = [
        Row(id: "a", name: "整理 12-02 产品会纪要", cwd: "/Users/k/life-os", kind: .background, phase: .working, step: Step(done: 2, of: 4)),
        Row(id: "b", name: "island: the notch", cwd: "/Users/k/cesium", phase: .asking(ask)),
        Row(id: "c", name: "W49 周复盘", cwd: "/Users/k/life-os", kind: .background, phase: .done,
            said: "复盘写在 TIMELINE.md 的 12-02 一节：六条线各一句，完成率 71%，落后的是求职线。"),
        Row(id: "d", name: "Cesium 实验计划", cwd: "/Users/k/research"),
        Row(id: "e", name: "修调度器的测试", cwd: "/Users/k/cesium", kind: .background, phase: .working,
            doing: Doing(tool: "Bash", what: "cargo test -p cesium-core sched::"), used: 7),
    ]

    static func take(into dir: String) throws {
        try FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
        var on = Line()
        (on.silence, on.place, on.keyed, on.hears) = (nil, "cesium", true, ["c"])
        var voiced = on
        (voiced.voiced, voiced.you) = (true, 0.8)
        var hearing = voiced
        (hearing.talking, hearing.heard, hearing.you) = (true, "cesium 的测试挂了，帮我看看。", 0.7)
        var speaking = hearing
        (speaking.said, speaking.you, speaking.taco, speaking.replied, speaking.voiced) = ("行，我来。", 0, 0.8, true, false)
        var chatting = speaking
        (chatting.heard, chatting.said) = ("Rust 的生命周期到底在防什么？", "防悬垂引用：借来的东西不能比它的主人活得长。")
        func job(_ fate: Fate, _ task: String = "cesium 的测试挂了：找出是哪几个，修到全过。", project: String = "cesium", session: String? = nil, amend: String = "", keyed: Bool = true) -> Line {
            var line = hearing
            (line.heard, line.you, line.keyed, line.amend) = ("", amend.isEmpty ? 0 : 0.7, keyed, amend)
            line.order = Order(task: task, project: project, session: session, fate: fate)
            return line
        }
        var telling = on
        telling.telling = "c"
        var turnedOn = on
        turnedOn.turned = true
        var turnedOff = Line()
        turnedOff.turned = false
        var unset = Line()
        unset.silence = .unset
        var asleep = Line()
        asleep.silence = .asleep
        // The line to the model, as its bars say it.
        var quick = on
        quick.health = Health(ping: 84)
        var redialling = Line()
        (redialling.silence, redialling.health) = (.dialling, Health(redialling: true))
        var unpaid = Line()
        unpaid.silence = .unpaid

        var idle = Row(id: "i", name: "W48 周复盘", cwd: "/Users/k/life-os", kind: .background)
        idle.said = "写好了。"
        let idler = Row(id: "j", name: "查一下南昌的天气", cwd: "/Users/k/life-os", kind: .background)
        // name, rows, line, hovering, the session that has just stopped
        let shots: [(String, [Row], Line, Bool, String?)] = [
            ("3-voiced", [rows[0]], voiced, false, nil),
            ("1-off", [rows[3]], Line(), false, nil),
            ("1-turned-off", [rows[3]], turnedOff, false, nil),
            ("1-asleep", [rows[3]], asleep, false, nil),
            ("8-open-asleep", Array(rows.prefix(3)), asleep, true, nil),
            ("2-on", [rows[0], rows[3]], on, false, nil),
            ("2-turned-on", [rows[0], rows[3]], turnedOn, false, nil),
            ("3-hearing", [rows[0]], hearing, false, nil),
            ("4-speaking", [rows[0]], speaking, false, nil),
            ("4-chatting", [rows[0]], chatting, false, nil),
            ("5-job-offered", [rows[0]], job(.offered), false, nil),
            ("5-job-amending", [rows[0]], job(.offered, amend: "只看调度器的"), false, nil),
            ("5-job-changed", [rows[0]], job(.offered, "只看调度器的那几个测试：找出挂的，修到全过。"), false, nil),
            ("5-job-moved", [rows[0]], job(.offered, "只看调度器的那几个测试：找出挂的，修到全过。", project: "trio-engine", amend: "放到 trio-engine 里"), false, nil),
            ("5-job-long", [rows[0]], job(.offered, "把今天下午产品会的笔记整理成纪要，笔记在 inbox 里，决定和待办各一栏，待办要写负责人。", project: "life-os", session: "整理 12-02 产品会纪要"), true, nil),
            ("5-job-typing", [rows[0]], job(.offered, keyed: false), false, nil),
            ("5-job-sent", [rows[0]], job(.sent), false, nil),
            ("5-job-added", [rows[0]], job(.offered, "查一下南昌和新加坡今天的天气\n看看明天会不会下雨", project: "life-os"), false, nil),
            ("5-job-going", [rows[0]], job(.going, "查一下南昌和上海今天的天气\n看看明天会不会下雨", project: "life-os"), false, nil),
            ("5-job-started", [rows[0]], job(.started, "查一下南昌和上海今天的天气\n看看明天会不会下雨", project: "life-os"), false, nil),
            ("5-job-lost", [rows[0]], job(.lost("Codex could not open this workspace.")), false, nil),
            ("6-working", [rows[4], rows[0]], on, false, "e"),
            ("6-live", [rows[4], rows[0]], on, false, nil),
            ("6-live-thinking", [rows[0]], on, false, nil),
            ("6-predicting", [rows[0]], { var line = on; line.predicting = "Claude"; return line }(), false, nil),
            ("6-live-edit", [Row(id: "f", name: "把 README 的安装一节重写成三步", cwd: "/Users/k/cesium", kind: .background, phase: .working, doing: Doing(tool: "Edit", what: "/Users/k/cesium/README.md"), used: 12)], on, false, nil),
            ("6-asking", Array(rows.prefix(2)), on, false, nil),
            ("7-done", [rows[2], rows[3]], on, false, "c"),
            ("7-done-telling", [rows[2], rows[3]], telling, false, "c"),
            ("8-open", rows, on, true, nil),
            ("8-open-folded", [rows[4], rows[2], idle, idler], on, true, nil),
            ("8-open-only-idle", [idle, idler], on, true, nil),
            ("8-open-off", Array(rows.prefix(4)), Line(), true, nil),
            ("8-open-unset", Array(rows.prefix(2)), unset, true, nil),
            ("8-open-quick", Array(rows.prefix(2)), quick, true, nil),
            ("8-open-redialling", Array(rows.prefix(2)), redialling, true, nil),
            ("8-open-unpaid", Array(rows.prefix(2)), unpaid, true, nil),
            ("9-open-empty", [], on, true, nil),
            ("9-open-empty-off", [], Line(), true, nil),
        ]
        for (name, rows, line, hovering, fresh) in shots {
            try write(IslandView.picture(rows: rows, line: line, hovering: hovering, fresh: fresh), "\(dir)/\(name).png")
        }
        try write(IslandView.picture(rows: [rows[4], rows[2], idle, idler], line: on, hovering: true, all: true), "\(dir)/8-open-unfolded.png")
        try write(IslandView.picture(rows: [rows[2], rows[3]], line: on, hovering: false, fresh: "c", pressed: true), "\(dir)/7-done-pressed.png")
        try write(IslandView.picture(rows: [rows[0]], line: job(.offered, "查一下南昌和新加坡今天的天气\n看看明天会不会下雨", project: "life-os"), hovering: false, theme: .pine), "\(dir)/5-job-added-pine.png")
        try write(IslandView.picture(rows: [rows[4], rows[2], idle, idler], line: on, hovering: true, theme: .pine), "\(dir)/8-open-pine.png")

        // A session, read.
        let reading = Reading()
        var weather = Row(id: "w", name: "查一下南昌和新加坡今天的天气", cwd: "/Users/k/life-os", kind: .background, phase: .working, doing: Doing(tool: "WebFetch", what: "https://www.nea.gov.sg/weather"), used: 4)
        reading.row = weather
        reading.said = [
            .you("查一下南昌和新加坡今天的天气\n看看明天会不会下雨"),
            .claude("I'll look up today's weather in both cities and tomorrow's forecast."),
            .tools([Doing(tool: "WebSearch", what: "南昌 今天 天气"), Doing(tool: "WebSearch", what: "Singapore weather today"), Doing(tool: "WebFetch", what: "https://weather.cma.cn/web/weather/58606.html"), Doing(tool: "WebFetch", what: "https://www.nea.gov.sg/weather")], failed: 1),
        ]
        try write(Picture.conversation(reading), "\(dir)/c-working.png")
        (weather.phase, weather.doing, weather.used) = (.done, nil, 6)
        weather.said = "南昌今天多云，12 到 19 度；新加坡午后有雷阵雨，26 到 32 度。明天南昌转小雨，记得带伞。"
        reading.row = weather
        reading.hears = true
        reading.said += [
            .claude("""
                ## Today

                - **南昌**：多云，12–19°C，东北风 2 级
                - **新加坡**：午后雷阵雨，26–32°C

                ## Tomorrow

                南昌转小雨，降水概率 70%；新加坡依旧午后阵雨。数据来自 `weather.cma.cn` 和 NEA。

                南昌今天多云，12 到 19 度；新加坡午后有雷阵雨，26 到 32 度。明天南昌转小雨，记得带伞。
                """),
        ]
        try write(Picture.conversation(reading), "\(dir)/c-done.png")
        reading.pending = "也看看杭州的"
        weather.phase = .working
        reading.row = weather
        try write(Picture.conversation(reading), "\(dir)/c-sending.png")
        (reading.pending, reading.dictating, reading.dictated) = (nil, true, "顺便看看下周末")
        try write(Picture.conversation(reading), "\(dir)/c-dictating.png")
        (reading.dictating, reading.dictated) = (false, "")
        // Markdown as Claude Code writes it, a command run, and what was compacted.
        var tested = Row(id: "m", name: "修调度器的测试", cwd: "/Users/k/cesium", kind: .background, phase: .idle, used: 7)
        reading.row = tested
        reading.said = [
            .you("sched 的测试为什么挂了？"),
            .tools([Doing(tool: "Bash", what: "cargo test -p cesium-core sched::"), Doing(tool: "Read", what: "core/src/sched/deadline.rs")], failed: 1),
            .claude("""
                ## What failed

                Two tests in `sched::deadline`, both off by **one tick**:

                | test | expected | got |
                |:--|--:|--:|
                | `late_by_one` | 12 ms | 13 ms |
                | `rounds_down` | 4 ms | 5 ms |

                1. The clock was rounded *up* in `Deadline::new`.
                2. Every later sum carried it.
                   - `tick.rs` adds it once more
                - [x] Round down, as the docs say
                - [ ] Add a case for a zero deadline

                > The scheduler is held to the millisecond: see `docs/DESIGN.md`.

                ```rust
                let at = start + Duration::from_millis(ms); // was: ceil
                ```
                """),
            .note("Conversation compacted"),
            .command("/context", out: "gpt-6.2-sol · 41k / 200k tokens (20%)"),
        ]
        try write(Picture.conversation(reading), "\(dir)/c-markdown.png")
        reading.draft = "/co"
        reading.commands = [Command(name: "compact", about: "Free up context by summarizing the conversation so far"), Command(name: "context", about: "How much of the context is used, and by what"), Command(name: "humanize:gen-plan", about: "Generate implementation plan from draft document"), Command(name: "code-review", about: "Review the current diff for correctness bugs")]
        try write(Picture.conversation(reading), "\(dir)/c-commands.png")
        reading.draft = ""
        // What a session asks, where the conversation has got to.
        let offers = try? JSONSerialization.data(withJSONObject: [["type": "addRules", "rules": [["toolName": "Bash", "ruleContent": "git push:*"]], "behavior": "allow", "destination": "localSettings"]])
        let asks: [(String, Ask)] = [
            ("bash", Ask(id: "e1", tool: "Bash", what: "git push origin island", input: Data(#"{"command":"git push origin island && gh pr create --fill --base main"}"#.utf8), offers: offers)),
            ("edit", Ask(id: "e2", tool: "Edit", what: "core/src/sched/deadline.rs", input: Data(#"{"file_path":"/Users/k/cesium/core/src/sched/deadline.rs","old_string":"let at = start + ms.ceil();","new_string":"let at = start + Duration::from_millis(ms);"}"#.utf8))),
            ("question", Ask(id: "e3", tool: "AskUserQuestion", what: "", input: Data(#"{"questions":[{"question":"Which way should the clock round?","header":"Rounding","multiSelect":false,"options":[{"label":"Down","description":"As DESIGN.md says: a deadline is never late by rounding."},{"label":"To the nearest","description":"Closer on average; a deadline may be late by half a tick."}]}]}"#.utf8))),
            ("plan", Ask(id: "e4", tool: "ExitPlanMode", what: "", input: Data(###"{"plan":"## Fix the rounding\n\n1. Round down in `Deadline::new`.\n2. Add `zero_deadline` to `sched::deadline` tests.\n3. Run `scripts/check`."}"###.utf8), offers: try? JSONSerialization.data(withJSONObject: [["type": "setMode", "mode": "acceptEdits", "destination": "session"]]))),
        ]
        reading.said = Array(reading.said.prefix(2))
        for (name, ask) in asks {
            tested.phase = .asking(ask)
            reading.row = tested
            try write(Picture.conversation(reading), "\(dir)/c-ask-\(name).png")
        }
        // A job, as it is sent to someone.
        let told = Story(row: Row(id: "w", name: "week", cwd: NSHomeDirectory() + "/cesium", phase: .done), said: [
            .you("taco, what did I get done in cesium this week?"),
            .tools([Doing(tool: "Bash", what: "git log --since=monday"), Doing(tool: "Read", what: "CHANGELOG.md")], failed: 0),
            .claude("A big week for cesium:\n\n- **The island shipped**: taco hears you in the notch and hands jobs to Codex.\n- **The scheduler** now keeps deadlines to the millisecond; 41 tests pass.\n- **Docs**: a cookbook page for every pipeline."),
        ])
        try write(told?.picture, "\(dir)/s-story.png")

        // name, the stage, how each need stands, the voice, whether taco has heard something
        let met: [Need: Standing] = [.microphone: .met, .voice: .met, .claude: .met]
        let unmet: [Need: Standing] = [.microphone: .unmet, .voice: .unmet, .claude: .unmet]
        let pages: [(String, Stage, [Need: Standing], Voice, Bool, Silence?)] = [
            ("w1-hello", .hello, unmet, .listening, false, .off),
            ("w2-microphone", .microphone, unmet, .listening, false, .off),
            ("w2-microphone-met", .microphone, met, .you(0.8), false, .off),
            ("w2-microphone-refused", .microphone, unmet.merging([.microphone: Mac.refusedMicrophone]) { $1 }, .listening, false, .off),
            ("w3-voice", .voice, unmet, .listening, false, .off),
            ("w3-voice-refused", .voice, unmet.merging([.voice: .refused("MOSS-Live doesn\u{2019}t take this key.")]) { $1 }, .listening, false, .off),
            ("w4-codex", .claude, unmet, .listening, false, .off),
            ("w4-codex-absent", .claude, unmet.merging([.claude: .absent]) { $1 }, .listening, false, .off),
            ("w4-lesson", .lesson, met, .listening, false, .off),
            ("w5-ready", .ready, met, .listening, false, .off),
            ("w5-ready-heard", .ready, met, .taco(0.8), true, .off),
            ("w5-ready-mute", .ready, unmet, .listening, false, .off),
        ]
        for (name, stage, standing, voice, heard, silence) in pages {
            let setup = Setup()
            (setup.stage, setup.standing, setup.voice, setup.heard, setup.login, setup.version) = (stage, standing, voice, heard, true, "0.9.0")
            (setup.silence, setup.place) = (silence, "cesium")
            try write(Picture.window(setup), "\(dir)/\(name).png")
        }
        // The last page, as it follows the first job.
        for (name, first, voice) in [("offered", First.offered, Voice.listening), ("working", .working("Bash  git log --since=monday --oneline"), .listening), ("done", .done, .listening), ("told", .told, .taco(0.6))] {
            let setup = Setup()
            (setup.stage, setup.standing, setup.voice, setup.heard, setup.login, setup.version) = (.ready, met, voice, true, true, "0.9.0")
            (setup.silence, setup.place, setup.first) = (nil, "cesium", first)
            try write(Picture.window(setup), "\(dir)/w5-first-\(name).png")
        }
        for beat in Lesson().beatIndices {
            try write(Picture.lesson(at: beat), "\(dir)/l\(beat + 1)-lesson.png")
        }
        // taco's window, a page at a time, with jobs and projects in it.
        let home = NSHomeDirectory()
        var finished = Row(id: "f", name: "看看 cesium 的测试为什么挂了", cwd: home + "/cesium", kind: .background, phase: .idle)
        (finished.said, finished.used) = ("挂的是 sched::deadline 里的两个，时钟取整差了一拍；改了以后四十一个全过。", 12)
        let jobs = [rows[4], rows[0], rows[2], finished]
        for (room, voice, silence, theme) in [(Room.voice, Voice.taco(0.7), Silence?.none, Theme.seal), (.voice, .off, .unset, .seal), (.jobs, .listening, nil, .seal), (.ahead, .listening, nil, .seal), (.settings, .listening, nil, .seal), (.voice, .listening, nil, .pine), (.settings, .listening, nil, .pine)] {
            let setup = Setup()
            if room == .settings { setup.coding = Taco.codingPreference() }
            setup.theme = theme
            defer { setup.theme = .seal }
            (setup.stage, setup.standing, setup.voice, setup.login, setup.version) = (nil, met, voice, true, "0.9.0")
            if silence == .unset { setup.standing[.voice] = .unmet }
            (setup.silence, setup.place, setup.room, setup.jobs) = (silence, "cesium", room, jobs)
            (setup.ahead, setup.sight, setup.pen) = (true, .met, .met)
            (setup.keys, setup.checks) = ([.moss: "x7Qa", .deepseek: "93fd"], [.moss: .answered(412), .deepseek: .answered(286)])
            setup.spend = [.moss: Spend(today: 4.2, pace: 6.3, hourly: 9), .deepseek: Spend(left: 12.21, today: 0.04, pace: 0.05, tokens: 38_400)]
            (setup.lately.app, setup.lately.field, setup.lately.offered, setup.lately.taken, setup.lately.took) = ("Claude", true, 14, 9, [0.71, 0.84, 1.1])
            (setup.projects, setup.usual) = ([home + "/cesium", home + "/life-os", home + "/trio-engine", home + "/research"], home + "/life-os")
            try write(Picture.window(setup), "\(dir)/h-\(room.rawValue)\(silence == .unset ? "-unset" : "")\(theme == .pine ? "-pine" : "").png")
        }
        for (name, silence, health) in [("quick", Silence?.none, Health(ping: 84)), ("redialling", .dialling, Health(redialling: true)), ("unpaid", .unpaid, Health())] {
            let setup = Setup()
            (setup.stage, setup.standing, setup.voice, setup.login, setup.version) = (nil, met, silence == nil ? .listening : .off, true, "0.9.0")
            (setup.silence, setup.health, setup.place, setup.room, setup.jobs) = (silence, health, "cesium", .voice, jobs)
            try write(Picture.window(setup), "\(dir)/h-voice-\(name).png")
        }
        print("pictures in \(dir)")
    }

    /// The icon in every size a Mac asks for, as `iconutil` wants them, and what a disk image
    /// shows behind it at one and two pixels a point.
    static func icon(into dir: String) throws {
        let set = "\(dir)/AppIcon.iconset"
        try FileManager.default.createDirectory(atPath: set, withIntermediateDirectories: true)
        for points in [16, 32, 128, 256, 512] {
            try write(Picture.icon(pixels: points), "\(set)/icon_\(points)x\(points).png")
            try write(Picture.icon(pixels: points * 2), "\(set)/icon_\(points)x\(points)@2x.png")
        }
        try write(Picture.disk(scale: 1), "\(dir)/disk.png")
        try write(Picture.disk(scale: 2), "\(dir)/disk@2x.png")
    }

    private static func write(_ image: CGImage?, _ path: String) throws {
        guard let image, let png = NSBitmapImageRep(cgImage: image).representation(using: .png, properties: [:]) else {
            throw Taco.Wrong(description: "nothing was drawn for \(path)")
        }
        try png.write(to: URL(fileURLWithPath: path))
    }
}
