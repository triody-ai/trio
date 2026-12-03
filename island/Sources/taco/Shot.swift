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
        var hearing = on
        (hearing.talking, hearing.heard, hearing.you) = (true, "cesium 的测试挂了，帮我看看。", 0.7)
        var speaking = hearing
        (speaking.said, speaking.you, speaking.taco) = ("行，我来。", 0, 0.8)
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

        // name, rows, line, hovering, the session that has just stopped
        let shots: [(String, [Row], Line, Bool, String?)] = [
            ("1-off", [rows[3]], Line(), false, nil),
            ("1-turned-off", [rows[3]], turnedOff, false, nil),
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
            ("5-job-lost", [rows[0]], job(.lost("Workspace not trusted. Run `claude` in /Users/k/cesium once and accept the trust prompt, then retry.")), false, nil),
            ("6-working", [rows[4], rows[0]], on, false, "e"),
            ("6-asking", Array(rows.prefix(2)), on, false, nil),
            ("7-done", [rows[2], rows[3]], on, false, "c"),
            ("7-done-telling", [rows[2], rows[3]], telling, false, "c"),
            ("8-open", rows, on, true, nil),
            ("8-open-off", Array(rows.prefix(4)), Line(), true, nil),
            ("8-open-unset", Array(rows.prefix(2)), unset, true, nil),
            ("9-open-empty", [], on, true, nil),
            ("9-open-empty-off", [], Line(), true, nil),
        ]
        for (name, rows, line, hovering, fresh) in shots {
            try write(IslandView.picture(rows: rows, line: line, hovering: hovering, fresh: fresh), "\(dir)/\(name).png")
        }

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
            ("w4-claude", .claude, unmet, .listening, false, .off),
            ("w4-claude-absent", .claude, unmet.merging([.claude: .absent]) { $1 }, .listening, false, .off),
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
        // taco's home, a page at a time, with jobs and projects in it.
        let home = NSHomeDirectory()
        var finished = Row(id: "f", name: "看看 cesium 的测试为什么挂了", cwd: home + "/cesium", kind: .background, phase: .idle)
        (finished.said, finished.used) = ("挂的是 sched::deadline 里的两个，时钟取整差了一拍；改了以后四十一个全过。", 12)
        let jobs = [rows[4], rows[0], rows[2], finished]
        for (room, voice, silence) in [(Room.home, Voice.taco(0.7), Silence?.none), (.home, .off, .off), (.jobs, .listening, nil), (.projects, .listening, nil), (.settings, .listening, nil)] {
            let setup = Setup()
            (setup.stage, setup.standing, setup.voice, setup.login, setup.version) = (nil, met, voice, true, "0.9.0")
            (setup.silence, setup.place, setup.room, setup.jobs) = (silence, "cesium", room, jobs)
            (setup.projects, setup.usual) = ([home + "/cesium", home + "/life-os", home + "/trio-engine", home + "/research"], home + "/life-os")
            try write(Picture.window(setup), "\(dir)/h-\(room.rawValue)\(silence == .off ? "-off" : "").png")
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
