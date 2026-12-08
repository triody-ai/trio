import AppKit
import Face
import Sessions

/// The lesson the first run shows, played on the real notch with nobody behind it: no call, no
/// coding session. What a recording is made of, and what is looked at while a view is changed.
@MainActor
final class Demo {
    private let lesson = Lesson(codingName: Taco.codingPreference().backend.name)
    private var island: Island { lesson.island }
    private var notch: Notch?

    /// With somewhere to film to, the minute is played once and kept, fifteen frames a second:
    /// motion is judged by looking at it, and this is how it is looked at.
    func run(silent: Bool, film: String? = nil) {
        let app = NSApplication.shared
        app.setActivationPolicy(.accessory)
        island.silent = silent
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
                try? await lesson.run()
                camera.invalidate()
                exit(0)
            }
        } else {
            lesson.looping = true
            lesson.play()
        }
        app.run()
    }

    /// A mouse coming to the notch, staying, and leaving, over a few sessions of nobody's;
    /// filmed, sixty frames a second, where there is somewhere to film to.
    func hover(film: String?) {
        let app = NSApplication.shared
        app.setActivationPolicy(.accessory)
        island.silent = true
        notch = Notch(island: island, follows: false)
        notch?.show()
        let home = NSHomeDirectory()
        island.line.silence = nil
        island.change { table in
            let now = Date().timeIntervalSince1970
            table.take(Event(kind: .prompt, session: "a", cwd: home + "/cesium", title: "修调度器的测试", at: now - 60))
            table.take(Event(kind: .using, session: "a", tool: "Bash", what: "cargo test -p cesium-core sched::", at: now - 5))
            table.take(Event(kind: .prompt, session: "b", cwd: home + "/life-os", title: "W49 周复盘", at: now - 400))
            table.take(Event(kind: .stopped, session: "b", said: "复盘写在 TIMELINE.md 的 12-02 一节：六条线各一句，完成率 71%，落后的是求职线。", at: now - 300))
            table.seen("b")
            for (id, name, ago) in [("c", "查一下南昌的天气", 900.0), ("d", "整理 12-02 产品会纪要", 1800)] {
                table.take(Event(kind: .started, session: id, cwd: home + "/life-os", title: name, at: now - ago))
            }
        }
        var frame = 0
        let start = ProcessInfo.processInfo.systemUptime
        let camera = film.map { film in
            try? FileManager.default.createDirectory(atPath: film, withIntermediateDirectories: true)
            return Timer.scheduledTimer(withTimeInterval: 1.0 / 60, repeats: true) { [weak self] _ in
                MainActor.assumeIsolated {
                    guard let image = self?.notch?.picture(),
                        let jpeg = NSBitmapImageRep(cgImage: image).representation(using: .jpeg, properties: [.compressionFactor: 0.8])
                    else { return }
                    try? jpeg.write(to: URL(fileURLWithPath: String(format: "%@/%04d-%05dms.jpg", film, frame, Int((ProcessInfo.processInfo.systemUptime - start) * 1000))))
                    frame += 1
                }
            }
        }
        Task {
            repeat {
                try? await Task.sleep(for: .seconds(0.6))
                island.hovering = true
                try? await Task.sleep(for: .seconds(1.4))
                island.hovering = false
                island.glanced()
                try? await Task.sleep(for: .seconds(1))
            } while film == nil
            camera?.invalidate()
            exit(0)
        }
        app.run()
    }

    /// A card coming out of the notch and going back into it, with `page` on it and a session of
    /// nobody's beside it; filmed, once, where there is somewhere to film to, and a picture of it
    /// landed where that is a `.png`.
    func unveil(page: String, film: String?) {
        let app = NSApplication.shared
        app.setActivationPolicy(.accessory)
        island.silent = true
        notch = Notch(island: island)
        notch?.show()
        let (card, reading) = (Card(), Reading())
        let pane = CardPane(card: card, reading: reading)
        let row = Row(id: "card", name: "看看这周做了什么", cwd: NSHomeDirectory() + "/cesium", phase: .done)
        (card.row, card.drawn, reading.row) = (row, .drawn(page), row)
        reading.said = [.you("what did I get done this week?"), .tools([Doing(tool: "Bash", what: "git log --since=monday")], failed: 0), .claude("A good week.")]
        var frame = 0
        let camera = film.map { film in
            if film.hasSuffix(".png") {
                return Timer.scheduledTimer(withTimeInterval: 2.4, repeats: false) { _ in
                    MainActor.assumeIsolated {
                        guard let image = pane.picture(scale: 2), let png = NSBitmapImageRep(cgImage: image).representation(using: .png, properties: [:]) else { return }
                        try? png.write(to: URL(fileURLWithPath: film))
                    }
                }
            }
            try? FileManager.default.createDirectory(atPath: film, withIntermediateDirectories: true)
            return Timer.scheduledTimer(withTimeInterval: 1.0 / 30, repeats: true) { _ in
                MainActor.assumeIsolated {
                    guard let image = pane.picture(scale: 0.4),
                        let jpeg = NSBitmapImageRep(cgImage: image).representation(using: .jpeg, properties: [.compressionFactor: 0.7])
                    else { return }
                    try? jpeg.write(to: URL(fileURLWithPath: String(format: "%@/%04d.jpg", film, frame)))
                    frame += 1
                }
            }
        }
        Task {
            // The job stops, and the notch says so; Tab is held on it.
            island.line.hears = [row.id]
            island.change { $0.take(Event(kind: .prompt, session: row.id, cwd: row.cwd, title: row.name)) }
            island.change { $0.take(Event(kind: .stopped, session: row.id, said: "A good week.")) }
            try? await Task.sleep(for: .seconds(film == nil ? 1.6 : 0.6))
            island.pressed = true
            pane.ready(from: notch?.drawn)
            try? await Task.sleep(for: .seconds(0.4))
            pane.show(from: notch?.drawn)
            island.dismiss()
            island.pressed = false
            try? await Task.sleep(for: .seconds(film == nil ? 16 : 3))
            pane.hide()
            try? await Task.sleep(for: .seconds(1.6))
            camera?.invalidate()
            exit(0)
        }
        app.run()
    }
}
