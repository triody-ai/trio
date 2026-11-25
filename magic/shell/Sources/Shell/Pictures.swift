import AppKit
import SwiftUI

/// Pictures of what the app draws, with no Mac behind them: `cesium-magic --snapshot <dir>` writes the island
/// in each of its phases, the glow, and the app's icon.  They are how a change to the look is looked at.
enum Pictures {
    @MainActor
    static func write(to directory: URL) {
        try? FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let levels = Levels()
        levels.mic = 0.7
        levels.voice = 0.85

        func island(_ name: String, at moment: Double = 42.3, _ set: (IslandModel) -> Void) {
            let model = IslandModel(levels: levels)
            model.notch = CGSize(width: 185, height: 32)
            set(model)
            let view = ZStack(alignment: .top) {
                LinearGradient(colors: [Color(white: 0.32), Color(white: 0.2)], startPoint: .top, endPoint: .bottom)
                IslandView(model: model, still: moment)
            }
            .frame(width: 460, height: 230)
            save(view, directory.appendingPathComponent("island-\(name).png"))
        }
        let call = Activity(id: 1, state: .live, label: "personaplex-7b-v1 · 127.0.0.1:8000", sees: true, since: Date())
        island("idle") { _ in }
        island("connecting") { $0.activity = Activity(id: 1, state: .connecting) }
        island("live") { $0.activity = call }
        levels.voice = 0
        // A ripple is a thing in time: three moments of it, a fifth of a second apart.
        for (n, moment) in [42.3, 42.5, 42.7].enumerated() {
            island("thinking-\(n + 1)", at: moment) { $0.activity = call; $0.activity?.thinking = true }
        }
        levels.voice = 0.85
        island("open") { $0.activity = call; $0.swollen = true; $0.open = true }
        island("swollen") { $0.swollen = true }
        island("home") {
            $0.swollen = true
            $0.open = true
            $0.glance.headline = "Ready"
            $0.glance.detail = "MOSS-Live"
            $0.glance.brief = "6 calls · 1 min today"
            $0.glance.actions = [
                Glance.Action(id: "talk", title: "Talk", icon: "waveform", key: "fn+t"),
                Glance.Action(id: "screen-talk", title: "Screen & Talk", icon: "eye", key: "fn+s"),
            ]
        }
        island("home-missing") {
            $0.swollen = true
            $0.open = true
            $0.glance.headline = "Not ready"
            $0.glance.detail = "Add your MOSI API key (platform.moss.cn)"
        }

        for (name, presence, loud) in [("ringing", 0.5, Float(0)), ("listening", 1, 0), ("speaking", 1, 0.9)] {
            let model = GlowModel(levels: levels)
            model.presence = presence
            for (ground, colour) in [("light", Color(white: 0.93)), ("dark", Color(white: 0.12))] {
                let view = ZStack {
                    colour
                    GlowView(model: model, still: 42.3, loud: loud)
                    // The system's pointer, which is drawn over everything, where it would be.
                    if let pointer = model.pointer {
                        Image(decorative: pointer, scale: 1).resizable().frame(width: model.size.width, height: model.size.height)
                            .offset(x: model.size.width / 2 - model.hotSpot.x, y: model.size.height / 2 - model.hotSpot.y)
                    }
                }
                .frame(width: 140, height: 140)
                save(view, directory.appendingPathComponent("glow-\(name)-\(ground).png"), scale: 4)
            }
        }

        save(Icon().frame(width: 1024, height: 1024), directory.appendingPathComponent("icon.png"), scale: 1)
    }

    /// Home as it is with a model connected and another to choose from: for a look at the window, which only a
    /// window draws (`cesium-magic --preview [page]`).
    static func sample() -> HomeModel {
        let home = HomeModel()
        home.permissions = Permissions()
        home.permissions.microphone = true
        home.permissions.accessibility = true
        home.permissions.screen = false
        let status: Message = [
            "cesium": ["ok": true, "says": "Ready · personaplex-7b-v1 · 1 of 64 calls"],
            "moss": ["ok": true, "says": "Ready · MOSS-Live"],
            "usage": ["says": "Today 3 calls, 12 min · all time 40 calls, 3 h"],
        ]
        let rows: [Message] = [
            ["id": "cesium", "name": "cesium", "title": "Cesium server", "provider": "Cesium", "kind": "model", "icon": "server.rack", "provides": ["realtime"],
             "description": "A cesium server you run: what it serves is what the Mac can do", "state": "on",
             "config": ["server": "http://127.0.0.1:8000", "voice": "", "wire": "auto"], "fields": ["server", "voice", "wire"],
             "choices": ["wire": ["auto", "websocket", "webrtc"]], "advanced": ["wire"], "secrets": ["key": ""]],
            ["id": "moss", "name": "moss", "title": "MOSS-Live", "account": "mosi", "provider": "MOSI", "kind": "model", "icon": "cloud", "provides": ["realtime", "live"],
             "description": "A voice by MOSI that listens and answers at once, and sees what it is shown. Billed by the minute, to your key",
             "state": "on", "config": ["voice": "", "instructions": ""], "fields": ["voice", "instructions"], "advanced": ["instructions"],
             "labels": ["key": "API key"], "secrets": ["key": "b391"]],
            ["id": "moss-vl", "name": "moss-vl", "title": "MOSS-VL", "account": "mosi", "provider": "MOSI", "kind": "model", "icon": "eye",
             "provides": ["vision"], "description": "A model by MOSI that watches a screen and answers questions about it, in text",
             "state": "off", "config": ["instructions": ""], "fields": ["instructions"], "advanced": ["instructions"],
             "labels": ["key": "API key"], "secrets": ["key": "b391"]],
            ["id": "moss-asr", "name": "moss-asr", "title": "MOSS Transcribe", "account": "mosi", "provider": "MOSI", "kind": "model", "icon": "text.bubble",
             "provides": ["transcribe"], "description": "Speech into words, by MOSI", "state": "off", "labels": ["key": "API key"], "secrets": ["key": "b391"]],
            ["id": "moss-tts", "name": "moss-tts", "title": "MOSS TTS", "account": "mosi", "provider": "MOSI", "kind": "model", "icon": "speaker.wave.2",
             "provides": ["speak"], "description": "Words into speech, by MOSI", "state": "off",
             "config": ["voice": "", "model": "moss-tts-2.0-flash-preview"], "fields": ["voice", "model"], "advanced": ["model"],
             "labels": ["key": "API key"], "secrets": ["key": "b391"]],
            ["id": "cascade", "name": "cascade", "title": "Cascade", "provider": "Built in", "kind": "model", "icon": "square.stack.3d.up",
             "provides": ["live"], "description": "A model that hears, one that looks and one that speaks, in a row: slower than one that does all three",
             "state": "off",
             "needs": [
                ["capability": "transcribe", "could": ["moss-asr"]], ["capability": "vision", "could": ["moss-vl"]],
                ["capability": "speak", "could": ["moss-tts"]],
             ]],
            ["id": "screen-talk", "name": "screen-talk", "title": "Screen & Talk", "kind": "feature", "icon": "eye",
             "description": "Talk about what is on your screen: it looks at it with you, and answers aloud", "state": "on",
             "needs": [["capability": "live", "from": "moss", "could": ["cascade", "moss"]]],
             "config": ["key": "fn+s"], "fields": ["key"], "choices": ["key": ["fn+t", "fn+s", "right-option"]]],
            ["id": "talk", "name": "talk", "kind": "feature", "icon": "waveform",
             "description": "Talk, and it answers aloud. Speak over it whenever you like", "state": "on",
             "needs": [["capability": "realtime", "from": "moss", "could": ["cesium", "moss"]]],
             "config": ["key": "fn+t"], "fields": ["key"], "choices": ["key": ["fn+t", "fn+s", "right-option"]]],
            ["id": "usage", "name": "usage", "kind": "other", "icon": "chart.bar",
             "description": "Counts what each capability was used for, by day", "state": "on"],
        ]
        home.plugins = rows.map { PluginRow($0, status: status) }
        return home
    }

    @MainActor
    static func save(_ view: some View, _ url: URL, scale: CGFloat = 2) {
        let renderer = ImageRenderer(content: view)
        renderer.scale = scale
        guard let image = renderer.cgImage else { return }
        let bitmap = NSBitmapImageRep(cgImage: image)
        try? bitmap.representation(using: .png, properties: [:])?.write(to: url)
    }
}

/// The app's icon: the glow, by itself, in the dark.
struct Icon: View {
    var body: some View {
        ZStack {
            RoundedRectangle(cornerRadius: 185, style: .continuous)
                .fill(LinearGradient(colors: [Color(white: 0.13), .black], startPoint: .top, endPoint: .bottom))
                .padding(100)
            let ring = Aura.angular(.degrees(200))
            Circle().stroke(ring, lineWidth: 90).blur(radius: 70).opacity(0.75).frame(width: 330, height: 330)
            Circle().stroke(ring, lineWidth: 26).blur(radius: 5).frame(width: 330, height: 330)
            Circle().stroke(.white.opacity(0.6), lineWidth: 5).blur(radius: 2).frame(width: 330, height: 330)
        }
    }
}
