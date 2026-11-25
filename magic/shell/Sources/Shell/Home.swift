import AVFoundation
import AppKit
import ApplicationServices
import SwiftUI

// Home: the app's one window.  What it can do and whether it is ready to, then every feature and every model
// as a page of its own.  A feature says which model it has its abilities from; a model says how it is reached
// and whether it answers.  Nothing here knows any plugin by name, so one written tomorrow is shown the same way.

/// A plugin as the kernel lists it (`state` on the wire).
public struct PluginRow: Identifiable, Equatable {
    public enum Kind: String { case model, feature, other }

    public struct Need: Equatable {
        public var capability: String
        /// The model it is had from, and the models it could be had from, by their ids.
        public var from: String?
        public var could: [String]
    }

    public struct Field: Identifiable, Equatable {
        public var id: String
        public var label: String
        public var value: String
        public var secret = false
        /// The last few characters of the secret that is kept, or nothing when none is.
        public var kept = ""
        public var isSet: Bool { !kept.isEmpty }
        public var choices: [String] = []
        /// One few will ever change: shown after the others, folded away.
        public var advanced = false
    }

    public var id: String
    public var name: String
    /// Whose secrets its are: the models of one company share a key.
    public var account: String
    /// Whose model it is, as that company is called.
    public var provider: String
    public var title: String
    public var description: String
    public var icon: String
    public var kind: Kind
    public var state: String
    public var waiting: [String]
    public var error: String?
    public var provides: [String]
    public var needs: [Need]
    public var fields: [Field]
    /// The line it says of itself: a server how it is, the usage its counts.
    public var says: String?
    /// The few words of it there is room for on the island.
    public var brief: String?
    /// Whether what it is for can be had, when it says.
    public var ok: Bool?

    public init(_ row: Message, status: Message) {
        id = row["id"] as? String ?? ""
        name = row["name"] as? String ?? id
        account = row["account"] as? String ?? id
        provider = row["provider"] as? String ?? PluginRow.title(account)
        title = row["title"] as? String ?? PluginRow.title(name)
        description = row["description"] as? String ?? ""
        kind = (row["kind"] as? String).flatMap(Kind.init) ?? .other
        icon = row["icon"] as? String ?? (kind == .model ? "cpu" : kind == .feature ? "sparkles" : "puzzlepiece")
        state = row["state"] as? String ?? "off"
        waiting = row["waiting"] as? [String] ?? []
        error = row["error"] as? String
        provides = row["provides"] as? [String] ?? []
        needs = (row["needs"] as? [Message] ?? []).map {
            Need(capability: $0["capability"] as? String ?? "", from: $0["from"] as? String, could: $0["could"] as? [String] ?? [])
        }
        let said = status[name] as? Message
        says = said?["says"] as? String
        brief = said?["brief"] as? String
        ok = said?["ok"] as? Bool
        let choices = row["choices"] as? [String: [String]] ?? [:]
        let config = row["config"] as? Message ?? [:]
        let labels = row["labels"] as? [String: String] ?? [:]
        let advanced = Set(row["advanced"] as? [String] ?? [])
        let label = { (key: String) in labels[key] ?? PluginRow.title(key) }
        // A secret comes first: it is what a model is connected with.
        fields = (row["secrets"] as? [String: String] ?? [:]).sorted(by: { $0.key < $1.key }).map { key, kept in
            Field(id: key, label: label(key), value: "", secret: true, kept: kept)
        }
        fields += (row["fields"] as? [String] ?? config.keys.sorted()).map { key in
            Field(id: key, label: label(key), value: (config[key] as? String) ?? config[key].map { "\($0)" } ?? "",
                  choices: choices[key] ?? [], advanced: advanced.contains(key))
        }
    }

    public var isOn: Bool { state != "off" }

    /// How it is, in a light: green when it does what it is for, amber when it is on and cannot, none when off.
    var light: Color? {
        guard isOn else { return nil }
        if state == "failed" || state == "waiting" || ok == false { return .orange }
        return .green
    }

    /// How it is, in a word or two.
    var standing: String {
        switch state {
        case "off": return "Off"
        case "failed": return "Failed"
        case "waiting": return "Needs a model"
        default: return ok == false ? "Not ready" : "Ready"
        }
    }

    static func title(_ key: String) -> String {
        key.replacingOccurrences(of: "-", with: " ").capitalized
    }

    /// A capability, as a person would call it.
    static func ability(_ capability: String) -> String {
        ["realtime": "Voice conversation", "live": "Voice and sight", "transcribe": "Speech to text", "vision": "Sight", "speak": "Text to speech", "chat": "Language"][capability]
            ?? title(capability)
    }
}

@Observable
public final class HomeModel {
    public var plugins: [PluginRow] = []
    /// Why the kernel is not running, when it is not.
    public var trouble: String?
    public var permissions = Permissions()
    public var home = URL(fileURLWithPath: NSHomeDirectory())
    /// The page shown: "home", or a plugin's id.
    public var page = "home"
    /// The call, while there is one: Home says so too.
    public var call: Activity?
    public let levels: Levels
    public var send: (Message) -> Void = { _ in }
    public var secret: (String, String) -> Void = { _, _ in }
    public var talk: () -> Void = {}
    public var end: () -> Void = {}

    public init(levels: Levels = Levels()) {
        self.levels = levels
    }

    /// The key a call is opened with: the key of the first feature that has one.  (A model's key is a secret,
    /// and is not that.)
    public var key: String {
        plugins.lazy.compactMap { $0.fields.first { $0.id == "key" && !$0.secret }?.value }.first ?? "fn+t"
    }

    /// The providers: every company that has a model here, and its models.
    var providers: [Provider] {
        var order: [String] = []
        for row in rows(.model) where !order.contains(row.account) { order.append(row.account) }
        return order.map { account in Provider(id: account, models: rows(.model).filter { $0.account == account }) }
    }

    /// Where a plugin is shown: a model on its provider's page, anything else on its own.
    func page(of row: PluginRow) -> String { row.kind == .model ? "provider:\(row.account)" : row.id }

    /// The features that are on, each with the key that starts it and whether everything it needs is there.
    var features: [(row: PluginRow, key: String, ready: Bool)] {
        rows(.feature).filter(\.isOn).compactMap { row in
            guard let key = row.fields.first(where: { $0.id == "key" && !$0.secret })?.value else { return nil }
            let ready = row.state == "on" && row.needs.allSatisfy { need in self.row(need.from).map { $0.ok != false } ?? false }
            return (row, key, ready)
        }
    }

    /// The keys those features have: the ones the shell takes for them.
    public var keys: Set<String> { Set(features.map(\.key)) }

    func row(_ id: String?) -> PluginRow? { plugins.first { $0.id == id } }
    func rows(_ kind: PluginRow.Kind) -> [PluginRow] { plugins.filter { $0.kind == kind } }

    /// What stands between the owner and a call, in the order it is dealt with; nil when nothing does.
    enum Missing: Equatable { case trouble(String), permissions, model(String), notReady(String) }

    /// How things are: a headline, a line under it, and the two words of it the island has room for.
    var standing: (headline: String, line: String, short: String) {
        if let call { return (call.state == .live ? "Listening" : "Calling", call.label ?? "", call.label ?? "") }
        let from = rows(.feature).first(where: \.isOn)?.needs.first.flatMap { row($0.from) }
        switch missing {
        case .trouble(let trouble): return ("Something is wrong", trouble, trouble)
        case .permissions:
            return ("Let it hear you", "cesium-magic needs your microphone to hear you, and Accessibility for the key that starts a call.", "Allow the microphone")
        case .model: return ("Connect a model", "Talking needs a model that listens and answers. Choose one to connect.", "No model yet")
        case .notReady(let id): return ("Not ready", row(id)?.says ?? "The model is on, and cannot be reached.", row(id)?.says ?? "Not answering")
        case nil:
            return ("Ready when you are", "Press \(Keys.label(key)) anywhere and start talking. Press it again to stop.", from?.title ?? "")
        }
    }

    var missing: Missing? {
        if let trouble { return .trouble(trouble) }
        if !permissions.microphone || !permissions.accessibility { return .permissions }
        guard let feature = rows(.feature).first(where: \.isOn) ?? rows(.feature).first else { return nil }
        if let need = feature.needs.first(where: { $0.from == nil }) { return .model(feature.id) }
        if let model = feature.needs.compactMap({ row($0.from) }).first(where: { $0.ok == false }) { return .notReady(model.id) }
        return nil
    }
}

/// A company whose models some of the plugins are.
struct Provider: Identifiable, Equatable {
    var id: String
    var models: [PluginRow]

    var title: String { models.first?.provider ?? PluginRow.title(id) }
    var icon: String { models.count == 1 ? models[0].icon : "building.2" }
    /// Its secrets, each once: its models share them.
    var secrets: [PluginRow.Field] {
        var seen: [PluginRow.Field] = []
        for field in models.flatMap(\.fields) where field.secret && !seen.contains(where: { $0.id == field.id }) { seen.append(field) }
        return seen
    }
    private var inUse: [PluginRow] { models.filter(\.isOn) }
    /// Green when what is in use of it answers, amber when some of it does not, none when none of it is in use.
    var light: Color? { inUse.isEmpty ? nil : inUse.contains { $0.light == .orange } ? .orange : .green }
    var standing: String {
        if inUse.isEmpty { return secrets.contains { !$0.isSet } ? "Needs a key" : "Not in use" }
        return light == .green ? "Ready" : "Not ready"
    }
}

/// What macOS must allow, and whether it has.
public struct Permissions: Equatable {
    public var microphone = AVCaptureDevice.authorizationStatus(for: .audio) == .authorized
    public var accessibility = AXIsProcessTrusted()
    public var screen = CGPreflightScreenCaptureAccess()

    public init() {}

    public var all: Bool { microphone && accessibility && screen }

    static func open(_ pane: String) {
        NSWorkspace.shared.open(URL(string: "x-apple.systempreferences:com.apple.preference.security?\(pane)")!)
    }

    static func askAccessibility() {
        _ = AXIsProcessTrustedWithOptions([kAXTrustedCheckOptionPrompt.takeUnretainedValue() as String: true] as CFDictionary)
    }

    static func askMicrophone() {
        if AVCaptureDevice.authorizationStatus(for: .audio) == .notDetermined {
            AVCaptureDevice.requestAccess(for: .audio) { _ in }
        } else {
            open("Privacy_Microphone")
        }
    }

    static func askScreen() {
        if !CGRequestScreenCaptureAccess() { open("Privacy_ScreenCapture") }
    }
}

/// The corners.  The window has one, and every corner inside it follows from that: a pane set in from an edge
/// by some distance has the corner's radius less that distance, so that the two curves run side by side.
/// Nothing in the window picks a radius of its own.
enum Corner {
    static let window: CGFloat = 26
    /// A pane's distance from the window's edge, and a row's from its pane's.
    static let inset: CGFloat = 10
    static let pane = window - inset
    static let row = pane - 6
    /// The square a page's icon sits in: the same curve as a pane, at its own size.
    static let badge: CGFloat = 14

    static func shape(_ radius: CGFloat) -> RoundedRectangle {
        RoundedRectangle(cornerRadius: radius, style: .continuous)
    }
}

public struct HomeView: View {
    @Bindable var model: HomeModel
    public static let size = CGSize(width: 880, height: 600)
    /// The smallest it is any use at.
    public static let least = CGSize(width: 760, height: 520)

    public init(model: HomeModel) {
        self.model = model
    }

    public var body: some View {
        HStack(spacing: 0) {
            Sidebar(model: model)
                .frame(width: 216)
                .padding(.leading, Corner.inset)
                .padding(.vertical, Corner.inset)
            Group {
                if let provider = model.providers.first(where: { "provider:\($0.id)" == model.page }) {
                    ProviderPage(provider: provider, model: model).id(provider.id)
                } else if let row = model.row(model.page) {
                    PluginPage(row: row, model: model).id(row.id)
                } else {
                    Overview(model: model)
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .transition(.opacity)
        }
        .frame(minWidth: HomeView.least.width, maxWidth: .infinity, minHeight: HomeView.least.height, maxHeight: .infinity)
        // The window is one pane of glass over whatever is behind it.  Its shape is the window's own, which
        // the system cuts: the glass runs to the edges and has no corner to disagree with it.
        .background { Rectangle().fill(.clear).glassEffect(.regular, in: Rectangle()).gesture(WindowDragGesture()) }
        .ignoresSafeArea()
        .animation(.smooth(duration: 0.25), value: model.page)
    }
}

// MARK: the sidebar

struct Sidebar: View {
    @Bindable var model: HomeModel

    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            // The window's own buttons sit in this pane's corner; the list begins under them.
            Color.clear.frame(height: 34)
            Item(id: "home", title: "Home", icon: "house.fill", light: nil, page: $model.page)
            section("Features", model.rows(.feature))
            providers
            section("More", model.rows(.other))
            Spacer(minLength: 0)
            Button {
                NSWorkspace.shared.open(model.home.appendingPathComponent("plugins"))
            } label: {
                Label("Add a Plugin", systemImage: "plus").font(.system(size: 12, weight: .medium))
                    .foregroundStyle(.secondary)
                    .padding(.horizontal, 10).frame(height: 32)
            }
            .buttonStyle(.plain)
            .focusable(false)
            .help("A plugin is a file. One put in this folder is listed here, off, until you turn it on.")
        }
        .padding(6)
        .frame(maxHeight: .infinity, alignment: .top)
        .glassEffect(.regular, in: Corner.shape(Corner.pane))
    }

    @ViewBuilder
    private var providers: some View {
        Text("Providers").font(.system(size: 11, weight: .semibold)).foregroundStyle(.tertiary)
            .padding(.horizontal, 10).padding(.top, 16).padding(.bottom, 4)
        ForEach(model.providers) { provider in
            Item(id: "provider:\(provider.id)", title: provider.title, icon: provider.icon, light: provider.light, page: $model.page)
        }
    }

    @ViewBuilder
    private func section(_ title: String, _ rows: [PluginRow]) -> some View {
        if !rows.isEmpty {
            Text(title).font(.system(size: 11, weight: .semibold)).foregroundStyle(.tertiary)
                .padding(.horizontal, 10).padding(.top, 16).padding(.bottom, 4)
            ForEach(rows) { row in
                Item(id: row.id, title: row.title, icon: row.icon, light: row.light, page: $model.page)
                    .opacity(row.isOn ? 1 : 0.55)
            }
        }
    }

    struct Item: View {
        let id: String
        let title: String
        let icon: String
        let light: Color?
        @Binding var page: String
        @State private var hovered = false

        var body: some View {
            Button { page = id } label: {
                HStack(spacing: 9) {
                    Image(systemName: icon).font(.system(size: 13, weight: .medium)).frame(width: 20)
                        .foregroundStyle(page == id ? .primary : .secondary)
                    Text(title).font(.system(size: 13, weight: page == id ? .semibold : .regular))
                    Spacer(minLength: 0)
                    if let light { Circle().fill(light).frame(width: 6, height: 6) }
                }
                .padding(.horizontal, 10)
                .frame(height: 32)
                .background(Corner.shape(Corner.row).fill(.primary.opacity(page == id ? 0.1 : hovered ? 0.05 : 0)))
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .focusable(false)  // the pointer chooses a page; the keyboard is for the fields
            .onHover { hovered = $0 }
        }
    }
}

// MARK: the overview

/// Home: whether it is ready, and the one thing to do about it.
struct Overview: View {
    @Bindable var model: HomeModel

    var body: some View {
        VStack(spacing: 0) {
            Spacer(minLength: 0)
            Orb(level: { model.call == nil ? 0 : max(model.levels.voice, model.levels.mic * 0.6) })
                .frame(width: 148, height: 148)
                .padding(.bottom, 26)
            Text(headline).font(.system(size: 30, weight: .semibold, design: .rounded))
                .contentTransition(.opacity)
            Text(line).font(.system(size: 14)).foregroundStyle(.secondary)
                .multilineTextAlignment(.center).frame(maxWidth: 420)
                .padding(.top, 6)
            action.padding(.top, 22)
            Spacer(minLength: 0)
            Ledger(model: model).padding(.horizontal, 24).padding(.bottom, 24)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .animation(.smooth(duration: 0.3), value: model.missing)
        .animation(.smooth(duration: 0.3), value: model.call?.state)
    }

    private var headline: String { model.standing.headline }
    private var line: String { model.standing.line }

    @ViewBuilder
    private var action: some View {
        if model.call != nil {
            Button(action: model.end) { Label("End", systemImage: "phone.down.fill").frame(minWidth: 92) }
                .buttonStyle(.glass).controlSize(.extraLarge)
        } else {
            switch model.missing {
            case .trouble:
                EmptyView()
            case .permissions:
                HStack(spacing: 10) {
                    if !model.permissions.microphone {
                        Button("Allow Microphone", action: Permissions.askMicrophone).buttonStyle(.glassProminent)
                    }
                    if !model.permissions.accessibility {
                        Button("Allow Accessibility", action: Permissions.askAccessibility).buttonStyle(.glassProminent)
                    }
                }
                .controlSize(.extraLarge)
            case .model(let id), .notReady(let id):
                Button { model.page = model.row(id).map(model.page(of:)) ?? id } label: { Text("Set It Up").frame(minWidth: 92) }
                    .buttonStyle(.glassProminent).controlSize(.extraLarge)
            case nil:
                Button(action: model.talk) { Label("Talk", systemImage: "waveform").frame(minWidth: 92) }
                    .buttonStyle(.glassProminent).controlSize(.extraLarge)
            }
        }
    }
}

/// Under the overview: each feature and the model it runs on, and what the app counts.
struct Ledger: View {
    @Bindable var model: HomeModel

    var body: some View {
        GlassEffectContainer(spacing: 10) {
            HStack(alignment: .top, spacing: 10) {
                ForEach(model.rows(.feature).filter(\.isOn)) { feature in
                    let from = model.row(feature.needs.first?.from)
                    tile(feature.title, from.map { "on \($0.title)" } ?? "No model yet", feature.icon, light: from?.light ?? .orange) {
                        model.page = feature.id
                    }
                }
                if !model.permissions.screen {
                    tile("Screen", "Not shown to it yet", "eye.slash", light: nil, action: Permissions.askScreen)
                }
                ForEach(model.rows(.other).filter { $0.isOn && $0.says != nil }) { other in
                    // The first thing it says: there is room for one.
                    tile(other.title, other.says?.components(separatedBy: " · ").first ?? "", other.icon, light: nil) { model.page = other.id }
                }
            }
        }
    }

    private func tile(_ title: String, _ line: String, _ icon: String, light: Color?, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            HStack(spacing: 10) {
                Image(systemName: icon).font(.system(size: 14, weight: .medium)).foregroundStyle(.secondary).frame(width: 22)
                VStack(alignment: .leading, spacing: 1) {
                    HStack(spacing: 6) {
                        Text(title).font(.system(size: 13, weight: .semibold))
                        if let light { Circle().fill(light).frame(width: 6, height: 6) }
                    }
                    Text(line).font(.system(size: 11)).foregroundStyle(.secondary).lineLimit(1).truncationMode(.middle)
                }
                Spacer(minLength: 0)
            }
            .padding(.horizontal, 14)
            .frame(maxWidth: .infinity, minHeight: 54, alignment: .leading)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .focusable(false)
        .glassEffect(.regular.interactive(), in: Corner.shape(Corner.pane))
    }
}

/// The app's mark, alive: colour turning slowly inside a glass bead, swelling with a voice.
struct Orb: View {
    var level: () -> Float = { 0 }
    /// A fixed moment, for a picture of it.
    var still: Double?
    @State private var smooth = Bars<Color>.Smooth()

    var body: some View {
        TimelineView(.animation(minimumInterval: 1 / 60, paused: still != nil)) { timeline in
            let t = still ?? timeline.date.timeIntervalSinceReferenceDate
            let loud = CGFloat(smooth.step(level()))
            GeometryReader { box in
                let d = min(box.size.width, box.size.height)
                ZStack {
                    Circle().fill(Color(red: 0.06, green: 0.05, blue: 0.12))
                    ForEach(Array(Aura.colors.enumerated()), id: \.offset) { index, color in
                        let turn = t * (0.35 + 0.07 * Double(index)) + Double(index) * 1.26
                        Circle().fill(color)
                            .frame(width: d * 0.62, height: d * 0.62)
                            .offset(x: cos(turn) * d * (0.2 + 0.06 * loud), y: sin(turn * 1.3) * d * (0.2 + 0.06 * loud))
                            .blur(radius: d * 0.16)
                            .opacity(0.9)
                    }
                    // The light on the bead: a soft highlight above, a rim all round.
                    Ellipse().fill(.white.opacity(0.38))
                        .frame(width: d * 0.5, height: d * 0.28).offset(y: -d * 0.27).blur(radius: d * 0.09)
                    Circle().strokeBorder(
                        LinearGradient(colors: [.white.opacity(0.7), .white.opacity(0.05), .white.opacity(0.25)], startPoint: .top, endPoint: .bottom),
                        lineWidth: max(1, d * 0.012))
                }
                .clipShape(Circle())
                .scaleEffect(1 + 0.07 * loud + 0.012 * sin(t * 1.6))
                .shadow(color: Aura.colors[2].opacity(0.35 + 0.3 * loud), radius: d * 0.18, y: d * 0.06)
            }
        }
    }
}

// MARK: a provider's page

/// A provider: a company whose models these are.  Its key is given once, here; under it, each of its models,
/// what the model is for, who is using it, and what of it can be set.  Nothing here turns a model on or off:
/// a model runs when a feature has an ability from it, which is chosen on the feature's page.
struct ProviderPage: View {
    let provider: Provider
    @Bindable var model: HomeModel

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                header
                if !provider.secrets.isEmpty {
                    Card(title: "Account") {
                        VStack(spacing: 12) {
                            ForEach(provider.secrets) { field in
                                FieldRow(field: field) { model.secret("\(provider.id).\(field.id)", $0) }
                            }
                            if provider.models.count > 1 {
                                Divider().opacity(0.4)
                                Text("One key for all of \(provider.title)'s models. It is kept in your keychain.")
                                    .font(.footnote).foregroundStyle(.secondary).frame(maxWidth: .infinity, alignment: .leading)
                            }
                        }
                    }
                }
                VStack(alignment: .leading, spacing: 8) {
                    Text(provider.models.count == 1 ? "Model" : "Models").font(.system(size: 11, weight: .semibold))
                        .foregroundStyle(.tertiary).padding(.leading, 6)
                    GlassEffectContainer(spacing: 10) {
                        VStack(spacing: 10) {
                            ForEach(provider.models) { row in ModelCard(row: row, model: model) }
                        }
                    }
                }
            }
            .padding(.horizontal, 24)
            .padding(.top, 34)
            .padding(.bottom, 24)
        }
        .scrollIndicators(.never)
    }

    private var header: some View {
        HStack(alignment: .center, spacing: 16) {
            Image(systemName: provider.icon).font(.system(size: 22, weight: .medium))
                .frame(width: 56, height: 56)
                .glassEffect(.regular, in: Corner.shape(Corner.badge))
            VStack(alignment: .leading, spacing: 4) {
                HStack(spacing: 10) {
                    Text(provider.title).font(.system(size: 26, weight: .semibold, design: .rounded))
                    HStack(spacing: 5) {
                        if let light = provider.light { Circle().fill(light).frame(width: 6, height: 6) }
                        Text(provider.standing).font(.system(size: 11, weight: .medium))
                    }
                    .foregroundStyle(.secondary)
                    .padding(.horizontal, 8).padding(.vertical, 3)
                    .background(Capsule().fill(.primary.opacity(0.07)))
                }
                Text(provider.models.count == 1 ? "One model" : "\(provider.models.count) models")
                    .font(.system(size: 13)).foregroundStyle(.secondary)
            }
            Spacer(minLength: 0)
        }
    }
}

/// What a plugin needs, and the model each is had from: a feature's models, or the models a model is a row of.
struct Needs: View {
    let row: PluginRow
    @Bindable var model: HomeModel

    var body: some View {
        VStack(spacing: 14) {
            ForEach(row.needs, id: \.capability) { need in
                let from = model.row(need.from)
                VStack(alignment: .leading, spacing: 8) {
                    HStack {
                        Text(PluginRow.ability(need.capability))
                        Spacer(minLength: 0)
                        if need.could.isEmpty {
                            Text("No model provides it").foregroundStyle(.secondary)
                        } else {
                            Picker("", selection: Binding(
                                get: { need.from ?? "" },
                                set: { model.send(["op": "choose", "capability": need.capability, "id": $0]) }
                            )) {
                                if need.from == nil { Text("Choose").tag("") }
                                ForEach(need.could, id: \.self) { id in
                                    Text(model.row(id).map { $0.provider == $0.title ? $0.title : "\($0.title) · \($0.provider)" } ?? id).tag(id)
                                }
                            }
                            .labelsHidden().fixedSize()
                        }
                    }
                    if let from {
                        Button { model.page = model.page(of: from) } label: {
                            HStack(spacing: 6) {
                                Circle().fill(from.light ?? .gray).frame(width: 6, height: 6)
                                Text(from.says ?? from.standing).lineLimit(1).truncationMode(.middle)
                                Image(systemName: "chevron.right").font(.system(size: 9, weight: .semibold))
                            }
                            .font(.footnote).foregroundStyle(.secondary)
                        }
                        .buttonStyle(.plain)
                    }
                }
            }
        }
    }
}

/// One model of a provider's: what it is for, who has it in use, and what of it can be set.
struct ModelCard: View {
    let row: PluginRow
    @Bindable var model: HomeModel
    @State private var unfolded = false

    var body: some View {
        // Who has something from it: a feature, or a model that is a row of others.
        let users = model.plugins.filter { user in user.isOn && user.needs.contains { $0.from == row.id } }
        VStack(alignment: .leading, spacing: 12) {
            HStack(alignment: .firstTextBaseline, spacing: 8) {
                Image(systemName: row.icon).font(.system(size: 13, weight: .medium)).foregroundStyle(.secondary).frame(width: 20)
                Text(row.title).font(.system(size: 15, weight: .semibold))
                ForEach(row.provides, id: \.self) { capability in
                    Text(PluginRow.ability(capability)).font(.system(size: 11, weight: .medium)).foregroundStyle(.secondary)
                        .padding(.horizontal, 7).padding(.vertical, 2)
                        .background(Capsule().fill(.primary.opacity(0.07)))
                }
                Spacer(minLength: 0)
                HStack(spacing: 5) {
                    if !users.isEmpty, let light = row.light { Circle().fill(light).frame(width: 6, height: 6) }
                    Text(users.isEmpty ? "Not in use" : "Used by " + users.map(\.title).joined(separator: ", "))
                        .font(.system(size: 11)).foregroundStyle(.secondary)
                }
            }
            Text(row.error ?? (users.isEmpty ? row.description : row.says ?? row.description))
                .font(.footnote).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            let plain = row.fields.filter { !$0.secret && !$0.advanced }
            let advanced = row.fields.filter { !$0.secret && $0.advanced }
            if !row.needs.isEmpty {
                Divider().opacity(0.4)
                Needs(row: row, model: model).font(.body).foregroundStyle(.primary)
            }
            if !plain.isEmpty {
                Divider().opacity(0.4)
                VStack(spacing: 12) { ForEach(plain) { field in self.field(field) } }
            }
            if !advanced.isEmpty {
                DisclosureGroup("Advanced", isExpanded: $unfolded) {
                    VStack(spacing: 12) { ForEach(advanced) { field in self.field(field) } }.padding(.top, 12)
                }
                .font(.footnote).foregroundStyle(.secondary)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(16)
        .glassEffect(.regular, in: Corner.shape(Corner.pane))
    }

    private func field(_ field: PluginRow.Field) -> some View {
        FieldRow(field: field) { model.send(["op": "configure", "id": row.id, "config": [field.id: $0]]) }
            .font(.body).foregroundStyle(.primary)
    }
}

// MARK: a plugin's page

struct PluginPage: View {
    let row: PluginRow
    @Bindable var model: HomeModel
    @State private var unfolded = false

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                header
                if let error = row.error {
                    Card { Label(error, systemImage: "exclamationmark.triangle").foregroundStyle(.secondary) }
                }
                if row.isOn {
                    if !row.needs.isEmpty { models }
                    if !row.fields.isEmpty { options }
                }
            }
            .padding(.horizontal, 24)
            .padding(.top, 34)
            .padding(.bottom, 24)
        }
        .scrollIndicators(.never)
    }

    private var header: some View {
        HStack(alignment: .center, spacing: 16) {
            Image(systemName: row.icon).font(.system(size: 22, weight: .medium))
                .frame(width: 56, height: 56)
                .glassEffect(.regular, in: Corner.shape(Corner.badge))
            VStack(alignment: .leading, spacing: 4) {
                HStack(spacing: 10) {
                    Text(row.title).font(.system(size: 26, weight: .semibold, design: .rounded))
                    Standing(row: row)
                }
                Text(row.description).font(.system(size: 13)).foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            Spacer(minLength: 12)
            Toggle("", isOn: Binding(get: { row.isOn }, set: turn)).toggleStyle(.switch).labelsHidden().controlSize(.large)
        }
    }

    private func turn(_ on: Bool) {
        model.send(["op": "enable", "id": row.id, "on": on])
    }

    /// A feature: what it needs, and the model each is had from.
    private var models: some View {
        Card(title: row.needs.count == 1 ? "Model" : "Models") { Needs(row: row, model: model) }
    }

    private var options: some View {
        Card(title: "Options") {
            VStack(spacing: 12) {
                ForEach(row.fields.filter { !$0.advanced }) { field in self.field(field) }
                let advanced = row.fields.filter(\.advanced)
                if !advanced.isEmpty {
                    DisclosureGroup("Advanced", isExpanded: $unfolded) {
                        VStack(spacing: 12) { ForEach(advanced) { field in self.field(field) } }.padding(.top, 12)
                    }
                    .font(.footnote).foregroundStyle(.secondary)
                }
                if let says = row.says, row.kind != .feature {
                    Divider().opacity(0.4)
                    Text(says).font(.footnote).foregroundStyle(.secondary).frame(maxWidth: .infinity, alignment: .leading)
                }
            }
        }
    }

    private func field(_ field: PluginRow.Field) -> some View {
        FieldRow(field: field) { value in
            if field.secret {
                model.secret("\(row.account).\(field.id)", value)
            } else {
                model.send(["op": "configure", "id": row.id, "config": [field.id: value]])
            }
        }
        .font(.body).foregroundStyle(.primary)
    }
}

/// How a plugin is, as a small label beside its name.
struct Standing: View {
    let row: PluginRow

    var body: some View {
        HStack(spacing: 5) {
            if let light = row.light { Circle().fill(light).frame(width: 6, height: 6) }
            Text(row.standing).font(.system(size: 11, weight: .medium))
        }
        .foregroundStyle(.secondary)
        .padding(.horizontal, 8).padding(.vertical, 3)
        .background(Capsule().fill(.primary.opacity(0.07)))
    }
}

/// A pane of glass, with a word over it for what is on it.
struct Card<Content: View>: View {
    var title: String?
    @ViewBuilder var content: Content

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            if let title {
                Text(title).font(.system(size: 11, weight: .semibold)).foregroundStyle(.tertiary).padding(.leading, 6)
            }
            content
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(16)
                .glassEffect(.regular, in: Corner.shape(Corner.pane))
        }
    }
}

/// One field of a plugin's config.  Nothing is kept until Save is pressed (or Return), and what is kept says so:
/// a secret shows the end of itself and a button to change it, and a field that was just saved shows a tick.
struct FieldRow: View {
    let field: PluginRow.Field
    let commit: (String) -> Void

    @State private var text = ""
    @State private var editing = false
    @State private var saved = false
    @FocusState private var focused: Bool

    private var dirty: Bool { field.secret ? !text.isEmpty : text != field.value }

    var body: some View {
        HStack(spacing: 10) {
            Text(field.label).foregroundStyle(.secondary)
            Spacer(minLength: 0)
            if !field.choices.isEmpty {
                Picker("", selection: Binding(get: { field.value }, set: commit)) {
                    ForEach(field.choices, id: \.self) { Text(field.id == "key" ? Keys.label($0) : PluginRow.title($0)).tag($0) }
                }
                .labelsHidden().fixedSize()
            } else if field.secret, field.isSet, !editing {
                // Kept: the end of it, enough to tell which it is.
                Text("••••••••" + field.kept).font(.body.monospaced()).foregroundStyle(.secondary)
                if saved { tick }
                Button("Edit") {
                    text = ""
                    editing = true
                    focused = true
                }
                .buttonStyle(.glass).controlSize(.small)
            } else {
                Group {
                    if field.secret {
                        SecureField("", text: $text, prompt: Text("Paste it here"))
                    } else {
                        TextField("", text: $text, prompt: Text("Default"))
                    }
                }
                .textFieldStyle(.plain)
                .multilineTextAlignment(.trailing)
                .focused($focused)
                .onSubmit(save)
                if saved, !dirty { tick }
                if dirty {
                    Button("Save", action: save).buttonStyle(.glassProminent).controlSize(.small)
                }
                if editing || (dirty && !field.secret) {
                    Button("Cancel") {
                        text = field.secret ? "" : field.value
                        editing = false
                    }
                    .buttonStyle(.glass).controlSize(.small)
                }
            }
        }
        .frame(minHeight: 24)
        .onAppear { text = field.value }
        .onChange(of: field.value) { _, value in if !focused { text = value } }
        .animation(.smooth(duration: 0.2), value: dirty)
        .animation(.smooth(duration: 0.2), value: saved)
    }

    private var tick: some View {
        Image(systemName: "checkmark.circle.fill").foregroundStyle(.green).transition(.scale.combined(with: .opacity))
    }

    private func save() {
        guard dirty else { return }
        commit(text)
        if field.secret { text = "" }
        editing = false
        focused = false
        saved = true
        DispatchQueue.main.asyncAfter(deadline: .now() + 2) { saved = false }
    }
}
