import AppKit
import SwiftUI

// The island: what is going on now, said from the notch.  It shows a call for as long as the call lasts and
// nothing the rest of the time; it has no settings and no menu.

/// Something going on, as the kernel says it (`activity` on the wire).
public struct Activity: Equatable {
    public enum State: String { case connecting, live, ended }
    public var id: Int
    public var state: State
    public var reason: String?
    public var label: String?
    public var sees: Bool
    /// It has heard a question out and has not begun to answer: its side of the island says it is thinking.
    public var thinking: Bool
    /// When it went live, for the time it shows.
    public var since: Date?

    public init(id: Int, state: State, reason: String? = nil, label: String? = nil, sees: Bool = false, thinking: Bool = false, since: Date? = nil) {
        self.id = id
        self.state = state
        self.reason = reason
        self.label = label
        self.sees = sees
        self.thinking = thinking
        self.since = since
    }
}

@Observable
public final class IslandModel {
    /// The call, while there is one.
    public var activity: Activity?
    /// A line to say and take back: why a call ended, or could not begin.
    public var message: String?
    /// The pointer is on the island: it swells to say it has been found.
    public var swollen = false
    /// The pointer stayed: the island is open.
    public var open = false
    /// How things are, as the island says it between calls.
    public var glance = Glance()
    /// The notch this island hangs from, in points; no width where the display has none.
    public var notch = CGSize(width: 0, height: 28)
    public let levels: Levels
    public var end: () -> Void = {}
    /// A feature's key, pressed with the pointer.
    public var press: (String) -> Void = { _ in }
    public var settings: () -> Void = {}

    private var forgetting: DispatchWorkItem?

    public init(levels: Levels) {
        self.levels = levels
    }

    /// What the kernel said of an activity.
    public func tell(_ told: Activity) {
        if told.state == .ended {
            if activity?.id == told.id || activity == nil { activity = nil }
            if let reason = told.reason { say(reason) }
            return
        }
        var next = told
        next.since = told.state == .live ? (activity?.id == told.id ? activity?.since : nil) ?? Date() : nil
        activity = next
        message = nil
    }

    func say(_ line: String) {
        message = line
        forgetting?.cancel()
        let forget = DispatchWorkItem { [weak self] in self?.message = nil }
        forgetting = forget
        DispatchQueue.main.asyncAfter(deadline: .now() + 3.5, execute: forget)
    }

    /// `home` is the island open with no call on it; `open` is a call, looked at.
    enum Phase: Equatable { case idle, home, connecting, live, open, message }

    var phase: Phase {
        if message != nil { return .message }
        guard let activity else { return open ? .home : .idle }
        if open { return .open }
        return activity.state == .connecting ? .connecting : .live
    }

    /// The island's size in each phase.  Its wings are the same either side of the notch, so that the notch
    /// stays in the middle of it.
    var size: CGSize {
        let wing: CGFloat = 46
        let base = max(notch.width, 120)
        switch phase {
        case .idle: return CGSize(width: base, height: notch.height)
        case .connecting, .live: return CGSize(width: base + 2 * wing, height: notch.height)
        case .home: return CGSize(width: max(base + 2 * wing, 372), height: notch.height + 82 + 46 * CGFloat(max(1, glance.actions.count)))
        case .open: return CGSize(width: max(base + 2 * wing, 340), height: notch.height + 62)
        case .message: return CGSize(width: max(base + 2 * wing, 340), height: notch.height + 34)
        }
    }
}

/// The colors of the one thing here that has any: the model's voice.
enum Aura {
    static let colors: [Color] = [
        Color(red: 1.00, green: 0.60, blue: 0.36),
        Color(red: 1.00, green: 0.42, blue: 0.56),
        Color(red: 0.74, green: 0.51, blue: 0.95),
        Color(red: 0.42, green: 0.62, blue: 1.00),
        Color(red: 0.55, green: 0.86, blue: 0.98),
    ]
    static var linear: LinearGradient {
        LinearGradient(colors: colors, startPoint: .leading, endPoint: .trailing)
    }
    static func angular(_ angle: Angle) -> AngularGradient {
        AngularGradient(colors: colors + [colors[0]], center: .center, angle: angle)
    }
}

/// The notch's own outline, grown: square shoulders that curve out into the screen's edge, round below.
struct NotchShape: Shape {
    var shoulder: CGFloat = 6
    var corner: CGFloat

    var animatableData: CGFloat {
        get { corner }
        set { corner = newValue }
    }

    func path(in rect: CGRect) -> Path {
        let s = shoulder
        let r = min(corner, (rect.height - s) / 1, (rect.width - 2 * s) / 2)
        var path = Path()
        path.move(to: CGPoint(x: rect.minX, y: rect.minY))
        path.addQuadCurve(to: CGPoint(x: rect.minX + s, y: rect.minY + s), control: CGPoint(x: rect.minX + s, y: rect.minY))
        path.addLine(to: CGPoint(x: rect.minX + s, y: rect.maxY - r))
        path.addQuadCurve(to: CGPoint(x: rect.minX + s + r, y: rect.maxY), control: CGPoint(x: rect.minX + s, y: rect.maxY))
        path.addLine(to: CGPoint(x: rect.maxX - s - r, y: rect.maxY))
        path.addQuadCurve(to: CGPoint(x: rect.maxX - s, y: rect.maxY - r), control: CGPoint(x: rect.maxX - s, y: rect.maxY))
        path.addLine(to: CGPoint(x: rect.maxX - s, y: rect.minY + s))
        path.addQuadCurve(to: CGPoint(x: rect.maxX, y: rect.minY), control: CGPoint(x: rect.maxX - s, y: rect.minY))
        path.closeSubpath()
        return path
    }
}

/// A voice, as a few bars: how loud it is now, each bar a little out of step with the next so that the
/// whole reads as sound and not as a meter.
struct Bars<Fill: ShapeStyle>: View {
    let level: () -> Float
    let fill: Fill
    /// Whether an answer is owed: with no voice to show, the bars rise one after another, as something
    /// that is on its way.
    var waiting: () -> Bool = { false }
    /// A fixed moment, for a picture of it; nil follows the clock.
    var still: Double?

    @State private var smooth = Smooth()

    var body: some View {
        TimelineView(.animation(minimumInterval: 1 / 60, paused: still != nil)) { timeline in
            let t = still ?? timeline.date.timeIntervalSinceReferenceDate
            let loud = CGFloat(smooth.step(level()))
            HStack(spacing: 2.5) {
                ForEach(0..<5, id: \.self) { bar in
                    let sway = 0.55 + 0.45 * sin(t * (5.2 + Double(bar) * 1.3) + Double(bar) * 1.7)
                    let shape: [CGFloat] = [0.55, 0.85, 1, 0.8, 0.5]
                    let ripple = waiting() ? CGFloat(pow(0.5 + 0.5 * sin(t * 5.5 - Double(bar) * 0.95), 3)) : 0
                    Capsule().fill(fill).frame(width: 3, height: 3 + max(13 * loud * shape[bar] * CGFloat(sway), 8 * ripple))
                }
            }
            .frame(width: 26, height: 16)
        }
    }

    /// A level that rises at once and falls slowly, as a voice seems to.
    final class Smooth {
        private var value: Float = 0
        func step(_ target: Float) -> Float {
            value = target > value ? target : value * 0.86 + target * 0.14
            return value
        }
    }
}

public struct IslandView: View {
    let model: IslandModel
    /// A fixed moment, for a picture of it.
    var still: Double?

    public init(model: IslandModel, still: Double? = nil) {
        self.model = model
        self.still = still
    }

    public var body: some View {
        let phase = model.phase
        let size = model.size
        ZStack(alignment: .top) {
            NotchShape(corner: phase == .open || phase == .home || phase == .message ? 22 : 10)
                .fill(.black)
            // The row beside the notch: your voice on its left, the model's on its right.
            HStack(spacing: 0) {
                HStack(spacing: 6) {
                    if model.activity?.sees == true {
                        Image(systemName: "eye.fill").font(.system(size: 9, weight: .semibold)).foregroundStyle(.white.opacity(0.55))
                            .transition(.opacity.combined(with: .scale(scale: 0.6)))
                    }
                    Bars(level: { model.levels.mic }, fill: Color.white.opacity(0.92), still: still)
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                Group {
                    if phase == .connecting {
                        Breath(still: still)
                    } else {
                        Bars(level: { model.levels.voice }, fill: Aura.linear, waiting: { model.activity?.thinking == true }, still: still)
                    }
                }
                .frame(maxWidth: .infinity, alignment: .trailing)
            }
            .padding(.horizontal, 18)
            .frame(height: model.notch.height)
            .opacity(model.activity == nil ? 0 : 1)

            if phase == .open, let activity = model.activity {
                Detail(activity: activity, end: model.end, still: still)
                    .padding(.top, model.notch.height + 4)
                    .transition(.opacity.combined(with: .scale(scale: 0.92, anchor: .top)))
            }
            if phase == .home {
                Home(glance: model.glance, press: model.press, settings: model.settings, still: still)
                    .padding(.top, model.notch.height + 8)
                    .transition(.opacity.combined(with: .scale(scale: 0.92, anchor: .top)))
            }
            if phase == .message, let message = model.message {
                Text(message)
                    .font(.system(size: 12, weight: .medium))
                    .foregroundStyle(.white.opacity(0.88))
                    .lineLimit(1).truncationMode(.middle)
                    .padding(.horizontal, 22)
                    .frame(height: 26)
                    .padding(.top, model.notch.height)
                    .transition(.opacity.combined(with: .offset(y: -6)))
            }
        }
        .frame(width: size.width, height: size.height)
        .clipShape(NotchShape(corner: 22))
        // Found by the pointer, it swells; it opens when the pointer stays.
        .scaleEffect(model.swollen && !model.open ? 1.07 : 1, anchor: .top)
        .shadow(color: .black.opacity(phase == .home || phase == .open ? 0.35 : 0), radius: 18, y: 8)
        .opacity(phase == .idle && model.notch.width == 0 && !model.swollen ? 0 : 1)  // no notch to hide in
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
        .animation(.spring(response: 0.3, dampingFraction: 0.55), value: model.swollen)
        .animation(.spring(response: 0.45, dampingFraction: 0.76), value: phase)
        .animation(.spring(response: 0.3, dampingFraction: 0.8), value: model.activity?.sees)
    }
}

/// Waiting to be picked up: one light, breathing.
struct Breath: View {
    var still: Double?

    var body: some View {
        TimelineView(.animation(minimumInterval: 1 / 60, paused: still != nil)) { timeline in
            let t = still ?? timeline.date.timeIntervalSinceReferenceDate
            let breath = 0.5 + 0.5 * sin(t * 2.6)
            Circle().fill(Aura.linear)
                .frame(width: 7, height: 7)
                .scaleEffect(0.75 + 0.35 * breath)
                .opacity(0.45 + 0.55 * breath)
                .frame(width: 26, height: 16, alignment: .trailing)
        }
    }
}

/// How things are, in the few words the island has room for.
public struct Glance: Equatable {
    /// Something to start from here: a feature that is ready, and the key that starts it.
    public struct Action: Equatable, Identifiable {
        public var id: String
        public var title: String
        public var icon: String
        public var key: String

        public init(id: String, title: String, icon: String, key: String) {
            (self.id, self.title, self.icon, self.key) = (id, title, icon, key)
        }
    }

    /// "Ready", or what is missing.
    public var headline = "Starting"
    /// The model a call would go to, or why there is none.
    public var detail = ""
    /// What was used today.
    public var brief: String?
    /// What can be started, the first of them the one that most often is.
    public var actions: [Action] = []

    public init() {}
}

/// The island with no call on it, looked at: the app's mark, alive; how things are; and what there is to start.
struct Home: View {
    let glance: Glance
    let press: (String) -> Void
    let settings: () -> Void
    var still: Double?

    var body: some View {
        VStack(spacing: 14) {
            HStack(spacing: 12) {
                Orb(still: still).frame(width: 40, height: 40)
                VStack(alignment: .leading, spacing: 2) {
                    Text(glance.headline).font(.system(size: 16, weight: .semibold, design: .rounded)).foregroundStyle(.white)
                    Text(glance.detail).font(.system(size: 12)).foregroundStyle(.white.opacity(0.55))
                        .lineLimit(1).truncationMode(.middle)
                }
                Spacer(minLength: 8)
                if let brief = glance.brief {
                    // What was used today: the number first, as a number.
                    let parts = brief.components(separatedBy: " · ")
                    VStack(alignment: .trailing, spacing: 2) {
                        Text(parts.first ?? "").font(.system(size: 13, weight: .semibold, design: .rounded).monospacedDigit())
                            .foregroundStyle(.white.opacity(0.9))
                        Text(parts.dropFirst().joined(separator: " · ")).font(.system(size: 11)).foregroundStyle(.white.opacity(0.45))
                    }
                }
                Button(action: settings) {
                    Image(systemName: "slider.horizontal.3")
                        .font(.system(size: 12, weight: .semibold))
                        .foregroundStyle(.white.opacity(0.9))
                        .frame(width: 30, height: 30)
                        .background(Circle().fill(.white.opacity(0.14)))
                }
                .help("Open cesium-magic")
            }
            VStack(spacing: 8) {
                if glance.actions.isEmpty {
                    start(title: "Set It Up", icon: "arrow.right", key: nil, first: true, action: settings)
                }
                ForEach(Array(glance.actions.enumerated()), id: \.element.id) { index, action in
                    start(title: action.title, icon: action.icon, key: action.key, first: index == 0) { press(action.key) }
                }
            }
        }
        .buttonStyle(Pressing())
        .padding(.horizontal, 20)
    }

    /// Something to start: its name, and the key that does the same, where the hand will learn it.  The first is
    /// the one in white.
    private func start(title: String, icon: String, key: String?, first: Bool, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            HStack(spacing: 8) {
                Image(systemName: icon).font(.system(size: 12, weight: .bold)).frame(width: 18)
                Text(title).font(.system(size: 14, weight: .semibold, design: .rounded))
                Spacer(minLength: 0)
                if let key {
                    Text(Keys.label(key)).font(.system(size: 11, weight: .semibold, design: .rounded))
                        .opacity(0.6)
                        .padding(.horizontal, 8).frame(height: 22)
                        .background(Capsule().fill((first ? Color.black : .white).opacity(0.1)))
                }
            }
            .foregroundStyle(first ? .black : .white)
            .padding(.leading, 14).padding(.trailing, 8)
            .frame(height: 38)
            .background(Capsule().fill(first ? Color.white : .white.opacity(0.14)))
        }
    }
}

/// A button on the island: it gives a little under the pointer, and has no look of the system's.
struct Pressing: ButtonStyle {
    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .scaleEffect(configuration.isPressed ? 0.94 : 1)
            .opacity(configuration.isPressed ? 0.8 : 1)
            .animation(.spring(response: 0.2, dampingFraction: 0.7), value: configuration.isPressed)
    }
}

/// The call, looked at: who is on the other side, for how long, and a way to end it with the pointer.
struct Detail: View {
    let activity: Activity
    let end: () -> Void
    var still: Double?

    var body: some View {
        HStack(alignment: .center, spacing: 12) {
            VStack(alignment: .leading, spacing: 3) {
                TimelineView(.periodic(from: .now, by: 1)) { timeline in
                    Text(Detail.clock(still ?? timeline.date.timeIntervalSince(activity.since ?? timeline.date)))
                        .font(.system(size: 20, weight: .medium, design: .rounded).monospacedDigit())
                        .foregroundStyle(.white)
                }
                Text(activity.label ?? "")
                    .font(.system(size: 11, weight: .regular))
                    .foregroundStyle(.white.opacity(0.5))
                    .lineLimit(1).truncationMode(.middle)
            }
            Spacer(minLength: 0)
            Button(action: end) {
                Image(systemName: "phone.down.fill")
                    .font(.system(size: 13, weight: .semibold))
                    .foregroundStyle(.white)
                    .frame(width: 34, height: 34)
                    .background(Circle().fill(.white.opacity(0.16)))
            }
            .buttonStyle(Pressing())
            .help("End the call")
        }
        .padding(.horizontal, 22)
        .frame(height: 52)
    }

    static func clock(_ seconds: Double) -> String {
        let whole = max(0, Int(seconds))
        return String(format: "%d:%02d", whole / 60, whole % 60)
    }
}

/// The island's window: a panel over the menu bar that never takes the keyboard, on every space, and lets
/// the pointer through wherever the island is not.
public final class IslandPanel: NSPanel {
    static let size = CGSize(width: 560, height: 200)
    private let model: IslandModel
    private var watching: Any?
    private var local: Any?
    private var staying: DispatchWorkItem?
    /// Seconds the pointer stays on the island before it opens.
    static let dwell = 0.4

    public init(model: IslandModel) {
        self.model = model
        super.init(contentRect: .zero, styleMask: [.borderless, .nonactivatingPanel], backing: .buffered, defer: false)
        isOpaque = false
        backgroundColor = .clear
        hasShadow = false
        level = NSWindow.Level(rawValue: Int(CGWindowLevelForKey(.mainMenuWindow)) + 2)
        collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary, .ignoresCycle]
        ignoresMouseEvents = true
        isMovable = false
        contentView = FirstClick(rootView: IslandView(model: model).ignoresSafeArea())
        place()
        NotificationCenter.default.addObserver(
            forName: NSApplication.didChangeScreenParametersNotification, object: nil, queue: .main
        ) { [weak self] _ in self?.place() }
        // The pointer over the island opens it; anywhere else it is not there to be clicked.
        let moved: (NSEvent) -> Void = { [weak self] _ in self?.point() }
        watching = NSEvent.addGlobalMonitorForEvents(matching: [.mouseMoved, .leftMouseDragged], handler: moved)
        local = NSEvent.addLocalMonitorForEvents(matching: [.mouseMoved, .leftMouseDragged]) { moved($0); return $0 }
        orderFrontRegardless()
    }

    public override var canBecomeKey: Bool { false }

    /// Hang from the top of the screen that has the notch, or of the main one.
    func place() {
        guard let screen = NSScreen.screens.first(where: { $0.safeAreaInsets.top > 0 }) ?? NSScreen.main else { return }
        let left = screen.auxiliaryTopLeftArea?.width ?? 0
        let right = screen.auxiliaryTopRightArea?.width ?? 0
        let notched = screen.safeAreaInsets.top > 0 && left > 0 && right > 0
        model.notch = notched
            ? CGSize(width: screen.frame.width - left - right, height: screen.safeAreaInsets.top)
            : CGSize(width: 0, height: max(24, screen.frame.maxY - screen.visibleFrame.maxY))
        let size = IslandPanel.size
        setFrame(CGRect(x: screen.frame.midX - size.width / 2, y: screen.frame.maxY - size.height, width: size.width, height: size.height), display: true)
    }

    /// The pointer moved.  On the island it swells at once, and opens if the pointer stays; off it, it shuts.
    private func point() {
        let island = model.size
        let rect = CGRect(x: frame.midX - island.width / 2, y: frame.maxY - island.height, width: island.width, height: island.height)
        let inside = model.message == nil && rect.insetBy(dx: -6, dy: -6).contains(NSEvent.mouseLocation)
        if ignoresMouseEvents == inside { ignoresMouseEvents = !inside }
        guard inside != model.swollen else { return }
        model.swollen = inside
        staying?.cancel()
        if inside {
            let stay = DispatchWorkItem { [weak self] in
                guard let self, self.model.swollen else { return }
                self.model.open = true
                NSHapticFeedbackManager.defaultPerformer.perform(.alignment, performanceTime: .now)
            }
            staying = stay
            DispatchQueue.main.asyncAfter(deadline: .now() + IslandPanel.dwell, execute: stay)
        } else {
            model.open = false
        }
    }
}

/// The island's content: a click on it is a click, though its window never has the keyboard.
final class FirstClick<Content: View>: NSHostingView<Content> {
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }
}
