import AppKit
import Sessions
import SwiftUI
import WebKit

/// What came of a job, shown: the animation Claude Code made of it, on a card that rises out of
/// the notch, with the session beside it to go on with.  Whoever draws it writes it here; the
/// window only plays it.
@MainActor
public final class Card: ObservableObject {
    public enum Drawn: Equatable, Sendable {
        case drawing
        case drawn(String)
        /// Nothing could be drawn: the card tells the job in words instead.
        case undrawn
    }

    @Published public var row: Row?
    @Published public var drawn = Drawn.drawing
    /// The card is out of the notch, or going back into it.
    @Published var out = false
    /// The notch it comes out of, as it is drawn when the card is asked for.
    @Published var from = CGSize.zero

    public init() {}
}

/// The window the card rises in: the whole screen, over everything but the notch, so that the card
/// comes out from under it.
@MainActor
public final class CardPane {
    private let card: Card
    private let reading: Reading
    /// Made once and kept: a window as large as the screen, and all that is in it, is too much to
    /// make in the frame the card is to start moving in.
    private var window: NSWindow?
    private var up = false

    public init(card: Card, reading: Reading) {
        self.card = card
        self.reading = reading
    }

    /// The card is out, or on its way out or back.
    public var visible: Bool { up }

    /// Tab is down, and may be held: the window is put up unseen, and what is in it laid out and
    /// drawn, the session's words, the page and the picture the card flies as, so that when Tab is
    /// held all there is left to do is for the card to move.
    public func ready(from: CGSize? = nil) {
        guard !up else { return }
        let window = made(from: from)
        window.alphaValue = 0
        window.ignoresMouseEvents = true
        window.orderFront(nil)
    }

    /// Tab came up before it was held: the card was not wanted.
    public func cancel() {
        guard !up else { return }
        window?.orderOut(nil)
    }

    /// The card comes out of something the size of `from` at the top of the screen: the notch as it
    /// is drawn when it is asked for, or the notch itself.
    public func show(from: CGSize? = nil) {
        guard !up else { return }
        let window = made(from: from)
        up = true
        window.alphaValue = 1
        window.ignoresMouseEvents = false
        NSApp.activate(ignoringOtherApps: true)
        window.makeKeyAndOrderFront(nil)
        card.out = true
        NSHapticFeedbackManager.defaultPerformer.perform(.levelChange, performanceTime: .now)
    }

    private func made(from: CGSize?) -> NSWindow {
        let screen = NSScreen.screens.first { $0.safeAreaInsets.top > 0 } ?? NSScreen.main ?? NSScreen.screens[0]
        card.from = from ?? Notch.notch(of: screen)
        if let window {
            if window.frame != screen.frame { window.setFrame(screen.frame, display: false) }
            return window
        }
        let window = Overlay(contentRect: screen.frame, styleMask: [.borderless], backing: .buffered, defer: false)
        window.isOpaque = false
        window.backgroundColor = .clear
        window.hasShadow = false
        // Under the notch's own panel, which is the notch: the card comes from behind it.
        window.level = .mainMenu + 2
        window.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .transient, .ignoresCycle]
        window.isReleasedWhenClosed = false
        window.contentView = NSHostingView(rootView: Unveiling(card: card, reading: reading) { [weak self] in self?.hide() })
        window.setFrame(screen.frame, display: false)
        self.window = window
        return window
    }

    /// The window as it is drawn this instant, but for the animation itself, which is drawn
    /// apart: a frame of a film of the card coming out.
    public func picture(scale: CGFloat = 1) -> CGImage? {
        guard let view = window?.contentView,
            let frame = NSBitmapImageRep(
                bitmapDataPlanes: nil, pixelsWide: Int(view.bounds.width * scale), pixelsHigh: Int(view.bounds.height * scale),
                bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)
        else { return nil }
        frame.size = view.bounds.size
        view.cacheDisplay(in: view.bounds, to: frame)
        return frame.cgImage
    }

    /// The card goes back into the notch, and the window after it.
    public func hide() {
        guard let window, card.out else { return }
        card.out = false
        Task {
            // The card, aside, comes back under the notch, and then pours into it.
            try? await Task.sleep(for: .seconds(0.9))
            guard !card.out else { return }
            window.orderOut(nil)
            up = false
        }
    }
}

/// A window with nothing to frame it that still takes the keyboard: the session is typed into.
private final class Overlay: NSWindow {
    override var canBecomeKey: Bool { true }
    override var canBecomeMain: Bool { true }
}

/// The card and the session, laid on a screen: the card as large as the screen lets it be, at its
/// own proportions; where it lands, right under the notch it comes out of; and where it goes to
/// make room for the session, the two of them centred together.
struct Spread: Equatable {
    let alone: CGRect
    let card: CGRect
    let talk: CGRect
    /// How much smaller than the page the card is drawn.
    let zoom: CGFloat

    static let gap: CGFloat = 16

    init(screen: CGSize) {
        let page = CGSize(width: 600, height: 680)
        // Half the card, the gap and the session, from the middle of the screen to its edge.
        zoom = min(1, (screen.height - 180) / page.height, (screen.width - 120 - Spread.gap) / (page.width + 420))
        let size = CGSize(width: (page.width * zoom).rounded(), height: (page.height * zoom).rounded())
        let talk = (420 * zoom).rounded()
        let top = ((screen.height - size.height) / 2 + 12).rounded()
        alone = CGRect(x: ((screen.width - size.width) / 2).rounded(), y: top, width: size.width, height: size.height)
        card = CGRect(x: ((screen.width - size.width - Spread.gap - talk) / 2).rounded(), y: top, width: size.width, height: size.height)
        self.talk = CGRect(x: card.maxX + Spread.gap, y: top, width: talk, height: size.height)
    }
}

/// The card coming out of the notch as a window comes out of the Dock: its sides bend into a
/// funnel whose neck is the notch, it pours down through it, and straightens where it lands.  The
/// session eases out beside it.  Going back, what is on the card at that moment pours back up.
struct Unveiling: View {
    @ObservedObject var card: Card
    @ObservedObject var reading: Reading
    let close: () -> Void

    /// How far out of the notch the card is, 0 in it and 1 landed; whether it is in flight, drawn
    /// as a picture of itself; and that picture.  The picture of a card with nothing on it yet is
    /// drawn before it is wanted, and kept.
    @State private var out = 0.0
    @State private var flying = true
    @State private var still: Image?
    @State private var blank: Image?
    /// The screen behind it is blurred, from when the card starts out until it is back.
    @State private var veiled = false
    /// What is on the card is shown, live; and the card has moved aside for the session.
    @State private var shown = false
    @State private var landed = false
    @State private var take = 0
    @State private var hovering = false
    @State private var lens = Lens()

    static let radius: CGFloat = 28
    /// How long the card takes to pour out of the notch.
    static let pour = 0.52

    var body: some View {
        GeometryReader { proxy in
            let spread = Spread(screen: proxy.size)
            let from = CGRect(x: (proxy.size.width - card.from.width) / 2, y: 0, width: card.from.width, height: card.from.height)
            ZStack(alignment: .topLeading) {
                Color.black.opacity(0.3 * out)
                    .background { if veiled { Blur().opacity(out) } }
                    .contentShape(Rectangle())
                    .onTapGesture(perform: close)
                talk(spread)
                // The card is there all the while, laid out, and only seen once it has landed:
                // nothing in it is made in the frame it is first seen in.
                slab(spread)
                    .opacity(flying ? 0 : 1)
                    .allowsHitTesting(!flying)
                if flying, veiled, let still {
                    Genie(out: out, picture: still, card: spread.alone.insetBy(dx: -Shell.margin, dy: -Shell.margin), notch: Unveiling.neck(from, card: spread.alone))
                        .allowsHitTesting(false)
                }
                Button("", action: close).keyboardShortcut(.cancelAction).opacity(0).frame(width: 0, height: 0)
            }
            .frame(width: proxy.size.width, height: proxy.size.height)
            .onAppear {
                blank = Unveiling.picture(of: Shell(size: spread.card.size))
                // Asked for before it was ever drawn: it comes out now.
                if card.out { come(spread) }
            }
            .onChange(of: spread) { _, spread in blank = Unveiling.picture(of: Shell(size: spread.card.size)) }
            .onChange(of: card.out) { _, isOut in isOut ? come(spread) : go(spread) }
        }
        .ignoresSafeArea()
        .preferredColorScheme(.dark)
    }

    /// Where the picture of the card goes into the notch: as much wider than the notch as the
    /// picture is than the card, for the shadow drawn round it, so that the card itself is the
    /// notch's width at the neck.
    static func neck(_ notch: CGRect, card: CGRect) -> CGRect {
        let wider = (card.width + 2 * Shell.margin) / card.width
        return CGRect(x: notch.midX - notch.width * wider / 2, y: notch.minY, width: notch.width * wider, height: notch.height)
    }

    private func come(_ spread: Spread) {
        still = blank ?? Unveiling.picture(of: Shell(size: spread.card.size))
        (flying, veiled) = (true, true)
        withAnimation(.timingCurve(0.45, 0, 0.3, 1, duration: Unveiling.pour)) { out = 1 }
        Task {
            try? await Task.sleep(for: .seconds(Unveiling.pour))
            guard card.out else { return }
            flying = false
            withAnimation(.easeOut(duration: 0.35)) { shown = true }
            withAnimation(.spring(duration: 0.55, bounce: 0.12).delay(0.05)) { landed = true }
        }
    }

    private func go(_ spread: Spread) {
        Task {
            // What is on the card goes back as it is: the animation where it had got to.
            let now = await lens.picture()
            guard !card.out else { return }
            still = Unveiling.picture(of: Shell(size: spread.card.size, shown: now))
            withAnimation(.spring(duration: 0.3, bounce: 0)) { landed = false }
            try? await Task.sleep(for: .seconds(0.26))
            // The picture takes the card's place where the card is: nothing is seen to change.
            (flying, shown) = (true, false)
            withAnimation(.timingCurve(0.5, 0, 0.7, 0.4, duration: 0.5)) { out = 0 }
            try? await Task.sleep(for: .seconds(0.5))
            if !card.out { veiled = false }
        }
    }

    /// A view, drawn once at two pixels a point.
    private static func picture(of view: some View) -> Image? {
        let renderer = ImageRenderer(content: view.environment(\.still, 5))
        renderer.scale = 2
        return renderer.cgImage.map { Image(decorative: $0, scale: 2) }
    }

    // MARK: the card

    /// The card, landed: what is on it, live; under the notch, and then aside, for the session.
    private func slab(_ spread: Spread) -> some View {
        let at = landed ? spread.card : spread.alone
        let shape = RoundedRectangle(cornerRadius: Unveiling.radius, style: .continuous)
        return ZStack {
            face(spread)
                .frame(width: spread.card.width, height: spread.card.height)
                .opacity(shown ? 1 : 0)
            shape.strokeBorder(Color.white.opacity(0.07), lineWidth: 1)
        }
        .frame(width: spread.card.width, height: spread.card.height)
        .clipShape(shape)
        // The shadow is the shape's, not what is on it: a shadow of the page would be drawn again
        // for every frame the page draws, and every frame the card moves.
        .background(shape.fill(Ink.night).shadow(color: .black.opacity(0.45), radius: 36, y: 16))
        .position(x: at.midX, y: at.midY)
        .onHover { hovering = $0 }
    }

    /// What is on the card: the animation, or the ring while it is being made, or the job in words
    /// when there will be none.
    @ViewBuilder
    private func face(_ spread: Spread) -> some View {
        switch card.drawn {
        case .drawn(let page):
            ZStack(alignment: .bottomTrailing) {
                Film(page: page, zoom: spread.zoom, take: take, playing: shown, lens: lens)
                Button { take += 1 } label: {
                    Label("Play again", systemImage: "arrow.counterclockwise").labelStyle(.iconOnly)
                        .font(.system(size: 12, weight: .semibold)).foregroundStyle(Ink.ink2)
                        .frame(width: 30, height: 30)
                        .background(Circle().fill(Ink.wash1.opacity(0.9)))
                }
                .buttonStyle(.plain)
                .help("Play again")
                .padding(16)
                .opacity(hovering ? 1 : 0)
                .animation(.easeOut(duration: 0.15), value: hovering)
            }
        case .drawing:
            // The ring turns for as long as it is drawn, so it is not drawn while nobody sees it.
            if !flying { drawing }
        case .undrawn:
            if let row = card.row, let story = Story(row: row, said: reading.said) {
                ScrollView { Told(story: story).frame(width: Told.width) }
                    .scrollIndicators(.never)
                    .scaleEffect(spread.zoom, anchor: .top)
                    .frame(width: spread.card.width, height: spread.card.height, alignment: .top)
            } else {
                Text(card.row?.said ?? "").font(Ink.text(20, .medium)).foregroundStyle(Ink.ink).lineSpacing(6).padding(40)
            }
        }
    }

    private var drawing: some View {
        VStack(spacing: 22) {
            Hole(voice: .taco(0.5), size: 64, cells: 22)
            Text("DRAWING WHAT CAME OF IT").font(Ink.label(10)).tracking(1.6).foregroundStyle(Ink.ink3)
                .phaseAnimator([0.45, 1]) { label, phase in label.opacity(phase) } animation: { _ in .easeInOut(duration: 1.1) }
        }
    }

    // MARK: the session

    /// The session, beside the card: slid out from behind it as the card makes room.
    private func talk(_ spread: Spread) -> some View {
        let shape = RoundedRectangle(cornerRadius: Unveiling.radius, style: .continuous)
        return Conversation(reading: reading, top: 26)
            .frame(width: spread.talk.width, height: spread.talk.height)
            .clipShape(shape)
            .overlay(shape.strokeBorder(Color.white.opacity(0.07), lineWidth: 1))
            .background(shape.fill(Ink.night).shadow(color: .black.opacity(0.45), radius: 36, y: 16))
            .offset(x: landed ? spread.talk.minX : spread.alone.maxX - spread.talk.width, y: spread.talk.minY)
            .opacity(landed ? 1 : 0)
            .allowsHitTesting(landed)
    }
}

/// The animation, played in a page that reaches nothing: no network (the page's own policy says
/// so, `Drawing.page`), no links followed, nothing kept.
struct Film: NSViewRepresentable {
    let page: String
    let zoom: CGFloat
    /// A new take plays it again from the start.
    let take: Int
    /// It plays once the card has landed, and stops when it goes: the page is made with the card,
    /// before it is seen, and is put to nothing in between.
    let playing: Bool
    let lens: Lens

    final class Coordinator: NSObject, WKNavigationDelegate {
        var played: (String, Int)?

        func webView(_ webView: WKWebView, decidePolicyFor action: WKNavigationAction) async -> WKNavigationActionPolicy {
            action.navigationType == .other && action.targetFrame?.isMainFrame != false ? .allow : .cancel
        }
    }

    func makeCoordinator() -> Coordinator { Coordinator() }

    func makeNSView(context: Context) -> WKWebView {
        let configuration = WKWebViewConfiguration()
        configuration.websiteDataStore = .nonPersistent()
        configuration.suppressesIncrementalRendering = true
        let view = WKWebView(frame: .zero, configuration: configuration)
        view.navigationDelegate = context.coordinator
        view.setValue(false, forKey: "drawsBackground")
        view.allowsMagnification = false
        lens.view = view
        return view
    }

    func updateNSView(_ view: WKWebView, context: Context) {
        view.pageZoom = zoom
        guard playing else {
            if context.coordinator.played != nil { view.loadHTMLString("", baseURL: nil) }
            context.coordinator.played = nil
            return
        }
        guard context.coordinator.played.map({ $0 != page || $1 != take }) ?? true else { return }
        context.coordinator.played = (page, take)
        view.loadHTMLString(page, baseURL: nil)
    }
}

/// The screen behind the card, blurred.
private struct Blur: NSViewRepresentable {
    func makeNSView(context: Context) -> NSVisualEffectView {
        let view = NSVisualEffectView()
        (view.material, view.blendingMode, view.state) = (.fullScreenUI, .behindWindow, .active)
        return view
    }

    func updateNSView(_ view: NSVisualEffectView, context: Context) {}
}

/// What the animation shows this instant, for the card to carry back into the notch.
@MainActor
final class Lens {
    weak var view: WKWebView?

    func picture() async -> NSImage? {
        guard let view else { return nil }
        return try? await view.takeSnapshot(configuration: nil)
    }
}

/// The card as it flies: night, its edge, what it showed, if anything, and its shadow, drawn once
/// into the picture so that it is not blurred again every frame of the flight.
struct Shell: View {
    let size: CGSize
    var shown: NSImage?

    /// Room round the card for its shadow.
    static let margin: CGFloat = 84

    var body: some View {
        let shape = RoundedRectangle(cornerRadius: Unveiling.radius, style: .continuous)
        ZStack {
            if let shown { Image(nsImage: shown).resizable().frame(width: size.width, height: size.height) }
            shape.strokeBorder(Color.white.opacity(0.07), lineWidth: 1)
        }
        .frame(width: size.width, height: size.height)
        .clipShape(shape)
        .background(shape.fill(Ink.night).shadow(color: .black.opacity(0.45), radius: 36, y: 16))
        .padding(Shell.margin)
    }
}

/// The genie: a picture of the card drawn in thin strips, each as wide as a funnel from the notch
/// to the card is where the strip is.  Coming out, it slides down the funnel first, and the funnel
/// straightens after; going back, the same backwards.
struct Genie: View, @preconcurrency Animatable {
    var out: Double
    let picture: Image
    let card: CGRect
    let notch: CGRect

    var animatableData: Double {
        get { out }
        set { out = newValue }
    }

    /// At most, thin enough that the edges read as curves; and no thinner than they need to be at
    /// the height the card is drawn this instant.
    private static let strips = 160
    private static let tall: CGFloat = 3

    var body: some View {
        // Drawn only where the card can be, not across the screen: the drawing is that much less,
        // every frame.
        let bounds = card.union(notch).integral
        Canvas { context, _ in
            context.translateBy(x: -bounds.minX, y: -bounds.minY)
            let t = min(max(out, 0), 1)
            let slide = Genie.ease(min(1, t / 0.7))
            let bend = 1 - Genie.ease(max(0, (t - 0.35) / 0.65))
            // The foot leads and the head follows, so the card is pulled out of the notch.
            let bottom = Genie.mix(notch.maxY, card.maxY, slide)
            let top = Genie.mix(notch.minY, card.minY, pow(slide, 1.6))
            let picture = context.resolve(picture)
            let source = picture.size
            // Straight, it is the picture itself.
            guard bend > 0.002 else {
                return context.draw(picture, in: CGRect(x: card.minX, y: top, width: card.width, height: bottom - top))
            }
            let strips = min(Genie.strips, max(12, Int((bottom - top) / Genie.tall)))
            // Strips meet on whole pixels and do not overlap: an edge shared, or drawn twice, would
            // show as a line across the card, and darker lines across its shadow.
            let scale = context.environment.displayScale
            let snap = { (y: CGFloat) in (y * scale).rounded() / scale }
            for i in 0..<strips {
                let (v0, v1) = (Double(i) / Double(strips), Double(i + 1) / Double(strips))
                let (y0, y1) = (Genie.mix(top, bottom, v0), Genie.mix(top, bottom, v1))
                let (from, to) = (snap(y0), snap(y1))
                guard to > from else { continue }
                let (left, right) = edges(at: (y0 + y1) / 2, bend: bend)
                var strip = context
                // Cut above and below only, and sharp: the picture drawn as wide as the funnel ends
                // where the funnel does, softly, in its own shadow.
                strip.clip(to: Path(CGRect(x: bounds.minX, y: from, width: bounds.width, height: to - from)), style: FillStyle(antialiased: false))
                let (sx, sy) = ((right - left) / source.width, (y1 - y0) / ((v1 - v0) * source.height))
                strip.translateBy(x: left, y: y0 - v0 * source.height * sy)
                strip.scaleBy(x: sx, y: sy)
                strip.draw(picture, at: .zero, anchor: .topLeading)
            }
        }
        .frame(width: bounds.width, height: bounds.height)
        .drawingGroup()
        .offset(x: bounds.minX, y: bounds.minY)
    }

    /// Where the funnel's sides are at a height: the notch's at its foot, the card's at the card's
    /// foot, an S between; and the card's own, all the way down, once it has straightened.
    private func edges(at y: CGFloat, bend: Double) -> (CGFloat, CGFloat) {
        let f = Genie.ease(min(max((y - notch.maxY) / (card.maxY - notch.maxY), 0), 1))
        let (left, right) = (Genie.mix(notch.minX, card.minX, f), Genie.mix(notch.maxX, card.maxX, f))
        return (Genie.mix(card.minX, left, bend), Genie.mix(card.maxX, right, bend))
    }

    private static func mix(_ a: CGFloat, _ b: CGFloat, _ t: Double) -> CGFloat { a + (b - a) * t }
    private static func ease(_ t: Double) -> Double { t * t * (3 - 2 * t) }
}
