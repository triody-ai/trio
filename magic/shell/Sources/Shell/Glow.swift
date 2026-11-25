import AppKit
import SwiftUI

// The glow: the pointer, alive for as long as a call is.  It is not a ring round the pointer but the pointer's
// own shape, lit from behind in the one colour the app has, breathing; when the model speaks it swells with
// the voice.  Nothing a plugin does draws it: it follows the call's state and the voice's level, so every
// feature that opens a call looks the same.
//
// The pointer itself is the system's, and is drawn over everything: what is drawn here is behind it, in its
// shape, whatever shape it has at the moment (an arrow, an I-beam, a hand).

@Observable
public final class GlowModel {
    /// 0 when there is no call, 0.5 while one rings, 1 while it is live.
    public var presence: Double = 0
    /// The pointer as it is now: its picture, its size in points, and the point of it that points.  The
    /// system's own, asked for as it is: the arrow by name has no picture to give.
    public var pointer: CGImage?
    public var size = CGSize.zero
    public var hotSpot = CGPoint.zero
    public let levels: Levels

    public init(levels: Levels) {
        self.levels = levels
        look()
    }

    /// Look at what the pointer is now.
    func look() {
        guard let now = NSCursor.currentSystem, now.image.size != .zero,
            let picture = now.image.cgImage(forProposedRect: nil, context: nil, hints: nil)
        else { return }
        guard now.image.size != size || now.hotSpot != hotSpot || picture.width != pointer?.width else { return }
        (pointer, size, hotSpot) = (picture, now.image.size, now.hotSpot)
    }
}

public struct GlowView: View {
    let model: GlowModel
    var still: Double?
    /// The voice's level, for a picture of it.
    var loud: Float?

    @State private var smooth = Bars<Color>.Smooth()

    public init(model: GlowModel, still: Double? = nil, loud: Float? = nil) {
        self.model = model
        self.still = still
        self.loud = loud
    }

    public var body: some View {
        TimelineView(.animation(minimumInterval: 1 / 60, paused: still != nil)) { timeline in
            let t = still ?? timeline.date.timeIntervalSinceReferenceDate
            let voice = Double(smooth.step(loud ?? model.levels.voice))
            let ringing = model.presence < 1
            // It breathes: slowly while a call is live, a little quicker while it rings.
            let breath = 0.5 + 0.5 * sin(t * (ringing ? 2.6 : 1.5))
            let size = model.size
            let colour = Aura.angular(.degrees(t * 60))
            let shape = model.pointer.map { Image(decorative: $0, scale: 1).resizable().frame(width: size.width, height: size.height) }
            ZStack {
                // The light behind it, spreading with the breath and with the voice.
                lit(colour, shape, size).blur(radius: 5 + 3 * breath + 9 * voice).opacity(0.75 + 0.25 * voice)
                lit(colour, shape, size).blur(radius: 2.2 + 1.2 * voice)
                // And its own edge, in colour.
                lit(colour, shape, size).blur(radius: 0.7)
            }
            // The point of the pointer that points is at the middle of the window, which is at the pointer.
            .offset(x: size.width / 2 - model.hotSpot.x, y: size.height / 2 - model.hotSpot.y)
            .opacity(model.presence == 0 ? 0 : ringing ? 0.45 + 0.4 * breath : 0.72 + 0.28 * max(breath, voice))
        }
        .frame(width: GlowPanel.side, height: GlowPanel.side)
        .animation(.easeInOut(duration: 0.45), value: model.presence)
    }

    /// The colour, in the pointer's shape, a little larger than the pointer so that it shows round its edge.
    private func lit(_ colour: AngularGradient, _ shape: some View, _ size: CGSize) -> some View {
        Rectangle().fill(colour)
            .frame(width: size.width * 3, height: size.height * 3)
            .mask(shape.scaleEffect(1.2))
    }
}

/// The glow's window: a small one that the pointer carries, and never feels.
public final class GlowPanel: NSPanel {
    static let side: CGFloat = 140
    private let model: GlowModel
    private var link: CADisplayLink?
    private var frames = 0

    public init(model: GlowModel) {
        self.model = model
        super.init(
            contentRect: CGRect(x: 0, y: 0, width: GlowPanel.side, height: GlowPanel.side),
            styleMask: [.borderless, .nonactivatingPanel], backing: .buffered, defer: false)
        isOpaque = false
        backgroundColor = .clear
        hasShadow = false
        level = .screenSaver
        collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary, .ignoresCycle]
        ignoresMouseEvents = true
        contentView = NSHostingView(rootView: GlowView(model: model))
    }

    public override var canBecomeKey: Bool { false }

    /// Show it, at the pointer and following it, or let it fade and go.
    public func follow(_ presence: Double) {
        model.presence = presence
        if presence > 0, link == nil {
            frames = 0
            step()
            orderFrontRegardless()
            link = NSScreen.main?.displayLink(target: self, selector: #selector(step))
            link?.add(to: .main, forMode: .common)
        } else if presence == 0, link != nil {
            link?.invalidate()
            link = nil
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) { [weak self] in
                if self?.model.presence == 0 { self?.orderOut(nil) }
            }
        }
    }

    @objc private func step() {
        let at = NSEvent.mouseLocation
        setFrameOrigin(CGPoint(x: at.x - GlowPanel.side / 2, y: at.y - GlowPanel.side / 2))
        // What shape the pointer has is looked at a few times a second: it changes as it moves over things.
        frames += 1
        if frames % 8 == 1 { model.look() }
    }
}
