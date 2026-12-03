import AppKit
import SwiftUI

/// The window the notch is drawn in: a panel over the menu bar that never takes the keyboard, and
/// takes the mouse only where the notch is drawn.
@MainActor
public final class Notch {
    private let island: Island
    private let panel: Panel
    private let notch: CGSize
    private var watch: Timer?
    /// Whether the mouse was over the notch when last looked for, and since when.
    private var wasInside = false
    private var since = 0.0

    /// The panel is as large as the notch ever is, and what is not drawn of it is clear.
    private static let room = CGSize(width: 640, height: 460)

    /// Whether the mouse is what opens it: a film of it opens it by itself.
    private let follows: Bool

    public init(island: Island, follows: Bool = true) {
        self.island = island
        self.follows = follows
        let screen = NSScreen.screens.first { $0.safeAreaInsets.top > 0 } ?? NSScreen.main ?? NSScreen.screens[0]
        notch = Notch.notch(of: screen)
        let frame = CGRect(
            x: screen.frame.midX - Notch.room.width / 2, y: screen.frame.maxY - Notch.room.height,
            width: Notch.room.width, height: Notch.room.height)
        panel = Panel(contentRect: frame, styleMask: [.borderless, .nonactivatingPanel], backing: .buffered, defer: false)
        panel.isOpaque = false
        panel.backgroundColor = .clear
        panel.hasShadow = false
        panel.level = .mainMenu + 3
        panel.collectionBehavior = [.fullScreenAuxiliary, .stationary, .canJoinAllSpaces, .ignoresCycle]
        panel.isMovable = false
        panel.ignoresMouseEvents = true
        panel.acceptsMouseMovedEvents = true
        panel.contentView = Clicked(rootView: IslandView(island: island, notch: notch))
        panel.setFrame(frame, display: true)
    }

    public func show() {
        panel.orderFrontRegardless()
        guard follows else { return }
        // The mouse is followed as it moves, wherever it is; the timer is for what changes under a
        // mouse that does not.
        let moved: NSEvent.EventTypeMask = [.mouseMoved, .leftMouseDragged]
        NSEvent.addGlobalMonitorForEvents(matching: moved) { [weak self] _ in MainActor.assumeIsolated { self?.look() } }
        NSEvent.addLocalMonitorForEvents(matching: moved) { [weak self] event in
            MainActor.assumeIsolated { self?.look() }
            return event
        }
        watch = Timer.scheduledTimer(withTimeInterval: 0.1, repeats: true) { [weak self] _ in
            MainActor.assumeIsolated { self?.look() }
        }
    }

    /// The size the notch is drawn at this instant, swollen if it is pressed on.
    public var drawn: CGSize {
        let size = island.scene.frame(notch: notch)
        let swell = island.pressed ? IslandView.swell : 1
        return CGSize(width: size.width * swell, height: size.height * swell)
    }

    /// The notch as it is drawn this instant: a frame of a film of it.
    public func picture() -> CGImage? {
        guard let view = panel.contentView, let frame = view.bitmapImageRepForCachingDisplay(in: view.bounds) else { return nil }
        view.cacheDisplay(in: view.bounds, to: frame)
        return frame.cgImage
    }

    /// Where the mouse is, of the notch as it is drawn now.  It opens under a mouse that has stayed
    /// a moment, so that one crossing the menu bar opens nothing, and closes a moment after the
    /// mouse has left, so that one grazing its edge closes nothing.
    private func look() {
        let size = island.scene.frame(notch: notch)
        let drawn = CGRect(x: panel.frame.midX - size.width / 2, y: panel.frame.maxY - size.height, width: size.width, height: size.height)
        let inside = drawn.insetBy(dx: -6, dy: -6).contains(NSEvent.mouseLocation)
        let now = ProcessInfo.processInfo.systemUptime
        if inside != wasInside { (wasInside, since) = (inside, now) }
        let hovering = inside ? island.hovering || now - since >= 0.06 : island.hovering && now - since < 0.18
        if hovering != island.hovering {
            island.hovering = hovering
            if hovering { NSHapticFeedbackManager.defaultPerformer.perform(.alignment, performanceTime: .now) } else { island.glanced() }
        }
        // What the notch opened by itself can be clicked as well.
        panel.ignoresMouseEvents = !inside
    }

    /// The physical notch of a screen; a screen without one is given the menu bar's height and the
    /// width a notch has.
    static func notch(of screen: NSScreen) -> CGSize {
        if screen.safeAreaInsets.top > 0, let left = screen.auxiliaryTopLeftArea, let right = screen.auxiliaryTopRightArea {
            return CGSize(width: screen.frame.width - left.width - right.width, height: screen.safeAreaInsets.top)
        }
        return CGSize(width: 185, height: max(24, screen.frame.maxY - screen.visibleFrame.maxY))
    }
}

/// A panel whose buttons work although it is never the active application's.
private final class Panel: NSPanel {
    override var canBecomeKey: Bool { true }
    override var canBecomeMain: Bool { false }
}

/// A click on the notch is a click, not what first brings the panel forward.
private final class Clicked<Content: View>: NSHostingView<Content> {
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }
}
