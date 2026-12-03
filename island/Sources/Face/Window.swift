import AppKit
import SwiftUI

/// The window taco has besides the notch.  While it is open taco is an app like any other, in the
/// Dock and among the windows; closed, it is the notch alone.
@MainActor
public final class Window: NSObject, NSWindowDelegate {
    private let setup: Setup
    private var window: NSWindow?

    public init(setup: Setup) {
        self.setup = setup
    }

    public func show() {
        let window = window ?? make()
        self.window = window
        NSApp.setActivationPolicy(.regular)
        if !window.isVisible {
            // What it shows may have changed while it was closed, when nothing was laid out.
            if let fits = window.contentViewController?.view.fittingSize { window.setContentSize(fits) }
            window.center()
        }
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
    }

    public func close() {
        window?.close()
    }

    public func windowWillClose(_ notification: Notification) {
        Pane.closing(notification.object as? NSWindow)
    }

    private func make() -> NSWindow {
        let host = NSHostingController(rootView: Front(setup: setup))
        // The window is as tall as what it shows: the settings are shorter than the first run.
        host.sizingOptions = [.preferredContentSize]
        // The window has no title bar to keep clear of: all of it is the page's.
        host.safeAreaRegions = []
        let window = NSWindow(contentViewController: host)
        window.styleMask = [.titled, .closable, .fullSizeContentView]
        window.titlebarAppearsTransparent = true
        window.titleVisibility = .hidden
        window.title = "taco"
        window.isMovableByWindowBackground = true
        window.backgroundColor = NSColor(Ink.night)
        window.appearance = NSAppearance(named: .darkAqua)
        window.standardWindowButton(.miniaturizeButton)?.isHidden = true
        window.standardWindowButton(.zoomButton)?.isHidden = true
        window.isReleasedWhenClosed = false
        window.delegate = self
        return window
    }
}
