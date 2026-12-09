import AppKit
import SwiftUI

/// taco's pictures that are files, drawn by the code that draws the notch: the app's icon, what a
/// disk image shows behind it, and the window as it reads at each step.
@MainActor
public enum Picture {
    /// The icon, `pixels` on a side: Triody's mark, the ring the notch shows, on the black of the
    /// notch, in the shape and the margins a Mac's icons have.
    public static func icon(pixels: Int) -> CGImage? {
        let icon = ZStack {
            RoundedRectangle(cornerRadius: 185, style: .continuous)
                .fill(LinearGradient(colors: [Color(hex: 0x1d2022), Color(hex: 0x050506)], startPoint: .top, endPoint: .bottom))
                .overlay(
                    RoundedRectangle(cornerRadius: 185, style: .continuous)
                        .strokeBorder(LinearGradient(colors: [.white.opacity(0.22), .white.opacity(0.02)], startPoint: .top, endPoint: .bottom), lineWidth: 4)
                )
                .frame(width: 824, height: 824)
                .shadow(color: .black.opacity(0.3), radius: 12, y: 10)
            Ring(voice: .listening, level: 0, time: 0, cells: 24)
                .frame(width: 720, height: 720)
                .shadow(color: Ink.accent.opacity(0.35), radius: 40)
        }
        .frame(width: 1024, height: 1024)
        let renderer = ImageRenderer(content: icon)
        renderer.scale = CGFloat(pixels) / 1024
        return renderer.cgImage
    }

    /// What a disk image shows behind taco and the Applications folder: where to drag.  It is
    /// neither light nor dark, so that the names under the icons read in either.
    public static let disk = CGSize(width: 600, height: 380)

    public static func disk(scale: CGFloat) -> CGImage? {
        let arrow = Path { path in
            path.move(to: CGPoint(x: 258, y: 170))
            path.addLine(to: CGPoint(x: 336, y: 170))
            path.move(to: CGPoint(x: 322, y: 156))
            path.addLine(to: CGPoint(x: 337, y: 170))
            path.addLine(to: CGPoint(x: 322, y: 184))
        }
        let picture = ZStack(alignment: .topLeading) {
            LinearGradient(colors: [Color(hex: 0x9db9b0), Color(hex: 0x7f9c95)], startPoint: .top, endPoint: .bottom)
            arrow.stroke(Color.black.opacity(0.42), style: StrokeStyle(lineWidth: 3, lineCap: .round, lineJoin: .round))
        }
        .frame(width: disk.width, height: disk.height)
        let renderer = ImageRenderer(content: picture)
        renderer.scale = scale
        return renderer.cgImage
    }

    /// A session as its window reads it, as a picture.
    public static func conversation(_ reading: Reading) -> CGImage? {
        _ = NSApplication.shared
        let host = NSHostingView(rootView: Conversation(reading: reading).frame(width: Conversation.size.width, height: Conversation.size.height).environment(\.still, 5))
        host.safeAreaRegions = []
        let window = NSWindow(contentRect: CGRect(origin: .zero, size: Conversation.size), styleMask: [.borderless], backing: .buffered, defer: false)
        window.appearance = NSAppearance(named: .darkAqua)
        window.contentView = host
        host.layoutSubtreeIfNeeded()
        guard let picture = host.bitmapImageRepForCachingDisplay(in: host.bounds) else { return nil }
        host.cacheDisplay(in: host.bounds, to: picture)
        return picture.cgImage
    }

    /// taco's window at a stage of the first run, or its settings, as a picture.  It is drawn in a
    /// window nobody sees, because its switches and its field are the Mac's own, and only a window
    /// draws those.
    public static func window(_ setup: Setup) -> CGImage? {
        windowed(Front(setup: setup))
    }

    /// The lesson as the first run's window shows it, as a beat begins.
    public static func lesson(at beat: Int) -> CGImage? {
        let lesson = Lesson()
        lesson.island.silent = true
        lesson.begin(beat)
        return windowed(LessonView(lesson: lesson).padding(32).background(Ink.night).preferredColorScheme(.dark))
    }

    private static func windowed(_ view: some View) -> CGImage? {
        _ = NSApplication.shared
        let host = NSHostingView(rootView: view.environment(\.still, 5))
        host.safeAreaRegions = []
        let window = NSWindow(contentRect: CGRect(origin: .zero, size: host.fittingSize), styleMask: [.borderless], backing: .buffered, defer: false)
        window.appearance = NSAppearance(named: .darkAqua)
        window.contentView = host
        host.layoutSubtreeIfNeeded()
        guard let picture = host.bitmapImageRepForCachingDisplay(in: host.bounds) else { return nil }
        host.cacheDisplay(in: host.bounds, to: picture)
        return picture.cgImage
    }
}
