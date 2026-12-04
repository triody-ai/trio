import AppKit
import CoreText

/// Words written ahead of a person, drawn in grey after their caret as if already typed, in the
/// app they are in: in the app's own type, on the caret's baseline, the first line going on from
/// the caret and the rest wrapping back to where its line begins, inside the field.  A small Tab
/// key at the end says how to take them.  Nothing here can be clicked.
@MainActor
public final class AheadPane {
    private let panel: NSPanel
    private let view = Lines()
    private var showing = false

    /// The grey of words not yet written: half way between black and white, read on either.
    static let ink = NSColor(white: 0.5, alpha: 0.8)
    static let most = 6

    public init() {
        panel = NSPanel(contentRect: .zero, styleMask: [.borderless, .nonactivatingPanel], backing: .buffered, defer: true)
        panel.level = .floating
        (panel.isOpaque, panel.backgroundColor, panel.hasShadow) = (false, .clear, false)
        panel.ignoresMouseEvents = true
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary, .ignoresCycle]
        panel.hidesOnDeactivate = false
        panel.contentView = view
    }

    /// `mark` is the caret, `margin` where its line begins, `field` and `window` what it is in,
    /// all on the screen; `font` and `size` the type at the caret, where the app said.  Whether
    /// anything could be drawn there.
    public func show(_ words: String, mark: CGRect, margin: CGFloat, field: CGRect?, window: CGRect?, font name: String?, size: CGFloat?) -> Bool {
        let screen = NSScreen.screens.first { $0.frame.contains(CGPoint(x: mark.midX, y: mark.midY)) }?.visibleFrame
        let font = AheadPane.font(name, size: size, caret: mark.height)
        let natural = font.ascender - font.descender
        let pitch = max(mark.height, natural + font.leading)
        // A line taller than its type has the difference above the type in Cocoa's text (a
        // line height multiple), and its type's box is the caret's on the web: either way the
        // type stands on the bottom of the caret's box.
        let ascent = mark.height + font.descender

        // Inside the field, as far in from its right as its words are from its left; inside the
        // window and the screen whatever the field says.
        var right = field.map { $0.maxX - min(max(margin - $0.minX, 0), 40) } ?? window.map { $0.maxX - 16 } ?? mark.maxX + 400
        if let window { right = min(right, window.maxX - 8) }
        if let screen { right = min(right, screen.maxX - 8) }
        let floor = window.map { $0.minY + 6 } ?? screen?.minY ?? mark.minY - pitch * CGFloat(AheadPane.most)
        let room = Int((mark.maxY - floor) / pitch)
        let most = min(AheadPane.most, max(room, 1))

        let left = min(margin, mark.minX)
        let lines = AheadPane.lines(words, font: font, first: right - mark.minX, rest: right - margin, most: most)
        guard lines.contains(where: { !$0.isEmpty }), right > left else {
            hide()
            return false
        }

        let attributes: [NSAttributedString.Key: Any] = [.font: font, .foregroundColor: AheadPane.ink]
        let ellipsis = CTLineCreateWithAttributedString(NSAttributedString(string: "\u{2026}", attributes: attributes))
        var placed: [(CTLine, CGPoint)] = []
        for (i, words) in lines.enumerated() where !words.isEmpty {
            let x = i == 0 ? mark.minX : margin
            var line = CTLineCreateWithAttributedString(NSAttributedString(string: words, attributes: attributes))
            if CTLineGetTypographicBounds(line, nil, nil, nil) > right - x {
                line = CTLineCreateTruncatedLine(line, right - x, .end, ellipsis) ?? line
            }
            placed.append((line, CGPoint(x: x, y: mark.maxY - ascent - CGFloat(i) * pitch)))
        }

        let key = AheadPane.key(height: font.capHeight + font.pointSize * 0.3)
        var tab: CGPoint?
        if let (line, at) = placed.last {
            let after = at.x + CTLineGetTypographicBounds(line, nil, nil, nil) + font.pointSize * 0.35
            if after + key.size.width <= right {
                tab = CGPoint(x: after, y: at.y)
            } else if lines.count < most {
                tab = CGPoint(x: margin, y: at.y - pitch)
            }
        }

        let bottom = (tab ?? placed.last!.1).y + font.descender - 2
        let frame = CGRect(x: left, y: bottom, width: right - left + 1, height: mark.maxY - bottom + 1).integral
        let origin = frame.origin
        view.lines = placed.map { ($0.0, CGPoint(x: $0.1.x - origin.x, y: $0.1.y - origin.y)) }
        view.key = tab.map { (key, CGRect(x: $0.x - origin.x, y: $0.y - origin.y - font.pointSize * 0.15, width: key.size.width, height: key.size.height)) }
        panel.setFrame(frame, display: false)
        view.needsDisplay = true
        guard !showing else { return true }
        showing = true
        panel.alphaValue = 0
        panel.orderFrontRegardless()
        NSAnimationContext.runAnimationGroup { context in
            context.duration = 0.12
            panel.animator().alphaValue = 1
        }
        return true
    }

    public func hide() {
        guard showing else { return }
        showing = false
        panel.orderOut(nil)
    }

    /// The app's type where it said what it is; where it did not, the system's, at the size its
    /// caret is tall for.
    static func font(_ name: String?, size: CGFloat?, caret: CGFloat) -> NSFont {
        let size = size ?? min(max(caret / 1.25, 11), 28)
        return name.flatMap { NSFont(name: $0, size: size) } ?? .systemFont(ofSize: size)
    }

    /// The words broken into the lines they take: the first as wide as is left after the caret,
    /// the rest as wide as the field; the last holds whatever is left, to be cut short where it is
    /// drawn.  A first line with no room for a character is empty, and the words begin below it.
    static func lines(_ words: String, font: NSFont, first: CGFloat, rest: CGFloat, most: Int) -> [String] {
        let text = NSAttributedString(string: words, attributes: [.font: font])
        let typesetter = CTTypesetterCreateWithAttributedString(text)
        let all = words as NSString
        var lines: [String] = []
        var at = 0
        while at < all.length, lines.count < most {
            let width = lines.isEmpty ? first : rest
            if lines.isEmpty, width < font.pointSize * 1.5 {
                lines.append("")
                continue
            }
            let count = lines.count == most - 1 ? all.length - at : max(CTTypesetterSuggestLineBreak(typesetter, at, Double(width)), 1)
            lines.append(all.substring(with: NSRange(location: at, length: count)))
            at += count
        }
        return lines.map { $0.trimmingCharacters(in: .newlines) }
    }

    /// A key that says "tab", in the grey of the words, about the height of a capital.
    static func key(height: CGFloat) -> NSImage {
        let label = NSAttributedString(string: "tab", attributes: [.font: NSFont.systemFont(ofSize: height * 0.62, weight: .medium), .foregroundColor: ink])
        let size = CGSize(width: ceil(label.size().width + height * 0.7), height: ceil(height))
        return NSImage(size: size, flipped: false) { rect in
            let cap = NSBezierPath(roundedRect: rect.insetBy(dx: 0.5, dy: 0.5), xRadius: height * 0.24, yRadius: height * 0.24)
            ink.withAlphaComponent(0.6).setStroke()
            cap.lineWidth = 1
            cap.stroke()
            let at = CGPoint(x: (rect.width - label.size().width) / 2, y: (rect.height - label.size().height) / 2)
            label.draw(at: at)
            return true
        }
    }

    /// Lines of type, each on its own baseline, and the key after them.
    private final class Lines: NSView {
        var lines: [(CTLine, CGPoint)] = []
        var key: (NSImage, CGRect)?

        override func draw(_ dirty: NSRect) {
            guard let context = NSGraphicsContext.current?.cgContext else { return }
            context.textMatrix = .identity
            for (line, at) in lines {
                context.textPosition = at
                CTLineDraw(line, context)
            }
            if let (image, rect) = key { image.draw(in: rect) }
        }
    }
}
