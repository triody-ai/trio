import AppKit
import Sessions
import Testing
@testable import Face

@Test(.enabled(if: ProcessInfo.processInfo.environment["TACO_UI_TESTS"] == "1"))
@MainActor func wheelMovesTheResultTranscript() async throws {
    let card = Card(), reading = Reading()
    let pane = CardPane(card: card, reading: reading)
    let row = Row(id: "scroll-test", name: "Weather", cwd: "/tmp", phase: .done, said: "Rain")
    card.row = row
    card.drawn = .undrawn
    reading.row = row
    reading.said = (1...80).map { .claude("A long transcript line number " + String($0)) }
    pane.show()
    defer { pane.hide() }
    try await Task.sleep(for: .seconds(1.5))
    let window = try #require(NSApp.windows.first { $0.isVisible && String(describing: type(of: $0)).contains("Overlay") })
    let root = try #require(window.contentView)
    func descendants(_ v: NSView) -> [NSView] { [v] + v.subviews.flatMap(descendants) }
    let scroll = try #require(descendants(root).compactMap { $0 as? NSScrollView }.first { view in
        let rect = view.convert(view.bounds, to: root)
        return rect.midX > root.bounds.midX && (view.documentView?.bounds.height ?? 0) > view.bounds.height + 100
    })
    let old = scroll.contentView.bounds.origin.y
    let point = scroll.convert(NSPoint(x: 60, y: scroll.bounds.midY), to: nil)
    let screen = window.convertPoint(toScreen: point)
    let wheel = try #require(CGEvent(scrollWheelEvent2Source: nil, units: .pixel, wheelCount: 1, wheel1: 180, wheel2: 0, wheel3: 0))
    wheel.location = CGPoint(x: screen.x, y: NSScreen.screens[0].frame.maxY - screen.y)
    wheel.setIntegerValueField(.mouseEventWindowUnderMousePointer, value: Int64(window.windowNumber))
    window.sendEvent(try #require(NSEvent(cgEvent: wheel)))
    try await Task.sleep(for: .milliseconds(350))
    #expect(abs(scroll.contentView.bounds.origin.y - old) > 1)
}
