import AppKit
import Testing

@testable import Face

@MainActor
@Suite struct Ghostlines {
    let font = NSFont.systemFont(ofSize: 14)

    @Test func whatFitsAfterTheCaretStaysOnItsLine() {
        #expect(AheadPane.lines("see you then", font: font, first: 400, rest: 400, most: 6) == ["see you then"])
    }

    @Test func theRestWrapsAtAWordAndNothingIsLost() {
        let words = "thanks for the notes, I will read them tonight and write back tomorrow"
        let lines = AheadPane.lines(words, font: font, first: 120, rest: 220, most: 6)
        #expect(lines.count > 1)
        #expect(lines.joined() == words)
        #expect(lines.dropLast().allSatisfy { !$0.hasSuffix("tomor") })
    }

    @Test func aCaretAtTheRightEdgeStartsTheWordsBelowIt() {
        let lines = AheadPane.lines("好的，明天见", font: font, first: 8, rest: 300, most: 6)
        #expect(lines == ["", "好的，明天见"])
    }

    @Test func theLastLineHoldsWhatIsLeft() {
        let words = String(repeating: "word ", count: 80)
        let lines = AheadPane.lines(words, font: font, first: 200, rest: 200, most: 2)
        #expect(lines.count == 2)
        #expect(lines.joined() == words)
    }

    @Test func theAppsTypeIsUsedWhereItSaidWhatItIs() {
        #expect(AheadPane.font("Menlo-Regular", size: 13, caret: 40).fontName == "Menlo-Regular")
        #expect(AheadPane.font("Menlo-Regular", size: 13, caret: 40).pointSize == 13)
        #expect(AheadPane.font(nil, size: nil, caret: 20).pointSize == 16)
    }
}
