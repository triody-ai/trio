import Testing

@testable import Face

@Suite struct Markdowns {
    @Test func headingsParagraphsAndRulesAreBlocksOfTheirOwn() {
        #expect(
            Markdown.blocks("# Title\nOne line\nand the next.\n\n---\n### Small") == [
                .heading(1, "Title"), .words("One line\nand the next."), .rule, .heading(3, "Small"),
            ])
    }

    @Test func aListHangsAndKnowsItsKind() {
        let blocks = Markdown.blocks("1. first\n2. second\n   more of it\n  - under\n- [x] done\n- [ ] not yet")
        #expect(
            blocks == [
                .list([
                    .init(depth: 0, mark: .number(1), text: "first"),
                    .init(depth: 0, mark: .number(2), text: "second\nmore of it"),
                    .init(depth: 1, mark: .bullet, text: "under"),
                    .init(depth: 0, mark: .task(true), text: "done"),
                    .init(depth: 0, mark: .task(false), text: "not yet"),
                ])
            ])
    }

    @Test func aTableHasItsHeadItsRowsAndHowEachColumnIsSet() {
        let blocks = Markdown.blocks("| name | n | where |\n|:--|--:|:-:|\n| a \\| b | 1 | here |\n| c | 22 | there |\nafter")
        #expect(
            blocks == [
                .table([["name", "n", "where"], ["a | b", "1", "here"], ["c", "22", "there"]], aligns: [.left, .right, .center]),
                .words("after"),
            ])
    }

    @Test func codeIsKeptAsItIsWithItsLanguage() {
        #expect(Markdown.blocks("```swift\n  let a = 1\n\n  # not a heading\n```") == [.code("let a = 1\n\n# not a heading", language: "swift")])
        // A fence never closed holds the rest.
        #expect(Markdown.blocks("~~~\nx") == [.code("x", language: "")])
    }

    @Test func aQuoteHoldsMarkdownOfItsOwn() {
        #expect(Markdown.blocks("> **Note**\n> - one\n\nafter") == [.quote("**Note**\n- one"), .words("after")])
    }

    @Test func aLineWithABarIsNotATableWithoutItsRule() {
        #expect(Markdown.blocks("a | b\nc") == [.words("a | b\nc")])
    }
}
