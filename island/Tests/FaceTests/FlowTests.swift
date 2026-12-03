import Foundation
import Testing

@testable import Face

@Suite struct Rewriting {
    private let then = Date(timeIntervalSinceReferenceDate: 100)
    private let now = Date(timeIntervalSinceReferenceDate: 200)

    private func written(_ words: String) -> [Flow.Letter] {
        Flow.rewrite([], to: words, at: then)
    }

    private func said(_ letters: [Flow.Letter]) -> String {
        String(letters.map(\.character))
    }

    @Test func whatIsSaidNextIsWrittenAfterWhatStands() {
        let old = written("只看")
        let new = Flow.rewrite(old, to: "只看调度器", at: now)
        #expect(said(new) == "只看调度器")
        // What stood is not written again, and the rest comes a letter after a letter.
        #expect(new.prefix(2).map(\.born) == old.map(\.born))
        #expect(new.dropFirst(2).map(\.born) == new.dropFirst(2).map(\.born).sorted() && new[2].born == now && new[4].born > now)
    }

    @Test func aChangeLeavesTheWordsItDidNotChange() {
        let old = written("cesium 的测试挂了，帮我看看。")
        let new = Flow.rewrite(old, to: "cesium 的测试挂了：找出是哪几个。", at: now)
        #expect(said(new) == "cesium 的测试挂了：找出是哪几个。")
        #expect(new.prefix(12).allSatisfy { $0.born < now })
        // The comma the two share by chance is written with the words around it; the stop
        // they both end on stays.
        #expect(new.dropFirst(12).dropLast().allSatisfy { $0.born >= now } && new.last!.born < now)
    }

    @Test func allThatIsNewIsWrittenInTheSameWhileHoweverMuchItIs() {
        let long = Flow.rewrite(written("a"), to: "a" + String(repeating: "整理纪要", count: 30), at: now)
        #expect(long.last!.born.timeIntervalSince(now) <= Flow.most)
        #expect(Flow.rewrite(written("整理"), to: "", at: now).isEmpty)
    }

    @Test func anEditShowsWhatItTookOutWhereItStoodAndWritesInAfter() {
        let old = written("查一下南昌和新加坡今天的天气")
        let new = Flow.rewrite(old, to: "查一下南昌和上海今天的天气", at: now, strikes: true)
        let words = new.filter { $0.gone == nil }
        #expect(said(words) == "查一下南昌和上海今天的天气")
        // What was taken out stands where it was, struck out now, before what takes its place.
        #expect(said(new) == "查一下南昌和新加坡上海今天的天气")
        #expect(new.filter { $0.gone != nil }.map(\.character) == Array("新加坡") && new.allSatisfy { $0.gone == nil || $0.gone == now })
        #expect(words.filter { $0.born >= now }.map(\.character) == Array("上海"))
        #expect(words.filter { $0.born >= now }.allSatisfy { $0.born >= now.addingTimeInterval(Flow.strike) })
        // What was struck out is gone from the next edit.
        #expect(said(Flow.rewrite(new, to: "查一下上海今天的天气", at: now.addingTimeInterval(1), strikes: true).filter { $0.gone == nil }) == "查一下上海今天的天气")
    }

    @Test func wordsBeingSaidAreNotStruckOut() {
        let new = Flow.rewrite(written("帮我查一下南昌"), to: "帮我查一下", at: now)
        #expect(new.allSatisfy { $0.gone == nil } && said(new) == "帮我查一下")
    }
}
