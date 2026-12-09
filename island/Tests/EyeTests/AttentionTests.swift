import Foundation
import Testing

@testable import Eye

private func at(_ minutes: Double) -> Date { Date(timeIntervalSinceReferenceDate: minutes * 60) }

private func read(_ place: String, _ text: String, at minutes: Double, app: String = "Chrome") -> Moment {
    Moment(at: at(minutes), kind: .read, app: app, place: place, text: text)
}

@Suite struct Attending {
    @Test func aPlaceLookedAtAgainIsWhatItShowsNowAndWhenItWasLastLookedAt() {
        var attention = Attention()
        attention.add(read("Inbox", "three mails", at: 0))
        attention.add(read("Docs", "a plan", at: 1))
        attention.add(read("Inbox", "four mails", at: 2))
        #expect(attention.moments.map(\.text) == ["a plan", "four mails"])
    }

    @Test func whatIsTooOldOrTooMuchGoesOldestFirst() {
        var attention = Attention(span: 10 * 60, most: 10)
        attention.add(read("a", "12345", at: 0))
        attention.add(read("b", "12345", at: 5))
        attention.add(read("c", "12345", at: 6))
        #expect(attention.moments.map(\.place) == ["b", "c"])
        attention.add(Moment(at: at(16), kind: .copied, app: "Notes", place: "", text: "x"))
        #expect(attention.moments.map(\.place) == ["c", ""])
    }

    @Test func theSameThingCopiedTwiceIsCopiedOnce() {
        var attention = Attention()
        for minute in [0.0, 1] { attention.add(Moment(at: at(minute), kind: .copied, app: "Chrome", place: "p", text: "an address")) }
        #expect(attention.moments.count == 1)
    }

    @Test func whatIsRecentFitsTheBudgetNewestKeptAndLeavesOutThePlaceBeingWrittenIn() {
        var attention = Attention()
        attention.add(read("old", "aaaaaaaaaa", at: 0))
        attention.add(read("Chat", "the conversation", at: 1, app: "Claude"))
        attention.add(read("new", "bbbbb", at: 2))
        attention.add(Moment(at: at(3), kind: .wrote, app: "Claude", place: "Chat", text: "ok"))
        let recent = attention.recent(10, besides: "Claude", "Chat")
        #expect(recent.map(\.text) == ["bbbbb", "ok"])
    }
}

@Suite struct Fields {
    @Test func theCaretSplitsTheTextWhereAppsCountIt() {
        // An emoji is two units of UTF-16, as apps count the caret.
        let field = Field(id: 1, app: "Claude", place: "", text: "好的😀 then", caret: 4)
        #expect(field.before == "好的😀")
        #expect(field.after == " then")
    }
}
