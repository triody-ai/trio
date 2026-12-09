import Foundation
import Testing

@testable import Phone

private let first = Reply(run: .text("run-1"), turn: .text("1"))
private let second = Reply(run: .text("run-2"), turn: .text("2"))
private let sound = Data(count: 4800)

/// A call whose line is open.
private func open() -> Call {
    var call = Call(knows: "s1 · life-os · notes")
    _ = call.take(.attached, at: 0)
    _ = call.take(.updated, at: 0)
    return call
}

extension Call {
    /// A reply of one piece, sent whole; what the call asked for while it came.
    fileprivate mutating func reply(_ reply: Reply, saying words: String = "", at now: Double) -> [Call.Effect] {
        take(.began(reply), at: now) + take(.piece(reply, .number(1)), at: now) + take(.sound(sound), at: now)
            + take(.saying(reply, words), at: now) + take(.spoken(reply), at: now) + take(.ended(reply), at: now)
    }

}

@Suite struct Opening {
    @Test func theLineIsOpenedInThreeSteps() {
        var call = Call(knows: "the table")
        #expect(call.dial() == [.say(.attach)])
        #expect(call.take(.attached, at: 0) == [.say(.session(prompt: Call.prompt, names: Call.names, knows: "the table"))])
        #expect(!call.open)
        #expect(call.take(.updated, at: 0) == [.say(.media), .say(.microphone(true))])
        #expect(call.open)
    }

    @Test func theSessionsAreToldAgainOnlyWhenTheyChange() {
        var call = open()
        #expect(call.know("s1 · life-os · notes") == [])
        #expect(call.know("s1 · cesium · island").count == 1)
    }
}

@Suite struct Speaking {
    @Test func whatYouSayIsOnTheNotchBeforeTheSentenceIsOver() {
        var call = open()
        #expect(!call.talking)
        _ = call.take(.hearing("帮我"), at: 1)
        #expect(call.talking && call.heard == "帮我")
        _ = call.take(.transcript("帮我整理一下会议纪要。"), at: 2)
        #expect(call.heard == "帮我整理一下会议纪要。")
    }

    @Test func whatTacoSaysIsPlayedAndReportedAsItComesOut() {
        var call = open()
        _ = call.take(.transcript("帮我整理一下会议纪要。"), at: 1)
        #expect(call.reply(first, saying: "哪个会？", at: 2) == [.play(sound, first, .number(1))])
        // What it answers stays over the answer.
        #expect(call.speaking && call.said == "哪个会？" && call.heard == "帮我整理一下会议纪要。")
        #expect(call.played(first, .number(1), milliseconds: 100, at: 3) == [.say(.played(first, .number(1))), .say(.finished(first))])
        #expect(!call.speaking)
    }

    @Test func whatIsHeardIsAnsweredOnlyOnceTacoSaysSomething() {
        var call = open()
        _ = call.take(.transcript("今天星期几？"), at: 1)
        #expect(call.talking && !call.replied)
        _ = call.take(.began(first), at: 2)
        _ = call.take(.saying(first, ""), at: 2)
        #expect(!call.replied)
        _ = call.take(.saying(first, "星期四。"), at: 2)
        #expect(call.replied)
        // Said over, it is still a conversation that has been answered.
        _ = call.take(.hearing("那明天呢"), at: 3)
        #expect(call.replied && call.said.isEmpty)
        _ = call.tick(at: 3 + call.attention + 4)
        #expect(!call.talking && !call.replied)
    }

    @Test func theConversationLeavesTheNotchAWhileAfterTheLastWord() {
        var call = open()
        _ = call.take(.transcript("今天星期几？"), at: 1)
        _ = call.reply(first, saying: "星期四。", at: 2)
        _ = call.played(first, .number(1), milliseconds: 100, at: 3)
        #expect(call.tick(at: 3 + call.attention - 0.1) == [] && call.talking)
        #expect(call.tick(at: 3 + call.attention) == [] && !call.talking)
        #expect(call.heard.isEmpty && call.said.isEmpty)
    }

    @Test func speakingOverItStopsTheSpeakerAndSaysHowMuchCameOut() {
        var call = open()
        _ = call.take(.transcript("讲讲调度器"), at: 1)
        _ = call.take(.began(first), at: 2)
        for piece in 1...3 {
            _ = call.take(.piece(first, .number(piece)), at: 2)
            _ = call.take(.sound(sound), at: 2)
        }
        _ = call.played(first, .number(1), milliseconds: 100, at: 2.1)
        #expect(call.take(.cut(first), at: 2.2) == [.hush, .say(.stopped(first, milliseconds: 100))])
        // What the speaker reports of a reply it was told to drop, and what is still sent of it, is nothing.
        #expect(call.played(first, .number(2), milliseconds: 100, at: 2.3) == [])
        #expect(call.take(.piece(first, .number(4)), at: 2.3) + call.take(.sound(sound), at: 2.3) == [])
    }

    @Test func aLineThatIsNotOpenHearsNothing() {
        #expect(!Call().talking && !Call().open)
    }
}

@Suite struct Offering {
    private let said = ["cesium 的测试挂了，帮我看看"]
    private let offer = Heard.offered(job: "dlg_1", objective: "项目：cesium\n找出挂掉的测试，修到全过。", said: ["cesium 的测试挂了，帮我看看"])
    private var order: Call.Order { Call.Order(job: "dlg_1", task: "找出挂掉的测试，修到全过。", folder: "cesium", said: said) }

    /// taco was asked for something it cannot do, and offers it at 3.
    private func offered() -> Call {
        var call = open()
        _ = call.take(.transcript(said[0]), at: 1)
        _ = call.take(offer, at: 3)
        return call
    }

    /// The offer was sent at 5, and Claude Code began the session `34885e0d` for it.
    private func gone() -> Call {
        var call = offered()
        _ = call.send(at: 5)
        _ = call.handed(order, session: "34885e0d", "发了", at: 6)
        return call
    }

    @Test func whatTheModelCannotDoItOffersAndNothingGoesForBeingOffered() {
        var call = offered()
        #expect(call.order == order)
        #expect(call.wait(at: 3) == .offered)
        #expect(call.tick(at: 3 + call.patience - 0.1) == [])
        #expect(call.order == order)
    }

    @Test func anOfferNobodyDoesAnythingAboutIsPutAway() {
        var call = offered()
        #expect(call.tick(at: 3 + call.patience) == [.say(.cancel(job: "dlg_1"))])
        #expect(call.order == nil && call.wait(at: 30) == nil)
    }

    @Test func aKeySendsIt() {
        var call = offered()
        #expect(call.send(at: 5) == [.hand(order)])
        #expect(call.wait(at: 5) == .going)
        // The conversation was for this: the notch closes on the job as it leaves.
        #expect(!call.talking)
        #expect(call.send(at: 5.1) == [])  // once
        #expect(call.tick(at: 60) == [])  // and it is not put away on its way
    }

    @Test(arguments: ["好", "好的。", "对，就这样", "嗯嗯", "OK", "Yes.", "可以可以", "发吧", "Go ahead"])
    func sayingYesSendsIt(yes: String) {
        var call = offered()
        #expect(call.take(.transcript(yes), at: 6) == [.hand(order)])
    }

    @Test(arguments: ["算了，不查了", "不用了。", "取消", "算了吧", "Never mind.", "cancel it"])
    func sayingNoPutsItAway(no: String) {
        var call = offered()
        #expect(call.take(.transcript(no), at: 6) == [.say(.cancel(job: "dlg_1"))])
        #expect(call.order == nil)
    }

    @Test(arguments: ["只看调度器的", "放到 life-os 那个项目里", "把取消按钮也一起修了，在设置页最下面那个", "等一下", "新加坡的不要了，换成上海"])
    func sayingAnythingElseLeavesItForTheModelToOfferAgain(other: String) {
        var call = offered()
        #expect(call.take(.transcript(other), at: 6) == [])
        #expect(call.order == order)
        // It is kept as long again: the model is rewording it.
        #expect(call.tick(at: 3 + call.patience) == [])
    }

    @Test func whatIsSaidOfAnOfferIsOnItUntilItIsChanged() {
        var call = open()
        _ = call.take(.hearing("cesium 的"), at: 1)
        #expect(call.amend.isEmpty)
        _ = call.take(.transcript(said[0]), at: 2)
        _ = call.take(offer, at: 3)
        // As it is said, and before the sentence is over.
        _ = call.take(.hearing("只看调"), at: 5)
        #expect(call.amend == "只看调")
        _ = call.take(.transcript("只看调度器的"), at: 6)
        #expect(call.amend == "只看调度器的")
        _ = call.take(.offered(job: "dlg_2", objective: "项目：cesium\n只看调度器的测试。", said: []), at: 8)
        #expect(call.amend.isEmpty)
        // What the model made nothing of does not stand there for ever.
        _ = call.take(.transcript("等一下"), at: 10)
        #expect(call.amend == "等一下")
        #expect(call.tick(at: 22.1) == [] && call.amend.isEmpty && call.order != nil)
    }

    @Test(arguments: ["好", "算了"])
    func aYesOrANoIsNoChangeToAnOffer(word: String) {
        var call = offered()
        _ = call.take(.transcript(word), at: 6)
        #expect(call.amend.isEmpty)
    }

    @Test func aPlaceSaidOfAnOfferIsWhereItGoesBeforeTheModelSaysSo() {
        var call = offered()
        call.place("life-os")
        #expect(call.order == Call.Order(job: "dlg_1", task: order.task, folder: "life-os", said: said))
        // What has gone has gone where it went.
        _ = call.send(at: 5)
        call.place("research")
        #expect(call.order?.folder == "life-os")
    }

    @Test func whatASessionIsDoingIsNotedToTheModelAndNotSaid() {
        var call = gone()
        #expect(call.progress("34885e0d", "进度：用了三次工具") == [.say(.note(job: "dlg_1", "进度：用了三次工具"))])
        // A session that is nobody's job on this line is nothing to it.
        #expect(call.progress("ffffffff", "进度") == [])
        _ = call.report("34885e0d", "四十一个全过", at: 300)
        #expect(call.progress("34885e0d", "进度") == [])
    }

    @Test func whatIsOfferedNextTakesItsPlace() {
        var call = offered()
        _ = call.take(.transcript("只看调度器的"), at: 6)
        let again = Heard.offered(job: "dlg_2", objective: "项目：cesium\n只看调度器的测试：找出挂的，修到全过。", said: [])
        #expect(call.take(again, at: 8) == [.say(.cancel(job: "dlg_1"))])
        #expect(call.order?.job == "dlg_2" && call.order?.task == "只看调度器的测试：找出挂的，修到全过。")
        #expect(call.take(again, at: 8.1) == [])  // an offer is taken once
    }

    @Test func aSoundKeepsItAWhileLonger() {
        var call = offered()
        _ = call.take(.speech, at: 3 + call.patience - 1)
        #expect(call.tick(at: 3 + call.patience) == [])
        #expect(call.tick(at: 3 + 1.5 * call.patience) == [.say(.cancel(job: "dlg_1"))])
    }

    @Test func anOfferOfNoWordsIsNone() {
        var call = open()
        #expect(call.take(.offered(job: "dlg_1", objective: "项目：无\n", said: []), at: 3) == [.say(.cancel(job: "dlg_1"))])
        #expect(call.order == nil)
    }

    @Test func theModelTakingItBackPutsItAway() {
        var call = offered()
        #expect(call.take(.withdrawn(job: "dlg_1"), at: 6) == [])
        #expect(call.order == nil)
    }

    @Test func aButtonPutsItAwayAndWhatTacoWasSayingOfItStops() {
        var call = offered()
        _ = call.take(.began(first), at: 3)
        _ = call.take(.piece(first, .number(1)), at: 3)
        _ = call.take(.sound(sound), at: 3)
        #expect(call.drop() == [.hush, .say(.stopped(first, milliseconds: 0)), .say(.cancel(job: "dlg_1"))])
        #expect(call.order == nil && !call.speaking)
        #expect(call.drop() == [])
    }

    @Test func anOfferThatCannotGoIsSaidBackToTheModelWithWhy() {
        var call = offered()
        #expect(call.drop(saying: "没有这个项目", at: 4) == [.say(.result(job: "dlg_1", "没有这个项目", done: false))])
    }

    @Test func aJobThatWentIsNotedAndSaidOnlyWhenAPersonAsksToHear() {
        var call = offered()
        _ = call.send(at: 5)
        #expect(!call.reports("34885e0d"))
        #expect(call.handed(order, session: "34885e0d", "发了", at: 6) == [.say(.note(job: "dlg_1", "发了"))])
        #expect(call.order == nil && call.reports("34885e0d"))
        // Long after: the session stopped, and a person pressed the key.
        #expect(call.report("34885e0d", "四十一个全过", at: 300) == [.say(.result(job: "dlg_1", "四十一个全过", done: true))])
        // The conversation begins again when taco begins to say it, and not before.
        #expect(!call.talking)
        #expect(call.reply(first, saying: "修好了。", at: 301) == [.play(sound, first, .number(1))])
        #expect(call.talking && call.said == "修好了。")
        #expect(!call.reports("34885e0d") && call.report("34885e0d", "again", at: 302) == [])
    }

    @Test func aJobOfferedOnALineThatClosedIsKnownOnTheNextAndNotSaid() {
        let before = gone()
        #expect(before.owed == ["34885e0d"] && before.held == ["34885e0d"])
        // The line closed anyway, and was dialled again: the model of the new line never named the
        // job, and MOSS-Live cannot say what came of a job it has no name for.
        var call = Call(knows: "s1 · life-os · notes", carried: before.owed)
        _ = call.take(.attached, at: 0)
        _ = call.take(.updated, at: 0)
        #expect(call.held.isEmpty && !call.reports("34885e0d"))
        #expect(call.progress("34885e0d", "做完了") == [.say(.note(job: nil, "做完了"))])
        #expect(call.report("34885e0d", "四十一个全过", at: 300) == [])
    }

    @Test func theLineIsHeldUntilWhatCameOfItsJobIsSaid() {
        var call = gone()
        #expect(call.held == ["34885e0d"])
        _ = call.report("34885e0d", "四十一个全过", at: 300)
        #expect(call.held.isEmpty)
    }

    @Test func aJobThatDidNotGoIsSaidAtOnceAndCanBeOfferedAgain() {
        var call = offered()
        _ = call.send(at: 5)
        #expect(call.handed(order, session: nil, "没发出去", at: 6) == [.say(.result(job: "dlg_1", "没发出去", done: false))])
        #expect(call.order == nil)
        _ = call.take(.offered(job: "dlg_2", objective: "项目：cesium\n找出挂掉的测试，修到全过。", said: []), at: 8)
        #expect(call.order?.job == "dlg_2")
    }

    @Test func theModelOfferingAgainWhatJustWentIsNotShownAgain() {
        var call = offered()
        _ = call.take(.transcript("好"), at: 5)
        _ = call.handed(order, session: "34885e0d", "发了", at: 6)
        // It heard the yes as well.
        #expect(call.take(.offered(job: "dlg_2", objective: "项目：cesium\n找出挂掉的测试，修到全过。", said: []), at: 7) == [.say(.cancel(job: "dlg_2"))])
        #expect(call.order == nil)
    }

    @Test func aJobOfALineThatIsGoneCannotBeSaid() {
        let call = gone()
        #expect(call.reports("34885e0d"))
        #expect(!Call().reports("34885e0d"))
    }
}

@Suite struct Objectives {
    @Test func whereAJobGoesIsReadOffItsHead() {
        let plain = Call.Order(job: "j", objective: "项目：cesium\n修测试。")
        #expect((plain.folder, plain.session, plain.task) == ("cesium", "", "修测试。"))
        let both = Call.Order(job: "j", objective: "项目: life-os\n会话：s2\n\n接着整理纪要，\n只要待办。")
        #expect((both.folder, both.session, both.task) == ("life-os", "s2", "接着整理纪要，\n只要待办。"))
        let english = Call.Order(job: "j", objective: "Project: none\nSession: -\nCheck the weather.")
        #expect((english.folder, english.session, english.task) == ("", "", "Check the weather."))
    }

    @Test(arguments: ["项目：无\n查一下新加坡的天气。", "查一下新加坡的天气。"])
    func aJobWithNoProjectNamedHasNone(objective: String) {
        let order = Call.Order(job: "j", objective: objective)
        #expect(order.folder.isEmpty && order.task == "查一下新加坡的天气。")
    }

    @Test func aTaskThatHasAColonInItIsNotAHead() {
        #expect(Call.Order(job: "j", objective: "项目：cesium\n注意：只看调度器。").task == "注意：只看调度器。")
    }
}

@Suite struct Wording {
    @Test func whatMossSaysIsRead() {
        #expect(Heard(moss: #"{"action":"input.transcript.done","data":{"text":"Taco。","turn":"1"}}"#) == .transcript("Taco。"))
        #expect(Heard(moss: #"{"action":"response.audio.started","data":{"kind":"speech","run_id":"run-1","turn_id":"1"}}"#) == .began(first))
        #expect(Heard(moss: #"{"action":"response.audio.context","data":{"run_id":"run-1","turn_id":"1","chunk_id":7}}"#) == .piece(first, .number(7)))
        #expect(Heard(moss: #"{"action":"session.updated","data":{"error":""}}"#) == .updated)
        #expect(Heard(moss: #"{"action":"session.updated","data":{"error":"no such tool"}}"#) == .refused("no such tool"))
        let offered = #"{"action":"session.delegation.created","data":{"delegation":{"id":"dlg_1"},"objective":"项目：无\n查天气。","context":[{"role":"user","content":"查一下天气"},{"role":"assistant","content":"查天气，按 Tab 就发。"}]}}"#
        #expect(Heard(moss: offered) == .offered(job: "dlg_1", objective: "项目：无\n查天气。", said: ["查一下天气"]))
        let withdrawn = #"{"action":"session.delegation.cancelled","data":{"delegation_id":"dlg_1","reason":"cancelled_by_user"}}"#
        #expect(Heard(moss: withdrawn) == .withdrawn(job: "dlg_1"))
        #expect(Heard(moss: #"{"action":"input.transcript.updated","data":{"stable_text":"Ta","text":"Taco","turn":"1"}}"#) == .hearing("Taco"))
        #expect(Heard(moss: #"{"action":"media.configured","data":{}}"#) == nil)
    }

    @Test func idsGoBackAsTheyCame() {
        #expect(Say.played(first, .number(7)).moss == #"{"action":"playback.chunk.completed","chunk_id":7,"run_id":"run-1","turn_id":"1"}"#)
        #expect(Say.stopped(first, milliseconds: 40).moss == #"{"action":"playback.stopped","played_audio_ms":40,"run_id":"run-1","turn_id":"1"}"#)
    }

    @Test func theLineAsksForJobsToBeOfferedToIt() {
        #expect(Say.attach.moss == #"{"action":"attach_session","delegation":{"type":"client"}}"#)
        #expect(Say.cancel(job: "dlg_1").moss == #"{"action":"session.delegation.cancel","delegation_id":"dlg_1"}"#)
    }

    @Test func whatCameOfAJobIsSaidToItsNameAndNoLongerThanTheLineTakes() throws {
        let long = String(repeating: "长", count: 3000)
        for (say, action, status) in [(Say.result(job: "dlg_1", long, done: true), "session.commentary.append", "completed"),
                                      (Say.result(job: "dlg_1", "why", done: false), "session.commentary.append", "failed"),
                                      (Say.note(job: "dlg_1", "sent"), "session.thinking.append", "in_progress")] {
            let object = try #require(JSONSerialization.jsonObject(with: Data(say.moss.utf8)) as? [String: Any])
            #expect(object["action"] as? String == action && object["status"] as? String == status)
            #expect(object["delegation_id"] as? String == "dlg_1")
            #expect((object["content"] as? String ?? "").count <= 2000 && object["event_id"] is String)
        }
        // A job of an earlier line is said of the session as a whole.
        let object = try #require(JSONSerialization.jsonObject(with: Data(Say.result(job: nil, "done", done: true).moss.utf8)) as? [String: Any])
        #expect(object["delegation_id"] is NSNull)
    }
}

/// What is said to a question Claude Code asks, while the notch shows it.
@Suite struct Answering {
    @Test func aWordThatMeansYesAllows() {
        for yes in ["可以", "可以的", "好", "好吧", "行", "允许", "OK", "yes, go ahead", "Sure."] {
            #expect(Call.answers(yes) == true, "\(yes)")
        }
    }

    @Test func aWordThatMeansNoRefuses() {
        for no in ["不行", "不可以", "别", "拒绝", "算了吧", "No.", "nope"] {
            #expect(Call.answers(no) == false, "\(no)")
        }
    }

    @Test func aSoundOrASentenceIsNoAnswer() {
        for neither in ["嗯", "啊", "可以帮我看看测试吗", "好像不太对", "no idea", "不好说", ""] {
            #expect(Call.answers(neither) == nil, "\(neither)")
        }
    }
}
