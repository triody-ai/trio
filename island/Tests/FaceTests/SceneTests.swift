import CoreGraphics
import Testing

@testable import Face
import Sessions

private func row(_ id: String, _ phase: Phase = .idle, at: Double = 0) -> Row {
    Row(id: id, name: id, cwd: "/w/\(id)", phase: phase, at: at)
}

private let ask = Ask(id: "e1", tool: "Bash", what: "ls")

@Suite struct Scenes {
    @Test func asleepTheRingBreathesAndTheNotchSaysHowToWakeIt() {
        var line = Line()
        line.silence = .asleep
        #expect(Scene(rows: [], line: line, hovering: false).voice == .asleep)
        #expect(Scene(rows: [], line: line, hovering: false).size == .closed)
        #expect(!line.on)
    }

    @Test func aQuietNotchIsClosedAndOff() {
        let scene = Scene(rows: [row("a"), row("b")], line: Line(), hovering: false)
        #expect(scene.size == .closed)
        #expect(scene.voice == .off)
        #expect(scene.dots.isEmpty)
    }

    @Test func anOpenLineListens() {
        var line = Line()
        line.silence = nil
        #expect(Scene(rows: [], line: line, hovering: false).voice == .listening)
    }

    @Test func aCallOpensTheBarAndTheVoiceIsWhoeverSpeaks() {
        var line = Line()
        (line.silence, line.talking, line.replied) = (nil, true, true)
        #expect(Scene(rows: [], line: line, hovering: false).size == .call)
        #expect(Scene(rows: [], line: line, hovering: false).voice == .listening)
        line.you = 0.6
        #expect(Scene(rows: [], line: line, hovering: false).voice == .you(0.6))
        line.taco = 0.8
        #expect(Scene(rows: [], line: line, hovering: false).voice == .taco(0.8))
    }

    @Test func theRingTakesUpAVoiceTheMomentTheMacHearsIt() {
        var line = Line()
        (line.silence, line.you) = (nil, 0.9)
        #expect(Scene(rows: [], line: line, hovering: false).voice == .you(0.9))
        // A microphone that is closed hears nothing, whatever a meter says.
        line.silence = .off
        #expect(Scene(rows: [], line: line, hovering: false).voice == .off)
    }

    @Test func aVoiceWidensTheNotchAndOnlyAnAnswerBringsItDown() {
        let notch = CGSize(width: 185, height: 34)
        var line = Line()
        (line.silence, line.voiced) = (nil, true)
        let heard = Scene(rows: [], line: line, hovering: false)
        #expect(heard.size == .wide)
        #expect(heard.frame(notch: notch) == CGSize(width: Scene.wide, height: notch.height))
        // The model has made words of it, and has not answered: they may be to someone else.
        (line.talking, line.heard) = (true, "几点了")
        #expect(Scene(rows: [], line: line, hovering: false).size == .wide)
        // Nobody is heard any more, and nobody answered: the notch is the notch again.
        line.voiced = false
        #expect(Scene(rows: [], line: line, hovering: false).size == .closed)
        // taco answers: the notch comes down with its words.
        (line.said, line.replied) = ("三点。", true)
        #expect(Scene(rows: [], line: line, hovering: false).size == .call)
        // A line that is not open widens for nobody.
        var off = Line()
        off.voiced = true
        #expect(Scene(rows: [], line: off, hovering: false).size == .closed)
    }

    @Test func hoveringOpensTheListWhateverElseIsOn() {
        var line = Line()
        line.talking = true
        #expect(Scene(rows: [], line: line, hovering: true).size == .open)
    }

    @Test func aLineBeingDialledIsNeitherOffNorListening() {
        var line = Line()
        line.silence = .dialling
        #expect(Scene(rows: [], line: line, hovering: false).voice == .waking)
        #expect(line.on)
        for silence: Silence in [.off, .unset, .deaf, .barred, .unpaid] {
            line.silence = silence
            #expect(Scene(rows: [], line: line, hovering: false).voice == .off)
            #expect(!line.on)
        }
    }

    @Test func beingTurnedOnOrOffIsSaidUnderTheNotchUnlessAPersonIsLookingAtIt() {
        var line = Line()
        line.turned = false
        #expect(Scene(rows: [], line: line, hovering: false).size == .call)
        #expect(Scene(rows: [], line: line, hovering: true).size == .open)
    }

    @Test func aNotchAPersonOpenedSaysWhyTacoHearsOrDoesNot() {
        let asking = Row(id: "a", name: "a", cwd: "/w", phase: .asking(Ask(id: "e1", tool: "Bash", what: "ls")))
        let opened = Scene(rows: [asking], line: Line(), hovering: true)
        let itself = Scene(rows: [asking], line: Line(), hovering: false)
        #expect(opened.footed)
        #expect(!itself.footed)
        let notch = CGSize(width: 185, height: 34)
        #expect(opened.frame(notch: notch).height - itself.frame(notch: notch).height == Scene.foot - Scene.below)
    }

    @Test func anOfferIsShownWhateverElseIs() {
        var line = Line()
        for fate: Fate in [.offered, .sent, .lost("Workspace not trusted.")] {
            line.order = Order(task: "t", project: "cesium", fate: fate)
            // Nobody need be speaking, and a mouse over the notch does not put it away.
            #expect(Scene(rows: [row("a")], line: line, hovering: false).size == .call)
            let hovered = Scene(rows: [row("a")], line: line, hovering: true)
            #expect(hovered.size == .call && !hovered.footed)
        }
    }

    @Test func aJobThatWasSentIsADotAmongTheSessionsBeforeClaudeCodeSaysSo() {
        var line = Line()
        line.order = Order(task: "t", project: "cesium")
        #expect(Scene(rows: [row("a", .working)], line: line, hovering: false).dots == [.working])
        line.order?.fate = .sent
        #expect(Scene(rows: [row("a", .working)], line: line, hovering: false).dots == [.working, .working])
        line.order?.fate = .going
        let going = Scene(rows: [row("a", .working)], line: line, hovering: false)
        #expect(going.dots == [.working, .working])
    }

    @Test func theCardStaysWhileTheJobGoesAndIsAsHighWhenItHasGone() {
        var line = Line()
        line.order = Order(task: "查一下南昌和上海今天的天气\n看看明天会不会下雨", project: "life-os")
        let notch = CGSize(width: 185, height: 32)
        let offered = Scene(rows: [], line: line, hovering: false)
        for fate in [Fate.sent, .going, .started] {
            line.order?.fate = fate
            let going = Scene(rows: [], line: line, hovering: true)
            // It is what a person is waiting on, mouse or none; and nothing is left to send.
            #expect(going.size == .call && going.order?.fate == fate && going.tab == nil && going.listed.isEmpty)
            #expect(going.frame(notch: notch) == offered.frame(notch: notch))
        }
    }

    @Test func aJobOfSeveralThingsHasALineForEach() {
        #expect(Scene.lines(of: "查一下南昌和上海今天的天气", size: Scene.task, most: 6) == 1)
        #expect(Scene.lines(of: "查一下南昌和上海今天的天气\n看看明天会不会下雨", size: Scene.task, most: 6) == 2)
        #expect(Scene.most(of: "a\nb\nc\nd\ne\nf\ng") == 6)
        var one = Line(), two = Line()
        one.order = Order(task: "查一下南昌今天的天气", project: "life-os")
        two.order = Order(task: "查一下南昌今天的天气\n看看明天会不会下雨", project: "life-os")
        let notch = CGSize(width: 185, height: 32)
        #expect(Scene(rows: [], line: two, hovering: false).frame(notch: notch).height - Scene(rows: [], line: one, hovering: false).frame(notch: notch).height == Scene.line)
    }

    @Test func aSessionTacoHasJustBegunIsSeenToStartOnItsJob() {
        var begun = row("a", .working)
        begun.doing = Doing(tool: "Bash", what: "cargo test")
        let scene = Scene(rows: [begun, row("b", .working)], line: Line(), hovering: false, fresh: "a")
        #expect(scene.size == .open && scene.listed.map(\.id) == ["a"])
        // It does not light up, and there is nothing of it to hear yet.
        #expect(scene.pulse == nil && scene.tab == nil)
        let notch = CGSize(width: 185, height: 34)
        #expect(scene.frame(notch: notch).height == 34 + Scene.above + Scene.row + Scene.doing + Scene.below)
        // One that works and was not just begun opens nothing: the notch widens, and is no lower.
        let working = Scene(rows: [begun], line: Line(), hovering: false)
        #expect(working.size == .live && working.frame(notch: notch).height == 34)
    }

    @Test func whatIsSaidToChangeAnOfferHasALineOfItsOwn() {
        let notch = CGSize(width: 185, height: 34)
        var line = Line()
        line.order = Order(task: "t", project: "cesium")
        let offered = Scene(rows: [], line: line, hovering: false)
        line.amend = "只看调度器的"
        let amending = Scene(rows: [], line: line, hovering: false)
        #expect(!offered.amending && amending.amending)
        #expect(amending.frame(notch: notch).height - offered.frame(notch: notch).height == Scene.amend)
        // It can still be sent as it stands.
        #expect(amending.tab == .send)
        line.order?.fate = .lost("no")
        #expect(!Scene(rows: [], line: line, hovering: false).amending)
    }

    @Test func tacoAnswersUnderWhatItWasTold() {
        let notch = CGSize(width: 185, height: 34)
        var line = Line()
        (line.talking, line.heard, line.replied) = (true, "几点了", true)
        let heard = Scene(rows: [], line: line, hovering: false)
        line.said = "三点。"
        let answered = Scene(rows: [], line: line, hovering: false)
        #expect(!heard.answered && answered.answered)
        #expect(answered.frame(notch: notch).height - heard.frame(notch: notch).height == Scene.reply)
        // An offer is the answer, once there is one.
        line.order = Order(task: "t", project: "cesium")
        #expect(!Scene(rows: [], line: line, hovering: false).answered)
    }

    @Test func whatASessionIsDoingIsSaidAsAPersonWould() {
        #expect(Doing(tool: "Read", what: "/w/core/src/sched/deadline.rs").line == "Reading deadline.rs")
        #expect(Doing(tool: "Edit", what: "/w/a.swift").line == "Editing a.swift")
        #expect(Doing(tool: "Bash", what: "cargo test\n  --all").line == "Running cargo test")
        #expect(Doing(tool: "Grep", what: "fn deadline").line == "Searching for fn deadline")
        #expect(Doing(tool: "WebFetch", what: "https://docs.rs/tokio/latest").line == "Reading docs.rs")
        #expect(Doing(tool: "mcp__x__y", what: "").line == "mcp__x__y")
        #expect(Doing(tool: "", what: "Starting Claude Code").line == "Starting Claude Code")
    }

    @Test func anOfferHasRoomForWhereItGoesAndItsKeysAndOneWithLongWordsForTwoLines() {
        let notch = CGSize(width: 185, height: 34)
        var line = Line()
        func height(_ task: String, _ fate: Fate) -> CGFloat {
            line.order = Order(task: task, project: "cesium", fate: fate)
            return Scene(rows: [], line: line, hovering: false).frame(notch: notch).height
        }
        // Over its words is where it goes, and under them the keys: a job that did not go has neither.
        #expect(height("修测试", .offered) - height("修测试", .lost("no")) > Scene.route + Scene.waiting - Scene.caption + Scene.line)
        // The card does not move under the key that is being pressed.
        #expect(height("修测试", .sent) == height("修测试", .offered))
        #expect(height(String(repeating: "整理纪要", count: 12), .offered) - height("修测试", .offered) == Scene.line)
    }

    @Test func whatStoppedSaysWhatItDidAsSoonAsTheListIsOpen() {
        var done = row("a", .done)
        done.said = "written"
        let scene = Scene(rows: [done, row("b", .working)], line: Line(), hovering: true)
        #expect(scene.unfolded == ["a"])
    }

    @Test func theDotsAreTheSessionsThatAreNotIdle() {
        let scene = Scene(rows: [row("a"), row("b", .working), row("c", .done)], line: Line(), hovering: false)
        #expect(scene.dots == [.working, .done])
    }

    @Test func theListPutsTheNewestFirst() {
        let rows = [row("old", .done, at: 1), row("new", .working, at: 9), row("mid", .idle, at: 5)]
        #expect(Scene(rows: rows, line: Line(), hovering: true).listed.map(\.id) == ["new", "mid", "old"])
        // Sessions that did something at the same moment stay in the order they are named.
        #expect(Scene(rows: [row("a"), row("b")], line: Line(), hovering: true).listed.map(\.id) == ["a", "b"])
    }

    @Test func allButTheNewestAreFoldedUntilTheyAreAskedFor() {
        let notch = CGSize(width: 185, height: 34)
        let rows = (1...5).map { row("s\($0)", $0 == 2 ? .working : .idle, at: Double($0)) }
        let folded = Scene(rows: rows, line: Line(), hovering: true)
        #expect(folded.listed.map(\.id) == ["s5", "s4", "s3"])
        #expect(folded.folded == 2)
        let unfolded = Scene(rows: rows, line: Line(), hovering: true, all: true)
        #expect(unfolded.folded == 0)
        #expect(unfolded.frame(notch: notch).height - folded.frame(notch: notch).height == 2 * Scene.row - Scene.fold)
        // As many as a person chose; none folded where there are no more.
        #expect(Scene(rows: rows, line: Line(), hovering: true, shown: 1).listed.map(\.id) == ["s5"])
        #expect(Scene(rows: Array(rows.prefix(3)), line: Line(), hovering: true).folded == 0)
    }

    @Test func whatAsksForYouIsNeverFoldedAway() {
        let rows = [row("ask", .asking(ask), at: 1)] + (2...5).map { row("s\($0)", at: Double($0)) }
        let scene = Scene(rows: rows, line: Line(), hovering: true)
        #expect(scene.listed.map(\.id) == ["s5", "s4", "s3", "ask"])
        #expect(scene.folded == 1)
    }

    @Test func theNotchIsAsLargeAsWhatItShows() {
        let notch = CGSize(width: 185, height: 34)
        let closed = Scene(rows: [], line: Line(), hovering: false).frame(notch: notch)
        #expect(closed == CGSize(width: 185 + 2 * Scene.wing, height: 34))
        let rows = [row("a", .asking(Ask(id: "", tool: "", what: "a permission"))), row("b", .working)]
        let open = Scene(rows: rows, line: Line(), hovering: true).frame(notch: notch)
        #expect(open.height == 34 + Scene.above + Scene.row + Scene.asked + Scene.row + Scene.foot)
        #expect(open.width > closed.width)
    }

    @Test func aBriefMakesTheCallTaller() {
        let notch = CGSize(width: 185, height: 34)
        var line = Line()
        line.talking = true
        let plain = Scene(rows: [], line: line, hovering: false).frame(notch: notch)
        line.order = Order(task: "t", project: "s")
        #expect(Scene(rows: [], line: line, hovering: false).frame(notch: notch).height > plain.height)
    }

    @Test func aSessionThatCanBeAnsweredOpensTheNotchByItself() {
        let scene = Scene(rows: [row("a", .working), row("b", .asking(ask))], line: Line(), hovering: false)
        #expect(scene.size == .open)
        #expect(scene.listed.map(\.id) == ["b"])
    }

    @Test func oneClaudeCodeOnlyListsAsWaitingDoesNot() {
        let listed = Ask(id: "", tool: "", what: "a permission")
        #expect(Scene(rows: [row("a", .asking(listed))], line: Line(), hovering: false).size == .closed)
    }

    @Test func aSessionThatHasJustStoppedShowsItsLastWords() {
        var done = row("a", .done)
        done.said = "written"
        let scene = Scene(rows: [done, row("b", .working)], line: Line(), hovering: false, fresh: "a")
        #expect(scene.size == .open)
        #expect(scene.listed.map(\.id) == ["a"])
        #expect(scene.unfolded == ["a"])
        #expect(Scene(rows: [done], line: Line(), hovering: false).size == .closed)
    }

    @Test func aCallIsNotInterruptedByASession() {
        var line = Line()
        (line.talking, line.replied) = (true, true)
        #expect(Scene(rows: [row("b", .asking(ask))], line: line, hovering: false).size == .call)
    }
}

@Suite struct Keys {
    private func done(_ id: String) -> Row {
        var row = row(id, .done)
        row.said = "written"
        return row
    }

    @Test func tabIsTakenForNothingWhileTheNotchOffersNothing() {
        var line = Line()
        line.hears = ["a"]
        #expect(Scene(rows: [row("a", .working)], line: line, hovering: false).tab == nil)
        // What stopped a while ago is under no notch that opened by itself.
        #expect(Scene(rows: [done("a")], line: line, hovering: false).tab == nil)
        line.talking = true
        #expect(Scene(rows: [done("a")], line: line, hovering: false).tab == nil)
    }

    @Test func tabSendsWhatIsOfferedAndNothingElseWhileItIs() {
        var line = Line()
        (line.order, line.hears) = (Order(task: "t", project: "cesium"), ["a"])
        #expect(Scene(rows: [done("a")], line: line, hovering: false, fresh: "a").tab == .send)
        line.order?.fate = .sent
        #expect(Scene(rows: [done("a")], line: line, hovering: false, fresh: "a").tab == nil)
        line.order?.fate = .lost("no")
        #expect(Scene(rows: [done("a")], line: line, hovering: false, fresh: "a").tab == nil)
    }

    @Test func tabHearsTheSessionThatHasJustStopped() {
        var line = Line()
        line.hears = ["a", "b"]
        let scene = Scene(rows: [done("a"), done("b")], line: line, hovering: false, fresh: "b")
        #expect(scene.tab == .hear("b") && scene.pulse == "b")
        // One taco cannot say anything of has no key.
        line.hears = ["a"]
        #expect(Scene(rows: [done("a"), done("b")], line: line, hovering: false, fresh: "b").tab == nil)
    }

    @Test func onceAskedTheKeyIsGivenBackWhileTacoIsAboutToSpeak() {
        var line = Line()
        (line.hears, line.telling) = (["a"], "a")
        let scene = Scene(rows: [done("a")], line: line, hovering: false, fresh: "a")
        #expect(scene.tab == nil && scene.listed.map(\.id) == ["a"])
    }

    @Test func underAMouseTabHearsTheOneThingThatStopped() {
        var line = Line()
        line.hears = ["a", "b"]
        #expect(Scene(rows: [done("a"), row("c", .working)], line: line, hovering: true).tab == .hear("a"))
        // Of two, a key cannot say which.
        #expect(Scene(rows: [done("a"), done("b")], line: line, hovering: true).tab == nil)
    }

    @Test func aWordSaidInTheRoomDoesNotKeepWhatTacoCanTellOfOffTheNotch() {
        var line = Line()
        (line.hears, line.talking, line.heard) = (["a"], true, "好。")
        let scene = Scene(rows: [done("a")], line: line, hovering: false, fresh: "a")
        #expect(scene.size == .open && scene.tab == .hear("a"))
        // taco's speaking does.
        (line.said, line.replied) = ("南昌今天多云。", true)
        #expect(Scene(rows: [done("a")], line: line, hovering: false, fresh: "a").tab == nil)
        // And one it cannot tell of waits for the conversation, as it did.
        (line.hears, line.said) = ([], "")
        #expect(Scene(rows: [done("a")], line: line, hovering: false, fresh: "a").size == .call)
    }

    @Test func theNotchLightsUpOnlyForWhatHasJustStopped() {
        #expect(Scene(rows: [done("a")], line: Line(), hovering: false, fresh: "a").pulse == "a")
        #expect(Scene(rows: [done("a")], line: Line(), hovering: true).pulse == nil)
        #expect(Scene(rows: [row("a", .working)], line: Line(), hovering: false, fresh: "a").pulse == nil)
    }
}

@Suite struct Sounds {
    @Test func aSessionThatBeginsToAskIsHeard() {
        #expect(Sound(from: [row("a", .working)], to: [row("a", .asking(ask))]) == .asks)
    }

    @Test func aSessionThatStopsIsHeard() {
        #expect(Sound(from: [row("a", .working)], to: [row("a", .done)]) == .done)
    }

    @Test func aStopTacoCanTellOfIsNotHeardHereButWhenTabCanAskForIt() {
        #expect(Sound(from: [row("a", .working)], to: [row("a", .done)], told: ["a"]) == nil)
        #expect(Sound(from: [row("a", .working), row("b", .working)], to: [row("a", .done), row("b", .done)], told: ["a"]) == .done)
        #expect(Sound(from: [row("a", .working)], to: [row("a", .asking(ask))], told: ["a"]) == .asks)
    }

    @Test func askingIsHeardOverStopping() {
        #expect(Sound(from: [row("a", .working), row("b", .working)], to: [row("a", .done), row("b", .asking(ask))]) == .asks)
    }

    @Test func whatDidNotChangeMakesNoSound() {
        #expect(Sound(from: [row("a", .done)], to: [row("a", .done), row("b")]) == nil)
        #expect(Sound(from: [row("a", .idle)], to: [row("a", .working)]) == nil)
    }

    @Test(arguments: Sound.allCases)
    func everySoundIsShortAndNeverClips(sound: Sound) {
        let samples = sound.samples()
        #expect(samples.count > 4000 && samples.count < 22050)
        #expect(samples.allSatisfy { abs($0) <= 0.2 })
        #expect(samples.first == 0 && abs(samples.last!) < 0.01)
    }
}

@Suite struct Finished {
    @MainActor @Test func aJobTacoCanTellOfStaysDoneUntilItIsHeard() {
        let island = Island()
        island.silent = true
        island.change {
            $0.seed([Row(id: "a", name: "a", cwd: "/w", phase: .working), Row(id: "b", name: "b", cwd: "/w", phase: .working)])
            $0.take(Event(kind: .stopped, session: "a", said: "done"))
            $0.take(Event(kind: .stopped, session: "b", said: "done"))
        }
        island.line.hears = ["a"]
        island.glanced()
        // Looked at and put away: what taco can tell of is still to be heard; the rest was seen.
        #expect(island.table["a"]?.phase == .done)
        #expect(island.table["b"]?.phase == .idle)
    }
}

/// Where the card and the session are, on a screen.
@Suite struct Spreads {
    @Test func theCardLandsUnderTheNotchAndMakesRoomForTheSessionOnAnyScreen() {
        for screen in [CGSize(width: 1512, height: 982), CGSize(width: 1280, height: 800), CGSize(width: 3008, height: 1692)] {
            let spread = Spread(screen: screen)
            let both = spread.card.union(spread.talk)
            #expect(CGRect(origin: .zero, size: screen).insetBy(dx: 40, dy: 60).contains(both), "\(screen)")
            // It lands under the notch, and moves aside so that the two are centred together.
            #expect(abs(spread.alone.midX - screen.width / 2) <= 1, "\(screen)")
            #expect(abs(both.midX - screen.width / 2) <= 1, "\(screen)")
            #expect(spread.alone.size == spread.card.size && spread.alone.minY == spread.card.minY)
            // The page's proportions, never stretched; and never drawn larger than it was made.
            #expect(abs(spread.card.width / spread.card.height - 600.0 / 680) < 0.01)
            #expect(spread.zoom <= 1)
            #expect(spread.talk.minX - spread.card.maxX == Spread.gap)
            #expect(spread.talk.height == spread.card.height)
        }
    }
}

@Suite struct Healths {
    @Test func anOpenLineIsLitByHowQuicklyItAnswers() {
        #expect(Health(ping: 84).bars(nil) == .lit(3))
        #expect(Health(ping: 400).bars(nil) == .lit(2))
        #expect(Health(ping: 1800).bars(nil) == .lit(1))
        // Not yet timed, or not answering: it is still being reached for.
        #expect(Health().bars(nil) == .sweep(lost: false))
    }

    @Test func aLineThatDroppedIsSweptInRedWhileItIsDialledAgain() {
        #expect(Health().bars(.dialling) == .sweep(lost: false))
        #expect(Health(redialling: true).bars(.dialling) == .sweep(lost: true))
    }

    @Test func aLineThatCannotBeHadIsDarkAndOneThatIsNotWantedIsNotShown() {
        for silence: Silence in [.barred, .unpaid] { #expect(Health(ping: 84).bars(silence) == .lit(0)) }
        for silence: Silence in [.off, .asleep, .unset, .deaf] { #expect(Health(ping: 84).bars(silence) == .none) }
    }
}

/// A session at work is seen beside the notch, widened: its name at one side, what it does at the
/// other.
@Suite struct Lives {
    private let notch = CGSize(width: 185, height: 34)

    @Test func theSessionAtWorkThatDidSomethingLastIsTheOneBesideTheNotch() {
        let scene = Scene(rows: [row("a", .working, at: 5), row("b", .working, at: 9), row("c", .done, at: 12)], line: Line(), hovering: false)
        #expect(scene.size == .live && scene.live?.id == "b" && scene.others == 1)
        #expect(scene.frame(notch: notch) == CGSize(width: Scene.live, height: notch.height))
        #expect(scene.listed.isEmpty)
    }

    @Test func whatOpensTheNotchComesBeforeTheSessionAtWork() {
        let rows = [row("a", .working)]
        #expect(Scene(rows: rows, line: Line(), hovering: true).live == nil)
        var asking = row("b")
        asking.phase = .asking(ask)
        #expect(Scene(rows: rows + [asking], line: Line(), hovering: false).size == .open)
        var heard = Line()
        (heard.silence, heard.voiced) = (nil, true)
        #expect(Scene(rows: rows, line: heard, hovering: false).size == .wide)
        var talking = Line()
        talking.order = Order(task: "t", project: "cesium")
        #expect(Scene(rows: rows, line: talking, hovering: false).live == nil)
        // Nobody at work: the notch is the notch.
        #expect(Scene(rows: [row("a", .done)], line: Line(), hovering: false).size == .closed)
    }

}

@Suite struct Predictions {
    private var predicting: Line {
        var line = Line()
        line.predicting = "Claude"
        return line
    }

    @Test func whileTacoWorksOutWhatComesNextTheNotchWidensAndSaysWhere() {
        let scene = Scene(rows: [row("a", .working)], line: predicting, hovering: false)
        #expect(scene.size == .wide && scene.predicting == "Claude" && scene.live == nil)
    }

    @Test func whatOpensTheNotchComesBeforeIt() {
        #expect(Scene(rows: [], line: predicting, hovering: true).predicting == nil)
        var asking = row("b")
        asking.phase = .asking(ask)
        #expect(Scene(rows: [asking], line: predicting, hovering: false).predicting == nil)
        var offered = predicting
        offered.order = Order(task: "t", project: "cesium")
        #expect(Scene(rows: [], line: offered, hovering: false).predicting == nil)
    }
}
