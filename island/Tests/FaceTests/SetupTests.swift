import Testing

@testable import Face

private let unmet: [Need: Standing] = [.microphone: .unmet, .voice: .unmet, .claude: .unmet]

@Suite struct FirstRun {
    @Test func aStageAsksForOneThingAndThenTheNext() {
        #expect(Stage.hello.next(unmet) == .microphone)
        #expect(Stage.microphone.next(unmet) == .voice)
        #expect(Stage.voice.next(unmet) == .claude)
        #expect(Stage.claude.next(unmet) == .ready)
        #expect(Stage.ready.next(unmet) == .ready)
    }

    @Test func whatTheMacHasAlreadyIsNotAskedForAgain() {
        #expect(Stage.hello.next([.microphone: .met, .voice: .met, .claude: .unmet]) == .claude)
        #expect(Stage.hello.next([.microphone: .met, .voice: .met, .claude: .met]) == .ready)
        // What was refused, or is not there to ask, still has its page: it says what to do.
        #expect(Stage.microphone.next([.microphone: .met, .voice: .refused("no"), .claude: .absent]) == .voice)
        #expect(Stage.voice.next([.microphone: .met, .voice: .unmet, .claude: .absent]) == .claude)
    }

    @Test func aStageCanAlwaysBeLeft() {
        for stage in Stage.allCases {
            for standing: Standing in [.unmet, .asking, .met, .refused("why"), .absent] {
                let page = Page(stage, standing: [.microphone: standing, .voice: standing, .claude: standing])
                let ways = ([page.main].compactMap { $0 } + page.other).map(\.deed)
                // While an answer is awaited there is nothing to press but what leaves; the key's
                // page is left by its key or by "Not Now".
                #expect(ways.contains(.next) || ways.contains(.done), "\(stage) \(standing)")
            }
        }
    }

    @Test func theMicrophoneIsAskedForOnceAndThenSentFor() {
        #expect(Page(.microphone, standing: unmet).main == Page.Act(label: "Allow Microphone", deed: .wish(.microphone)))
        let asking = Page(.microphone, standing: unmet.merging([.microphone: .asking]) { $1 })
        #expect(asking.main == nil)
        #expect(asking.waiting != nil)
        let refused = Page(.microphone, standing: unmet.merging([.microphone: .refused("It is off.")]) { $1 })
        #expect(refused.main?.label == "Open System Settings")
        #expect(refused.trouble == "It is off.")
        #expect(Page(.microphone, standing: unmet.merging([.microphone: .met]) { $1 }).main?.deed == .next)
    }

    @Test func aKeyIsTypedWhereItsCostIsSaid() {
        let page = Page(.voice, standing: unmet)
        #expect(page.field)
        #expect(page.main?.deed == .key)
        #expect(page.small?.contains("bills by the minute") == true)
        #expect(page.other.map(\.deed) == [.wish(.site(.moss)), .next])
        #expect(Page(.voice, standing: unmet.merging([.voice: .refused("Not this one.")]) { $1 }).trouble == "Not this one.")
    }

    @Test func aMacWithoutClaudeCodeIsToldWhereToGetIt() {
        let page = Page(.claude, standing: unmet.merging([.claude: .absent]) { $1 })
        #expect(page.main?.deed == .next)
        #expect(page.other.map(\.deed) == [.wish(.site(.claude))])
        #expect(Page(.claude, standing: unmet).main?.deed == .wish(.claude(true)))
    }

    @Test func theLastPageSaysWhatThereIsToTry() {
        let voiced = unmet.merging([.voice: .met]) { $1 }
        #expect(Page(.ready, standing: voiced).title == "Just say it")
        #expect(Page(.ready, standing: voiced, heard: true).title == "It heard you")
        // How a job is handed over is said in three steps, with a project of the person's own.
        let steps = Page(.ready, standing: voiced, place: "cesium").steps
        #expect(steps.map(\.label) == ["SAY", "TAB", "HEAR"])
        #expect(steps[0].words.contains("in cesium"))
        // With no voice there is nothing to say to it, and the page does not ask for it.
        #expect(Page(.ready, standing: unmet).steps.isEmpty)
        #expect(Page(.ready, standing: voiced, login: true).login)
        #expect(Page(.ready, standing: voiced).main?.deed == .done)
    }

    @Test @MainActor func nextMovesTheWindowAndNothingMovesSettings() {
        let setup = Setup()
        setup.next()
        #expect(setup.stage == nil)
        setup.stage = .hello
        setup.standing[.microphone] = .met
        setup.next()
        #expect(setup.stage == .voice)
    }
}
