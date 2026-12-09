import Foundation
import Hand
import Sessions
import Testing

@testable import Face
@testable import taco

private let unmet: [Need: Standing] = [.microphone: .unmet, .voice: .unmet, .claude: .unmet]

@Suite struct FirstRun {
    @Test func aStageAsksForOneThingAndThenTheNext() {
        #expect(Stage.hello.next(unmet) == .microphone)
        #expect(Stage.microphone.next(unmet) == .voice)
        #expect(Stage.voice.next(unmet) == .claude)
        #expect(Stage.claude.next(unmet) == .lesson)
        #expect(Stage.lesson.next(unmet) == .ready)
        #expect(Stage.ready.next(unmet) == .ready)
    }

    @Test func whatTheMacHasAlreadyIsNotAskedForAgain() {
        #expect(Stage.hello.next([.microphone: .met, .voice: .met, .claude: .unmet]) == .claude)
        // How taco is used is shown to everyone, whatever their Mac has.
        #expect(Stage.hello.next([.microphone: .met, .voice: .met, .claude: .met]) == .lesson)
        // What was refused, or is not there to ask, still has its page: it says what to do.
        #expect(Stage.microphone.next([.microphone: .met, .voice: .refused("no"), .claude: .absent]) == .voice)
        #expect(Stage.voice.next([.microphone: .met, .voice: .unmet, .claude: .absent]) == .claude)
    }

    @Test func aStageIsLeftOnlyWithWhatItAsksFor() {
        for stage in Stage.allCases {
            for standing: Standing in [.unmet, .asking, .refused("why"), .absent] {
                let page = Page(stage, standing: [.microphone: standing, .voice: standing, .claude: standing])
                let ways = ([page.main].compactMap { $0 } + page.other).map(\.deed)
                guard stage.need != nil else { continue }
                // taco works when the first run is over, so what it needs is not skipped...
                #expect(!ways.contains(.next) && !ways.contains(.done), "\(stage) \(standing)")
                // ...and there is always something to do about it, but wait for an answer.
                #expect(page.main != nil || standing == .asking, "\(stage) \(standing)")
            }
        }
        #expect(Page(.hello, standing: unmet).main?.deed == .next)
        #expect(Page(.lesson, standing: unmet).main?.deed == .next)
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
        #expect(page.other.map(\.deed) == [.wish(.site(.moss))])
        // What is typed, and where one is got, are the chosen far end's.
        let served = Page(.voice, standing: unmet, far: .cesium)
        #expect(served.words.contains("server address"))
        #expect(served.other.map(\.label) == ["How to Serve One"] && served.other.map(\.deed) == [.wish(.site(.cesium))])
        #expect(Page(.voice, standing: unmet.merging([.voice: .refused("Not this one.")]) { $1 }).trouble == "Not this one.")
    }

    @Test func aMacWithoutCodexOffersTheCodexInstallerByDefault() {
        let page = Page(.claude, standing: unmet.merging([.claude: .absent]) { $1 })
        #expect(page.main?.deed == .wish(.find))
        #expect(page.other.map(\.deed) == [.wish(.site(.codex))])
    }

    @Test func aMacWithoutClaudeCodeIsToldWhereToGetItAndLookedAtAgain() {
        let page = Page(.claude, standing: unmet.merging([.claude: .absent]) { $1 }, codingName: "Claude Code")
        #expect(page.main?.deed == .wish(.find))
        #expect(page.other.map(\.deed) == [.wish(.site(.claude))])
        #expect(Page(.claude, standing: unmet, codingName: "Claude Code").main?.deed == .wish(.claude(true)))
    }

    @Test func theLastPageSaysWhatThereIsToTry() {
        let voiced = unmet.merging([.voice: .met]) { $1 }
        #expect(Page(.ready, standing: voiced).title == "Try it now")
        #expect(Page(.ready, standing: voiced, heard: true).title == "It heard you")
        // How a job is handed over is said in three steps, with a project of the person's own.
        let steps = Page(.ready, standing: voiced, place: "cesium").steps
        #expect(steps.map(\.label) == ["SAY", "TAB", "HEAR"])
        #expect(steps[0].words.contains("in cesium"))
        #expect(Page(.ready, standing: voiced, login: true).login)
    }

    @Test func theLastPageFollowsTheFirstJobToItsEnd() {
        let voiced = unmet.merging([.voice: .met]) { $1 }
        let states = { (first: First) in Page(.ready, standing: voiced, first: first).steps.map(\.state) }
        #expect(states(.asking) == [.now, .later, .later])
        #expect(states(.offered) == [.past, .now, .later])
        #expect(states(.working("")) == [.past, .past, .now])
        #expect(states(.done) == [.past, .past, .now])
        #expect(states(.told) == [.past, .past, .past])
        // What Claude Code is doing is said where what comes of it will be.
        #expect(Page(.ready, standing: voiced, first: .working("Bash  git log")).steps[2].words == "Bash  git log")
        // Until taco has said what came of it the page can only be skipped; then it is done.
        #expect(Page(.ready, standing: voiced).main?.deed == .wish(.project))
        #expect(Page(.ready, standing: voiced, place: "cesium").main == nil)
        #expect(Page(.ready, standing: voiced).other.map(\.deed) == [.done])
        #expect(Page(.ready, standing: voiced, first: .told).main?.deed == .done)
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

@Suite @MainActor struct BackendSettings {
    @Test func aWishIsKeptAndShownOnTheNextLaunch() throws {
        let suite = "taco-tests.\(UUID())"
        let defaults = try #require(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }

        let app = App(.init(), backendDefaults: defaults, environment: [:])
        #expect(app.setup.coding.backend == .codex)
        #expect(!app.setup.coding.overridden)

        app.setup.wish(.codingBackend(.claude))
        #expect(app.setup.coding.backend == .claude)
        #expect(Mac.savedCodingBackend(in: defaults) == "claude")

        let reopened = try #require(UserDefaults(suiteName: suite))
        #expect(CodingBackend.resolve(environment: [:], saved: Mac.savedCodingBackend(in: reopened)).backend == .claude)
    }

    @Test func anEnvironmentOverrideDisablesThePickerAndIgnoresTheWish() throws {
        let suite = "taco-tests.\(UUID())"
        let defaults = try #require(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }

        Mac.saveCodingBackend(.claude, in: defaults)
        let app = App(.init(), backendDefaults: defaults, environment: ["TACO_CODING_BACKEND": "codex"])
        #expect(app.setup.coding.overridden)
        #expect(app.setup.coding.backend == .codex)

        app.setup.wish(.codingBackend(.codex))
        #expect(Mac.savedCodingBackend(in: defaults) == "claude")
        #expect(app.setup.coding.backend == .codex)
    }
}

/// How taco is used, shown before it is.
@Suite @MainActor struct Lessons {
    private func lesson(at beat: Int) -> Lesson {
        let island = Island()
        island.silent = true
        let lesson = Lesson(island: island)
        lesson.begin(beat)
        return lesson
    }

    @Test func eachBeatBeginsWhereTheOneBeforeLeftTheNotch() {
        // Before anything is said, there is nothing under the notch.
        #expect(lesson(at: 0).island.table.rows.isEmpty)
        #expect(lesson(at: 0).island.line.order == nil)
        // Something was said: a job waits for Tab.
        #expect(lesson(at: 1).island.line.order != nil)
        #expect(lesson(at: 1).island.table.rows.isEmpty)
        // It was sent: Claude Code is at work on it, and nothing waits.
        for beat in Lesson().beatIndices where beat >= 2 {
            let at = lesson(at: beat)
            #expect(at.island.line.order == nil)
            #expect(at.island.table.rows.map(\.phase) == [.working], "\(beat)")
            #expect(at.beat == beat)
            #expect(at.key == nil)
        }
    }
}

/// What a job is when it is shown to someone else.
@Suite struct Stories {
    @Test func aStoryIsTheLastJobAskedAndWhatCameOfIt() {
        let row = Row(id: "s", name: "看看这周", cwd: "/Users/a/cesium", phase: .done)
        let said: [Said] = [
            .you("fix the build"), .claude("Fixed."),
            .you("what did I get done in cesium this week?"),
            .tools([Doing(tool: "Bash", what: "git log"), Doing(tool: "Read", what: "CHANGELOG.md")], failed: 0),
            .claude("Looking."), .tools([Doing(tool: "Bash", what: "git diff --stat")], failed: 1),
            .claude("Three things: the scheduler, the island, the docs."),
        ]
        let story = Story(row: row, said: said)
        #expect(story?.asked == "what did I get done in cesium this week?")
        #expect(story?.tools == 3)
        #expect(story?.result == "Three things: the scheduler, the island, the docs.")
        #expect(story?.project == "cesium")
        // Nothing to show before anything came of it.
        #expect(Story(row: row, said: [.you("hi"), .tools([Doing(tool: "Bash")], failed: 0)]) == nil)
    }
}
