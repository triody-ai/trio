import Foundation
import Testing

@testable import Sessions

private func hook(_ fields: [String: Any]) -> Data {
    try! JSONSerialization.data(withJSONObject: fields)
}

@Suite struct Events {
    /// The fields Claude Code 2.1.296 gave an http hook for `touch hello.txt`.
    @Test func aPermissionRequestSaysWhatIsAsked() throws {
        let event = try #require(
            Event(
                hook: hook([
                    "session_id": "s1", "hook_event_name": "PermissionRequest", "cwd": "/work/cesium",
                    "permission_mode": "default", "tool_name": "Bash",
                    "tool_input": ["command": "touch hello.txt", "description": "Create a file"],
                ]), id: "e1", at: 0))
        #expect((event.kind, event.session, event.cwd, event.tool, event.what) == (.asked, "s1", "/work/cesium", "Bash", "touch hello.txt"))
        #expect(Ask(id: event.id, tool: "Bash", what: "touch hello.txt", input: event.input).kind == .command("touch hello.txt"))
        #expect(event.offers == nil)
    }

    /// What Claude Code offers to remember with a yes is kept as it offered it, to be given back.
    @Test func whatIsOfferedWithAnAskIsKept() throws {
        let rules: [[String: Any]] = [["type": "addRules", "rules": [["toolName": "Bash", "ruleContent": "git push:*"]], "behavior": "allow", "destination": "localSettings"]]
        let event = try #require(
            Event(hook: hook(["session_id": "s1", "hook_event_name": "PermissionRequest", "tool_name": "Bash", "tool_input": ["command": "git push"], "permission_suggestions": rules])))
        var table = Table()
        table.take(event)
        guard case .asking(let ask)? = table["s1"]?.phase else { return #expect(Bool(false)) }
        #expect(ask.offer == "don\u{2019}t ask again for Bash(git push:*)")
        #expect(ask.answerable && !ask.chooses)
    }

    @Test func anEditIsAskedAsTheLinesThatGoAndCome() throws {
        let event = try #require(
            Event(hook: hook(["session_id": "s1", "hook_event_name": "PermissionRequest", "tool_name": "Edit", "tool_input": ["file_path": "/w/a.rs", "old_string": "let a = 1;", "new_string": "let a = 2;\nlet b = 3;"]])))
        #expect(Ask(id: "e", tool: "Edit", what: "/w/a.rs", input: event.input).kind == .edit(file: "/w/a.rs", [.gone("let a = 1;"), .added("let a = 2;"), .added("let b = 3;")]))
    }

    @Test func aQuestionIsAnsweredInItsOwnInput() throws {
        let questions: [[String: Any]] = [["question": "Which database?", "header": "Store", "multiSelect": false, "options": [["label": "Postgres", "description": "the usual"], ["label": "SQLite", "description": "a file"]]]]
        let event = try #require(
            Event(hook: hook(["session_id": "s1", "hook_event_name": "PermissionRequest", "tool_name": "AskUserQuestion", "tool_input": ["questions": questions]])))
        let ask = Ask(id: "e", tool: "AskUserQuestion", what: "", input: event.input)
        #expect(ask.chooses)
        #expect(ask.kind == .questions([Question(text: "Which database?", header: "Store", options: [.init(label: "Postgres", about: "the usual"), .init(label: "SQLite", about: "a file")])]))
        let given = try JSONSerialization.jsonObject(with: ask.answered(["Which database?": "SQLite"])) as? [String: Any]
        #expect(given?["answers"] as? [String: String] == ["Which database?": "SQLite"])
        #expect((given?["questions"] as? [Any])?.count == 1)
    }

    @Test func aPlanIsAskedAsThePlan() throws {
        let event = try #require(
            Event(hook: hook(["session_id": "s1", "hook_event_name": "PermissionRequest", "tool_name": "ExitPlanMode", "tool_input": ["plan": "# Plan\n1. a"]])))
        #expect(Ask(id: "e", tool: "ExitPlanMode", what: "", input: event.input).kind == .plan("# Plan\n1. a"))
    }

    @Test func aStopCarriesTheLastWords() throws {
        let event = try #require(
            Event(hook: hook(["session_id": "s1", "hook_event_name": "Stop", "cwd": "/w", "last_assistant_message": "pong"]), id: "e"))
        #expect(event.kind == .stopped)
        #expect(event.said == "pong")
    }

    @Test func aToolAboutToBeUsedSaysWhatItIsToDo() throws {
        let event = try #require(
            Event(hook: hook(["session_id": "s1", "hook_event_name": "PreToolUse", "tool_name": "Read", "tool_input": ["file_path": "/w/a.rs"]]), id: "e", at: 0))
        #expect((event.kind, event.tool, event.what) == (.using, "Read", "/w/a.rs"))
    }

    @Test(arguments: ["Notification", "SubagentStop", "PreCompact"])
    func aHookTheTableTakesNoNoteOfIsNoEvent(name: String) {
        #expect(Event(hook: hook(["session_id": "s1", "hook_event_name": name])) == nil)
    }

    @Test func whatIsNoHookIsNoEvent() {
        #expect(Event(hook: Data("not json".utf8)) == nil)
        #expect(Event(hook: hook(["hook_event_name": "Stop"])) == nil)
    }
}

@Suite struct Phases {
    private func table(after events: Event...) -> Table {
        var table = Table()
        for event in events { table.take(event) }
        return table
    }

    @Test func aSessionIsNamedByItsFirstHook() {
        let started = Event(kind: .started, session: "s1", cwd: "/work/cesium")
        let table = table(after: started)
        #expect(table.rows == [Row(id: "s1", name: "cesium", cwd: "/work/cesium", at: started.at)])
    }

    @Test func aTitleRenamesIt() {
        let table = table(
            after: Event(kind: .started, session: "s1", cwd: "/work/cesium"),
            Event(kind: .prompt, session: "s1", cwd: "/work/cesium", title: "meeting notes"))
        #expect(table["s1"]?.name == "meeting notes")
    }

    @Test func aPromptAndAToolAreWork() {
        #expect(table(after: Event(kind: .prompt, session: "s1"))["s1"]?.phase == .working)
        #expect(table(after: Event(kind: .tool, session: "s1"))["s1"]?.phase == .working)
    }

    @Test func whatASessionIsDoingIsTheToolItUsesAndHowManyItHasUsed() {
        var table = table(
            after: Event(kind: .prompt, session: "s1"),
            Event(kind: .using, session: "s1", tool: "Read", what: "/w/a.rs"))
        #expect(table["s1"]?.doing == Doing(tool: "Read", what: "/w/a.rs") && table["s1"]?.used == 0)
        _ = table.take(Event(kind: .tool, session: "s1", tool: "Read", what: "/w/a.rs"))
        _ = table.take(Event(kind: .using, session: "s1", tool: "Bash", what: "cargo test"))
        #expect(table["s1"]?.doing == Doing(tool: "Bash", what: "cargo test") && table["s1"]?.used == 1)
        // What stopped is doing nothing, and the next prompt counts from none.
        _ = table.take(Event(kind: .stopped, session: "s1", said: "done"))
        #expect(table["s1"]?.doing == nil && table["s1"]?.used == 1)
        _ = table.take(Event(kind: .prompt, session: "s1"))
        #expect(table["s1"]?.used == 0)
    }

    @Test func aToolAboutToBeUsedDoesNotAnswerWhatIsAsked() {
        let ask = Event(id: "e7", kind: .asked, session: "s1", tool: "Bash", what: "rm -rf build")
        let table = table(after: ask, Event(kind: .using, session: "s1", tool: "Read", what: "/w/a.rs"))
        #expect(table["s1"]?.phase == .asking(Ask(id: "e7", tool: "Bash", what: "rm -rf build")))
    }

    @Test func aPermissionRequestAsks() {
        let table = table(
            after: Event(kind: .prompt, session: "s1"),
            Event(id: "e7", kind: .asked, session: "s1", tool: "Bash", what: "rm -rf build"))
        #expect(table["s1"]?.phase == .asking(Ask(id: "e7", tool: "Bash", what: "rm -rf build")))
    }

    @Test func theToolRunningMeansItWasAnswered() {
        let table = table(
            after: Event(kind: .asked, session: "s1", tool: "Bash", what: "ls"),
            Event(kind: .tool, session: "s1", tool: "Bash"))
        #expect(table["s1"]?.phase == .working)
    }

    @Test func tasksCountSteps() {
        let table = table(
            after: Event(kind: .taskCreated, session: "s1"), Event(kind: .taskCreated, session: "s1"),
            Event(kind: .taskCompleted, session: "s1"))
        #expect(table["s1"]?.step == Step(done: 1, of: 2))
    }

    @Test func aStoppedSessionHeldAtWorkStaysThereUntilLetStop() {
        let drawing = Doing(tool: "", what: "Drawing what came of it")
        var table = table(after: Event(kind: .prompt, session: "s1", cwd: "/w"), Event(kind: .stopped, session: "s1", said: "Done."))
        table.hold(["s1"], doing: drawing)
        #expect(table["s1"]?.phase == .working)
        #expect(table["s1"]?.doing == drawing)
        // The listing finds it idle: it was at work, so it stopped, and it is held again.
        table.seed([Row(id: "s1", name: "s1", cwd: "/w", phase: .idle)])
        table.hold(["s1"], doing: drawing)
        #expect(table["s1"]?.phase == .working)
        table.release("s1", from: drawing)
        #expect(table["s1"]?.phase == .done)
        #expect(table["s1"]?.said == "Done.")
        #expect(table["s1"]?.doing == nil)
    }

    @Test func aSessionGivenMoreToDoWhileHeldGoesOnWhenLetStop() {
        let drawing = Doing(tool: "", what: "Drawing what came of it")
        var table = table(after: Event(kind: .prompt, session: "s1", cwd: "/w"), Event(kind: .stopped, session: "s1", said: "Done."))
        table.hold(["s1"], doing: drawing)
        table.take(Event(kind: .prompt, session: "s1", cwd: "/w"))
        table.hold(["s1"], doing: drawing)
        table.release("s1", from: drawing)
        #expect(table["s1"]?.phase == .working)
    }

    @Test func stoppingIsDoneUntilSeen() {
        var table = table(
            after: Event(kind: .prompt, session: "s1"), Event(kind: .stopped, session: "s1", said: "notes are in notes/"))
        #expect(table["s1"]?.phase == .done)
        #expect(table["s1"]?.said == "notes are in notes/")
        table.seen("s1")
        #expect(table["s1"]?.phase == .idle)
        #expect(table["s1"]?.said == "notes are in notes/")
    }

    @Test func lookingAtASessionAtWorkChangesNothing() {
        var table = table(after: Event(kind: .prompt, session: "s1"))
        table.seen("s1")
        #expect(table["s1"]?.phase == .working)
    }

    @Test func theNextPromptStartsOver() {
        let prompt = Event(kind: .prompt, session: "s1")
        let table = table(
            after: Event(kind: .taskCreated, session: "s1", cwd: "/w", at: 0), Event(kind: .stopped, session: "s1", said: "done", at: 0),
            prompt)
        #expect(table["s1"] == Row(id: "s1", name: "w", cwd: "/w", phase: .working, at: prompt.at))
    }

    @Test func aSessionIsAsNewAsTheLastThingItDid() {
        var table = table(after: Event(kind: .prompt, session: "s1", at: 5), Event(kind: .tool, session: "s1", at: 9))
        #expect(table["s1"]?.at == 9)
        // What comes late of something done earlier makes it no older.
        table.take(Event(kind: .tool, session: "s1", at: 3))
        #expect(table["s1"]?.at == 9)
        // The listing says when it began: that is all it knows of it.
        table.seed([Row(id: "s1", name: "s1", cwd: "/w", at: 1), Row(id: "s2", name: "s2", cwd: "/w", at: 12)])
        #expect(table.rows.map(\.at) == [9, 12])
    }

    @Test func aSessionThatEndedIsGone() {
        var table = table(after: Event(kind: .prompt, session: "s1"), Event(kind: .prompt, session: "s2"))
        #expect(table.take(Event(kind: .ended, session: "s1")) == nil)
        #expect(table.rows.map(\.id) == ["s2"])
    }

    @Test func aListingSaysWhichSessionsThereAre() {
        var table = table(
            after: Event(kind: .prompt, session: "s1", cwd: "/a", at: 0), Event(kind: .prompt, session: "gone", cwd: "/b", at: 0))
        table.seed([
            Row(id: "s0", name: "older", cwd: "/c"),
            Row(id: "s1", name: "notes", cwd: "/a", kind: .background, phase: .working),
        ])
        #expect(
            table.rows == [
                Row(id: "s0", name: "older", cwd: "/c"),
                Row(id: "s1", name: "notes", cwd: "/a", kind: .background, phase: .working),
            ])
    }

    @Test func aSessionTheListingFindsStoppedIsDoneUnseen() {
        var table = Table()
        table.seed([Row(id: "s1", name: "notes", cwd: "/a", phase: .working), Row(id: "s2", name: "idle", cwd: "/b")])
        table.seed([Row(id: "s1", name: "notes", cwd: "/a"), Row(id: "s2", name: "idle", cwd: "/b")])
        #expect(table["s1"]?.phase == .done)
        #expect(table["s2"]?.phase == .idle)
        table.seed([Row(id: "s1", name: "notes", cwd: "/a"), Row(id: "s2", name: "idle", cwd: "/b")])
        #expect(table["s1"]?.phase == .done)
        table.seen("s1")
        table.seed([Row(id: "s1", name: "notes", cwd: "/a"), Row(id: "s2", name: "idle", cwd: "/b")])
        #expect(table["s1"]?.phase == .idle)
    }

    @Test func aListingKeepsWhatOnlyAHookCanSay() {
        var table = table(
            after: Event(kind: .taskCreated, session: "s1", cwd: "/a"),
            Event(id: "e7", kind: .asked, session: "s1", tool: "Bash", what: "ls"))
        table.seed([Row(id: "s1", name: "notes", cwd: "/a", phase: .working)])
        #expect(table["s1"]?.phase == .asking(Ask(id: "e7", tool: "Bash", what: "ls")))
        #expect(table["s1"]?.step == Step(done: 0, of: 1))
        table.take(Event(kind: .stopped, session: "s1", said: "listed"))
        table.seed([Row(id: "s1", name: "notes", cwd: "/a")])
        #expect(table["s1"]?.phase == .done)
        #expect(table["s1"]?.said == "listed")
    }

    @Test func whatWasAnsweredGoesOn() {
        var table = Table()
        table.take(Event(id: "e1", kind: .asked, session: "s1", tool: "Bash", what: "ls"))
        table.answered("e0")
        #expect(table["s1"]?.phase == .asking(Ask(id: "e1", tool: "Bash", what: "ls")))
        table.answered("e1")
        #expect(table["s1"]?.phase == .working)
    }
}
