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
                ]), id: "e1"))
        #expect(event == Event(id: "e1", kind: .asked, session: "s1", cwd: "/work/cesium", tool: "Bash", what: "touch hello.txt"))
    }

    @Test func aStopCarriesTheLastWords() throws {
        let event = try #require(
            Event(hook: hook(["session_id": "s1", "hook_event_name": "Stop", "cwd": "/w", "last_assistant_message": "pong"]), id: "e"))
        #expect(event.kind == .stopped)
        #expect(event.said == "pong")
    }

    @Test func aToolAboutToBeUsedSaysWhatItIsToDo() throws {
        let event = try #require(
            Event(hook: hook(["session_id": "s1", "hook_event_name": "PreToolUse", "tool_name": "Read", "tool_input": ["file_path": "/w/a.rs"]]), id: "e"))
        #expect(event == Event(id: "e", kind: .using, session: "s1", tool: "Read", what: "/w/a.rs"))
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
        let table = table(after: Event(kind: .started, session: "s1", cwd: "/work/cesium"))
        #expect(table.rows == [Row(id: "s1", name: "cesium", cwd: "/work/cesium")])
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
        let table = table(
            after: Event(kind: .taskCreated, session: "s1", cwd: "/w"), Event(kind: .stopped, session: "s1", said: "done"),
            Event(kind: .prompt, session: "s1"))
        #expect(table["s1"] == Row(id: "s1", name: "w", cwd: "/w", phase: .working))
    }

    @Test func aSessionThatEndedIsGone() {
        var table = table(after: Event(kind: .prompt, session: "s1"), Event(kind: .prompt, session: "s2"))
        #expect(table.take(Event(kind: .ended, session: "s1")) == nil)
        #expect(table.rows.map(\.id) == ["s2"])
    }

    @Test func aListingSaysWhichSessionsThereAre() {
        var table = table(
            after: Event(kind: .prompt, session: "s1", cwd: "/a"), Event(kind: .prompt, session: "gone", cwd: "/b"))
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
