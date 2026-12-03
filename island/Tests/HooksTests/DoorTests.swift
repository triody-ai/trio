import Foundation
import Testing

@testable import Hooks
import Sessions
import Wire

/// A door of a test's own, at a path short enough for a socket.
private func door() throws -> (Door, String) {
    let path = "/tmp/taco-\(UUID().uuidString.prefix(8)).sock"
    return (try Door(at: path), path)
}

private func hook(_ fields: [String: Any]) -> Data {
    try! JSONSerialization.data(withJSONObject: fields)
}

/// A hook as taco-hook carries one: what Claude Code wrote on one pipe, what it reads back on another.
private func carry(_ said: Data, to path: String) async -> Data {
    await withCheckedContinuation { done in
        DispatchQueue.global().async {
            let (stdin, stdout) = (Pipe(), Pipe())
            stdin.fileHandleForWriting.write(said)  // and left open, as Claude Code may leave it
            Wire.carry(from: stdin.fileHandleForReading.fileDescriptor, to: stdout.fileHandleForWriting.fileDescriptor, at: path)
            stdout.fileHandleForWriting.closeFile()
            done.resume(returning: stdout.fileHandleForReading.readDataToEndOfFile())
        }
    }
}

@Suite struct Doors {
    @Test func aHookIsAnEventAndIsNotKeptWaiting() async throws {
        let (door, path) = try door()
        defer { door.close() }
        let answered = await carry(hook(["session_id": "s1", "hook_event_name": "Stop", "cwd": "/w", "last_assistant_message": "pong"]), to: path)
        #expect(answered.isEmpty)
        var events = door.events.makeAsyncIterator()
        let event = try #require(await events.next())
        #expect(event.kind == .stopped)
        #expect(event.said == "pong")
    }

    @Test func aSessionThatAsksWaitsForItsAnswer() async throws {
        let (door, path) = try door()
        defer { door.close() }
        async let answered = carry(
            hook(["session_id": "s1", "hook_event_name": "PermissionRequest", "tool_name": "Bash", "tool_input": ["command": "ls"]]),
            to: path)
        var events = door.events.makeAsyncIterator()
        let event = try #require(await events.next())
        #expect(event.kind == .asked)
        door.answer(event.id, .allow)
        #expect(await answered == Answer.allow.hook)
    }

    @Test func aSessionAnsweredInItsTerminalIsLetGoOf() async throws {
        let (door, path) = try door()
        defer { door.close() }
        var table = Table()
        async let answered = carry(
            hook(["session_id": "s1", "hook_event_name": "PermissionRequest", "tool_name": "Bash", "tool_input": ["command": "ls"]]),
            to: path)
        var events = door.events.makeAsyncIterator()
        door.take(try #require(await events.next()), into: &table)
        door.take(Event(kind: .tool, session: "s1", tool: "Bash"), into: &table)
        #expect(await answered.isEmpty)
        #expect(table["s1"]?.phase == .working)
    }

    @Test func withNoTacoAHookSaysNothing() async {
        #expect(await carry(hook(["session_id": "s1", "hook_event_name": "Stop"]), to: "/tmp/taco-nobody.sock").isEmpty)
    }

    @Test func aSecondTacoIsRefused() throws {
        let (door, path) = try door()
        defer { door.close() }
        #expect(throws: Wire.Failed.self) { try Door(at: path) }
    }

    @Test func theSocketIsTheUsersAlone() throws {
        let (door, path) = try door()
        defer { door.close() }
        let mode = try FileManager.default.attributesOfItem(atPath: path)[.posixPermissions] as? Int
        #expect(mode == 0o600)
    }

    @Test func anAnswerIsWhatClaudeCodeReads() throws {
        let allow = try JSONSerialization.jsonObject(with: Answer.allow.hook) as? [String: [String: Any]]
        #expect(allow?["hookSpecificOutput"]?["hookEventName"] as? String == "PermissionRequest")
        #expect(allow?["hookSpecificOutput"]?["decision"] as? [String: String] == ["behavior": "allow"])
        let deny = try JSONSerialization.jsonObject(with: Answer.deny("no").hook) as? [String: [String: Any]]
        #expect(deny?["hookSpecificOutput"]?["decision"] as? [String: String] == ["behavior": "deny", "message": "no"])
    }

    @Test func theSettingsRunTheBridgeAndLetAnAskWait() throws {
        let settings = try JSONSerialization.jsonObject(with: hookSettings(bridge: "/Apps/it's/taco-hook")) as? [String: [String: [[String: Any]]]]
        let hooks = try #require(settings?["hooks"])
        #expect(Set(hooks.keys) == ["SessionStart", "UserPromptSubmit", "PreToolUse", "PostToolUse", "PermissionRequest", "TaskCreated", "TaskCompleted", "Stop", "SessionEnd"])
        let ask = try #require((hooks["PermissionRequest"]?[0]["hooks"] as? [[String: Any]])?.first)
        #expect(ask["command"] as? String == #"'/Apps/it'\''s/taco-hook'"#)
        #expect(ask["timeout"] as? Int == 86400)
    }
}
