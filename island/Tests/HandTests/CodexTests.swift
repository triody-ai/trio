import Foundation
import Sessions
import Testing
@testable import Hand

struct CodexTests {
    @Test func selectsCodexWithBothInstalledAndClaudeOnlyOnRequest() throws {
        let dir = URL.temporaryDirectory.appending(path: UUID().uuidString)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: dir) }
        for name in ["codex", "claude"] {
            let file = dir.appending(path: name)
            try "#!/bin/sh\nexit 0\n".write(to: file, atomically: true, encoding: .utf8)
            try FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: file.path)
        }

        var environment = ["SHLVL": "1", "PATH": dir.path]
        let defaultBackend = try #require(CodingBackend.resolve(environment: environment, saved: nil).backend.open(environment: environment))
        #expect(defaultBackend.backend == .codex)
        #expect(defaultBackend.executable == dir.appending(path: "codex"))
        environment["TACO_CODING_BACKEND"] = "codex"
        #expect(CodingBackend.resolve(environment: environment, saved: nil).backend == .codex)
        environment["TACO_CODING_BACKEND"] = "claude"
        let optionalBackend = try #require(CodingBackend.resolve(environment: environment, saved: nil).backend.open(environment: environment))
        #expect(optionalBackend.backend == .claude)
        #expect(optionalBackend.executable == dir.appending(path: "claude"))
    }

    @Test func resolvesEnvironmentThenSettingsThenCodex() {
        #expect(CodingBackend.resolve(environment: [:], saved: nil).backend == .codex)
        #expect(CodingBackend.resolve(environment: [:], saved: "claude").backend == .claude)
        #expect(CodingBackend.resolve(environment: [:], saved: "garbage").backend == .codex)

        let overridden = CodingBackend.resolve(environment: ["TACO_CODING_BACKEND": "codex"], saved: "claude")
        #expect(overridden.backend == .codex)
        #expect(overridden.overridden)

        let invalid = CodingBackend.resolve(environment: ["TACO_CODING_BACKEND": "garbage"], saved: "claude")
        #expect(invalid.backend == .claude)
        #expect(!invalid.overridden)
    }

    @Test func recordsWorkResultsAndFollowUpsAcrossWrapperInstances() async throws {
        let dir = URL.temporaryDirectory.appending(path: UUID().uuidString)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: dir) }
        let executable = dir.appending(path: "codex")
        let thread = "018e99ba-e142-7e58-a573-991ff7417c1f"
        let script = """
            #!/bin/sh
            printf '%s\\n' "$@" > calls
            /bin/cat > input
            printf '%s\\n' '{"type":"thread.started","thread_id":"\(thread)"}'
            printf '%s\\n' '{"type":"item.started","item":{"type":"command_execution","command":"pwd"}}'
            while [ ! -f release ]; do /bin/sleep 0.02; done
            if /usr/bin/grep -qx fail input; then
                printf '%s\\n' '{"type":"turn.failed","error":{"message":"denied"}}'
                exit 1
            fi
            printf '%s\\n' '{"type":"item.completed","item":{"type":"command_execution","command":"pwd","exit_code":0}}'
            printf '%s\\n' '{"type":"item.completed","item":{"type":"agent_message","text":"All done."}}'
            printf '%s\\n' '{"type":"turn.completed"}'
            """
        try script.write(to: executable, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: executable.path)
        let jobs = dir.appending(path: "jobs")
        let codex = Codex(executable: executable, jobs: jobs)
        let first = Brief(task: "Check the repo", said: ["Look at it"], to: .new(in: dir.path))
        let id = try codex.hand(first)
        let resumed = Codex(executable: executable, jobs: jobs)
        let live = try await observe(resumed) { $0.doing == Doing(tool: "Shell", what: "pwd") }
        #expect(live.id == id)
        #expect(live.phase == .working)
        let followup = Brief(task: "fail", to: Destination(live), typed: true)
        #expect(throws: CodingError.self) { try resumed.hand(followup) }
        let calls = dir.appending(path: "calls")
        #expect(try String(contentsOf: calls, encoding: .utf8).contains("-m\ngpt-6.2-sol\n"))
        let input = dir.appending(path: "input")
        #expect(try String(contentsOf: input, encoding: .utf8) == first.text)

        try Data().write(to: dir.appending(path: "release"))
        let done = try await observe(resumed) { $0.phase == .done }
        #expect(done.used == 1)
        #expect(done.said == "All done.")
        #expect(resumed.terminal(done) == ["resume", "--include-non-interactive", thread])
        #expect(resumed.said(in: done) == [.you(first.task), .tools([Doing(tool: "Shell", what: "pwd")], failed: 0), .claude("All done.")])

        var table = Sessions.Table()
        table.replace(with: [done])
        table.seen(id)
        table.replace(with: [done])
        #expect(table[id]?.phase == .idle)
        try resumed.seen(done)
        #expect(try codex.rows().first?.phase == .idle)
        #expect(try resumed.hand(followup) == id)
        let failed = try await observe(resumed) { $0.at > done.at && $0.phase == .done }
        #expect(try String(contentsOf: calls, encoding: .utf8).hasPrefix("exec\nresume\n"))
        #expect(try String(contentsOf: calls, encoding: .utf8).hasSuffix("\(thread)\n-\n"))
        #expect(failed.said == "Codex stopped: denied")
        table.replace(with: [failed])
        #expect(table[id]?.phase == .done)
        #expect(resumed.said(in: failed).suffix(2) == [.you("fail"), .note("Codex stopped: denied")])
    }

    private func observe(_ codex: Codex, until match: (Row) -> Bool) async throws -> Row {
        let deadline = ContinuousClock.now + .seconds(5)
        while ContinuousClock.now < deadline {
            if let row = try codex.rows().first(where: match) { return row }
            try await Task.sleep(for: .milliseconds(20))
        }
        return try #require(try codex.rows().first(where: match))
    }
}
