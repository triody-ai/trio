import Foundation
import Testing

@testable import Hand
import Sessions

/// A `claude` that writes down how it was called and says what the real one says.
private func fake(saying said: String, status: Int = 0) throws -> (Claude, calls: URL) {
    let dir = FileManager.default.temporaryDirectory.appendingPathComponent("taco-\(UUID().uuidString)")
    try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
    let (script, calls) = (dir.appendingPathComponent("claude"), dir.appendingPathComponent("calls"))
    let body = """
        #!/bin/sh
        { pwd; printf '%s\\n' "$@"; } > '\(calls.path)'
        cat <<'SAID'
        \(said)
        SAID
        exit \(status)
        """
    try body.write(to: script, atomically: true, encoding: .utf8)
    try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: script.path)
    return (Claude(executable: script), calls)
}

@Suite struct Handing {
    @Test func aTaskGoesOnFromWhatASessionKnows() {
        let row = Row(id: "aaa", name: "notes", cwd: "/w", kind: .background)
        #expect(Destination(row) == .after("aaa", in: "/w"))
        let brief = Brief(task: "tidy the notes", to: Destination(row))
        #expect(Claude.arguments(brief) == ["--resume", "aaa", "--bg", brief.text, "--name", "tidy the notes"])
    }

    @Test func aNewSessionIsNamedForTheStartOfItsTask() {
        let task = String(repeating: "整理会议纪要", count: 10)
        let brief = Brief(task: task, to: .new(in: "/w"))
        #expect(Claude.arguments(brief) == ["--bg", brief.text, "--name", String(task.prefix(40))])
    }

    @Test func claudeCodeIsGivenWhatWasSaidAsWellAsTheSentenceMadeOfIt() {
        let brief = Brief(task: "修测试", said: ["taco，把挂掉的测试修一下", "cesium"], to: .new(in: "/w"))
        #expect(brief.text.hasPrefix("修测试\n\n"))
        #expect(brief.text.hasSuffix("> taco，把挂掉的测试修一下\n> cesium"))
        #expect(Claude.arguments(brief) == ["--bg", brief.text, "--name", "修测试"])
    }

    @Test func claudeCodeIsAskedToEndWithWhatCanBeSaidAloud() {
        // What a session says last is what taco says of it, to someone who is not reading.
        #expect(Brief(task: "修测试", to: .new(in: "/w")).text == "修测试\n\n" + Brief.manner)
        #expect(Brief.manner.contains("said aloud"))
    }

    @Test func aSessionTacoBeginsIsGivenItsPlugin() {
        let arguments = Claude.arguments(Brief(task: "tidy", to: .new(in: "/w")), plugin: "/taco/plugin/taco")
        #expect(arguments.suffix(2) == ["--plugin-dir", "/taco/plugin/taco"])
    }

    @Test func theShellsPathIsFoundAmongWhatItsFilesSay() {
        #expect(Claude.path(said: "welcome back\n-taco-path-\n/opt/homebrew/bin:/usr/bin\n-taco-path-\n") == "/opt/homebrew/bin:/usr/bin")
        #expect(Claude.path(said: "the shell died") == nil)
        #expect(Claude.path(said: "-taco-path-\n\n-taco-path-\n") == nil)
    }

    @Test func claudeCodeHasThePluginWhenItListsItEnabled() throws {
        let listed = #"[{"id": "taco@taco", "version": "0.1.0", "scope": "user", "enabled": true}]"#
        #expect(try fake(saying: listed).0.connected())
        #expect(try !fake(saying: #"[{"id": "taco@taco", "enabled": false}, {"id": "other@x", "enabled": true}]"#).0.connected())
        #expect(try !fake(saying: "[]").0.connected())
        #expect(try !fake(saying: "no such command", status: 1).0.connected())
    }

    @Test func handingRunsClaudeWhereTheSessionIs() throws {
        let (claude, calls) = try fake(saying: "backgrounded · 34885e0d · tidy the notes\n  claude attach 34885e0d    open in this terminal")
        let cwd = String(cString: realpath(FileManager.default.temporaryDirectory.path, nil))  // as `pwd` says it
        let brief = Brief(task: "tidy the notes", to: .new(in: cwd))
        #expect(try claude.hand(brief) == "34885e0d")
        let called = try String(contentsOf: calls, encoding: .utf8).split(separator: "\n", omittingEmptySubsequences: false).map(String.init)
        #expect(called == [cwd, "--bg"] + brief.text.split(separator: "\n", omittingEmptySubsequences: false).map(String.init) + ["--name", "tidy the notes", ""])
    }

    @Test func whatClaudeRefusesIsSaidAsItSaidIt() throws {
        let (claude, _) = try fake(saying: "Workspace not trusted. Run `claude` in /w once and accept the trust prompt, then retry.")
        #expect(throws: Claude.Refused(description: "Workspace not trusted. Run `claude` in /w once and accept the trust prompt, then retry.\n")) {
            try claude.hand(Brief(task: "x", to: .new(in: "/tmp")))
        }
    }

    /// The fields `claude agents --json --all` gave, 2.1.296.
    @Test func theListingIsTheRows() throws {
        let listed = """
            [{"pid": 1, "cwd": "/Users/k/life-os", "kind": "interactive", "startedAt": 1, "sessionId": "0de957a7", "name": "design", "status": "idle"},
             {"pid": 2, "id": "34885e0d", "cwd": "/Users/k/cesium", "kind": "background", "sessionId": "34885e0d-3a44", "name": "tidy", "status": "busy", "state": "working"},
             {"cwd": "/Users/k/research", "kind": "background", "sessionId": "9f", "status": "waiting", "waitingFor": "permission to run rm"}]
            """
        #expect(
            try Claude.rows(listed: Data(listed.utf8)) == [
                Row(id: "0de957a7", name: "design", cwd: "/Users/k/life-os", kind: .interactive, phase: .idle, pid: 1),
                Row(id: "34885e0d-3a44", name: "tidy", cwd: "/Users/k/cesium", kind: .background, phase: .working, pid: 2),
                Row(id: "9f", name: "research", cwd: "/Users/k/research", kind: .background, phase: .asking(Ask(id: "", tool: "", what: "permission to run rm"))),
            ])
    }
}

@Suite struct Where {
    private let rows = [
        Row(id: "aaa", name: "island: the notch", cwd: "/Users/k/cesium"),
        Row(id: "bbb", name: "周复盘", cwd: "/Users/k/life-os"),
    ]

    @Test func theModelIsToldTheProjectsAndTheSessions() {
        let places = Places(sessions: rows, folders: ["/Users/k/life-os", "/Users/k/research"])
        // Where a session is comes first, and no project twice.
        #expect(places.folders == ["/Users/k/cesium", "/Users/k/life-os", "/Users/k/research"])
        #expect(places.told.contains("cesium\nlife-os\nresearch"))
        #expect(places.told.contains("s2 · life-os · 周复盘"))
        #expect(Places().told.contains("还没有项目"))
    }

    @Test func aJobBeginsASessionInTheProjectThatWasNamed() {
        let places = Places(sessions: rows, folders: ["/Users/k/research"])
        #expect(places.find(folder: "research") == Places.Found(to: .new(in: "/Users/k/research"), project: "research"))
        // A recogniser writes a name its own way.
        #expect(places.find(folder: "Life OS")?.to == .new(in: "/Users/k/life-os"))
        #expect(places.find(folder: "/Users/k/cesium")?.to == .new(in: "/Users/k/cesium"))
    }

    @Test func itGoesOnFromASessionOnlyWhenTheSessionWasNamed() {
        let places = Places(sessions: rows)
        #expect(places.find(folder: "cesium", session: "s1") == Places.Found(to: .after("aaa", in: "/Users/k/cesium"), project: "cesium", session: "island: the notch"))
        #expect(places.find(folder: "cesium", session: "")?.to == .new(in: "/Users/k/cesium"))
        #expect(places.find(folder: "cesium", session: "s9")?.to == .new(in: "/Users/k/cesium"))
    }

    @Test func aJobIsNeverBegunInAPlaceThatWasNamedAndIsNotThere() {
        let places = Places(sessions: rows)
        #expect(places.find(folder: "taste") == nil)
        #expect(places.find(folder: "/tmp") == nil)
    }

    @Test func aJobNobodyNamedAPlaceForGoesWhereTheLastWent() {
        // Weather is no project's: it goes where the last job went, and a person sees where
        // before it goes anywhere.
        let places = Places(sessions: rows, folders: ["/Users/k/research"], usual: "/Users/k/research")
        #expect(places.find(folder: "") == Places.Found(to: .new(in: "/Users/k/research"), project: "research"))
        // Before any job went, or when where it went is gone: where Claude Code is now.
        #expect(Places(sessions: rows, usual: "/Users/k/gone").find(folder: " ")?.to == .new(in: "/Users/k/cesium"))
        #expect(Places().find(folder: "") == nil)
    }

    @Test func aProjectIsKnownAsSoonAsItIsSaid() {
        let places = Places(sessions: rows, folders: ["/Users/k/research", "/Users/k/os"])
        #expect(places.named(in: "放到 life-os 那个项目里") == "life-os")
        // As a recogniser writes it, too.
        #expect(places.named(in: "换成 Life OS") == "life-os")
        #expect(places.named(in: "只看调度器的") == nil)
        // A name of a letter or two is in too many words to be meant by them.
        #expect(places.named(in: "macOS 上跑一下") == nil)
    }

    @Test func theModelIsToldHowToNameAPlace() {
        let told = Places(sessions: rows).told
        #expect(told.contains("「项目：」") && told.contains("「会话：」"))
    }

    @Test func twoProjectsOfOneNameAreSaidWithTheirParents() {
        let places = Places(folders: ["/Users/k/work/app", "/Users/k/play/app", "/Users/k/cesium"])
        #expect(places.name(of: "/Users/k/work/app") == "work/app")
        #expect(places.name(of: "/Users/k/cesium") == "cesium")
        #expect(places.find(folder: "play/app")?.to == .new(in: "/Users/k/play/app"))
        #expect(places.find(folder: "app")?.to == .new(in: "/Users/k/work/app"))
    }

    @Test func theProjectsAreTheFoldersClaudeCodeTrustsLastWorkedInFirst() {
        let config = """
            {"numStartups": 3, "projects": {
              "/Users/k": {"hasTrustDialogAccepted": true},
              "/Users/k/old": {"hasTrustDialogAccepted": true},
              "/Users/k/new": {"hasTrustDialogAccepted": true, "lastCost": 1.5},
              "/Users/k/gone": {"hasTrustDialogAccepted": true},
              "/Users/k/untrusted": {"hasTrustDialogAccepted": false},
              "/Users/k/.claude/worktrees/x": {"hasTrustDialogAccepted": true},
              "/Users/k/Library/Application Support/Claude/scratch-1": {"hasTrustDialogAccepted": true},
              "/private/tmp/scratch": {"hasTrustDialogAccepted": true}}}
            """
        let used = ["/Users/k/gone": nil, "/Users/k/old": Date(timeIntervalSince1970: 1), "/Users/k/new": Date(timeIntervalSince1970: 2)]
        #expect(Claude.folders(config: Data(config.utf8), home: "/Users/k") { used[$0] ?? .distantPast } == ["/Users/k/new", "/Users/k/old"])
        #expect(Claude.folders(config: Data("not json".utf8), home: "/Users/k") { _ in .distantPast } == [])
    }
}
