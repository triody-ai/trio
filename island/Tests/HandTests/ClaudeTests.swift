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

    @Test func whatIsTypedIntoASessionGoesAsItWasTypedUnderTheNameItHas() {
        let brief = Brief(task: "也看看明天的", to: .after("aaa", in: "/w"), typed: true)
        #expect(brief.text == "也看看明天的")
        #expect(Claude.arguments(brief) == ["--resume", "aaa", "--bg", "也看看明天的"])
        // And it reads back as what was asked.
        #expect(Transcript.asked(brief.text) == "也看看明天的")
    }

    @Test func aJobHandedOverByVoiceReadsBackAsTheJob() {
        let brief = Brief(task: "看看 cesium 的测试为什么挂了", said: ["cesium 的测试挂了帮我看看"], to: .new(in: "/w"))
        #expect(Transcript.asked(brief.text) == "看看 cesium 的测试为什么挂了")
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
                Row(id: "0de957a7", name: "design", cwd: "/Users/k/life-os", kind: .interactive, phase: .idle, pid: 1, at: 0.001),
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

/// What came of a job, drawn apart from it.
@Suite struct Drawings {
    private let row = Row(id: "s", name: "看看这周", cwd: "/Users/a/cesium", phase: .done, said: "这周修了两个测试。")

    @Test func thePageIsWhatWasAnsweredMadeUnableToReachAnything() throws {
        let page = "<!doctype html><html><head><title>t</title></head><body><svg></svg></body></html>"
        let (claude, calls) = try fake(saying: "Here it is:\n```html\n\(page)\n```\nEnjoy.")
        let drawn = try claude.draw(row, said: [.you("这周做了什么？")], accent: "#d95a41", tint: "#3d241f")
        #expect(drawn.hasPrefix("<!doctype html><html><head><meta http-equiv=\"Content-Security-Policy\" content=\"default-src 'none';"))
        #expect(drawn.hasSuffix("</body></html>"))
        // Asked with nothing to use, nothing to tell, and nothing kept, nowhere near the project.
        let called = try String(contentsOf: calls, encoding: .utf8)
        #expect(!called.hasPrefix("/Users/a/cesium"))
        for each in ["-p", "--tools", "--no-session-persistence", #"{"disableAllHooks":true}"#, "--system-prompt"] {
            #expect(called.contains("\n\(each)\n"), "\(each)")
        }
        #expect(called.contains("#d95a41"))
    }

    @Test func anAnswerWithNoPageInItIsNoCard() throws {
        let (claude, _) = try fake(saying: "I can't draw that.")
        #expect(throws: Claude.Refused.self) { try claude.draw(row, said: [], accent: "#d95a41", tint: "#3d241f") }
        #expect(Drawing.page(in: "<html><body>no end") == nil)
    }

    @Test func thePolicyGoesFirstWhereverThePageBegins() {
        let policy = Drawing.policy
        #expect(Drawing.page(in: "<html lang=\"zh\"><body>x</body></html>") == "<html lang=\"zh\">\(policy)<body>x</body></html>")
        #expect(Drawing.page(in: "<!DOCTYPE html><header>x</header></html>") == "<!DOCTYPE html>\(policy)<header>x</header></html>")
    }

    @Test func theOneWhoDrawsIsToldTheJobFromItsEnd() {
        let said: [Said] = [.you("这周做了什么？"), .tools([Doing(tool: "Bash", what: "git log")], failed: 1)]
            + (0..<50).map { .claude("一段很长的话 \($0) " + String(repeating: "字", count: 400)) }
        let prompt = Drawing.prompt(row: row, said: said)
        #expect(prompt.contains("这周做了什么？"))
        #expect(prompt.contains("1 tools used, 1 of them failed."))
        #expect(prompt.contains("这周修了两个测试。"))
        // What was said last is kept; what does not fit before it is left out, and said to be.
        #expect(prompt.contains("一段很长的话 49"))
        #expect(!prompt.contains("一段很长的话 0 "))
        #expect(prompt.contains("left out"))
    }
}

@Suite struct Commands {
    @Test func theFieldsAtTheHeadOfAFileAreRead() {
        let text = "---\nname: gen-plan\ndescription: \"Generate a plan\"\nlong: >\n  folded onto\n  two lines\nuser-invocable: false\n---\n# body"
        #expect(Claude.front(text) == ["name": "gen-plan", "description": "Generate a plan", "long": "folded onto two lines", "user-invocable": "false"])
        #expect(Claude.front("# no head") == [:])
    }

    @Test func commandsAndSkillsAreFoundWhereClaudeCodeKeepsThem() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("taco-commands-\(UUID().uuidString)").path
        defer { try? FileManager.default.removeItem(atPath: root) }
        let files = [
            "commands/ship.md": "---\ndescription: Ship it\n---\nbody",
            "commands/git/sync.md": "no head",
            "skills/notes/SKILL.md": "---\nname: notes\ndescription: Take notes\n---",
            "skills/hidden/SKILL.md": "---\nname: hidden\nuser-invocable: false\n---",
        ]
        for (path, text) in files {
            try FileManager.default.createDirectory(atPath: root + "/" + (path as NSString).deletingLastPathComponent, withIntermediateDirectories: true)
            try text.write(toFile: root + "/" + path, atomically: true, encoding: .utf8)
        }
        #expect(Set(Claude.commands(at: root + "/commands")) == [Command(name: "ship", about: "Ship it"), Command(name: "git:sync", about: "")])
        #expect(Claude.skills(at: root + "/skills") == [Command(name: "notes", about: "Take notes")])
    }

    @Test func aSlashListsWhatItCouldBeginTheBegunFirst() {
        let all = [Command(name: "compact", about: ""), Command(name: "context", about: ""), Command(name: "humanize:gen-plan", about: ""), Command(name: "recap", about: "")]
        #expect(Command.matching("/co", in: all).map(\.name) == ["compact", "context"])
        #expect(Command.matching("/gen", in: all).map(\.name) == ["humanize:gen-plan"])
        #expect(Command.matching("/ca", in: all).map(\.name) == ["recap"])
        #expect(Command.matching("/", in: all).count == 4)
        #expect(Command.matching("/compact now", in: all).isEmpty)
        #expect(Command.matching("compact", in: all).isEmpty)
    }
}
