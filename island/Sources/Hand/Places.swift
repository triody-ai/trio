import Foundation
import Sessions

/// Where a job can go: a project, which is a folder Claude Code has worked in, or a session there
/// is.  The model is told of them, and what it names is looked for among them and nowhere else.
/// A job for which it named nothing would go where the last one went; a person sees where before
/// it goes anywhere.
public struct Places: Equatable, Sendable {
    public let sessions: [Row]
    /// The projects: where a session is now first, then where Claude Code worked last.
    public let folders: [String]
    /// Where a job goes when nobody said: where the last one went.
    public let usual: String?

    public static let most = 16

    public init(sessions: [Row] = [], folders: [String] = [], usual: String? = nil) {
        self.sessions = Array(sessions.prefix(12))
        var seen = Set<String>()
        self.folders = Array((sessions.map(\.cwd) + folders).filter { seen.insert($0).inserted }.prefix(Places.most))
        self.usual = self.folders.first { $0 == usual } ?? self.folders.first
    }

    /// A project as it is said: its folder's name, and its parent's before it where two share one.
    public func name(of folder: String) -> String {
        let name = (folder as NSString).lastPathComponent
        guard folders.contains(where: { $0 != folder && ($0 as NSString).lastPathComponent == name }) else { return name }
        return (((folder as NSString).deletingLastPathComponent as NSString).lastPathComponent as NSString).appendingPathComponent(name)
    }

    /// The places as the model is told of them: the sessions are `s1`, `s2`, … in this order.
    public var told: String {
        let projects = folders.isEmpty ? "项目表：还没有项目。" : "项目表（委派时「项目：」后面填这里的名字）：\n" + folders.map(name).joined(separator: "\n")
        guard !sessions.isEmpty else { return projects + "\n会话表：现在没有会话。" }
        let lines = sessions.enumerated().map { "s\($0.offset + 1) · \(name(of: $0.element.cwd)) · \($0.element.name)" }
        return projects + "\n会话表（编号 · 项目 · 名字；这件事是接着哪个会话做的，「会话：」后面才填它的编号）：\n" + lines.joined(separator: "\n")
    }

    public struct Found: Equatable, Sendable {
        public let to: Destination
        /// The project as it is said, and the session's name where the job goes on from one.
        public let project: String
        public let session: String?

        public init(to: Destination, project: String, session: String? = nil) {
            (self.to, self.project, self.session) = (to, project, session)
        }

        /// The place as a person would say it: the session's name, or the project's.
        public var name: String { session ?? project }
    }

    /// What the model named: a session by its number, where it named one there is, and else a
    /// project.  A recogniser and a model each write a name their own way, so a project is known
    /// by its letters and digits alone.
    public func find(folder: String, session: String = "") -> Found? {
        let numbered = session.trimmingCharacters(in: .whitespaces).lowercased()
        if numbered.hasPrefix("s"), let n = Int(numbered.dropFirst()), sessions.indices.contains(n - 1) {
            return Found(to: Destination(sessions[n - 1]), project: name(of: sessions[n - 1].cwd), session: sessions[n - 1].name)
        }
        let named = folder.trimmingCharacters(in: .whitespaces)
        guard !Places.letters(named).isEmpty else { return usual.map { Found(to: .new(in: $0), project: name(of: $0)) } }
        let found = folders.first { $0 == named }
            ?? folders.first { Places.letters(name(of: $0)) == Places.letters(named) }
            ?? folders.first { Places.letters(($0 as NSString).lastPathComponent) == Places.letters((named as NSString).lastPathComponent) }
        return found.map { Found(to: .new(in: $0), project: name(of: $0)) }
    }

    /// The project a few words name, if they name one: "放到 life-os 那个项目里".  It is known
    /// before the model has said anything, so the card can change as the words are said.  The
    /// longest name wins, and a name of a letter or two is nobody's.
    public func named(in words: String) -> String? {
        let said = Places.letters(words)
        return folders.map { ($0, Places.letters(($0 as NSString).lastPathComponent)) }
            .filter { $0.1.count >= 3 && said.contains($0.1) }
            .max { $0.1.count < $1.1.count }
            .map { name(of: $0.0) }
    }

    private static func letters(_ name: String) -> String {
        name.lowercased().filter { $0.isLetter || $0.isNumber }
    }
}
