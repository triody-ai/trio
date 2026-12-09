import Foundation

/// taco, as Claude Code is given it: a plugin whose hooks tell taco what a session does.  It is
/// written as a marketplace of one, because that is what Claude Code installs from; a session can
/// also be given the plugin's own directory, for itself alone.
public enum Plugin {
    public static let name = "taco"
    private static let about = "Claude Code's sessions, shown in the Mac's notch by taco"

    /// The files of the marketplace, by where each is in it.  The hooks run `bridge` (taco-hook).
    public static func files(bridge: String, version: String) -> [String: Data] {
        func json(_ object: [String: Any]) -> Data {
            try! JSONSerialization.data(withJSONObject: object, options: [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes])
        }
        let author = ["name": name]
        return [
            ".claude-plugin/marketplace.json": json([
                "name": name, "owner": author, "metadata": ["description": about],
                "plugins": [["name": name, "source": "./\(name)", "description": about]],
            ]),
            "\(name)/.claude-plugin/plugin.json": json(["name": name, "version": version, "description": about, "author": author]),
            "\(name)/hooks/hooks.json": hookSettings(bridge: bridge),
        ]
    }

    /// The marketplace written at `dir`, its hooks running a copy of `bridge` kept beside it: the
    /// copy stays where it is when the app is moved, and says nothing when the app is gone.
    /// Returns the plugin's own directory.
    @discardableResult
    public static func write(at dir: String, bridge: String, version: String) throws -> String {
        let files = FileManager.default
        let kept = (dir as NSString).deletingLastPathComponent + "/" + (bridge as NSString).lastPathComponent
        try files.createDirectory(atPath: dir, withIntermediateDirectories: true)
        if kept != bridge {
            // Claude Code may be running the copy there is: it is replaced in one move, never written over.
            try Data(contentsOf: URL(fileURLWithPath: bridge)).write(to: URL(fileURLWithPath: kept), options: .atomic)
            try files.setAttributes([.posixPermissions: 0o755], ofItemAtPath: kept)
        }
        for (path, data) in Plugin.files(bridge: kept, version: version) {
            let file = URL(fileURLWithPath: dir).appendingPathComponent(path)
            try files.createDirectory(at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
            try data.write(to: file, options: .atomic)
        }
        return dir + "/" + name
    }
}
