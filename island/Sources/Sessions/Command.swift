/// A command a session can be given by its name after a slash: Claude Code's own, or one of the
/// person's, of a project's or of a plugin's.
public struct Command: Hashable, Sendable, Identifiable {
    /// Without the slash: `compact`, `review`, `humanize:gen-plan`.
    public let name: String
    public let about: String

    public var id: String { name }

    public init(name: String, about: String) {
        (self.name, self.about) = (name, about)
    }

    /// Of `commands`, those that `typed` (a slash and what follows it, with no space yet) could be
    /// the start of: those it begins first, then those it is in, as many as are shown.
    public static func matching(_ typed: String, in commands: [Command], most: Int = 7) -> [Command] {
        guard typed.hasPrefix("/"), !typed.contains(where: \.isWhitespace) else { return [] }
        let query = typed.dropFirst().lowercased()
        let begun = commands.filter { $0.name.lowercased().hasPrefix(query) }
        // A plugin's command is begun by its own name as well as by its plugin's.
        let named = commands.filter { !$0.name.lowercased().hasPrefix(query) && $0.name.lowercased().split(separator: ":").last?.hasPrefix(query) == true }
        let within = query.isEmpty ? [] : commands.filter { command in
            !begun.contains(command) && !named.contains(command) && command.name.lowercased().contains(query)
        }
        return Array((begun + named + within).prefix(most))
    }
}
