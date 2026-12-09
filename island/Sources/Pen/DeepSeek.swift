import Foundation

/// The model that writes ahead: DeepSeek's fast one, with its thinking off.  A suggestion late
/// is worse than none, and most of the time it takes is opening the connection, so one is kept
/// open and opened again before it is needed.
public final class DeepSeek: Sendable {
    public struct Refused: Error, CustomStringConvertible {
        public let description: String
    }

    private let key: String
    private let model: String
    private let site = URL(string: "https://api.deepseek.com")!
    private let session: URLSession
    private let warmed = Warmed()
    /// The tokens each answer took, read and written, as DeepSeek counted them.
    private let counted: @Sendable (Int) -> Void

    public init(key: String, model: String = "deepseek-flash", counted: @escaping @Sendable (Int) -> Void = { _ in }) {
        (self.key, self.model, self.counted) = (key, model, counted)
        let configuration = URLSessionConfiguration.ephemeral
        configuration.timeoutIntervalForRequest = 15
        configuration.httpMaximumConnectionsPerHost = 2
        session = URLSession(configuration: configuration)
    }

    /// The connection is opened, if it may have closed, by asking what costs nothing: which
    /// models there are.
    public func warm() async {
        guard warmed.due() else { return }
        var request = URLRequest(url: site.appendingPathComponent("models"))
        request.setValue("Bearer \(key)", forHTTPHeaderField: "Authorization")
        _ = try? await session.data(for: request)
    }

    /// What is left in the account a key is of, in yuan; nil where it could not be asked.
    public static func balance(_ key: String) async -> Double? {
        var request = URLRequest(url: URL(string: "https://api.deepseek.com/user/balance")!)
        request.setValue("Bearer \(key)", forHTTPHeaderField: "Authorization")
        guard let (data, _) = try? await URLSession.shared.data(for: request),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let infos = json["balance_infos"] as? [[String: Any]],
              let yuan = infos.first(where: { $0["currency"] as? String == "CNY" }) ?? infos.first,
              let total = (yuan["total_balance"] as? String).flatMap(Double.init)
        else { return nil }
        return total
    }

    /// Whether DeepSeek takes a key; nil where it could not be asked.
    public static func takes(_ key: String) async -> Bool? {
        var request = URLRequest(url: URL(string: "https://api.deepseek.com/models")!)
        request.setValue("Bearer \(key)", forHTTPHeaderField: "Authorization")
        guard let (_, response) = try? await URLSession.shared.data(for: request), let status = (response as? HTTPURLResponse)?.statusCode else { return nil }
        return status == 200 ? true : status == 401 ? false : nil
    }

    public func write(_ prompt: Prompt) async throws -> String {
        var request = URLRequest(url: site.appendingPathComponent("chat/completions"))
        request.httpMethod = "POST"
        request.setValue("Bearer \(key)", forHTTPHeaderField: "Authorization")
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        let body: [String: Any] = [
            "model": model,
            "thinking": ["type": "disabled"],
            "max_tokens": prompt.most,
            "temperature": 0.2,
            "messages": [["role": "system", "content": prompt.system], ["role": "user", "content": prompt.user]],
        ]
        request.httpBody = try JSONSerialization.data(withJSONObject: body)
        let (data, response) = try await session.data(for: request)
        warmed.used()
        let status = (response as? HTTPURLResponse)?.statusCode ?? 0
        let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        guard status == 200, let choices = json?["choices"] as? [[String: Any]], let message = choices.first?["message"] as? [String: Any] else {
            let error = (json?["error"] as? [String: Any])?["message"] as? String
            throw Refused(description: "DeepSeek said \(status)\(error.map { ": \($0)" } ?? "")")
        }
        if let total = (json?["usage"] as? [String: Any])?["total_tokens"] as? Int { counted(total) }
        let content = message["content"] as? String ?? ""
        return (choices.first?["finish_reason"] as? String) == "length" ? DeepSeek.whole(content) : content
    }

    /// What was written before it was cut short, to its last whole word: what is offered is
    /// always something, never half a word.
    static func whole(_ text: String) -> String {
        guard let last = text.last, last.isASCII, last.isLetter || last.isNumber,
              let space = text.lastIndex(where: { !($0.isASCII && ($0.isLetter || $0.isNumber)) })
        else { return text }
        return String(text[...space])
    }

    /// When the connection was last used: a while unused, and it may have been closed.
    private final class Warmed: @unchecked Sendable {
        private let lock = NSLock()
        private var at = -Double.infinity

        func due() -> Bool {
            lock.withLock {
                let now = ProcessInfo.processInfo.systemUptime
                guard now - at > 45 else { return false }
                at = now
                return true
            }
        }

        func used() {
            lock.withLock { at = ProcessInfo.processInfo.systemUptime }
        }
    }
}
