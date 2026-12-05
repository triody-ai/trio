import Foundation

/// Whoever is at the far end of a call: what it says comes out as it is said, and it is told what
/// taco says and what the microphone hears.  MOSS-Live is one (`Moss`); a server of OpenAI's
/// Realtime API, OpenAI's own or a cesium server, another (`Realtime`); and `Call` reads them the
/// same way: each says what it does in `Heard`, and is told
/// in `Say`, and what one has no word for it leaves unsaid.
public protocol Party: AnyObject, Sendable {
    var heard: AsyncStream<Heard> { get }
    func say(_ say: Say)
    /// What the microphone hears: PCM16, 16 kHz, a frame of 20 ms at a time.
    func send(_ sound: Data)
    func close()
    /// Why the far end would not open the line; nil where it did, or did not say.
    var refused: Refusal? { get }
    /// How long a message takes to cross the line and come back, in seconds; nil where it did
    /// not come back.
    func ping(within seconds: Double) async -> Double?
}

public enum Refusal: Error, Sendable {
    /// It does not take the key.
    case key
    /// The account the key is of has nothing left to spend.
    case credit
}

/// The far end of taco's line, with what it is dialled by.
public enum Far: Equatable, Sendable {
    case moss(key: String)
    case openai(key: String)
    case cesium(URL)

    /// Which far end taco's voice goes through: one setting, a key or an address kept for each.
    public enum Kind: String, CaseIterable, Sendable {
        case moss, openai, cesium

        /// What it is called where taco says where its voice comes from.
        public var name: String {
            switch self {
            case .moss: "MOSS-Live"
            case .openai: "OpenAI"
            case .cesium: "cesium"
            }
        }

        /// What is kept for it: a key, or a server's address.
        public var asks: String {
            self == .cesium ? "server address" : "API key"
        }
    }

    /// The far end of a kind, by what was kept for it; nil where that is not one: an address is
    /// `http://host:8000` or `ws://…`, typed with its host.
    public init?(_ kind: Kind, _ kept: String) {
        let kept = kept.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !kept.isEmpty else { return nil }
        switch kind {
        case .moss: self = .moss(key: kept)
        case .openai: self = .openai(key: kept)
        case .cesium:
            guard let url = URL(string: kept), let scheme = url.scheme?.lowercased(), ["http", "https", "ws", "wss"].contains(scheme), url.host != nil else { return nil }
            self = .cesium(url)
        }
    }

    public var kind: Kind {
        switch self {
        case .moss: .moss
        case .openai: .openai
        case .cesium: .cesium
        }
    }

    public var name: String { kind.name }

    /// What of it the window shows: a key's last four characters, a server's place in full.
    public var shown: String {
        switch self {
        case .moss(let key), .openai(let key): "\u{2022}\u{2022}\u{2022}\u{2022}" + String(key.suffix(4))
        case .cesium(let url): url.host.map { $0 + (url.port.map { ":\($0)" } ?? "") } ?? url.absoluteString
        }
    }

    /// What is said where it could not be asked whether it takes the line.
    public var unreached: String {
        switch self {
        case .cesium: "Nothing answers at \(shown). Check the server is running, then try again."
        default: "\(name) can\u{2019}t be reached. Check your connection, then try again."
        }
    }

    /// Whether taco counts what the line costs: MOSS-Live's, by the minute.  OpenAI bills what is
    /// said by the token, which taco does not count; a cesium server is yours.
    public var paid: Bool {
        if case .moss = self { return true }
        return false
    }

    /// The line dialled; `words` makes words of the microphone where the far end does not.
    public func dial(words: (any Words)? = nil, log: (@Sendable (String) -> Void)? = nil) -> any Party {
        switch self {
        case .moss(let key): Moss(key: key, log: log)
        case .openai(let key): Realtime(.openai(key: key), words: words, log: log)
        case .cesium(let url): Realtime(.cesium(url), words: words, log: log)
        }
    }

    /// What the far end says to being dialled: it takes the line, it refuses it and why, or (nil)
    /// it could not be asked.
    public func takes(within seconds: Double = 8) async -> Result<Void, Refusal>? {
        switch self {
        case .moss(let key): await Moss.takes(key, within: seconds)
        case .openai(let key): await Realtime.takes(.openai(key: key), within: seconds)
        case .cesium(let url): await Realtime.takes(.cesium(url), within: seconds)
        }
    }
}

/// What makes words of what the microphone hears, on this Mac, for a far end that does not say
/// what it heard.
public protocol Words: AnyObject, Sendable {
    /// Words are made from now on: `heard` is told the whole of what is being said so far, and
    /// whether it is said (a pause ended it).
    func start(_ heard: @escaping @Sendable (String, Bool) -> Void)
    /// What the microphone hears: PCM16, 16 kHz.
    func send(_ sound: Data)
    func stop()
}

/// An id as the far end writes it, given back as it came: a string or a number.
public enum ID: Hashable, Sendable {
    case text(String), number(Int)

    init?(_ any: Any?) {
        if let text = any as? String { self = .text(text) } else if let number = any as? Int { self = .number(number) } else { return nil }
    }

    var any: Any {
        switch self {
        case .text(let text): text
        case .number(let number): number
        }
    }
}

/// One reply of the model's.
public struct Reply: Hashable, Sendable {
    public let run: ID
    public let turn: ID

    public init(run: ID, turn: ID) {
        self.run = run
        self.turn = turn
    }
}

/// What the far end says of a call, of what taco reads.
public enum Heard: Equatable, Sendable {
    case attached
    /// Who taco is was taken.
    case updated
    /// You began to make a sound.
    case speech
    /// What you are saying, so far.
    case hearing(String)
    /// What you said, once you stopped.
    case transcript(String)
    case began(Reply)
    /// The sound that comes next is this piece of this reply.
    case piece(Reply, ID)
    case sound(Data)
    /// What the reply says so far, all of it.
    case saying(Reply, String)
    /// The reply's last sound was sent.
    case spoken(Reply)
    /// You spoke over the reply.
    case cut(Reply)
    case ended(Reply)
    /// The model has something it cannot do itself and gives it away: a job, by the name it
    /// gave it, as the model words it, with what was said before it.
    case offered(job: String, objective: String, said: [String])
    /// The model took a job back.
    case withdrawn(job: String)
    case refused(String)
}

/// What taco says to the far end.
public enum Say: Equatable, Sendable {
    case attach
    /// Who taco is, and what it knows of the sessions.
    case session(prompt: String, names: [String], knows: String)
    /// Something more it is to know.
    case know(String)
    /// Something that happened to a job, for it to go by and not to speak of.  A job of an earlier
    /// line is none of this line's model's: what is said of it is said of the session (`nil`).
    case note(job: String?, String)
    /// What came of a job, for it to say: that Claude Code did it, or that it could not be given.
    case result(job: String?, String, done: Bool)
    /// A job it offered is not wanted.
    case cancel(job: String)
    case media
    case microphone(Bool)
    /// A piece of a reply came out of the speaker.
    case played(Reply, ID)
    /// All of a reply did.
    case finished(Reply)
    /// A reply was stopped, this much of it out.
    case stopped(Reply, milliseconds: Int)
}
