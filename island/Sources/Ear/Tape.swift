import Foundation

/// A microphone that says what is on files, one after another, and is silent between them: what a
/// call is tried with when nobody is there to speak.
public final class Tape: @unchecked Sendable {
    private let lock = NSLock()
    private var lines: [Data]
    private var saying = Data()
    /// For how long there has been nothing to wait for.
    private var quiet = 0.0
    private var held = true
    private var timer: DispatchSourceTimer?

    /// How long it waits, after it and the other side have fallen silent, before the next line.
    public let gap: Double

    /// `files` are WAV, PCM16, 16 kHz, one channel.
    public init(files: [String], gap: Double) throws {
        lines = try files.map(Tape.sound)
        self.gap = gap
    }

    /// The other side is speaking, or is not there yet: the next line waits.  It is held until it is let go.
    public var hold: Bool {
        get { lock.withLock { held } }
        set { lock.withLock { held = newValue } }
    }

    /// A line is being said.
    public var speaking: Bool {
        lock.withLock { !saying.isEmpty }
    }

    /// Nothing is left to say, and has not been for this long.
    public var over: Double? {
        lock.withLock { lines.isEmpty && saying.isEmpty ? quiet : nil }
    }

    public func start(hear: @escaping @Sendable (Data) -> Void, began: @escaping @Sendable (Int) -> Void = { _ in }) {
        let timer = DispatchSource.makeTimerSource(queue: DispatchQueue(label: "taco.tape"))
        timer.schedule(deadline: .now(), repeating: .milliseconds(20), leeway: .milliseconds(2))
        var said = 0
        timer.setEventHandler { [self] in
            let frame: Data = lock.withLock {
                if saying.isEmpty {
                    quiet = held ? 0 : quiet + 0.02
                    if quiet >= gap, !lines.isEmpty {
                        saying = lines.removeFirst()
                        said += 1
                        began(said)
                    }
                }
                guard !saying.isEmpty else { return Data(count: 640) }
                quiet = 0
                var frame = Data(saying.prefix(640))
                saying.removeFirst(frame.count)
                frame.append(Data(count: 640 - frame.count))
                return frame
            }
            hear(frame)
        }
        timer.resume()
        self.timer = timer
    }

    /// The samples of a WAV file: what follows `data` and its length.
    static func sound(_ path: String) throws -> Data {
        let file = try Data(contentsOf: URL(fileURLWithPath: path))
        guard let mark = file.range(of: Data("data".utf8)), mark.upperBound + 4 <= file.count else {
            throw Audio.Deaf(description: "\(path) is not a WAV file")
        }
        return file.subdata(in: mark.upperBound + 4..<file.count)
    }
}
