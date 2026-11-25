import Foundation

// The wire between the shell and the kernel: frames on the kernel's stdin and stdout.
//
// A frame is `u32 length | u8 type | body`, little-endian, the length counting the type and the body.
//   type 0, a message: JSON, an object with an `op`.
//   type 1, a chunk:   `u32 stream | f64 at | data`, an element of the stream of that number.
// The kernel's side is magic/kernel/src/wire.ts, and says the same.

public typealias Message = [String: Any]

public enum Frame {
    case message(Message)
    case chunk(stream: UInt32, at: Double, data: Data)
}

public enum Wire {
    public static func encode(_ message: Message) -> Data {
        frame(type: 0, body: (try? JSONSerialization.data(withJSONObject: message)) ?? Data("{}".utf8))
    }

    public static func encode(stream: UInt32, at: Double, data: Data) -> Data {
        var body = Data(capacity: 12 + data.count)
        withUnsafeBytes(of: stream.littleEndian) { body.append(contentsOf: $0) }
        withUnsafeBytes(of: at.bitPattern.littleEndian) { body.append(contentsOf: $0) }
        body.append(data)
        return frame(type: 1, body: body)
    }

    private static func frame(type: UInt8, body: Data) -> Data {
        var out = Data(capacity: 5 + body.count)
        withUnsafeBytes(of: UInt32(1 + body.count).littleEndian) { out.append(contentsOf: $0) }
        out.append(type)
        out.append(body)
        return out
    }
}

/// Bytes as they come, however they were cut, into the frames they carry.
public struct Decoder {
    private var pending = Data()

    public init() {}

    public mutating func push(_ bytes: Data) -> [Frame] {
        pending.append(bytes)
        var frames: [Frame] = []
        var at = pending.startIndex
        while pending.endIndex - at >= 4 {
            let length = Int(pending.loadLE(UInt32.self, at: at))
            guard pending.endIndex - at - 4 >= length, length >= 1 else { break }
            let type = pending[at + 4]
            let body = pending.subdata(in: (at + 5)..<(at + 4 + length))
            if type == 0, let message = try? JSONSerialization.jsonObject(with: body) as? Message {
                frames.append(.message(message))
            } else if type == 1, body.count >= 12 {
                let stream = body.loadLE(UInt32.self, at: body.startIndex)
                let seconds = Double(bitPattern: body.loadLE(UInt64.self, at: body.startIndex + 4))
                frames.append(.chunk(stream: stream, at: seconds, data: body.subdata(in: (body.startIndex + 12)..<body.endIndex)))
            }
            at += 4 + length
        }
        pending = pending.subdata(in: at..<pending.endIndex)
        return frames
    }
}

extension Data {
    /// A little-endian integer at an index, wherever the bytes happen to be aligned.
    func loadLE<T: FixedWidthInteger>(_: T.Type, at index: Index) -> T {
        var value: T = 0
        _ = Swift.withUnsafeMutableBytes(of: &value) { copyBytes(to: $0, from: index..<(index + MemoryLayout<T>.size)) }
        return T(littleEndian: value)
    }
}

/// The kernel: a Node process the shell starts and speaks to, started again when it dies.
public final class Kernel {
    /// What the kernel says, on the main queue.
    public var onMessage: (Message) -> Void = { _ in }
    public var onChunk: (UInt32, Double, Data) -> Void = { _, _, _ in }
    /// Whether it runs, and why not when it does not.
    public var onState: (String?) -> Void = { _ in }

    private let node: URL?
    private let main: URL
    private let home: URL
    /// Where what the kernel says of itself is kept: why a plugin failed is there, for whoever asks afterwards.
    private let log: URL?
    private var process: Process?
    private var input: FileHandle?
    private let writing = DispatchQueue(label: "magic.kernel.write")
    private var restarts = 0

    public init(node: URL?, main: URL, home: URL, log: URL? = nil) {
        self.node = node
        self.main = main
        self.home = home
        self.log = log
    }

    /// The log, open to be added to; begun again when it has grown long.
    private func logged() -> FileHandle? {
        guard let log else { return nil }
        let fm = FileManager.default
        try? fm.createDirectory(at: log.deletingLastPathComponent(), withIntermediateDirectories: true)
        let size = (try? fm.attributesOfItem(atPath: log.path)[.size] as? Int) ?? 0
        if size == 0 || size > 512 * 1024 { fm.createFile(atPath: log.path, contents: nil) }
        let handle = try? FileHandle(forWritingTo: log)
        _ = try? handle?.seekToEnd()
        try? handle?.write(contentsOf: Data("--- started \(Date())\n".utf8))
        return handle
    }

    public func start() {
        guard let node else {
            onState("Node.js 22 or later is needed: brew install node")
            return
        }
        let process = Process()
        let (stdin, stdout) = (Pipe(), Pipe())
        process.executableURL = node
        process.arguments = [main.path]
        process.environment = ProcessInfo.processInfo.environment.merging(["MAGIC_HOME": home.path]) { $1 }
        process.standardInput = stdin
        process.standardOutput = stdout
        process.standardError = logged() ?? FileHandle.standardError
        var decoder = Decoder()
        stdout.fileHandleForReading.readabilityHandler = { [weak self] handle in
            let bytes = handle.availableData
            guard !bytes.isEmpty else {
                handle.readabilityHandler = nil
                return
            }
            let frames = decoder.push(bytes)
            DispatchQueue.main.async {
                for frame in frames {
                    switch frame {
                    case .message(let message): self?.onMessage(message)
                    case .chunk(let stream, let at, let data): self?.onChunk(stream, at, data)
                    }
                }
            }
        }
        process.terminationHandler = { [weak self] _ in
            DispatchQueue.main.async { self?.died() }
        }
        do {
            try process.run()
        } catch {
            onState("The kernel did not start: \(error.localizedDescription)")
            return
        }
        self.process = process
        input = stdin.fileHandleForWriting
        onState(nil)
    }

    /// A kernel that dies is started again, a little later each time: its plugins are code somebody may be
    /// in the middle of writing.
    private func died() {
        guard process != nil else { return }
        process = nil
        input = nil
        restarts += 1
        onState("The kernel stopped; starting it again")
        DispatchQueue.main.asyncAfter(deadline: .now() + min(Double(restarts), 10)) { [weak self] in self?.start() }
    }

    public func stop() {
        let process = self.process
        self.process = nil
        try? input?.close()
        process?.terminate()
    }

    public func send(_ message: Message) {
        write(Wire.encode(message))
    }

    public func send(stream: UInt32, at: Double, data: Data) {
        write(Wire.encode(stream: stream, at: at, data: data))
    }

    private func write(_ bytes: Data) {
        guard let input else { return }
        writing.async { try? input.write(contentsOf: bytes) }
    }
}

/// The app's one clock, in seconds: what every element of every stream is stamped with.
public enum Clock {
    public static func now() -> Double { ProcessInfo.processInfo.systemUptime }
}
