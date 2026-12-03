@preconcurrency import AVFoundation
import Foundation

/// The microphone and the speaker of a call, on one engine: the system takes out of what the
/// microphone hears what the speaker is saying only when both are its own.
public final class Audio: @unchecked Sendable {
    private let engine = AVAudioEngine()
    private let player = AVAudioPlayerNode()
    private let lock = NSLock()
    private var levels = (you: 0.0, taco: 0.0)
    private var speech = Speech()
    /// Whoever else is to have what the microphone hears, as it is heard.
    private var others: (@Sendable (AVAudioPCMBuffer) -> Void)?

    /// What MOSS-Live speaks in, and what it hears in.
    public static let spoken = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 24000, channels: 1, interleaved: false)!
    public static let heard = AVAudioFormat(commonFormat: .pcmFormatInt16, sampleRate: 16000, channels: 1, interleaved: true)!
    /// 20 ms of what it hears.
    public static let frame = 640

    public init() {}

    /// How loud you are and taco is, 0 to 1.
    public var you: Double { lock.withLock { levels.you } }
    public var taco: Double { lock.withLock { levels.taco } }
    /// Someone is speaking, as the Mac can tell by itself (`Speech`).
    public var speaking: Bool { lock.withLock { speech.speaking } }

    /// What the microphone hears is given to `tap` as well, until it is given nil.
    public func also(_ tap: (@Sendable (AVAudioPCMBuffer) -> Void)?) {
        lock.withLock { others = tap }
    }

    /// Start the speaker, and the microphone when someone is to hear it: `hear` is given every
    /// 20 ms of it.  `silent` plays taco's voice to nobody, at the pace it would be heard.
    public func start(silent: Bool = false, hear: (@Sendable (Data) -> Void)? = nil) throws {
        if let hear { try listen(hear) }
        // With the system's voice processing on, the mixer joins itself to the speaker in a format
        // the speaker refuses, and the engine does not start (-10875).  So the speaker's format is
        // read before the mixer is first touched, and the two are joined in it.
        let speaker = engine.outputNode.inputFormat(forBus: 0)
        engine.attach(player)
        engine.connect(engine.mainMixerNode, to: engine.outputNode, format: speaker)
        engine.connect(player, to: engine.mainMixerNode, format: Audio.spoken)
        engine.mainMixerNode.outputVolume = silent ? 0 : 1
        player.installTap(onBus: 0, bufferSize: 2048, format: Audio.spoken) { [weak self] buffer, _ in
            let level = Audio.level(buffer)
            self?.lock.withLock { self?.levels.taco = level }
        }
        engine.prepare()
        try engine.start()
    }

    /// Sound of taco's, PCM16 at 24 kHz, after whatever is already to be played; `played` when it
    /// has come out, or was hushed.
    public func play(_ sound: Data, then played: @escaping @Sendable () -> Void) {
        let count = sound.count / 2
        guard count > 0, let buffer = AVAudioPCMBuffer(pcmFormat: Audio.spoken, frameCapacity: AVAudioFrameCount(count)) else { return played() }
        buffer.frameLength = AVAudioFrameCount(count)
        let samples = buffer.floatChannelData![0]
        sound.withUnsafeBytes { raw in
            for i in 0..<count { samples[i] = Float(Int16(littleEndian: raw.loadUnaligned(fromByteOffset: 2 * i, as: Int16.self))) / 32768 }
        }
        player.scheduleBuffer(buffer, completionCallbackType: .dataPlayedBack) { _ in played() }
        if !player.isPlaying { player.play() }
    }

    public func hush() {
        player.stop()
        lock.withLock { levels.taco = 0 }
    }

    public func stop() {
        engine.stop()
    }

    private func listen(_ hear: @escaping @Sendable (Data) -> Void) throws {
        let input = engine.inputNode
        try input.setVoiceProcessingEnabled(true)
        // Whatever else the Mac is playing stays as loud as it was.
        input.voiceProcessingOtherAudioDuckingConfiguration = .init(enableAdvancedDucking: false, duckingLevel: .min)
        let format = input.outputFormat(forBus: 0)
        guard format.sampleRate > 0, let mono = AVAudioFormat(standardFormatWithSampleRate: format.sampleRate, channels: 1),
            let converter = AVAudioConverter(from: mono, to: Audio.heard)
        else { throw Deaf(description: "there is no microphone to hear with") }
        var kept = Data()
        input.installTap(onBus: 0, bufferSize: 1024, format: format) { [weak self] buffer, _ in
            // The first channel is the voice; the system gives several on some machines.
            guard let channel = buffer.floatChannelData?[0], buffer.frameLength > 0,
                let one = AVAudioPCMBuffer(pcmFormat: mono, frameCapacity: buffer.frameLength)
            else { return }
            one.frameLength = buffer.frameLength
            one.floatChannelData![0].update(from: channel, count: Int(buffer.frameLength))
            let piece = Speech.Piece(UnsafeBufferPointer(start: one.floatChannelData![0], count: Int(one.frameLength)), rate: format.sampleRate)
            let tap = self?.lock.withLock { () -> (@Sendable (AVAudioPCMBuffer) -> Void)? in
                self?.levels.you = piece.level
                self?.speech.hear(piece)
                return self?.others
            }
            tap?(one)

            let capacity = AVAudioFrameCount(Double(buffer.frameLength) * Audio.heard.sampleRate / format.sampleRate) + 16
            guard let out = AVAudioPCMBuffer(pcmFormat: Audio.heard, frameCapacity: capacity) else { return }
            var given = false
            converter.convert(to: out, error: nil) { _, status in
                if given { status.pointee = .noDataNow; return nil }
                given = true
                status.pointee = .haveData
                return one
            }
            kept.append(Data(bytes: out.int16ChannelData![0], count: Int(out.frameLength) * 2))
            while kept.count >= Audio.frame {
                hear(kept.prefix(Audio.frame))
                kept.removeFirst(Audio.frame)
            }
        }
    }

    /// How loud a buffer is, as a meter shows it: 0 for silence, 1 for speech at its loudest.
    static func level(_ buffer: AVAudioPCMBuffer) -> Double {
        guard let samples = buffer.floatChannelData?[0], buffer.frameLength > 0 else { return 0 }
        var sum: Float = 0
        for i in 0..<Int(buffer.frameLength) { sum += samples[i] * samples[i] }
        let rms = Double((sum / Float(buffer.frameLength)).squareRoot())
        return min(1, rms * 6)
    }

    public struct Deaf: Error, CustomStringConvertible {
        public let description: String
    }
}
