import AVFoundation

/// How loud each side of a call is, now: what the island draws.  Written from the audio threads, read
/// from the main one; a level a frame stale is of no consequence, so nothing guards them.
public final class Levels: @unchecked Sendable {
    public var mic: Float = 0
    public var voice: Float = 0
    public init() {}
}

/// The microphone and the speaker, as streams of PCM16 mono at 24 kHz.
///
/// Both are one engine.  While the microphone is open the system's voice processing is on its input, because
/// that is what takes the speaker's sound out of the microphone's: a call is full duplex on a laptop's own
/// speakers only if the model does not hear itself.  The engine runs while either stream is open, and the
/// microphone's light with it.
public final class Audio {
    public static let rate: Double = 24_000
    /// Samples a chunk of the microphone: 20 ms, small enough that the server can cut frames where it likes.
    static let chunk = 480

    public let levels = Levels()
    var send: (UInt32, Double, Data) -> Void = { _, _, _ in }
    var closed: (UInt32, String?) -> Void = { _, _ in }

    private let engine = AVAudioEngine()
    private let player = AVAudioPlayerNode()
    private let voice = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: Audio.rate, channels: 1, interleaved: false)!
    private var mic: UInt32?
    private var speaker: UInt32?
    private var attached = false  // the player is in the engine
    private var hearing = false  // voice processing is on, and the input tapped
    private var owed = 0  // buffers given to the player and not yet played
    private var epoch = 0  // which run of buffers those are: a cut begins another
    private var cushion = Cushion()

    public init() {
        NotificationCenter.default.addObserver(
            forName: .AVAudioEngineConfigurationChange, object: engine, queue: .main
        ) { [weak self] _ in self?.rewire() }
    }

    // MARK: the microphone

    func openMic(_ stream: UInt32) {
        mic = stream
        let allow: (Bool) -> Void = { [weak self] allowed in
            DispatchQueue.main.async {
                guard let self, self.mic == stream else { return }
                if allowed, self.run() { return }
                self.mic = nil
                self.closed(stream, allowed ? "The microphone could not be opened" : "Allow the microphone in System Settings")
                self.rest()
            }
        }
        switch AVCaptureDevice.authorizationStatus(for: .audio) {
        case .authorized: allow(true)
        case .notDetermined: AVCaptureDevice.requestAccess(for: .audio, completionHandler: allow)
        default: allow(false)
        }
    }

    func closeMic() {
        guard mic != nil else { return }
        mic = nil
        levels.mic = 0
        rest()
    }

    // MARK: the speaker

    func openSpeaker(_ stream: UInt32) {
        speaker = stream
        cushion = Cushion()
        guard run() else {
            speaker = nil
            return closed(stream, "The speaker could not be opened")
        }
    }

    /// A piece of the voice, PCM16: played after what was given before it.
    func play(_ stream: UInt32, _ pcm: Data) {
        guard stream == speaker, engine.isRunning else { return }
        let frames = pcm.count / 2
        guard frames > 0, let buffer = AVAudioPCMBuffer(pcmFormat: voice, frameCapacity: AVAudioFrameCount(frames)) else { return }
        // Sound that finds the player empty waits a moment first, so that the piece after it need not be on time
        // to the millisecond.
        let wait = AVAudioFrameCount(cushion.arrived(empty: owed == 0, now: Clock.now()) * Audio.rate)
        if wait > 0, let silence = AVAudioPCMBuffer(pcmFormat: voice, frameCapacity: wait) {
            silence.frameLength = wait
            memset(silence.floatChannelData![0], 0, Int(wait) * MemoryLayout<Float>.size)
            player.scheduleBuffer(silence)
        }
        buffer.frameLength = AVAudioFrameCount(frames)
        let out = buffer.floatChannelData![0]
        pcm.withUnsafeBytes { raw in
            let samples = raw.bindMemory(to: Int16.self)
            for i in 0..<frames { out[i] = Float(Int16(littleEndian: samples[i])) / 32768 }
        }
        owed += 1
        let run = epoch
        player.scheduleBuffer(buffer, completionCallbackType: .dataPlayedBack) { [weak self] _ in
            DispatchQueue.main.async {
                // A buffer that was cut says it is done too, and is no longer one of those waited for.
                guard let self, self.epoch == run else { return }
                self.owed -= 1
                if self.owed == 0 { self.cushion.emptied(now: Clock.now()) }
                self.rest()
            }
        }
    }

    /// What was given and not yet heard is cut: the model was spoken over, or the call hung up.
    func truncate(_ stream: UInt32) {
        guard stream == speaker else { return }
        epoch += 1
        owed = 0
        cushion.cut()
        player.stop()
        if engine.isRunning { player.play() }
    }

    /// Nothing more comes; what was given is heard out.
    func closeSpeaker() {
        speaker = nil
        rest()
    }

    // MARK: the engine

    /// Bring the engine to what is open: running, and hearing if the microphone is.  Whether it is.
    ///
    /// Voice processing makes the engine's two ends one unit, which is set up whole before it starts.  So
    /// whether the engine hears is settled each time it starts, and a microphone that opens on a running
    /// engine starts it again.
    private func run() -> Bool {
        let hears = mic != nil && AVCaptureDevice.authorizationStatus(for: .audio) == .authorized
        if engine.isRunning, hears == hearing { return true }
        if engine.isRunning {
            epoch += 1
            owed = 0
            player.stop()
            engine.stop()
        }
        do {
            if !attached {
                engine.attach(player)
                attached = true
            }
            if hears != hearing {
                let input = engine.inputNode
                input.removeTap(onBus: 0)
                try input.setVoiceProcessingEnabled(hears)
                hearing = hears
            }
            // What the unit takes was found on a Mac, and is not in its documentation.  With voice processing
            // on, the way out is connected outright, at the output's rate, in a format made here: left to
            // itself the engine picks one the unit refuses, and so is the output's own format handed back to
            // it.  Any other rate, and the engine does not start (-10875).
            let out = engine.outputNode.inputFormat(forBus: 0)
            guard let way = AVAudioFormat(standardFormatWithSampleRate: out.sampleRate, channels: min(2, max(1, out.channelCount)))
            else { throw CocoaError(.featureUnsupported) }
            engine.connect(player, to: engine.mainMixerNode, format: voice)
            engine.connect(engine.mainMixerNode, to: engine.outputNode, format: way)
            player.removeTap(onBus: 0)
            player.installTap(onBus: 0, bufferSize: 1024, format: voice) { [weak self] buffer, _ in
                guard let samples = buffer.floatChannelData?[0] else { return }
                var sum: Float = 0
                for i in 0..<Int(buffer.frameLength) { sum += samples[i] * samples[i] }
                self?.levels.voice = Audio.shape((sum / Float(max(1, buffer.frameLength))).squareRoot())
            }
            if hears { try listen() }
            engine.prepare()
            try engine.start()
            player.play()
            return true
        } catch {
            NSLog("cesium-magic: the audio engine did not start: \(error)")
            return false
        }
    }

    /// Tap the input, and give what it hears on as chunks of the microphone's stream.
    private func listen() throws {
        let input = engine.inputNode
        // The call is quiet company: what else is playing is turned down as little as the system allows.
        input.voiceProcessingOtherAudioDuckingConfiguration = .init(enableAdvancedDucking: false, duckingLevel: .min)
        let heard = input.outputFormat(forBus: 0)
        guard heard.channelCount > 0, let chunks = Hearing(rate: heard.sampleRate) else { throw CocoaError(.featureUnsupported) }
        input.removeTap(onBus: 0)
        input.installTap(onBus: 0, bufferSize: 1024, format: heard) { [weak self] buffer, when in
            // The first channel is the processed voice, whatever else the device carries beside it.
            guard let self, let stream = self.mic, let channel = buffer.floatChannelData?[0] else { return }
            let at = when.isHostTimeValid ? AVAudioTime.seconds(forHostTime: when.hostTime) : Clock.now()
            for chunk in chunks.take(channel, count: Int(buffer.frameLength), at: at) {
                self.levels.mic = Audio.level(chunk.pcm)
                self.send(stream, chunk.at, chunk.pcm)
            }
        }
    }

    /// Stop the engine when nothing is open and nothing is left to hear.
    private func rest() {
        guard mic == nil, speaker == nil, owed == 0, engine.isRunning else { return }
        player.stop()
        engine.stop()
        levels.voice = 0
    }

    /// The devices changed under the engine (headphones in, a display's speakers gone): what was open is
    /// opened again on what is there now.
    private func rewire() {
        guard mic != nil || speaker != nil else { return }
        epoch += 1
        owed = 0
        engine.stop()
        guard !run() else { return }
        if let mic {
            self.mic = nil
            closed(mic, "The microphone went away")
        }
        if let speaker {
            self.speaker = nil
            closed(speaker, "The speaker went away")
        }
    }

    static func level(_ pcm: Data) -> Float {
        var sum: Float = 0
        pcm.withUnsafeBytes { raw in
            for sample in raw.bindMemory(to: Int16.self) {
                let value = Float(Int16(littleEndian: sample)) / 32768
                sum += value * value
            }
        }
        return shape((sum / Float(max(1, pcm.count / 2))).squareRoot())
    }

    /// Loudness as the eye wants it: speech sits between -50 and -10 dB, and that range is the bar's.
    static func shape(_ rms: Float) -> Float {
        let db = 20 * log10(max(rms, 1e-6))
        return min(1, max(0, (db + 50) / 40))
    }
}

/// What a microphone hears, as a stream carries it: mono float at the device's rate in, PCM16 at 24 kHz out,
/// in chunks of 20 ms, each with the time its first sample was heard.
final class Hearing {
    private let converter: AVAudioConverter
    private let mono: AVAudioFormat
    private let wire: AVAudioFormat
    private let ratio: Double
    private var pending = Data()  // PCM16 not yet a whole chunk
    private var next: Double?  // when the next chunk's first sample was heard

    init?(rate: Double) {
        guard rate > 0,
            let mono = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: rate, channels: 1, interleaved: false),
            let wire = AVAudioFormat(commonFormat: .pcmFormatInt16, sampleRate: Audio.rate, channels: 1, interleaved: true),
            let converter = AVAudioConverter(from: mono, to: wire)
        else { return nil }
        (self.mono, self.wire, self.converter, ratio) = (mono, wire, converter, Audio.rate / rate)
    }

    /// `count` samples heard at `at`: the whole chunks they complete.
    func take(_ samples: UnsafePointer<Float>, count: Int, at: Double) -> [(at: Double, pcm: Data)] {
        guard count > 0,
            let one = AVAudioPCMBuffer(pcmFormat: mono, frameCapacity: AVAudioFrameCount(count)),
            let out = AVAudioPCMBuffer(pcmFormat: wire, frameCapacity: AVAudioFrameCount(Double(count) * ratio) + 16)
        else { return [] }
        one.frameLength = AVAudioFrameCount(count)
        one.floatChannelData![0].update(from: samples, count: count)
        var given = false
        converter.convert(to: out, error: nil) { _, status in
            if given {
                status.pointee = .noDataNow
                return nil
            }
            given = true
            status.pointee = .haveData
            return one
        }
        guard out.frameLength > 0, let converted = out.int16ChannelData?[0] else { return [] }
        // The chunks are end to end in time, as their samples are: the next begins where the last ended.
        // The device's own time for these samples (less the sound still waiting from the ones before) only
        // says where that is to begin with, and again after a gap: the resampler holds a few samples back
        // from one call to the next, and a time taken from each buffer would stutter by as much.
        let heard = at - Double(pending.count / 2) / Audio.rate
        var when = next.flatMap { abs($0 - heard) < 0.05 ? $0 : nil } ?? heard
        pending.append(UnsafeBufferPointer(start: converted, count: Int(out.frameLength)))
        var chunks: [(at: Double, pcm: Data)] = []
        let size = Audio.chunk * 2
        while pending.count >= size {
            chunks.append((when, Data(pending.prefix(size))))
            pending.removeFirst(size)
            when += Double(Audio.chunk) / Audio.rate
        }
        next = when
        return chunks
    }
}

/// How long sound waits before it is played, when it finds the player empty.
///
/// A voice comes a frame at a time, each due as the one before it ends, and no path delivers to the
/// millisecond: with nothing in hand, every frame a little late is a click.  So the first piece waits a frame's
/// worth, and the pieces after it have that long to arrive.  A voice that runs out all the same, and goes on
/// at once, came by a path worse than that allowed for: the wait grows, up to a limit past which it would be
/// heard as a pause.  A call beside its server pays 80 ms; one a long way off pays for its own path.
public struct Cushion {
    public static let least = 0.08
    public static let most = 0.32
    /// Sooner than this after running out, sound is the same speech, late.
    public static let late = 0.5

    public private(set) var wait = Cushion.least
    private var ranOut: Double?

    public init() {}

    /// A piece of sound came.  Seconds of silence to put before it.
    public mutating func arrived(empty: Bool, now: Double) -> Double {
        guard empty else { return 0 }
        if let ranOut, now - ranOut < Cushion.late { wait = min(wait + 0.04, Cushion.most) }
        ranOut = nil
        return wait
    }

    /// The last of what was given has been played.
    public mutating func emptied(now: Double) {
        ranOut = now
    }

    /// What was given was cut, not played out: the next piece begins afresh.
    public mutating func cut() {
        ranOut = nil
    }
}
