import AVFoundation

extension Sound {
    enum Wave { case square, triangle }

    struct Note {
        let hz: Double
        let ms: Double
        var wave = Wave.square
    }

    /// Each sound is a few notes of a square or a triangle wave, made here: no file is shipped.
    var notes: [Note] {
        switch self {
        case .pickup: [Note(hz: 659.3, ms: 55), Note(hz: 987.8, ms: 90)]
        case .handoff: [Note(hz: 523.3, ms: 45, wave: .triangle), Note(hz: 659.3, ms: 45, wave: .triangle), Note(hz: 784.0, ms: 45, wave: .triangle), Note(hz: 1046.5, ms: 110, wave: .triangle)]
        case .asks: [Note(hz: 880.0, ms: 70), Note(hz: 0, ms: 50), Note(hz: 880.0, ms: 110)]
        case .done: [Note(hz: 784.0, ms: 60), Note(hz: 1046.5, ms: 60), Note(hz: 1318.5, ms: 150)]
        case .failed: [Note(hz: 329.6, ms: 90), Note(hz: 261.6, ms: 160)]
        case .on: [Note(hz: 523.3, ms: 60, wave: .triangle), Note(hz: 784.0, ms: 110, wave: .triangle)]
        case .off: [Note(hz: 784.0, ms: 60, wave: .triangle), Note(hz: 523.3, ms: 130, wave: .triangle)]
        }
    }

    static let rate = 44100.0

    func samples(volume: Float = 0.11) -> [Float] {
        var out: [Float] = []
        for note in notes {
            let count = Int(note.ms / 1000 * Sound.rate)
            for i in 0..<count {
                guard note.hz > 0 else {
                    out.append(0)
                    continue
                }
                let phase = (Double(i) * note.hz / Sound.rate).truncatingRemainder(dividingBy: 1)
                let wave: Double
                switch note.wave {
                case .square: wave = phase < 0.25 ? 1 : -1  // a quarter duty: the thin voice of old consoles
                case .triangle: wave = 4 * abs(phase - 0.5) - 1
                }
                // A note decays from its start and is let go of over its last few milliseconds, so none clicks.
                let decay = 1 - 0.6 * Double(i) / Double(count)
                let edge = min(1, Double(i) / 60, Double(count - i) / 300)
                out.append(Float(wave * decay * edge) * volume)
            }
        }
        return out
    }
}

/// The notch's own sounds, played.
@MainActor
final class Speaker {
    private let engine = AVAudioEngine()
    private let player = AVAudioPlayerNode()
    private let format = AVAudioFormat(standardFormatWithSampleRate: Sound.rate, channels: 1)!
    private var buffers: [Sound: AVAudioPCMBuffer] = [:]

    init() {
        engine.attach(player)
        engine.connect(player, to: engine.mainMixerNode, format: format)
        for sound in Sound.allCases {
            let samples = sound.samples()
            let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(samples.count))!
            buffer.frameLength = buffer.frameCapacity
            samples.withUnsafeBufferPointer { buffer.floatChannelData![0].update(from: $0.baseAddress!, count: samples.count) }
            buffers[sound] = buffer
        }
    }

    func play(_ sound: Sound) {
        guard let buffer = buffers[sound] else { return }
        if !engine.isRunning { try? engine.start() }
        player.scheduleBuffer(buffer, at: nil, options: .interrupts)
        player.play()
    }
}
