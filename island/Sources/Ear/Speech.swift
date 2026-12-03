import Foundation

/// Whether what the microphone hears is someone speaking, as the Mac can tell by itself before any
/// model has heard it.  A voice is loud for a while, and smooth: its loudest moments are not far
/// above the rest of it, and it crosses zero at the pace of its pitch and its vowels.  A key being
/// struck is a click: a peak far above the rest, made of every pitch at once, and over in a few
/// milliseconds; a burst of typing is clicks with quiet between.  So a piece of sound is like a
/// voice when it is loud, smooth and low, and someone is speaking when most of the last moment was
/// like a voice.
public struct Speech: Sendable {
    /// How loud a piece of sound is (as a meter shows it, 0 to 1), how far its loudest sample is
    /// above the whole of it, and how many times a second it crosses zero.
    public struct Piece: Equatable, Sendable {
        public var level: Double
        public var crest: Double
        public var crossings: Double
        public var seconds: Double

        public init(level: Double, crest: Double, crossings: Double, seconds: Double) {
            (self.level, self.crest, self.crossings, self.seconds) = (level, crest, crossings, seconds)
        }

        /// The samples of a piece, at `rate` a second.
        public init(_ samples: UnsafeBufferPointer<Float>, rate: Double) {
            var (sum, peak, crossed) = (Float(0), Float(0), 0)
            var last = samples.first ?? 0
            for sample in samples {
                sum += sample * sample
                peak = max(peak, abs(sample))
                if (sample >= 0) != (last >= 0) { crossed += 1 }
                last = sample
            }
            let count = Double(max(1, samples.count))
            let rms = Double((sum / Float(count)).squareRoot())
            self.init(level: min(1, rms * 6), crest: rms > 0 ? Double(peak) / rms : 0, crossings: Double(crossed) / count * rate, seconds: count / rate)
        }

        public var voiceLike: Bool {
            level > Speech.loud && crest < Speech.smooth && crossings < Speech.low
        }
    }

    /// What was heard over the last `window` seconds, a piece at a time: how long, and whether it
    /// was like a voice.
    private var heard: [(seconds: Double, voice: Bool)] = []
    public private(set) var speaking = false

    public init() {}

    @discardableResult
    public mutating func hear(_ piece: Piece) -> Bool {
        heard.append((piece.seconds, piece.voiceLike))
        var (kept, total) = (0, 0.0)
        for item in heard.reversed() where total < Speech.window {
            total += item.seconds
            kept += 1
        }
        heard.removeFirst(heard.count - kept)
        speaking = heard.filter(\.voice).map(\.seconds).reduce(0, +) >= Speech.enough
        return speaking
    }

    /// A voice is above this on a meter, its peaks below this many times its whole, and it crosses
    /// zero fewer times a second than this.
    static let loud = 0.1
    static let smooth = 7.0
    static let low = 5000.0
    /// Of the last `window` seconds, this many were like a voice: a click, a cough or a word
    /// half-said to nobody is less.
    static let window = 0.3
    static let enough = 0.2
}
