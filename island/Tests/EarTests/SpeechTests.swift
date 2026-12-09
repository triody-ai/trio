import Foundation
import Testing

@testable import Ear

private let rate = 48000.0
/// 1024 samples, as the microphone gives them.
private let size = 1024

/// What a microphone gives over `seconds`, a piece at a time.
private func pieces(_ seconds: Double, _ sample: (Int) -> Float) -> [Speech.Piece] {
    let all = (0..<Int(seconds * rate)).map(sample)
    return stride(from: 0, to: all.count - size + 1, by: size).map { start in
        Array(all[start..<start + size]).withUnsafeBufferPointer { Speech.Piece($0, rate: rate) }
    }
}

/// A vowel: a pitch of 160 Hz and its harmonics, falling off.
private func vowel(_ i: Int) -> Float {
    let t = Double(i) / rate
    return Float((1...8).map { k in 0.04 / Double(k) * sin(2 * .pi * 160 * Double(k) * t + Double(k)) }.reduce(0, +))
}

/// Keys struck eight times a second: a click of noise that dies in three milliseconds, then quiet.
private func typing(_ i: Int) -> Float {
    var noise = SystemRandomNumberGenerator()
    let into = i % Int(rate / 8)
    let click = Float(exp(-Double(into) / (0.003 * rate / 3))) * 0.5
    return click * Float.random(in: -1...1, using: &noise) + Float.random(in: -0.001...0.001, using: &noise)
}

@Suite struct Voices {
    @Test func aVowelIsAVoice() {
        var speech = Speech()
        let heard = pieces(0.5, vowel).map { speech.hear($0) }
        let like = pieces(0.1, vowel).allSatisfy { $0.voiceLike }
        let early = heard.prefix(8).contains(true)
        #expect(like)
        #expect(heard.last == true)
        // Not at once: a fifth of a second of it first.
        #expect(!early)
    }

    @Test func typingIsNotAVoice() {
        var speech = Speech()
        let heard = pieces(2, typing).map { speech.hear($0) }
        #expect(!heard.contains(true))
    }

    @Test func silenceIsNotAVoice() {
        var speech = Speech()
        #expect(!pieces(1, { _ in 0 }).map { speech.hear($0) }.contains(true))
    }

    @Test func aSoundShorterThanAWordIsNotAVoice() {
        var speech = Speech()
        let cough = pieces(0.12, vowel) + pieces(0.5, { _ in 0 })
        #expect(!cough.map { speech.hear($0) }.contains(true))
    }

    @Test func aVoiceIsHeardThroughTheGapsInIt() {
        var speech = Speech()
        _ = pieces(0.4, vowel).map { speech.hear($0) }
        // A gap of a consonant's length leaves it speaking; a gap of a pause ends it.
        #expect(pieces(0.06, { _ in 0 }).map { speech.hear($0) }.last == true)
        #expect(pieces(0.3, { _ in 0 }).map { speech.hear($0) }.last == false)
    }
}
