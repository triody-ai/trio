// Raw PCM16LE on stdin, timestamped partial and final transcripts on stdout.
import AVFAudio
import Foundation
import Speech

struct Update: Encodable {
    let text: String
    let final: Bool
    let start: Double
    let end: Double
}

struct InputError: Error, CustomStringConvertible {
    let description: String
    init(_ message: String) { description = message }
}

let rate = 16000
let frames = 640  // 40 ms
let threshold = 500

func chunk(_ format: AVAudioFormat) throws -> AVAudioPCMBuffer? {
    var data = Data()
    while data.count < frames * 2,
          let part = try FileHandle.standardInput.read(upToCount: frames * 2 - data.count), !part.isEmpty {
        data.append(part)
    }
    if data.isEmpty { return nil }
    let count = AVAudioFrameCount(data.count / 2)
    guard data.count.isMultiple(of: 2),
          let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: count),
          let samples = buffer.int16ChannelData else { throw InputError("Invalid PCM16 buffer") }
    buffer.frameLength = count
    data.copyBytes(to: UnsafeMutableRawBufferPointer(start: samples[0], count: data.count))
    return buffer
}

func loud(_ buffer: AVAudioPCMBuffer) -> Bool {
    let samples = UnsafeBufferPointer(start: buffer.int16ChannelData![0], count: Int(buffer.frameLength))
    return samples.contains { abs(Int($0)) > threshold }
}

func transcribe(_ locale: Locale, format: AVAudioFormat, prefix: [AVAudioPCMBuffer], base: Double) async throws -> Int {
    let module = SpeechTranscriber(
        locale: locale, transcriptionOptions: [], reportingOptions: [.volatileResults, .fastResults],
        attributeOptions: [])
    let analyzer = SpeechAnalyzer(modules: [module])
    let (input, sender) = AsyncStream<AnalyzerInput>.makeStream()
    async let read: Void = {
        for try await result in module.results {
            let update = Update(
                text: String(result.text.characters), final: result.isFinal,
                start: base + result.range.start.seconds, end: base + result.range.end.seconds)
            var data = try JSONEncoder().encode(update)
            data.append(10)
            try FileHandle.standardOutput.write(contentsOf: data)
        }
    }()
    do {
        try await analyzer.start(inputSequence: input)
        for buffer in prefix { sender.yield(AnalyzerInput(buffer: buffer)) }
        var count = 0
        var quiet = 0
        while let buffer = try chunk(format) {
            count += Int(buffer.frameLength)
            quiet = loud(buffer) ? 0 : quiet + Int(buffer.frameLength)
            sender.yield(AnalyzerInput(buffer: buffer))
            // Flush after 240 ms of quiet rather than waiting for a dictation pause.
            if quiet >= 6 * frames { break }
        }
        sender.finish()
        try await analyzer.finalizeAndFinishThroughEndOfInput()
        try await read
        return count
    } catch {
        sender.finish()
        await analyzer.cancelAndFinishNow()
        throw error
    }
}

func listen(_ identifier: String) async throws {
    guard let locale = await SpeechTranscriber.supportedLocale(equivalentTo: Locale(identifier: identifier)),
          await SpeechTranscriber.installedLocales.contains(locale) else {
        throw InputError("No installed on-device speech model for \(identifier)")
    }
    let module = SpeechTranscriber(locale: locale, preset: .progressiveTranscription)
    guard let format = await module.availableCompatibleAudioFormats.first(where: {
        $0.sampleRate == Double(rate) && $0.channelCount == 1 && $0.commonFormat == .pcmFormatInt16
    }) else { throw InputError("Speech requires a different audio format for \(identifier)") }

    var offset = 0
    var prefix = [AVAudioPCMBuffer]()
    while let buffer = try chunk(format) {
        // Preserve soft consonants immediately before the first loud sample.
        prefix.append(buffer)
        if prefix.count > 4 { prefix.removeFirst() }
        offset += Int(buffer.frameLength)
        if loud(buffer) {
            let start = offset - prefix.reduce(0) { $0 + Int($1.frameLength) }
            offset += try await transcribe(locale, format: format, prefix: prefix, base: Double(start) / Double(rate))
            prefix.removeAll()
        }
    }
}

do {
    try await listen(CommandLine.arguments.dropFirst().first ?? "en-US")
} catch {
    FileHandle.standardError.write(Data("\(error)\n".utf8))
    exit(1)
}
