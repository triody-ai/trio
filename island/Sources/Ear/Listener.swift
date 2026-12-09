@preconcurrency import AVFoundation
import Foundation
@preconcurrency import Speech

/// What is said to taco, made into words on this Mac as it is said, for a line whose far end says what
/// its model says and not what it heard (a cesium server).  None of it leaves the Mac.  It hears what
/// the microphone gives the line (`send`: PCM16 at 16 kHz), and says what it made of the words being
/// said, the whole of them each time, and when they are said: when they stop changing for a pause, or
/// when the recogniser ends by itself.  Then it begins again, for what is said next.
public final class Listener: @unchecked Sendable {
    private let recognizer: SFSpeechRecognizer
    private let lock = NSLock()
    private var request: SFSpeechAudioBufferRecognitionRequest?
    private var task: SFSpeechRecognitionTask?
    private var heard: (@Sendable (String, Bool) -> Void)?
    private var last = ""
    private var pausing: DispatchWorkItem?

    /// A recogniser that works on this Mac alone, for the first language the Mac is set to that has
    /// one; nil where there is none, for what is said to taco is not sent anywhere to be made words.
    public init?() {
        let languages = Locale.preferredLanguages + ["zh-CN", "en-US"]
        guard let recognizer = languages.lazy.compactMap({ SFSpeechRecognizer(locale: Locale(identifier: $0)) }).first(where: \.supportsOnDeviceRecognition) else { return nil }
        self.recognizer = recognizer
    }

    public func start(_ heard: @escaping @Sendable (String, Bool) -> Void) {
        lock.withLock { self.heard = heard }
        listen()
    }

    public func send(_ sound: Data) {
        guard let buffer = Listener.buffer(sound) else { return }
        lock.withLock { request }?.append(buffer)
    }

    public func stop() {
        let task = lock.withLock { () -> SFSpeechRecognitionTask? in
            defer { (heard, request, self.task, pausing) = (nil, nil, nil, nil) }
            pausing?.cancel()
            return self.task
        }
        task?.cancel()
    }

    private func listen() {
        let request = SFSpeechAudioBufferRecognitionRequest()
        request.requiresOnDeviceRecognition = true
        request.shouldReportPartialResults = true
        request.addsPunctuation = true
        let task = recognizer.recognitionTask(with: request) { [weak self] result, error in
            guard let self else { return }
            if let result {
                self.made(result.bestTranscription.formattedString, over: result.isFinal, of: request)
            } else if error != nil {
                self.made("", over: true, of: request, failed: true)
            }
        }
        let old = lock.withLock { () -> SFSpeechRecognitionTask? in
            // Stopped meanwhile: the task just begun is the one let go of.
            guard heard != nil else { return task }
            pausing?.cancel()
            defer { (self.request, self.task, last, pausing) = (request, task, "", nil) }
            return self.task
        }
        old?.cancel()
    }

    /// What the recogniser made so far of what is being said.
    private func made(_ text: String, over: Bool, of request: SFSpeechAudioBufferRecognitionRequest, failed: Bool = false) {
        let (heard, fresh) = lock.withLock { () -> ((@Sendable (String, Bool) -> Void)?, Bool) in
            guard self.request === request else { return (nil, false) }
            defer { last = text }
            pausing?.cancel()
            pausing = nil
            return (self.heard, text != last)
        }
        guard let heard else { return }
        if over {
            if !text.isEmpty { heard(text, true) }
            // One that fails at once would fail again at once.
            DispatchQueue.global().asyncAfter(deadline: .now() + (failed ? 1 : 0)) { [weak self] in
                guard let self, self.lock.withLock({ self.request === request }) else { return }
                self.listen()
            }
            return
        }
        guard fresh, !text.isEmpty else { return }
        heard(text, false)
        let pause = DispatchWorkItem { [weak self] in self?.paused(text, of: request) }
        lock.withLock { pausing = pause }
        DispatchQueue.global().asyncAfter(deadline: .now() + Listener.pause, execute: pause)
    }

    /// The words stopped changing: they are said, and what is said next is listened for afresh.
    private func paused(_ text: String, of request: SFSpeechAudioBufferRecognitionRequest) {
        let heard = lock.withLock { self.request === request && last == text ? self.heard : nil }
        guard let heard else { return }
        heard(text, true)
        listen()
    }

    /// PCM16 at 16 kHz as the recogniser takes it.
    static func buffer(_ sound: Data) -> AVAudioPCMBuffer? {
        let count = sound.count / 2
        guard count > 0, let format = AVAudioFormat(standardFormatWithSampleRate: 16000, channels: 1),
            let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(count)), let out = buffer.floatChannelData?[0]
        else { return nil }
        sound.withUnsafeBytes { raw in
            let samples = raw.bindMemory(to: Int16.self)
            for k in 0..<count { out[k] = Float(samples[k]) / 32768 }
        }
        buffer.frameLength = AVAudioFrameCount(count)
        return buffer
    }

    /// How long what is being said stays as it is before it is taken as said.
    static let pause = 1.0
}
