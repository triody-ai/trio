@preconcurrency import AVFoundation
import Foundation
@preconcurrency import Speech

/// taco's name, listened for on this Mac while taco sleeps, and nothing else of what is heard:
/// no word of it leaves the Mac, and none is kept.  It hears what the microphone gives it
/// (`append`), and says once that it heard the name.
public final class Wake: @unchecked Sendable {
    private let recognizer: SFSpeechRecognizer
    private let lock = NSLock()
    private var request: SFSpeechAudioBufferRecognitionRequest?
    private var task: SFSpeechRecognitionTask?
    private var begun = Date.distantPast
    private var woke: (@Sendable () -> Void)?

    /// A recogniser that works on this Mac alone; nil where there is none, for the name is not
    /// listened for anywhere else.
    public init?() {
        let languages = ["en-US"] + Locale.preferredLanguages + ["zh-CN"]
        guard let recognizer = languages.lazy.compactMap({ SFSpeechRecognizer(locale: Locale(identifier: $0)) }).first(where: \.supportsOnDeviceRecognition) else { return nil }
        self.recognizer = recognizer
    }

    /// Whether this Mac lets taco make words of speech: nil until the person has been asked.
    public static var allowed: Bool? {
        switch SFSpeechRecognizer.authorizationStatus() {
        case .authorized: true
        case .notDetermined: nil
        default: false
        }
    }

    /// Whether words, as a recogniser made them, call taco: its name twice, at once, however
    /// a recogniser of either language spells it.
    public static func called(_ words: String) -> Bool {
        let plain = String(words.lowercased().filter(\.isLetter))
        return plain.range(of: "(\(Wake.spellings))s?(\(Wake.spellings))", options: .regularExpression) != nil
    }

    static let spellings = "taco|tako|tacko|takko|塔可|塔科|他可|踏可|塔克|它可"

    public func start(woke: @escaping @Sendable () -> Void) {
        lock.withLock { self.woke = woke }
        listen()
    }

    public func append(_ buffer: AVAudioPCMBuffer) {
        let (request, stale) = lock.withLock { (self.request, Date().timeIntervalSince(begun) > Wake.span) }
        request?.append(buffer)
        // A recogniser makes words of all it has heard since it began: what was said a while ago
        // is let go, so that it is the last moment that is listened to, and not the last hour.
        if stale { listen() }
    }

    public func stop() {
        lock.withLock {
            woke = nil
            task?.cancel()
            (request, task) = (nil, nil)
        }
    }

    private func listen() {
        let request = SFSpeechAudioBufferRecognitionRequest()
        request.requiresOnDeviceRecognition = true
        request.shouldReportPartialResults = true
        request.contextualStrings = ["taco taco", "taco"]
        let task = recognizer.recognitionTask(with: request) { [weak self] result, error in
            guard let self else { return }
            if let result, Wake.called(result.bestTranscription.formattedString) { return self.fire() }
            if error != nil || result?.isFinal == true { self.again(after: request, failed: error != nil) }
        }
        let old = lock.withLock { () -> SFSpeechRecognitionTask? in
            guard woke != nil else { return task }
            defer { (self.request, self.task, begun) = (request, task, Date()) }
            return self.task
        }
        old?.cancel()
    }

    /// A recogniser that has stopped by itself, at a pause or on an error, is begun again; one that
    /// was let go of, or ended by `stop`, is not.
    private func again(after request: SFSpeechAudioBufferRecognitionRequest, failed: Bool) {
        guard lock.withLock({ self.request === request && woke != nil }) else { return }
        // One that fails at once would fail again at once.
        DispatchQueue.global().asyncAfter(deadline: .now() + (failed ? 1 : 0)) { [weak self] in
            guard let self, self.lock.withLock({ self.request === request }) else { return }
            self.listen()
        }
    }

    private func fire() {
        let woke = lock.withLock { () -> (@Sendable () -> Void)? in
            defer { self.woke = nil }
            return self.woke
        }
        woke?()
        stop()
    }

    /// How long a recogniser listens before it is begun again.
    static let span = 20.0
}
