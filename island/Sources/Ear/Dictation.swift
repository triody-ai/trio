@preconcurrency import AVFoundation
import Foundation
import Speech

/// Words said into taco's window, made into text on this Mac: for a person who would rather say
/// what they would type.  It hears what the microphone gives it (`append`), and says what it made
/// of it as it goes, the whole of it each time.
public final class Dictation: @unchecked Sendable {
    private let recognizer: SFSpeechRecognizer
    private var request: SFSpeechAudioBufferRecognitionRequest?
    private var task: SFSpeechRecognitionTask?
    private let lock = NSLock()

    /// A recogniser for the first language the Mac is set to that it has one for.
    public init?() {
        let languages = Locale.preferredLanguages + ["zh-CN", "en-US"]
        guard let recognizer = languages.lazy.compactMap({ SFSpeechRecognizer(locale: Locale(identifier: $0)) }).first(where: \.isAvailable) else { return nil }
        self.recognizer = recognizer
    }

    /// Whether this program may make words of speech: an app says why it asks, and a program begun
    /// from a terminal is not one.
    public static var possible: Bool {
        Bundle.main.object(forInfoDictionaryKey: "NSSpeechRecognitionUsageDescription") != nil
    }

    /// The Mac asks the person, the first time.
    public static func allowed() async -> Bool {
        switch SFSpeechRecognizer.authorizationStatus() {
        case .authorized: return true
        case .notDetermined:
            return await withCheckedContinuation { done in SFSpeechRecognizer.requestAuthorization { done.resume(returning: $0 == .authorized) } }
        default: return false
        }
    }

    /// The words, kept on this Mac where it can make them here.
    public var local: Bool { recognizer.supportsOnDeviceRecognition }

    public func start(heard: @escaping @Sendable (String, Bool) -> Void) {
        let request = SFSpeechAudioBufferRecognitionRequest()
        request.shouldReportPartialResults = true
        request.requiresOnDeviceRecognition = recognizer.supportsOnDeviceRecognition
        request.addsPunctuation = true
        let task = recognizer.recognitionTask(with: request) { result, error in
            if let result { heard(result.bestTranscription.formattedString, result.isFinal) } else if error != nil { heard("", true) }
        }
        lock.withLock { (self.request, self.task) = (request, task) }
    }

    public func append(_ buffer: AVAudioPCMBuffer) {
        lock.withLock { request }?.append(buffer)
    }

    /// What has been said is made into words, and nothing more is heard.
    public func stop() {
        lock.withLock {
            request?.endAudio()
            request = nil
        }
    }

    public func cancel() {
        lock.withLock {
            task?.cancel()
            (request, task) = (nil, nil)
        }
    }
}
