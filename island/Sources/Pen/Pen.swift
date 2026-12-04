import Eye
import Foundation

/// Writes ahead of a person in whatever field they are in, from what they have been attending to
/// and from how they write.  It offers words only where it knows what they are answering, and
/// only once they pause; what it offers they take with Tab, eat by typing it, or drop.
@MainActor
public final class Pen {
    public private(set) var ghost: Ghost? {
        didSet { if ghost != oldValue { shown(ghost) } }
    }

    /// Whether the model is being asked what comes next, this moment.
    public private(set) var predicting = false {
        didSet { if predicting != oldValue { busy(predicting) } }
    }

    public var shown: (Ghost?) -> Void = { _ in }
    public var busy: (Bool) -> Void = { _ in }
    /// The model answered, after so many seconds, with words to offer or without.
    public var answered: (Double, Bool) -> Void = { _, _ in }
    /// What happened, for the log: how long and how much, never what was written.
    public var told: (String) -> Void = { _ in }
    /// Something a person sent, to be kept for how they write.
    public var kept: (Example) -> Void = { _ in }

    public private(set) var examples: [Example]
    private var attention = Attention()
    private let write: @Sendable (Prompt) async throws -> String
    private let warm: @Sendable () async -> Void
    private let pause: (draft: Double, rest: Double)
    private var field: Field?
    private var asking: Task<Void, Never>?
    /// Where a person said no: nothing is offered there again until they write more.
    private var hush: (field: Int, before: String)?

    public init(examples: [Example] = [], pause: (draft: Double, rest: Double) = (0.15, 0.45), write: @escaping @Sendable (Prompt) async throws -> String, warm: @escaping @Sendable () async -> Void = {}) {
        (self.examples, self.pause, self.write, self.warm) = (examples, pause, write, warm)
    }

    /// The field a person is in has changed, or they left it.
    public func saw(_ field: Field?) {
        let was = self.field
        self.field = field
        guard let field else {
            stop()
            return ghost = nil
        }
        if field.id != was?.id { Task { await warm() } }
        if let ghost, let left = ghost.after(field) {
            self.ghost = left
            return
        }
        ghost = nil
        // Where only the caret's place on the screen changed, what is being asked still holds.
        if let was, asking != nil, Pen.same(was, field) { return }
        stop()
        guard wanted(field) else { return }
        let prompt = Prompt(field, attention: attention.recent(6000, besides: field.app, field.place), examples: examples)
        let wait = prompt.kind == .draft ? pause.draft : pause.rest
        asking = Task { [write] in
            try? await Task.sleep(for: .seconds(wait))
            guard !Task.isCancelled else { return }
            self.predicting = true
            let start = ProcessInfo.processInfo.systemUptime
            let answer: String
            do { answer = try await write(prompt) } catch {
                if !Task.isCancelled {
                    self.predicting = false
                    self.told("ahead: \(error)")
                }
                return
            }
            guard !Task.isCancelled, let now = self.field, Pen.same(now, field) else { return }
            (self.asking, self.predicting) = (nil, false)
            let seconds = ProcessInfo.processInfo.systemUptime - start
            let took = String(format: "%.2f s", seconds)
            let words = prompt.words(answer, after: field.before)
            self.answered(seconds, words != nil)
            guard let words else { return self.told("ahead: nothing, in \(field.app), \(took)") }
            self.told("ahead: \(prompt.kind == .draft ? "a draft" : "the rest"), in \(field.app), \(took), \(words.count) characters")
            self.ghost = Ghost(field: field.id, before: field.before, rest: words)
        }
    }

    /// A person took the words: they are theirs, and what comes after them is asked for next.
    public func take() -> String? {
        guard let ghost else { return nil }
        self.ghost = nil
        told("ahead: taken, \(ghost.rest.count) characters")
        return ghost.rest
    }

    public func drop() {
        guard let ghost else { return }
        hush = (ghost.field, ghost.before)
        self.ghost = nil
        told("ahead: dropped")
    }

    public func noticed(_ moment: Moment) {
        attention.add(moment)
        guard moment.kind == .wrote else { return }
        let around = field.flatMap { $0.app == moment.app ? $0.around : nil } ?? ""
        let to = around.components(separatedBy: "\n[the field]\n").first ?? ""
        let example = Example(app: moment.app, to: String(to.suffix(400)), wrote: String(moment.text.prefix(1200)))
        examples.append(example)
        if examples.count > 600 { examples.removeFirst(examples.count - 600) }
        kept(example)
    }

    /// What is being asked is no longer wanted.
    public func settled() async {
        await asking?.value
    }

    private func stop() {
        asking?.cancel()
        (asking, predicting) = (nil, false)
    }

    /// On, it always offers: wherever the caret is at the end of what is written, with no word
    /// half made by an input method, once what is around the field has been read; except where
    /// the person just said no.  That it offers or not is never the model's to decide.
    private func wanted(_ field: Field) -> Bool {
        guard !field.composing, field.after.allSatisfy(\.isWhitespace), field.around != nil,
              field.before.utf16.count <= 6000
        else { return false }
        if let hush, hush.field == field.id, hush.before == field.before { return false }
        return true
    }

    /// Two moments of a field that ask the same: the same field, the same words, the same around.
    static func same(_ a: Field, _ b: Field) -> Bool {
        a.id == b.id && a.text == b.text && a.caret == b.caret && a.around == b.around && a.composing == b.composing
    }
}
