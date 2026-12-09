import SwiftUI

/// Words that are rewritten where they stand.  What stays, stays; what is new is written in, a
/// letter after a letter, in pine on a wash of it, and settles into the colour of the rest.  Where
/// it is an edit (`strikes`), what is taken out is struck through first and fades where it stood,
/// so that a person sees what changed, and not only that something did.
struct Flow: View {
    let text: String
    var font: Font = Ink.text(13)
    var color: Color = Ink.ink
    var lines = 1
    var cut: Text.TruncationMode = .tail
    /// More is being said: a caret stands where it will be written.
    var live = false
    /// What is taken out is seen to be.
    var strikes = false
    /// The words are on their way somewhere, since then: a light passes over them while they are.
    var shimmer: Date?
    /// What it first shows is written in; where it was read already elsewhere, it is simply there.
    var enters = true

    @Environment(\.still) private var still
    @State private var letters: [Letter] = []
    /// Each rewriting has a number, so that an older one does not end a newer.
    @State private var writing = 0
    @State private var settled = true

    struct Letter: Equatable {
        let character: Character
        /// When it is written.
        var born: Date
        /// When it was struck out; nil for a letter of the words.
        var gone: Date?
    }

    /// How long a letter takes to settle, how long all that is new takes to be written, how long
    /// what is struck out is seen, and how long it is seen before anything is written in its place.
    static let settle = 0.5
    static let most = 0.55
    static let fade = 0.5
    static let strike = 0.18

    var body: some View {
        Group {
            if still != nil {
                (Text(text).foregroundColor(color) + caret(1)).font(font)
            } else if let shimmer {
                TimelineView(.animation) { time in
                    Text(text).font(font).foregroundStyle(Flow.light(over: color, at: time.date.timeIntervalSince(shimmer)))
                }
            } else {
                TimelineView(.animation(paused: settled && !live)) { time in
                    (Text(written(at: time.date)) + caret(live ? 0.35 + 0.65 * abs(sin(time.date.timeIntervalSinceReferenceDate * 3)) : 0)).font(font)
                }
            }
        }
        .lineSpacing(3).lineLimit(lines).truncationMode(cut).fixedSize(horizontal: false, vertical: true)
        .onAppear {
            if enters { write(text) } else { letters = text.map { Letter(character: $0, born: .distantPast) } }
        }
        .onChange(of: text) { _, new in write(new) }
    }

    private func caret(_ light: Double) -> Text {
        live ? Text("\u{258F}").foregroundColor(Ink.accent.opacity(light)) : Text("")
    }

    private func write(_ new: String) {
        let now = Date()
        letters = Flow.rewrite(letters, to: new, at: now, strikes: strikes)
        let last = letters.filter { $0.gone == nil }.map(\.born).max() ?? now
        let struck = letters.contains { $0.gone != nil }
        writing += 1
        settled = false
        let (mine, wait) = (writing, max(max(0, last.timeIntervalSince(now)) + Flow.settle, struck ? Flow.fade : 0) + 0.05)
        Task {
            try? await Task.sleep(for: .seconds(wait))
            guard writing == mine else { return }
            letters.removeAll { $0.gone != nil }
            settled = true
        }
    }

    /// The letters of `new`: those `old` had keep the time they were written, and the rest are
    /// written one after another from `now`.  With `strikes`, what `old` had and `new` has not
    /// stands where it was, struck out at `now`, and what is new is written a moment after.
    nonisolated static func rewrite(_ old: [Letter], to new: String, at now: Date, strikes: Bool = false) -> [Letter] {
        let a = old.filter { $0.gone == nil }
        let b = Array(new)
        // The longest run of letters the two share, in order, is what stays.
        var table = Array(repeating: Array(repeating: 0, count: b.count + 1), count: a.count + 1)
        for i in stride(from: a.count - 1, through: 0, by: -1) {
            for j in stride(from: b.count - 1, through: 0, by: -1) {
                table[i][j] = a[i].character == b[j] ? table[i + 1][j + 1] + 1 : max(table[i + 1][j], table[i][j + 1])
            }
        }
        var kept: [(Int, Int)] = []
        var (i, j) = (0, 0)
        while i < a.count, j < b.count {
            if a[i].character == b[j] {
                kept.append((i, j))
                (i, j) = (i + 1, j + 1)
            } else if table[i + 1][j] >= table[i][j + 1] {
                i += 1
            } else {
                j += 1
            }
        }
        // A letter that stays between two that are written is a comma or a chance: it is
        // written with them, so that what stays is words.
        let stays = Set(kept.map(\.1))
        kept.removeAll { _, j in j > 0 && j < b.count - 1 && !stays.contains(j - 1) && !stays.contains(j + 1) }

        let struck = strikes && a.count > kept.count
        let fresh = b.count - kept.count
        let step = fresh > 0 ? min(0.024, Flow.most / Double(fresh)) : 0
        let start = now.addingTimeInterval(struck ? Flow.strike : 0)
        var out: [Letter] = []
        var written = 0
        var (pi, pj) = (0, 0)
        func upTo(_ i: Int, _ j: Int) {
            if strikes { out += a[pi..<i].map { Letter(character: $0.character, born: $0.born, gone: now) } }
            for character in b[pj..<j] {
                out.append(Letter(character: character, born: start.addingTimeInterval(Double(written) * step)))
                written += 1
            }
        }
        for (i, j) in kept {
            upTo(i, j)
            out.append(Letter(character: b[j], born: a[i].born))
            (pi, pj) = (i + 1, j + 1)
        }
        upTo(a.count, b.count)
        return out
    }

    /// The words as they stand at a moment: what is not written yet takes its room and is not
    /// seen, so nothing moves under what is being written; what was struck out is seen struck
    /// out, fading, until it is gone and the words close over where it was.
    private func written(at now: Date) -> AttributedString {
        var out = AttributedString()
        var (run, look) = ("", Look.unwritten)
        func close() {
            guard !run.isEmpty else { return }
            var piece = AttributedString(run)
            switch look {
            case .unwritten:
                piece.foregroundColor = .clear
            case .new(let shade):
                let part = Double(shade) / Double(Flow.shades)
                piece.foregroundColor = shade >= Flow.shades ? color : Flow.blend(Ink.accent, color, part)
                // An edit marks what it wrote in, as a reviewer would; words being said do not.
                if strikes, shade < Flow.shades { piece.backgroundColor = Ink.accent.opacity(0.22 * (1 - part)) }
            case .struck(let shade):
                let left = 1 - Double(shade) / Double(Flow.shades)
                piece.foregroundColor = Ink.ink3.opacity(0.85 * left)
                piece.strikethroughStyle = Text.LineStyle(pattern: .solid, color: Ink.accent.opacity(left))
            }
            out += piece
            run = ""
        }
        for letter in letters {
            let its: Look
            if let gone = letter.gone {
                let age = now.timeIntervalSince(gone)
                if age >= Flow.fade { continue }
                its = .struck(min(Flow.shades - 1, Int(age / Flow.fade * Double(Flow.shades))))
            } else {
                let age = now.timeIntervalSince(letter.born)
                its = age < 0 ? .unwritten : .new(min(Flow.shades, Int(age / Flow.settle * Double(Flow.shades))))
            }
            if its != look {
                close()
                look = its
            }
            run.append(letter.character)
        }
        close()
        return out
    }

    private enum Look: Equatable {
        case unwritten
        case new(Int)
        case struck(Int)
    }

    private static let shades = 6

    /// A light that passes over words, left to right, again and again.
    static func light(over color: Color, at age: Double) -> LinearGradient {
        let at = (age / 1.7).truncatingRemainder(dividingBy: 1) * 1.6 - 0.3
        let dim = color.opacity(0.62)
        func clamp(_ x: Double) -> Double { min(1, max(0, x)) }
        return LinearGradient(
            stops: [
                .init(color: dim, location: 0), .init(color: dim, location: clamp(at - 0.16)),
                .init(color: .white, location: clamp(at)), .init(color: dim, location: clamp(at + 0.16)),
                .init(color: dim, location: 1),
            ],
            startPoint: .leading, endPoint: .trailing)
    }

    static func blendColor(_ from: Color, _ to: Color, _ part: Double) -> Color { blend(from, to, part) }

    private static func blend(_ from: Color, _ to: Color, _ part: Double) -> Color {
        guard let a = NSColor(from).usingColorSpace(.sRGB), let b = NSColor(to).usingColorSpace(.sRGB) else { return to }
        return Color(nsColor: a.blended(withFraction: part, of: b) ?? b)
    }
}
