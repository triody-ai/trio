import SwiftUI

/// The line to the model, as three bars of the notch's cells: lit by how quickly it answers,
/// swept while it is being dialled, red where it dropped and is dialled again or cannot be.
struct Signal: View {
    let bars: Health.Bars

    var body: some View {
        TimelineView(.animation(paused: !sweeping)) { time in
            HStack(alignment: .bottom, spacing: Ink.cell) {
                ForEach(0..<3, id: \.self) { i in
                    Rectangle().fill(tone(i, at: time.date.timeIntervalSinceReferenceDate))
                        .frame(width: Ink.cell * 1.5, height: Ink.cell * CGFloat(2 + 2 * i))
                }
            }
        }
        .animation(.easeOut(duration: 0.3), value: bars)
    }

    private var sweeping: Bool {
        if case .sweep = bars { true } else { false }
    }

    private func tone(_ i: Int, at time: Double) -> Color {
        switch bars {
        case .none: Ink.wash1
        // One bar after another, and all three dark a beat: a call going out.
        case .sweep(let lost): Int(time * 4) % 4 > i ? (lost ? Ink.seal : Ink.ink3) : Ink.wash1
        case .lit(0): Ink.seal.opacity(0.55)
        case .lit(let n): i < n ? Ink.accent : Ink.wash1
        }
    }
}

extension Health {
    /// What the bars say, in a few letters beside them.
    func words(_ silence: Silence?) -> String? {
        switch bars(silence) {
        case .lit(let n) where n > 0: ping.map { "\($0) MS" }
        case .sweep(true): "AGAIN"
        default: nil
        }
    }
}
