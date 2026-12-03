import SwiftUI

/// The voice on the line, as Triody's mark: a black hole's ring of light, lopsided, brightest near
/// the bottom where the disc turns toward us, dithered onto a grid of cells.  It is triody-web's
/// mark, drawn by the same sums, and set turning.
///
/// It is all there is of taco to see: taco is a voice.  Off, it is a grey ring that does not move;
/// asleep, a grey ring that breathes.
/// The line open and quiet, it is in taco's colour and turns slowly.  Whoever speaks lights it as
/// loud as they are, and widens it: you or taco, it is one voice on one line.
struct Hole: View {
    let voice: Voice
    /// Points on a side; and how many cells it is across, which is how fine its pixels are.
    var size: CGFloat = 20
    var cells = 20
    @Environment(\.still) private var still

    var body: some View {
        Group {
            if let still {
                Ring(voice: voice, level: level, time: Double(still) / 12, cells: cells)
            } else {
                TimelineView(.animation(paused: voice == .off)) { time in
                    Ring(voice: voice, level: level, time: time.date.timeIntervalSinceReferenceDate, cells: cells)
                }
            }
        }
        .frame(width: size, height: size)
        // A voice is light: the ring glows with it, a little past its own edge.
        .shadow(color: Ink.accent.opacity(0.75 * level), radius: size * 0.22)
        // A level comes twelve times a second; between two of them the ring is carried over.
        .animation(.easeOut(duration: 0.16), value: level)
    }

    private var level: Double {
        switch voice {
        case .off, .asleep, .waking, .listening: 0
        case .you(let level), .taco(let level): level
        }
    }
}

/// The ring at a moment.
struct Ring: View, Animatable {
    let voice: Voice
    var level: Double
    let time: Double
    let cells: Int
    /// The tones it is drawn in, where they are not the voice's.
    var tones: [Color]? = nil

    nonisolated var animatableData: Double {
        get { level }
        set { level = newValue }
    }

    var body: some View {
        Canvas { context, room in
            let cell = room.width / CGFloat(cells)
            let tones = self.tones ?? Ring.tones(voice)
            let grid = Ring.grid(cells: cells, level: level, turn: turn, breath: breath, gain: gain)
            for (i, tone) in grid.enumerated() where tone > 0 {
                let (x, y) = (i % cells, i / cells)
                context.fill(Path(CGRect(x: CGFloat(x) * cell, y: CGFloat(y) * cell, width: cell, height: cell)), with: .color(tones[tone]))
            }
        }
    }

    /// How far the disc has turned: not at all while off, slowly on a quiet line, faster with a
    /// voice, and fastest while the line is being dialled.
    private var turn: Double {
        switch voice {
        case .off, .asleep: 0
        case .waking: 3.2 * time
        case .listening: 0.7 * time
        case .you, .taco: (0.9 + 1.6 * level) * time
        }
    }

    private var breath: Double {
        switch voice {
        case .off: 0
        // Asleep, it breathes as a sleeping Mac's light once did: slowly, about twelve times a minute.
        case .asleep: 0.05 * sin(time * 1.26)
        default: 0.035 * sin(time * 1.7)
        }
    }

    private var gain: Double {
        switch voice {
        case .off: 0.62
        case .asleep: 0.66 + 0.12 * sin(time * 1.26)
        case .waking: 0.7 + 0.15 * sin(time * 6)
        // At rest it is the mark exactly; a voice only adds to it.
        case .listening: 1
        case .you, .taco: 1 + 0.35 * level
        }
    }

    /// triody-web's `markGrid`, with time in it: each cell's tone, 0 for none and 1 to 4 for the
    /// four the mark has.  `turn` turns the disc's knots; `breath` and `level` widen the ring.
    nonisolated static func grid(cells n: Int, level: Double = 0, turn: Double = 0, breath: Double = 0, gain: Double = 1) -> [Int] {
        let c = Double(n) / 2
        let radius = Double(n) * 0.28 * (1 + breath + 0.09 * level)
        var out = [Int](repeating: 0, count: n * n)
        for y in 0..<n {
            for x in 0..<n {
                let (dx, dy) = (Double(x) + 0.5 - c, Double(y) + 0.5 - c)
                let d = (dx * dx + dy * dy).squareRoot() - radius
                let a = atan2(dy, dx)
                let w = Double(n) * (d < 0 ? 0.045 : 0.07) * (1 + 0.45 * level)
                let lit = pow(0.5 + 0.5 * cos(a - 1.4 - 0.22 * sin(turn * 0.5)), 2)
                let knots = 0.9 + 0.1 * sin(3 * a + 3.65 - turn) + 0.05 * sin(7 * a + 2.77 - 1.7 * turn)
                let v = min(1, exp(-(d * d) / (2 * w * w)) * (0.6 + 0.4 * lit) * knots * gain)
                guard v >= 0.05 else { continue }
                out[y * n + x] = max(0, min(4, Int((v * 4 + Ring.threshold(x, y)).rounded(.down))))
            }
        }
        return out
    }

    /// The 4×4 ordered dither the web's pixels are made with.
    private static let bayer = [[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]
    nonisolated static func threshold(_ x: Int, _ y: Int) -> Double { (Double(bayer[y & 3][x & 3]) + 0.5) / 16 }

    /// The four tones of a ring, faintest first, as the web gives them on dark paper.
    static func tones(_ voice: Voice) -> [Color] {
        switch voice {
        case .off, .asleep: [.clear, Ink.wash1, Ink.wash1, Ink.wash2, Ink.wash3]
        case .waking: [.clear, Ink.wash1, Ink.wash2, Ink.wash3, Ink.ink3]
        case .listening, .you, .taco: [.clear] + Ink.ramp
        }
    }
}
