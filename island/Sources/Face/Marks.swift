import Sessions
import SwiftUI

/// A session, as a dot beside the notch.
struct Dot: View {
    let phase: Phase
    let tick: Int

    var body: some View {
        Rectangle().fill(color).frame(width: 2 * Ink.cell, height: 2 * Ink.cell)
    }

    private var color: Color {
        switch phase {
        case .working: tick % 12 < 6 ? Ink.accent : Ink.accent2
        case .asking: tick % 6 < 3 ? Ink.seal : Ink.wash1
        case .done: Ink.ink
        case .idle: Ink.wash2
        }
    }
}

/// A session's phase, as a picture seven cells square.
struct Glyph: View {
    let phase: Phase
    let tick: Int

    var body: some View {
        Pixels(rows: rows, palette: ["#": color, "-": Ink.accent2])
    }

    private var color: Color {
        switch phase {
        case .working: Ink.accent
        case .asking: Ink.seal
        case .done: Ink.ink
        case .idle: Ink.wash2
        }
    }

    private var rows: [String] {
        switch phase {
        case .working:
            // A cell going round a ring of four.
            var cells = Array(repeating: Array(repeating: Character("."), count: 7), count: 7)
            for (i, (x, y)) in [(1, 1), (4, 1), (4, 4), (1, 4)].enumerated() {
                let mark: Character = i == (tick / 3) % 4 ? "#" : "-"
                for dx in 0...1 { for dy in 0...1 { cells[y + dy][x + dx] = mark } }
            }
            return cells.map { String($0) }
        case .asking:
            return [".......", "...#...", "...#...", "...#...", ".......", "...#...", "......."]
        case .done:
            return [".......", "......#", ".....#.", "#...#..", ".#.#...", "..#....", "......."]
        case .idle:
            return [".......", ".......", "..###..", "..###..", "..###..", ".......", "......."]
        }
    }
}
