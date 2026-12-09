import Testing

@testable import Face

@Suite struct Rings {
    /// triody-web's mark, as its own `markGrid` draws it (src/lib/pixel.ts): a tone a cell.
    private let mark = [
        "000000000000000000000000",
        "000000000000000000000000",
        "000000000101010000000000",
        "000000101111211110000000",
        "000000011212121211000000",
        "000011222222223221100000",
        "000001122211122222110000",
        "000022222110101132211000",
        "000112220000000112220000",
        "001122210000000012321000",
        "000123110000000002221100",
        "001132200000000011322110",
        "000222100000000001221100",
        "001122200000000011322000",
        "000123210000000012221100",
        "001122321000001133321000",
        "000112231101011233220000",
        "000011333232223343211000",
        "000001122334443322110000",
        "000000112343433221100000",
        "000000011222221100000000",
        "000000001011111010000000",
        "000000000000000000000000",
        "000000000000000000000000",
    ]

    private func rows(_ grid: [Int], _ n: Int) -> [String] {
        stride(from: 0, to: grid.count, by: n).map { grid[$0..<$0 + n].map(String.init).joined() }
    }

    @Test func theRingAtRestIsTriodysMark() {
        #expect(rows(Ring.grid(cells: 24), 24) == mark)
    }

    @Test func aVoiceLightsTheRingAndWidensIt() {
        let rest = Ring.grid(cells: 24)
        let loud = Ring.grid(cells: 24, level: 1, gain: 1.35)
        #expect(loud.filter { $0 > 0 }.count > rest.filter { $0 > 0 }.count)
        #expect(loud.filter { $0 == 4 }.count > rest.filter { $0 == 4 }.count)
    }

    @Test func turningMovesTheKnotsAndNotTheRing() {
        let (now, later) = (Ring.grid(cells: 24), Ring.grid(cells: 24, turn: 1.3))
        #expect(now != later)
        #expect(abs(now.filter { $0 > 0 }.count - later.filter { $0 > 0 }.count) < 20)
    }
}
