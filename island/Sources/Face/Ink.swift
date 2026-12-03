import SwiftUI

/// The colour taco is in: seal red, as Triody's mark is, or pine.  Everything that is taco's own
/// is in it; what wants you is seal red whichever it is.
public enum Theme: String, CaseIterable, Sendable {
    case seal, pine

    /// The colour and its darkest, as a page writes them.
    public var hex: (accent: String, tint: String) { self == .seal ? ("#d95a41", "#3d241f") : ("#8fb3a8", "#1f2a28") }
}

/// Triody's pixel ink-wash, the dark half of it: the notch is black already.  Bone for words, the
/// theme's colour for taco and its work, seal red for what wants you, and nothing else in colour.
enum Ink {
    /// Set before anything is drawn, and when a person chooses: whatever reads it is drawn again then.
    nonisolated(unsafe) static var theme = Theme.seal

    static var accent: Color { accent(theme) }
    static var accent2: Color { theme == .seal ? sealDeep : pine2 }
    /// A ring's four tones, faintest first.
    static var ramp: [Color] { ramp(theme) }

    static func accent(_ theme: Theme) -> Color { theme == .seal ? seal : pine }
    static func ramp(_ theme: Theme) -> [Color] { theme == .seal ? [sealTint, seal, seal2, ink] : [pineTint, pine2, pine, ink] }

    static let ink = Color(hex: 0xece7da)
    static let ink2 = Color(hex: 0xcbc5b6)
    static let ink3 = Color(hex: 0x928d7f)
    static let pine = Color(hex: 0x8fb3a8)
    static let pine2 = Color(hex: 0x5b766f)
    static let pineTint = Color(hex: 0x1f2a28)
    static let seal = Color(hex: 0xd95a41)
    static let seal2 = Color(hex: 0xf0b3a3)
    static let sealTint = Color(hex: 0x3d241f)
    static let sealDeep = Color(hex: 0x9b3f2d)
    /// What taco's window is made of: the black of the notch, a shade up.
    static let night = Color(hex: 0x0e0f10)
    static let wash1 = Color(hex: 0x2a2d30)
    static let wash2 = Color(hex: 0x4b4f52)
    static let wash3 = Color(hex: 0x7d8078)

    /// A cell of every picture, in points: two, which is four of a Retina screen's pixels.
    static let cell: CGFloat = 2

    /// A label: small capitals of a fixed width, spaced out.
    static func label(_ size: CGFloat = 9) -> Font { .system(size: size, weight: .semibold, design: .monospaced) }
    static func mono(_ size: CGFloat = 10) -> Font { .system(size: size, weight: .regular, design: .monospaced) }
    static func text(_ size: CGFloat = 12, _ weight: Font.Weight = .regular) -> Font { .system(size: size, weight: weight) }
}

extension Color {
    init(hex: UInt32) {
        self.init(
            .sRGB, red: Double((hex >> 16) & 0xff) / 255, green: Double((hex >> 8) & 0xff) / 255,
            blue: Double(hex & 0xff) / 255, opacity: 1)
    }
}

/// A picture of cells: a row a string, a character a colour, anything else nothing.
struct Pixels: View {
    let rows: [String]
    let palette: [Character: Color]
    var cell: CGFloat = Ink.cell

    var body: some View {
        Canvas { context, _ in
            for (y, row) in rows.enumerated() {
                for (x, mark) in row.enumerated() {
                    guard let color = palette[mark] else { continue }
                    let square = CGRect(x: CGFloat(x) * cell, y: CGFloat(y) * cell, width: cell, height: cell)
                    context.fill(Path(square), with: .color(color))
                }
            }
        }
        .frame(width: CGFloat(rows.map(\.count).max() ?? 0) * cell, height: CGFloat(rows.count) * cell)
    }
}
