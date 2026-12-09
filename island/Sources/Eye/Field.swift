import CoreGraphics

/// The text a person is writing in, as it is this instant: what is in it, where the caret is, and
/// what is on the screen around it.
public struct Field: Equatable, Sendable {
    /// Which field it is: a new one each time the focus comes to a field it was not in.
    public var id: Int
    public var app: String
    public var place: String
    public var text: String
    /// Where the caret is, in UTF-16 units, as apps count.
    public var caret: Int
    /// What the screen shows around the field, nearest it last; nil until it has been read.
    public var around: String?
    /// An input method is still making a word of what was typed: it is not yet what was written.
    public var composing: Bool
    /// The caret, the start of its line, the field and the window it is in, on the screen in
    /// AppKit's coordinates; nil where the app would not say.
    public var mark: CGRect?
    public var margin: CGFloat?
    public var frame: CGRect?
    public var window: CGRect?
    /// The type the words at the caret are set in, so that words drawn after them match.
    public var typeface: Typeface?

    public init(id: Int, app: String, place: String, text: String, caret: Int, around: String? = nil, composing: Bool = false, mark: CGRect? = nil, margin: CGFloat? = nil, frame: CGRect? = nil) {
        (self.id, self.app, self.place, self.text, self.caret) = (id, app, place, text, caret)
        (self.around, self.composing, self.mark, self.margin, self.frame) = (around, composing, mark, margin, frame)
    }

    public struct Typeface: Equatable, Sendable {
        /// The font's PostScript name, where the app gives one.
        public var name: String?
        public var size: CGFloat

        public init(name: String?, size: CGFloat) { (self.name, self.size) = (name, size) }
    }

    public var before: String {
        let utf16 = text.utf16
        let at = utf16.index(utf16.startIndex, offsetBy: min(max(caret, 0), utf16.count))
        return String(text[..<(at.samePosition(in: text) ?? text.endIndex)])
    }

    public var after: String {
        let utf16 = text.utf16
        let at = utf16.index(utf16.startIndex, offsetBy: min(max(caret, 0), utf16.count))
        return String(text[(at.samePosition(in: text) ?? text.endIndex)...])
    }
}
