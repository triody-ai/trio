import AppKit
import SwiftUI

/// What Claude Code wrote, set as it meant it: Markdown, a block at a time, as a terminal would
/// show it and better: headings, lists that hang, tables, quotes, rules, and code set apart with
/// what language it is in and a way to copy it.  Nothing scrolls inside it, so that a picture of
/// it is all of it.
struct Prose: View {
    let text: String
    var size: CGFloat = 13.5
    var color: Color = Ink.ink

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            ForEach(Array(Markdown.blocks(text).enumerated()), id: \.offset) { _, block in
                view(block)
            }
        }
        .textSelection(.enabled)
        .tint(Ink.accent)
    }

    @ViewBuilder
    private func view(_ block: Markdown.Block) -> some View {
        switch block {
        case .heading(let level, let words):
            Text(Markdown.inline(words, size: size))
                .font(Ink.text(level == 1 ? size + 4 : level == 2 ? size + 1.5 : size, .semibold))
                .foregroundStyle(color)
                .padding(.top, level <= 2 ? 6 : 2)
        case .words(let words):
            Text(Markdown.inline(words, size: size)).font(Ink.text(size)).foregroundStyle(color).lineSpacing(4.5)
                .fixedSize(horizontal: false, vertical: true)
        case .list(let items):
            VStack(alignment: .leading, spacing: 6) {
                ForEach(Array(items.enumerated()), id: \.offset) { _, item in
                    HStack(alignment: .firstTextBaseline, spacing: 8) {
                        mark(item)
                        Text(Markdown.inline(item.text, size: size)).font(Ink.text(size))
                            .foregroundStyle(item.mark == .task(true) ? Ink.ink3 : color).lineSpacing(4)
                            .strikethrough(item.mark == .task(true), color: Ink.wash3)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                    .padding(.leading, CGFloat(item.depth) * 18)
                }
            }
        case .quote(let inner):
            HStack(alignment: .top, spacing: 12) {
                Rectangle().fill(Ink.wash2).frame(width: 2)
                // A quote holds Markdown of its own.
                AnyView(Prose(text: inner, size: size, color: Ink.ink2))
            }
            .fixedSize(horizontal: false, vertical: true)
        case .code(let code, let language):
            Code(code: code, language: language, size: size - 2)
        case .table(let rows, let aligns):
            Table(rows: rows, aligns: aligns, size: size - 1)
        case .rule:
            Rectangle().fill(Ink.wash1).frame(height: 1).padding(.vertical, 4)
        }
    }

    @ViewBuilder
    private func mark(_ item: Markdown.Item) -> some View {
        switch item.mark {
        case .bullet:
            Text(item.depth == 0 ? "\u{2022}" : "\u{25E6}").font(Ink.text(size)).foregroundStyle(Ink.ink3).frame(width: 12)
        case .number(let n):
            Text("\(n).").font(Ink.mono(size - 1.5)).monospacedDigit().foregroundStyle(Ink.ink3).frame(minWidth: 16, alignment: .trailing)
        case .task(let done):
            Image(systemName: done ? "checkmark.square.fill" : "square").font(.system(size: size - 2.5, weight: .medium))
                .foregroundStyle(done ? Ink.accent : Ink.ink3).frame(width: 14)
        }
    }
}

/// Code, apart: what it is written in above it, and a button that copies it.  A diff is read as
/// one, by the colour of its lines.
struct Code: View {
    let code: String
    var language = ""
    var size: CGFloat = 11.5
    @State private var hovered = false
    @State private var copied = false

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            if !language.isEmpty || hovered {
                HStack {
                    Text(language.uppercased()).font(Ink.label(8)).tracking(1.2).foregroundStyle(Ink.wash3)
                    Spacer()
                    if hovered {
                        Button(copied ? "COPIED" : "COPY") {
                            NSPasteboard.general.clearContents()
                            NSPasteboard.general.setString(code, forType: .string)
                            copied = true
                        }
                        .buttonStyle(Word())
                        .font(Ink.label(8))
                    }
                }
                .frame(height: 12)
            }
            Text(lines).font(Ink.mono(size)).lineSpacing(3)
                .fixedSize(horizontal: false, vertical: true)
                .frame(maxWidth: .infinity, alignment: .leading)
        }
        .padding(.horizontal, 12).padding(.vertical, 10)
        .background(RoundedRectangle(cornerRadius: 8, style: .continuous).fill(Color.black.opacity(0.35)))
        .overlay(RoundedRectangle(cornerRadius: 8, style: .continuous).strokeBorder(Color.white.opacity(0.05), lineWidth: 1))
        .onHover { hovered = $0; if !$0 { copied = false } }
        .animation(.easeOut(duration: 0.12), value: hovered)
    }

    private var lines: AttributedString {
        let diff = language == "diff" || language == "patch"
        var out = AttributedString()
        for (i, line) in code.split(separator: "\n", omittingEmptySubsequences: false).enumerated() {
            var piece = AttributedString((i == 0 ? "" : "\n") + line)
            piece.foregroundColor = !diff ? Ink.ink2 : line.hasPrefix("+") ? Ink.pine : line.hasPrefix("-") ? Ink.seal : line.hasPrefix("@@") ? Ink.wash3 : Ink.ink2
            out += piece
        }
        return out
    }
}

/// A table: its head on a plate of its own, a rule between rows, each column set as it asks.
private struct Table: View {
    let rows: [[String]]
    let aligns: [Markdown.Align]
    let size: CGFloat

    var body: some View {
        let columns = rows.map(\.count).max() ?? 0
        Grid(alignment: .leading, horizontalSpacing: 0, verticalSpacing: 0) {
            ForEach(Array(rows.enumerated()), id: \.offset) { r, row in
                GridRow {
                    ForEach(0..<columns, id: \.self) { c in
                        let align = c < aligns.count ? aligns[c] : .left
                        Text(Markdown.inline(c < row.count ? row[c] : "", size: size))
                            .font(Ink.text(size, r == 0 ? .semibold : .regular))
                            .foregroundStyle(r == 0 ? Ink.ink : Ink.ink2)
                            .multilineTextAlignment(align == .right ? .trailing : align == .center ? .center : .leading)
                            .fixedSize(horizontal: false, vertical: true)
                            .frame(maxWidth: .infinity, alignment: align == .right ? .trailing : align == .center ? .center : .leading)
                            .padding(.horizontal, 10).padding(.vertical, 7)
                            .background(r == 0 ? Color.white.opacity(0.045) : .clear)
                    }
                }
                if r < rows.count - 1 {
                    Rectangle().fill(Color.white.opacity(r == 0 ? 0.09 : 0.05)).frame(height: 1).gridCellUnsizedAxes(.horizontal)
                }
            }
        }
        .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: 8, style: .continuous).strokeBorder(Color.white.opacity(0.08), lineWidth: 1))
    }
}

enum Markdown {
    enum Block: Equatable {
        case heading(Int, String)
        case words(String)
        case list([Item])
        /// What is quoted, itself Markdown.
        case quote(String)
        case code(String, language: String)
        /// Its rows, the head first, and how each column is set.
        case table([[String]], aligns: [Align])
        case rule
    }

    struct Item: Equatable {
        /// How far in it is: an item under another is one more.
        let depth: Int
        let mark: Mark
        var text: String
    }

    enum Mark: Equatable {
        case bullet
        case number(Int)
        case task(Bool)
    }

    enum Align: Equatable {
        case left, center, right
    }

    /// The text, a block at a time: the room between them is the page's, not the blank lines'.
    static func blocks(_ text: String) -> [Block] {
        let lines = text.split(separator: "\n", omittingEmptySubsequences: false).map(String.init)
        var out: [Block] = []
        var words: [String] = []
        var items: [Item] = []
        var quoted: [String] = []
        func close() {
            let joined = words.joined(separator: "\n").trimmingCharacters(in: .whitespacesAndNewlines)
            if !joined.isEmpty { out.append(.words(joined)) }
            if !items.isEmpty { out.append(.list(items)) }
            if !quoted.isEmpty { out.append(.quote(quoted.joined(separator: "\n"))) }
            (words, items, quoted) = ([], [], [])
        }
        var i = 0
        while i < lines.count {
            let line = lines[i]
            let bare = line.trimmingCharacters(in: .whitespaces)
            i += 1
            if let fence = Markdown.fence(bare) {
                close()
                var code: [String] = []
                while i < lines.count, !lines[i].trimmingCharacters(in: .whitespaces).hasPrefix(fence.mark) {
                    code.append(lines[i])
                    i += 1
                }
                i += 1
                out.append(.code(Markdown.dedent(code).joined(separator: "\n"), language: fence.language))
            } else if bare.isEmpty {
                close()
            } else if bare.hasPrefix(">") {
                if quoted.isEmpty { close() }
                var inner = bare.dropFirst()
                if inner.hasPrefix(" ") { inner = inner.dropFirst() }
                quoted.append(String(inner))
            } else if let heading = Markdown.heading(bare) {
                close()
                out.append(heading)
            } else if Markdown.rule(bare) {
                close()
                out.append(.rule)
            } else if bare.contains("|"), i < lines.count, let aligns = Markdown.aligns(lines[i]) {
                close()
                var rows = [Markdown.cells(bare)]
                i += 1
                while i < lines.count, lines[i].contains("|"), !lines[i].trimmingCharacters(in: .whitespaces).isEmpty {
                    rows.append(Markdown.cells(lines[i].trimmingCharacters(in: .whitespaces)))
                    i += 1
                }
                out.append(.table(rows, aligns: aligns))
            } else if let item = Markdown.item(line) {
                if items.isEmpty { close() }
                items.append(item)
            } else if !items.isEmpty, line.hasPrefix(" ") || words.isEmpty && quoted.isEmpty {
                // A line under an item, without a mark of its own, is more of that item.
                items[items.count - 1].text += (line.hasPrefix(" ") ? "\n" : " ") + bare
            } else if !quoted.isEmpty {
                quoted.append(bare)
            } else {
                words.append(line)
            }
        }
        close()
        return out
    }

    static func fence(_ bare: String) -> (mark: String, language: String)? {
        for mark in ["```", "~~~"] where bare.hasPrefix(mark) {
            return (mark, bare.dropFirst(3).trimmingCharacters(in: .whitespaces).split(separator: " ").first.map(String.init) ?? "")
        }
        return nil
    }

    /// Code indented as a whole, as inside a list, is set from its own left edge.
    static func dedent(_ lines: [String]) -> [String] {
        let margin = lines.filter { !$0.trimmingCharacters(in: .whitespaces).isEmpty }.map { $0.prefix { $0 == " " }.count }.min() ?? 0
        return lines.map { String($0.dropFirst(min(margin, $0.prefix { $0 == " " }.count))) }
    }

    static func heading(_ bare: String) -> Block? {
        let level = bare.prefix { $0 == "#" }.count
        guard (1...6).contains(level), bare.dropFirst(level).first == " " else { return nil }
        let title = bare.dropFirst(level).trimmingCharacters(in: .whitespaces).trimmingCharacters(in: CharacterSet(charactersIn: "#")).trimmingCharacters(in: .whitespaces)
        return title.isEmpty ? nil : .heading(level, title)
    }

    static func rule(_ bare: String) -> Bool {
        let marks = bare.filter { $0 != " " }
        guard marks.count >= 3, let first = marks.first, "-*_".contains(first) else { return false }
        return marks.allSatisfy { $0 == first }
    }

    static func item(_ line: String) -> Item? {
        let indent = line.prefix { $0 == " " || $0 == "\t" }.reduce(0) { $0 + ($1 == "\t" ? 4 : 1) }
        let bare = line.drop { $0 == " " || $0 == "\t" }
        var mark: Mark
        var rest: Substring
        if let first = bare.first, "-*+".contains(first), bare.dropFirst().first == " " {
            (mark, rest) = (.bullet, bare.dropFirst(2))
        } else {
            let digits = bare.prefix { $0.isNumber }
            guard !digits.isEmpty, digits.count <= 3, let after = bare.dropFirst(digits.count).first, after == "." || after == ")",
                bare.dropFirst(digits.count + 1).first == " "
            else { return nil }
            (mark, rest) = (.number(Int(digits) ?? 1), bare.dropFirst(digits.count + 2))
        }
        rest = rest.drop { $0 == " " }
        if mark == .bullet, rest.hasPrefix("[ ] ") || rest.hasPrefix("[x] ") || rest.hasPrefix("[X] ") {
            (mark, rest) = (.task(rest.dropFirst().first != " "), rest.dropFirst(4))
        }
        return Item(depth: min(indent / 2, 4), mark: mark, text: String(rest))
    }

    /// The line under a table's head, that says how each column is set; nil where it is not one.
    static func aligns(_ line: String) -> [Align]? {
        let cells = Markdown.cells(line.trimmingCharacters(in: .whitespaces))
        guard !cells.isEmpty, cells.allSatisfy({ !$0.isEmpty && $0.allSatisfy { "-:".contains($0) } && $0.contains("-") }) else { return nil }
        return cells.map { cell in
            switch (cell.hasPrefix(":"), cell.hasSuffix(":")) {
            case (true, true): .center
            case (false, true): .right
            default: .left
            }
        }
    }

    static func cells(_ row: String) -> [String] {
        var row = Substring(row)
        if row.hasPrefix("|") { row = row.dropFirst() }
        if row.hasSuffix("|"), !row.hasSuffix("\\|") { row = row.dropLast() }
        var cells: [String] = []
        var cell = ""
        var escaped = false
        for character in row {
            if escaped {
                cell.append(character)
                escaped = false
            } else if character == "\\" {
                escaped = true
            } else if character == "|" {
                cells.append(cell.trimmingCharacters(in: .whitespaces))
                cell = ""
            } else {
                cell.append(character)
            }
        }
        cells.append(cell.trimmingCharacters(in: .whitespaces))
        return cells
    }

    /// Words in Markdown, as far as a line takes it: strong, emphasis, struck, links, and code on a
    /// tint of its own.
    static func inline(_ words: String, size: CGFloat) -> AttributedString {
        var text = (try? AttributedString(markdown: words, options: .init(interpretedSyntax: .inlineOnlyPreservingWhitespace))) ?? AttributedString(words)
        for run in text.runs {
            guard let intent = run.inlinePresentationIntent else {
                if run.link != nil { text[run.range].foregroundColor = Ink.accent }
                continue
            }
            if intent.contains(.code) {
                text[run.range].font = Ink.mono(size - 1.5)
                text[run.range].foregroundColor = Ink.theme == .seal ? Ink.seal2 : Ink.pine
                text[run.range].backgroundColor = Color.white.opacity(0.07)
            }
            if run.link != nil { text[run.range].foregroundColor = Ink.accent }
        }
        return text
    }
}
