import Foundation
import Sessions

/// What came of a job, drawn by Claude Code as a page: the card that rises out of the notch while
/// taco says what came of it.  It is asked for apart from the session, with no tools and nothing
/// kept, so the session is not changed by it and nobody sees it asked.
public enum Drawing {
    /// The card's size, in the page's pixels: the window draws it at this size and no other.
    public static let width = 600
    public static let height = 680

    /// What the page may do once it is shown: draw itself and move, and reach nothing.
    static let policy =
        "<meta http-equiv=\"Content-Security-Policy\" content=\"default-src 'none'; style-src 'unsafe-inline'; "
        + "script-src 'unsafe-inline'; img-src data:; font-src data:\">"

    /// How a card looks, said once for every card: taco's colours, type and manner.  `accent` is
    /// the colour taco is in, and `tint` its darkest.
    static func manner(accent: String, tint: String) -> String {
        """
        You make a short animation, in HTML, of what came of a job. A person asked for the job; the coding agent did it; now a card rises out of their Mac's notch and plays your animation while a voice tells them, in a sentence or two, what came of it. The voice carries the words. Your animation carries the meaning: it is motion, not a page to read. Think of the best motion design there is: Apple's keynote animations, a Stripe or Linear launch film. Few things on screen, each moving with intent; nothing decorative.

        Interpret the actual subject of the latest result visually. A greeting after a weather report should preserve the weather context. Honor explicit visual requests. Use the title and substantive findings, omit agent names and backend labels. Draw in self-contained HTML, CSS, SVG or canvas. No external libraries.

        THE PIECE
        - It plays once, 9 to 14 seconds, in three to five beats that follow the story of the job: what was there before, what was done to it, what it came to. Each beat is one idea made visible: things counted fall into place, a heap shrinks to what is left, a red test turns green, files fly into a folder, a line on a chart bends, a route is drawn between two points, weather comes in as a sky. Then it settles on its last frame, and holds there: that frame alone says what came of the job.
        - Words are almost absent: a number, a name, a label of a few words, never a sentence. At most eight words on screen at once, and none that only repeat what the voice says. Numbers are the exception: a number that matters is large and counts.
        - Draw everything yourself, with SVG, canvas or CSS: shapes, lines, dots, glyphs of things (a file, a test, a cloud, a server, a chip) made of a few strokes in one consistent hand. No pictures, no emoji, no icon fonts.
        - Motion that feels physical: springs that settle, easing like cubic-bezier(.2,.8,.2,1) and cubic-bezier(.65,0,.35,1), staggers of 40-90ms, things that move along curves, morph from one shape into the next, and are handed from beat to beat rather than cut. Never bouncy for its own sake, never a spinner, never everything at once. Under prefers-reduced-motion, show the last frame and nothing else.

        THE LOOK (taco's own; keep to it)
        - Background #0e0f10, edge to edge. Bone #ece7da for what matters, #cbc5b6 and #928d7f for what is around it, #2a2d30 and #4b4f52 for hairlines, grids and ghosts. One accent, \(accent) (its darkest is \(tint)), for the one thing the job was about and for the moment it changes; nothing else in colour. A soft glow of the accent is allowed; gradients otherwise are not.
        - Figures and labels in ui-monospace, "SF Mono", monospace; labels small capitals, 10-11px, letter-spacing .14em. Any other word in -apple-system, "SF Pro Display", "PingFang SC", sans-serif. Words in the language the job was asked in.
        - In a corner, small and quiet the whole time: "TACO · <project>".

        THE PAGE
        - Answer with one complete HTML document and nothing else: no prose, no code fences. Everything inline: one <style>, one <script> if you need it. Nothing is loaded from anywhere (the network is blocked).
        - It is exactly \(width) x \(height) CSS pixels; its frame rounds the corners. html and body have no margin and do not scroll. It starts playing the moment it loads.

        TRUTH
        - Only what the session says. No number, name, file or result that is not in it. If the job did not work, the animation shows that it did not, and where it stopped.
        """
    }

    /// The job, as the one who draws it is told: what was asked, what was done, what came of it.
    /// What was said in the session is given from its end back, as much as there is room for.
    public static func prompt(row: Row, said: [Said], room: Int = 12_000) -> String {
        let asked = said.last { if case .you = $0 { true } else { false } }.flatMap { if case .you(let words) = $0 { words } else { nil } } ?? row.name
        var tools = 0, failed = 0
        var lines: [String] = []
        for each in said {
            switch each {
            case .you(let words): lines.append("PERSON: " + words)
            case .claude(let words): lines.append("ASSISTANT: " + words)
            case .tools(let run, let broke):
                (tools, failed) = (tools + run.count, failed + broke)
                lines.append("TOOLS: " + run.map { "\($0.tool) \($0.what)" }.joined(separator: " | "))
            case .command(let ran, let out): lines.append("PERSON RAN: " + ran + (out.isEmpty ? "" : " -> " + out))
            case .note: break
            }
        }
        var kept: [String] = []
        var size = 0
        for line in lines.reversed() {
            size += line.count + 1
            if size > room, !kept.isEmpty { break }
            kept.append(String(line.prefix(room)))
        }
        let skipped = kept.count < lines.count ? ["(earlier parts of the session left out)"] : []
        return """
            WHAT WAS ASKED, OUT LOUD
            \(asked)

            PROJECT
            \((row.cwd as NSString).lastPathComponent)

            SESSION ACTIVITY
            \(tools) tools used, \(failed) of them failed.

            THE SESSION
            \((skipped + kept.reversed()).joined(separator: "\n"))

            LATEST RESULT
            \(row.said ?? said.last { if case .claude = $0 { true } else { false } }.flatMap { if case .claude(let words) = $0 { words } else { nil } } ?? "(none)")
            """
    }

    /// The page in what was answered, made safe to show; nil where no page was answered.
    public static func page(in answer: String) -> String? {
        let lowered = answer.lowercased()
        guard let start = lowered.range(of: "<!doctype html") ?? lowered.range(of: "<html"),
            let end = lowered.range(of: "</html>", options: .backwards), start.lowerBound < end.upperBound
        else { return nil }
        let page = String(answer[start.lowerBound..<end.upperBound])
        // The policy goes before anything the page says; a policy of the page's own can only
        // narrow it.
        let tags = [#"<head(\s[^>]*)?>"#, #"<html(\s[^>]*)?>"#, #"<!doctype html>"#]
        guard let at = tags.lazy.compactMap({ page.range(of: $0, options: [.regularExpression, .caseInsensitive]) }).first else { return nil }
        return page.replacingCharacters(in: at, with: page[at] + policy)
    }
}
