import Sessions
import SwiftUI

/// A job, told to someone who was not there: what was said out loud, where it went and how much
/// Claude Code did, and what came of it.  It is what a person sends when they want another to see
/// what taco is, so it is the three beats of using it and nothing else.
public struct Story: Equatable, Sendable {
    /// The job as it was asked for.
    public let asked: String
    public let project: String
    /// How many tools Claude Code used for it, and how many failed.
    public let tools: Int
    /// Claude Code's last words on it.
    public let result: String

    /// The last job asked of a session, and what came of it; nil until something did.
    public init?(row: Row, said: [Said]) {
        guard let at = said.lastIndex(where: { if case .you = $0 { true } else { false } }), case .you(let asked) = said[at] else { return nil }
        var (tools, result) = (0, "")
        for each in said[at...] {
            switch each {
            case .tools(let run, _): tools += run.count
            case .claude(let words): result = words
            case .you, .command, .note: break
            }
        }
        guard !result.isEmpty else { return nil }
        (self.asked, self.project, self.tools, self.result) = (asked, (row.cwd as NSString).lastPathComponent, tools, result)
    }

    /// The story as a picture, two pixels a point.
    @MainActor
    public var picture: CGImage? {
        let renderer = ImageRenderer(content: Told(story: self).environment(\.still, 5))
        renderer.scale = 2
        return renderer.cgImage
    }
}

/// The story, drawn: the dark of the notch, taco's ring, the words that were said large.
struct Told: View {
    let story: Story

    static let width: CGFloat = 600

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack(spacing: 10) {
                Hole(voice: .listening, size: 26, cells: 20)
                Text("taco").font(Ink.text(15, .semibold)).foregroundStyle(Ink.ink)
                Spacer()
                Text("VOICE \u{2192} CLAUDE CODE").font(Ink.label(8.5)).tracking(1.4).foregroundStyle(Ink.ink3)
            }

            beat("SAID OUT LOUD").padding(.top, 34)
            Text("\u{201C}\(story.asked)\u{201D}")
                .font(Ink.text(24, .semibold)).foregroundStyle(Ink.ink).lineSpacing(5)
                .lineLimit(4).fixedSize(horizontal: false, vertical: true)
                .padding(.top, 10)

            HStack(spacing: 10) {
                Rectangle().fill(Ink.accent).frame(width: 2, height: 30)
                Text(handed).font(Ink.mono(11.5)).foregroundStyle(Ink.ink2)
            }
            .padding(.top, 22)

            beat("WHAT CAME OF IT").padding(.top, 22)
            Prose(text: story.result)
                .frame(maxWidth: .infinity, maxHeight: 300, alignment: .topLeading)
                .clipped()
                // Words that go on past the card fade, rather than stop mid-line.
                .mask(LinearGradient(stops: [.init(color: .black, location: long ? 0.8 : 1), .init(color: long ? .clear : .black, location: 1)], startPoint: .top, endPoint: .bottom))
                .fixedSize(horizontal: false, vertical: true)
                .padding(.top, 10)

            Rectangle().fill(Ink.wash1).frame(height: 1).padding(.top, 26)
            Text("Said to the notch. Done by Claude Code.")
                .font(Ink.text(12)).foregroundStyle(Ink.ink3)
                .padding(.top, 14)
        }
        .padding(36)
        .frame(width: Told.width, alignment: .leading)
        .background(
            ZStack(alignment: .topLeading) {
                Ink.night
                // The ring's light, where the ring is.
                RadialGradient(colors: [Ink.accent.opacity(0.22), .clear], center: .topLeading, startRadius: 0, endRadius: 380)
            }
        )
        .preferredColorScheme(.dark)
    }

    /// Whether the words go on past what the card has room for, about.
    private var long: Bool {
        story.result.count > 420 || story.result.split(separator: "\n").count > 10
    }

    private var handed: String {
        let tools = story.tools == 0 ? "" : " \u{00B7} \(story.tools) \(story.tools == 1 ? "tool" : "tools")"
        return "Handed to Claude Code \u{00B7} \(story.project)\(tools)"
    }

    private func beat(_ label: String) -> some View {
        Text(label).font(Ink.label(8.5)).tracking(1.4).foregroundStyle(Ink.accent)
    }
}

/// The share menu for a story, with the story drawn once for as long as it is the same story.
struct Share: View {
    let story: Story
    @State private var drawn: (story: Story, image: Image)?

    var body: some View {
        Group {
            if let drawn, drawn.story == story {
                ShareLink(item: drawn.image, preview: SharePreview(story.asked, image: drawn.image)) {
                    Label("Share", systemImage: "square.and.arrow.up").labelStyle(.titleAndIcon)
                }
                .buttonStyle(Word())
                .help("Send what came of it to someone, as a picture")
            }
        }
        .task(id: story) {
            drawn = story.picture.map { (story, Image(decorative: $0, scale: 2)) }
        }
    }
}
