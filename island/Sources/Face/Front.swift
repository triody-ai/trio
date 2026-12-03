import SwiftUI

/// taco's window: the first run a stage at a time, and after it taco's home.
public struct Front: View {
    @ObservedObject var setup: Setup

    public static let width: CGFloat = 440

    public init(setup: Setup) {
        self.setup = setup
    }

    public var body: some View {
        Group {
            if let stage = setup.stage {
                Welcome(
                    setup: setup, stage: stage,
                    page: Page(stage, standing: setup.standing, heard: setup.heard, login: setup.login != nil, place: setup.place))
                    .frame(width: Front.width)
            } else {
                Home(setup: setup)
            }
        }
        .background(Ink.night)
        .preferredColorScheme(.dark)
    }
}

/// A stage of the first run: the voice, a title, a few words, and one thing to do.
struct Welcome: View {
    @ObservedObject var setup: Setup
    let stage: Stage
    let page: Page

    @State private var key = ""
    @State private var login = true

    var body: some View {
        VStack(spacing: 0) {
            // A page with a lesson on it gives the lesson the room: the ring is the same ring, smaller.
            Hole(voice: setup.voice, size: page.steps.isEmpty ? 120 : 84, cells: 24)
                .frame(height: page.steps.isEmpty ? 150 : 104, alignment: .bottom)
                .padding(.bottom, page.steps.isEmpty ? 32 : 26)
            VStack(spacing: 0) {
                Text(page.title).font(Ink.text(25, .semibold)).foregroundStyle(Ink.ink)
                Text(page.words).font(Ink.text(14)).foregroundStyle(Ink.ink2).lineSpacing(5)
                    .multilineTextAlignment(.center).fixedSize(horizontal: false, vertical: true)
                    .padding(.top, 12)
                if page.field {
                    SecureField("", text: $key, prompt: Text("MOSS API key").foregroundStyle(Ink.wash3))
                        .textFieldStyle(.plain).font(Ink.mono(13)).foregroundStyle(Ink.ink)
                        .padding(.horizontal, 12).frame(height: 36)
                        .background(RoundedRectangle(cornerRadius: 9, style: .continuous).fill(Ink.wash1.opacity(0.7)))
                        .overlay(RoundedRectangle(cornerRadius: 9, style: .continuous).strokeBorder(page.trouble == nil ? Ink.wash2 : Ink.seal, lineWidth: 1))
                        .padding(.top, 20)
                }
                if let trouble = page.trouble {
                    Text(trouble).font(Ink.text(12)).foregroundStyle(Ink.seal).multilineTextAlignment(.center)
                        .fixedSize(horizontal: false, vertical: true).padding(.top, 10)
                }
                if !page.steps.isEmpty {
                    VStack(alignment: .leading, spacing: 13) {
                        ForEach(page.steps, id: \.label) { step in
                            HStack(alignment: .firstTextBaseline, spacing: 0) {
                                Text(step.label).font(Ink.label()).tracking(1.2).foregroundStyle(Ink.pine).frame(width: 46, alignment: .leading)
                                Text(step.words).font(Ink.text(12.5)).foregroundStyle(step.label == "SAY" ? Ink.ink : Ink.ink2).lineSpacing(3)
                                    .fixedSize(horizontal: false, vertical: true)
                            }
                        }
                    }
                    .padding(.horizontal, 18).padding(.vertical, 16)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(RoundedRectangle(cornerRadius: 12, style: .continuous).fill(Ink.wash1.opacity(0.45)))
                    .padding(.horizontal, -14)
                    .padding(.top, 22)
                }
            }
            .id(page.title)
            .transition(.words)
            Spacer(minLength: 16)
            if page.login {
                Toggle(isOn: $login) { Text("Open taco at login").font(Ink.text(12.5)).foregroundStyle(Ink.ink2) }
                    .toggleStyle(.switch).controlSize(.small).tint(Ink.pine2)
                    .padding(.bottom, 18)
            }
            if let small = page.small {
                Text(small).font(Ink.text(11)).foregroundStyle(Ink.ink3).lineSpacing(3).multilineTextAlignment(.center)
                    .fixedSize(horizontal: false, vertical: true).padding(.bottom, 18)
            }
            if let main = page.main {
                Button(main.label) { act(main) }
                    .buttonStyle(Plate())
                    .keyboardShortcut(.defaultAction)
                    .disabled(main.deed == .key && key.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            } else {
                Text(page.waiting ?? "").font(Ink.text(13)).foregroundStyle(Ink.ink3).frame(height: Plate.height)
            }
            HStack(spacing: 22) {
                ForEach(page.other, id: \.label) { other in
                    Button(other.label) { act(other) }.buttonStyle(Quiet())
                }
            }
            .frame(height: 20)
            .padding(.top, 14)
            HStack(spacing: 7) {
                ForEach(Stage.allCases, id: \.self) { each in
                    Circle().fill(each == stage ? Ink.ink2 : Ink.wash2).frame(width: 5, height: 5)
                }
            }
            .padding(.top, 22)
            .padding(.bottom, 24)
        }
        .padding(.horizontal, 48)
        .frame(height: 580)
        .animation(.easeOut(duration: 0.22), value: page.title)
        .animation(.easeOut(duration: 0.16), value: page.trouble)
    }

    private func act(_ act: Page.Act) {
        switch act.deed {
        case .next: setup.next()
        case .wish(let wish): setup.wish(wish)
        case .key: setup.wish(.key(key.trimmingCharacters(in: .whitespacesAndNewlines)))
        case .done:
            if page.login { setup.wish(.login(login)) }
            setup.wish(.welcomed)
        }
    }
}

/// The one thing a page asks for.
struct Plate: ButtonStyle {
    static let height: CGFloat = 40

    func makeBody(configuration: Configuration) -> some View {
        Pressed(label: configuration.label, down: configuration.isPressed)
    }

    private struct Pressed<Label: View>: View {
        let label: Label
        let down: Bool
        @State private var hovered = false
        @Environment(\.isEnabled) private var enabled

        var body: some View {
            label
                .font(Ink.text(14, .semibold))
                .foregroundStyle(Color.black)
                .frame(width: 232, height: Plate.height)
                .background(RoundedRectangle(cornerRadius: 11, style: .continuous).fill(Ink.ink).brightness(hovered ? 0.06 : 0))
                .opacity(enabled ? 1 : 0.3)
                .scaleEffect(down ? 0.97 : 1)
                .onHover { hovered = $0 }
                .animation(.spring(response: 0.22, dampingFraction: 0.7), value: down)
                .animation(.easeOut(duration: 0.12), value: hovered)
                .animation(.easeOut(duration: 0.12), value: enabled)
        }
    }
}

/// What a page also lets a person do, said quietly.
struct Quiet: ButtonStyle {
    func makeBody(configuration: Configuration) -> some View {
        Pressed(label: configuration.label, down: configuration.isPressed)
    }

    private struct Pressed<Label: View>: View {
        let label: Label
        let down: Bool
        @State private var hovered = false

        var body: some View {
            label
                .font(Ink.text(12.5))
                .foregroundStyle(hovered ? Ink.ink : Ink.ink3)
                .opacity(down ? 0.6 : 1)
                .contentShape(Rectangle().inset(by: -6))
                .onHover { hovered = $0 }
                .animation(.easeOut(duration: 0.12), value: hovered)
        }
    }
}
