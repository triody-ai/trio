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
                    page: Page(stage, standing: setup.standing, heard: setup.heard, first: setup.first, login: setup.login != nil, place: setup.place, codingName: setup.codingName, far: setup.far))
                    .frame(width: Front.width)
            } else {
                Home(setup: setup)
            }
        }
        .background(Ink.night)
        .preferredColorScheme(.dark)
        // Every colour is drawn again in the colour chosen.
        .id(setup.theme)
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
            if stage == .lesson {
                Teaching(codingName: setup.codingName).padding(.top, 36).transition(.words)
            } else {
                written
            }
            Spacer(minLength: 16)
            if page.login {
                Toggle(isOn: $login) { Text("Open taco at login").font(Ink.text(12.5)).foregroundStyle(Ink.ink2) }
                    .toggleStyle(.switch).controlSize(.small).tint(Ink.accent2)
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
        .animation(.spring(response: 0.4, dampingFraction: 0.8), value: page.steps)
        .animation(.easeOut(duration: 0.16), value: page.trouble)
    }

    /// The page's words, under the ring.
    @ViewBuilder
    private var written: some View {
        // A page with a lesson on it gives the lesson the room: the ring is the same ring, smaller.
        Hole(voice: setup.voice, size: page.steps.isEmpty ? 120 : 84, cells: 24)
            .frame(height: page.steps.isEmpty ? 150 : 104, alignment: .bottom)
            .padding(.bottom, page.steps.isEmpty ? 32 : 26)
        VStack(spacing: 0) {
            Text(page.title).font(Ink.text(25, .semibold)).foregroundStyle(Ink.ink).contentTransition(.opacity)
            Text(page.words).font(Ink.text(14)).foregroundStyle(Ink.ink2).lineSpacing(5).contentTransition(.opacity)
                .multilineTextAlignment(.center).fixedSize(horizontal: false, vertical: true)
                .padding(.top, 12)
            if page.field {
                Picker("", selection: Binding(get: { setup.far }, set: { [setup] to in MainActor.assumeIsolated { setup.wish(.far(to)) } })) {
                    ForEach(Site.voices, id: \.self) { Text($0.name).tag($0) }
                }
                .pickerStyle(.segmented).labelsHidden().frame(width: 280)
                .padding(.top, 20)
                Group {
                    let prompt = Text("\(setup.far.name) \(setup.far.asks)").foregroundStyle(Ink.wash3)
                    if setup.far == .cesium {
                        TextField("", text: $key, prompt: prompt)
                    } else {
                        SecureField("", text: $key, prompt: prompt)
                    }
                }
                .textFieldStyle(.plain).font(Ink.mono(13)).foregroundStyle(Ink.ink)
                .padding(.horizontal, 12).frame(height: 36)
                .background(RoundedRectangle(cornerRadius: 9, style: .continuous).fill(Ink.wash1.opacity(0.7)))
                .overlay(RoundedRectangle(cornerRadius: 9, style: .continuous).strokeBorder(page.trouble == nil ? Ink.wash2 : Ink.seal, lineWidth: 1))
                .padding(.top, 12)
            }
            if let trouble = page.trouble {
                Text(trouble).font(Ink.text(12)).foregroundStyle(Ink.seal).multilineTextAlignment(.center)
                    .fixedSize(horizontal: false, vertical: true).padding(.top, 10)
            }
            if !page.steps.isEmpty {
                VStack(alignment: .leading, spacing: 13) {
                    ForEach(page.steps, id: \.label) { step in
                        HStack(alignment: .firstTextBaseline, spacing: 0) {
                            Text(step.label).font(Ink.label()).tracking(1.2)
                                .foregroundStyle(step.state == .now ? Ink.accent : Ink.ink3)
                                .frame(width: 46, alignment: .leading)
                            Text(step.words).font(Ink.text(12.5))
                                .foregroundStyle(step.state == .now ? Ink.ink : Ink.ink3).lineSpacing(3)
                                .lineLimit(step.label == "HEAR" ? 2 : nil)
                                .fixedSize(horizontal: false, vertical: true)
                                .contentTransition(.opacity)
                            Spacer(minLength: 8)
                            if step.state == .past {
                                Image(systemName: "checkmark").font(.system(size: 10, weight: .bold)).foregroundStyle(Ink.accent)
                                    .transition(.scale.combined(with: .opacity))
                            }
                        }
                        .opacity(step.state == .later ? 0.55 : 1)
                    }
                }
                .padding(.horizontal, 18).padding(.vertical, 16)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(RoundedRectangle(cornerRadius: 12, style: .continuous).fill(Ink.wash1.opacity(0.45)))
                .padding(.horizontal, -14)
                .padding(.top, 22)
            }
        }
        .id(page.steps.isEmpty ? page.title : "\(stage)")
        .transition(.words)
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

/// The lesson, played once when its page is shown and again whenever a person asks.
private struct Teaching: View {
    @StateObject private var lesson: Lesson

    init(codingName: String) {
        _lesson = StateObject(wrappedValue: Lesson(codingName: codingName))
    }

    var body: some View {
        VStack(spacing: 0) {
            LessonView(lesson: lesson)
            Button { lesson.play() } label: {
                Label("Watch again", systemImage: "arrow.counterclockwise")
            }
            .buttonStyle(Quiet())
            .opacity(lesson.over ? 1 : 0)
            .animation(.easeOut(duration: 0.3), value: lesson.over)
            .padding(.top, 16)
        }
        .padding(.horizontal, -16)
        .onAppear { lesson.play() }
        .onDisappear { lesson.stop() }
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
