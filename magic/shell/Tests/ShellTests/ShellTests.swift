import XCTest

@testable import Shell

final class WireTests: XCTestCase {
    /// The kernel's side cuts frames the same way (magic/kernel/test/stream.test.ts): a message, a chunk of
    /// sound and a chunk of text, read back whole wherever the bytes were cut.
    func testFramesSurviveBeingCutAnywhere() throws {
        let sound = Data([1, 2, 3, 4])
        let whole = Wire.encode(["op": "open", "stream": 7, "port": "mic"])
            + Wire.encode(stream: 7, at: 12.5, data: sound)
            + Wire.encode(stream: 8, at: 13, data: Data("words".utf8))
        for cut in [1, 3, 5, 17, whole.count - 1] {
            var decoder = Decoder()
            let frames = decoder.push(whole.prefix(cut)) + decoder.push(whole.suffix(from: cut))
            XCTAssertEqual(frames.count, 3)
            guard case .message(let message) = frames[0], case .chunk(let stream, let at, let data) = frames[1],
                case .chunk(_, _, let text) = frames[2]
            else { return XCTFail("the frames came out of order") }
            XCTAssertEqual(message["port"] as? String, "mic")
            XCTAssertEqual(message["stream"] as? Int, 7)
            XCTAssertEqual([stream, UInt32(at * 2)], [7, 25])
            XCTAssertEqual(data, sound)
            XCTAssertEqual(String(decoding: text, as: UTF8.self), "words")
        }
    }

    /// The bytes of a chunk, as wire.ts writes them: length 17, type 1, stream 7, 12.5 as a double, the data.
    func testAChunkIsTheBytesTheKernelExpects() {
        let bytes = [UInt8](Wire.encode(stream: 7, at: 12.5, data: Data([9, 8, 7, 6])))
        XCTAssertEqual(bytes, [17, 0, 0, 0, 1, 7, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x29, 0x40, 9, 8, 7, 6])
    }
}

final class TapsTests: XCTestCase {
    func testAKeyPressedAloneAndLetGoIsATap() {
        var taps = Taps()
        XCTAssertNil(taps.modifier(code: 61, isDown: true, alone: true, at: 1))
        XCTAssertEqual(taps.modifier(code: 61, isDown: false, alone: true, at: 1.15), "right-option")
    }

    func testAKeyHeldIsNotATap() {
        var taps = Taps()
        _ = taps.modifier(code: 61, isDown: true, alone: true, at: 1)
        XCTAssertNil(taps.modifier(code: 61, isDown: false, alone: true, at: 1.6))
    }

    func testAKeyHeldForALetterIsNotATap() {
        var taps = Taps()
        _ = taps.modifier(code: 61, isDown: true, alone: true, at: 1)
        taps.key()  // Option with a letter types a character, as it always did
        XCTAssertNil(taps.modifier(code: 61, isDown: false, alone: true, at: 1.1))
    }

    func testAKeyPressedWithAnotherModifierIsNotATap() {
        var taps = Taps()
        _ = taps.modifier(code: 61, isDown: true, alone: false, at: 1)
        XCTAssertNil(taps.modifier(code: 61, isDown: false, alone: true, at: 1.1))
        _ = taps.modifier(code: 58, isDown: true, alone: true, at: 2)  // the left Option is not watched
        XCTAssertNil(taps.modifier(code: 58, isDown: false, alone: true, at: 2.1))
    }
}

final class IslandTests: XCTestCase {
    func testTheIslandFollowsACall() {
        let model = IslandModel(levels: Levels())
        XCTAssertEqual(model.phase, .idle)
        model.tell(Activity(id: 3, state: .connecting))
        XCTAssertEqual(model.phase, .connecting)
        model.tell(Activity(id: 3, state: .live, label: "tiny · here"))
        XCTAssertEqual(model.phase, .live)
        let since = model.activity?.since
        XCTAssertNotNil(since)
        model.tell(Activity(id: 3, state: .live, sees: true))  // it changed; it did not begin again
        XCTAssertEqual(model.activity?.since, since)
        model.swollen = true  // the pointer found it: it is the same island, a little larger
        XCTAssertEqual(model.phase, .live)
        model.open = true  // and stayed
        XCTAssertEqual(model.phase, .open)
        XCTAssertGreaterThan(model.size.height, model.notch.height)
        model.tell(Activity(id: 3, state: .ended))
        XCTAssertEqual(model.phase, .home)  // still looked at, with no call on it
        model.open = false
        XCTAssertEqual(model.phase, .idle)
    }

    func testACallThatEndsForAReasonSaysIt() {
        let model = IslandModel(levels: Levels())
        model.tell(Activity(id: 3, state: .connecting))
        model.tell(Activity(id: 3, state: .ended, reason: "refused: sessions"))
        XCTAssertNil(model.activity)
        XCTAssertEqual(model.phase, .message)
        XCTAssertEqual(model.message, "refused: sessions")
    }

    /// A tap that no feature took is answered with a line and no call: it ends nothing that is going on.
    func testALineSaidDuringACallLeavesTheCall() {
        let model = IslandModel(levels: Levels())
        model.tell(Activity(id: 3, state: .live))
        model.tell(Activity(id: 0, state: .ended, reason: "No cesium server at 127.0.0.1:8000"))
        XCTAssertEqual(model.activity?.id, 3)
    }

    func testAPluginIsARowWhateverItIs() {
        let row = PluginRow(
            [
                "id": "cesium", "name": "cesium", "description": "A server", "state": "on", "waiting": [String](),
                "config": ["voice": "", "server": "http://127.0.0.1:8000"], "fields": ["server", "voice"], "secrets": ["key": "b391"],
                "choices": [String: [String]](),
            ], status: ["cesium": ["says": "Ready · tiny · 0 of 4 calls"]])
        XCTAssertEqual(row.fields.map(\.id), ["key", "server", "voice"])  // the secret first: it is what connects
        XCTAssertEqual(row.fields.first?.secret, true)
        XCTAssertEqual(row.fields.first?.isSet, true)
        XCTAssertEqual(row.fields.first?.kept, "b391")  // the end of it, to tell which key is kept
        XCTAssertEqual(row.says, "Ready · tiny · 0 of 4 calls")
        // The key a call is opened with is a feature's; a server's key is a secret, and is not that.
        let settings = HomeModel()
        settings.plugins = [row, PluginRow(["id": "talk", "kind": "feature", "state": "on", "config": ["key": "fn+s"], "fields": ["key"]], status: [:])]
        XCTAssertEqual(settings.key, "fn+s")
        XCTAssertEqual(settings.keys, ["fn+s"])  // and the keys the shell takes are the features', and no others
        XCTAssertEqual([Keys.label("fn+s"), Keys.label("right-option")], ["fn S", "Right Option"])
    }
}

final class HearingTests: XCTestCase {
    /// A second of a tone at a microphone's rate, as the engine hands it over, comes out as the stream wants
    /// it: 20 ms a chunk at 24 kHz, the chunks end to end in time, and still the tone that went in.
    func testAMicrophoneBecomesChunksOfTheStream() throws {
        let hearing = try XCTUnwrap(Hearing(rate: 48_000))
        var chunks: [(at: Double, pcm: Data)] = []
        var phase = 0.0
        for buffer in 0..<47 {  // 47 buffers of 1024 frames: a second, near enough
            let samples = (0..<1024).map { _ -> Float in
                phase += 2 * .pi * 440 / 48_000
                return Float(0.05 * sin(phase))
            }
            chunks += hearing.take(samples, count: 1024, at: 100 + Double(buffer) * 1024 / 48_000)
        }
        XCTAssertTrue((48...50).contains(chunks.count), "\(chunks.count) chunks")
        XCTAssertTrue(chunks.allSatisfy { $0.pcm.count == 960 })
        for (before, after) in zip(chunks, chunks.dropFirst()) {
            XCTAssertEqual(after.at - before.at, 0.02, accuracy: 1e-9)
        }
        XCTAssertEqual(chunks[0].at, 100, accuracy: 0.03)  // heard when it was heard, give or take the resampler
        // After a gap (the lid shut, another device) the time is the device's again, not the count's.
        let later = hearing.take([Float](repeating: 0, count: 1024), count: 1024, at: 200)
        XCTAssertEqual(try XCTUnwrap(later.first).at, 200, accuracy: 0.03)
        // A twentieth of full scale, as a sine, is -29 dB: a little over half of a bar on the island.
        XCTAssertEqual(Audio.level(chunks[20].pcm), 0.524, accuracy: 0.03)
    }
}

final class CushionTests: XCTestCase {
    func testAVoiceOnTimeWaitsOnceAndNeverAgain() {
        var cushion = Cushion()
        XCTAssertEqual(cushion.arrived(empty: true, now: 0), 0.08)  // the first frame, and a frame's worth in hand
        for frame in 1...50 {  // every frame after it finds the one before still playing
            XCTAssertEqual(cushion.arrived(empty: false, now: Double(frame) * 0.08), 0)
        }
        XCTAssertEqual(cushion.wait, 0.08)
    }

    func testAVoiceThatRunsOutAndGoesOnWaitsLonger() {
        var cushion = Cushion()
        _ = cushion.arrived(empty: true, now: 0)
        cushion.emptied(now: 0.16)
        XCTAssertEqual(cushion.arrived(empty: true, now: 0.19), 0.12, accuracy: 1e-9)  // a frame came 30 ms late
        for late in 1...10 {  // and however bad the path, the wait stops short of a pause
            cushion.emptied(now: Double(late))
            _ = cushion.arrived(empty: true, now: Double(late) + 0.03)
        }
        XCTAssertEqual(cushion.wait, 0.32, accuracy: 1e-9)
    }

    func testAVoiceThatBeginsAgainIsNotLate() {
        var cushion = Cushion()
        _ = cushion.arrived(empty: true, now: 0)
        cushion.emptied(now: 1)
        XCTAssertEqual(cushion.arrived(empty: true, now: 4), 0.08)  // a new sentence, seconds after the last
        cushion.emptied(now: 5)
        cushion.cut()
        XCTAssertEqual(cushion.arrived(empty: true, now: 5.01), 0.08)  // spoken over, and speaking again
    }
}

final class HomeTests: XCTestCase {
    private func home(_ rows: [Message], status: Message = [:]) -> HomeModel {
        let home = HomeModel()
        home.permissions.microphone = true
        home.permissions.accessibility = true
        home.plugins = rows.map { PluginRow($0, status: status) }
        return home
    }

    private let talk: Message = ["id": "talk", "name": "talk", "kind": "feature", "state": "on",
                                 "needs": [["capability": "realtime", "from": "cesium", "could": ["cesium", "moss"]]]]
    private let cesium: Message = ["id": "cesium", "name": "cesium", "kind": "model", "state": "on", "provides": ["realtime"]]

    /// Home says the one thing that stands between its owner and a call, in the order it is dealt with.
    func testHomeSaysWhatIsMissing() {
        let ready = home([talk, cesium], status: ["cesium": ["ok": true]])
        XCTAssertNil(ready.missing)
        XCTAssertEqual(ready.row("cesium")?.light, .green)

        let down = home([talk, cesium], status: ["cesium": ["ok": false, "says": "No cesium server at 127.0.0.1:8000"]])
        XCTAssertEqual(down.missing, .notReady("cesium"))
        XCTAssertEqual(down.row("cesium")?.standing, "Not ready")

        var alone = talk
        alone["needs"] = [["capability": "realtime", "could": ["cesium"]]]
        alone["state"] = "waiting"
        XCTAssertEqual(home([alone]).missing, .model("talk"))
        XCTAssertEqual(home([alone]).row("talk")?.standing, "Needs a model")

        ready.permissions.microphone = false
        XCTAssertEqual(ready.missing, .permissions)  // before anything else: it cannot hear
        ready.trouble = "Node.js 22 or later is needed"
        XCTAssertEqual(ready.missing, .trouble("Node.js 22 or later is needed"))
    }

    func testARowIsAModelOrAFeatureByWhatItProvidesAndNeeds() {
        let rows = home([talk, cesium, ["id": "usage", "name": "usage", "kind": "other", "state": "on"]])
        XCTAssertEqual(rows.rows(.feature).map(\.id), ["talk"])
        XCTAssertEqual(rows.rows(.model).map(\.id), ["cesium"])
        XCTAssertEqual(rows.row("talk")?.needs.first?.could, ["cesium", "moss"])
        // The models of one company are one provider, with its key once; a model is found on its provider's page.
        let mosi = home([talk, ["id": "moss", "name": "moss", "kind": "model", "state": "on", "account": "mosi", "provider": "MOSI", "secrets": ["key": "b391"]],
                         ["id": "moss-vl", "name": "moss-vl", "kind": "model", "state": "off", "account": "mosi", "provider": "MOSI", "secrets": ["key": "b391"]]],
                        status: ["moss": ["ok": true]])
        XCTAssertEqual(mosi.providers.map(\.title), ["MOSI"])
        XCTAssertEqual(mosi.providers[0].secrets.map(\.id), ["key"])
        XCTAssertEqual([mosi.providers[0].standing, mosi.page(of: mosi.row("moss-vl")!)], ["Ready", "provider:mosi"])
        XCTAssertEqual(PluginRow.ability("realtime"), "Voice conversation")
        XCTAssertEqual(PluginRow.ability("something-new"), "Something New")
    }
}
