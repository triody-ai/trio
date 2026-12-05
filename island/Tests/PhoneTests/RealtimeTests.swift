import Foundation
import Testing

@testable import Phone

private func event(_ object: [String: Any]) -> String {
    Realtime.Wire.json(object)
}

private func object(_ text: String) -> [String: Any] {
    (try? JSONSerialization.jsonObject(with: Data(text.utf8)) as? [String: Any]) ?? [:]
}

private let cesium = Realtime.Server.cesium(URL(string: "http://gpu.local:8000")!)
private let openai = Realtime.Server.openai(key: "sk-test")

private let created = event([
    "type": "session.created",
    "session": [
        "input_audio": ["rate": 16000, "frame": 1600], "output_audio": ["rate": 24000], "tools": [["name": "delegate"]],
        "capabilities": ["auto_tool_reply_generation": true],
    ],
])

/// A line that is open: the server said what it is, and the call was picked up.
private func open() -> Realtime.Wire {
    var wire = Realtime.Wire(cesium)
    _ = wire.take(created)
    _ = wire.say(.session(prompt: "", names: [], knows: ""))
    _ = wire.take(event(["type": "session.updated", "session": ["id": "7", "voice": "HT_ref_audio"]]))
    return wire
}

private func sound(_ samples: Int) -> String {
    event(["type": "response.output_audio.delta", "delta": Data(count: 2 * samples).base64EncodedString()])
}

@Suite struct ReadingCesium {
    @Test func theLineOpensAsMossLiveDoes() {
        var wire = Realtime.Wire(cesium)
        #expect(wire.take(created).0 == [.attached])
        let asked = wire.say(.session(prompt: "你叫 taco", names: ["taco"], knows: "项目表"))
        #expect(asked.count == 1 && object(asked[0])["type"] as? String == "session.update")
        #expect(wire.take(event(["type": "session.updated", "session": ["id": "7"]])).0 == [.updated])
        // Later ones say where the call stands on the server's clock, and are none of taco's.
        #expect(wire.take(event(["type": "session.updated", "session": ["audio_start_ms": -40]])).0 == [])
    }

    @Test func aReplyRunsFromItsFirstWordsToWhereTheServerSaysItsSoundIsDone() {
        var wire = open()
        let first = Reply(run: .text("7"), turn: .number(1))
        #expect(wire.take(event(["type": "response.output_audio_transcript.delta", "delta": "好，"])).0 == [.began(first), .saying(first, "好，")])
        #expect(wire.take(event(["type": "response.output_audio_transcript.delta", "delta": "这就看。"])).0 == [.saying(first, "好，这就看。")])
        let (heard, _) = wire.take(sound(24000))
        #expect(heard.count == 2 && heard[0] == .piece(first, .number(1)))
        if case .sound(let pcm) = heard[1] { #expect(pcm.count == 2 * 24000) } else { Issue.record("no sound") }
        #expect(wire.take(event(["type": "response.output_audio.done"])).0 == [.spoken(first), .ended(first)])
        // The next sound is another reply.
        let second = Reply(run: .text("7"), turn: .number(2))
        #expect(wire.take(sound(2400)).0.first == .began(second))
    }

    @Test func soundAtAnotherRateIsPlayedAtTacos() {
        var wire = Realtime.Wire(cesium)
        _ = wire.take(event(["type": "session.created", "session": ["input_audio": ["rate": 24000, "frame": 1920], "output_audio": ["rate": 48000]]]))
        _ = wire.take(event(["type": "session.updated", "session": ["id": "1"]]))
        let heard = wire.take(sound(4800)).0
        guard case .sound(let pcm)? = heard.last else { Issue.record("no sound"); return }
        #expect(pcm.count == 2 * 2400)
        // And the microphone, 20 ms at 16 kHz, goes at the rate the server hears.
        let sent = object(wire.send(Data(count: 640)) ?? "")
        #expect(sent["type"] as? String == "input_audio_buffer.append")
        #expect(Data(base64Encoded: sent["audio"] as? String ?? "")?.count == 2 * 480)
    }

    @Test func nothingIsSentBeforeTheCallIsPickedUp() {
        var wire = Realtime.Wire(cesium)
        _ = wire.take(created)
        #expect(wire.send(Data(count: 640)) == nil)
        #expect(open().send(Data(count: 640)) != nil)
    }

    @Test func aTaskTheModelHandsOffIsOfferedWithWhatWasSaidBeforeIt() {
        var wire = open()
        #expect(wire.words("帮我查一下", said: false) == [.speech, .hearing("帮我查一下")])
        #expect(wire.words("帮我查一下南昌", said: false) == [.hearing("帮我查一下南昌")])
        #expect(wire.words("帮我查一下南昌今天的天气。", said: true) == [.transcript("帮我查一下南昌今天的天气。")])
        #expect(wire.words("", said: true) == [])
        let call: [String: Any] = ["type": "function_call", "name": "delegate", "call_id": "call_7_1", "arguments": #"{"task": "查南昌今天的天气"}"#]
        #expect(wire.take(event(["type": "response.output_item.done", "item": call])).0 == [.offered(job: "call_7_1", objective: "查南昌今天的天气", said: ["帮我查一下南昌今天的天气。"])])
        // A function the model does not hand jobs off by is none of taco's.
        let other: [String: Any] = ["type": "function_call", "name": "weather", "call_id": "c", "arguments": "{}"]
        #expect(wire.take(event(["type": "response.output_item.done", "item": other])).0 == [])
    }

    @Test func whatIsAskedWhileAJobWaitsIsOneMoreLineOfIt() {
        var wire = open()
        func offer(_ id: String, _ task: String) -> [Heard] {
            let arguments = String(decoding: try! JSONSerialization.data(withJSONObject: ["task": task]), as: UTF8.self)
            let call: [String: Any] = ["type": "function_call", "name": "delegate", "call_id": id, "arguments": arguments]
            return wire.take(event(["type": "response.output_item.done", "item": call])).0
        }
        _ = wire.words("帮我查一下南昌今天的天气。", said: true)
        #expect(offer("c1", "查询南昌今日天气") == [.offered(job: "c1", objective: "查询南昌今日天气", said: ["帮我查一下南昌今天的天气。"])])
        _ = wire.words("再查一下新加坡的吧。", said: true)
        #expect(offer("c2", "查询新加坡今日天气") == [.offered(job: "c2", objective: "查询南昌今日天气\n查询新加坡今日天气", said: ["帮我查一下南昌今天的天气。", "再查一下新加坡的吧。"])])
        // The card that was replaced is put away by its old name, which leaves the job as it is.
        #expect(wire.say(.cancel(job: "c1")) == [])
        #expect(wire.card.count == 2)
        // Once the job goes, what is asked next is a job of its own.
        _ = wire.say(.note(job: "c2", "Claude Code has it"))
        _ = wire.words("顺便看看明天。", said: true)
        #expect(offer("c3", "查询明天天气") == [.offered(job: "c3", objective: "查询明天天气", said: ["帮我查一下南昌今天的天气。", "再查一下新加坡的吧。", "顺便看看明天。"])])
        // And once it is put away.
        _ = wire.say(.cancel(job: "c3"))
        #expect(offer("c4", "查询后天天气").first == .offered(job: "c4", objective: "查询后天天气", said: ["帮我查一下南昌今天的天气。", "再查一下新加坡的吧。", "顺便看看明天。"]))
    }

    @Test func whatCameOfAJobIsItsFunctionsOutput() {
        var wire = open()
        // cesium's model speaks of it unasked: no response is asked for.
        let told = wire.say(.result(job: "call_7_1", "南昌今天多云。十八到二十四度。", done: true))
        #expect(told.count == 1)
        let item = object(told[0])["item"] as? [String: Any] ?? [:]
        #expect(object(told[0])["type"] as? String == "conversation.item.create")
        #expect(item["type"] as? String == "function_call_output" && item["call_id"] as? String == "call_7_1")
        #expect(item["output"] as? String == "南昌今天多云。十八到二十四度。")
    }

    @Test func aResultTooLongToBeToldAtOnceIsToldAgainByItsEnd() {
        var wire = open()
        let long = (1...8).map { "第\($0)句。" }.joined()
        let first = object(wire.say(.result(job: "j", long, done: true))[0])
        let id = first["event_id"] as? String ?? ""
        let refused = event(["type": "error", "error": ["code": "invalid_event", "message": "a result is at most 254 tokens", "event_id": id]])
        let (heard, again) = wire.take(refused)
        #expect(heard == [] && again.count == 1)
        let shorter = object(again[0])
        #expect((shorter["item"] as? [String: Any])?["output"] as? String == "第5句。第6句。第7句。第8句。")
        // A sentence the server still will not take is not cut into words.
        let one = object(wire.say(.result(job: "j", "一句。", done: true))[0])["event_id"] as? String ?? ""
        #expect(wire.take(event(["type": "error", "error": ["code": "invalid_event", "event_id": one]])) .1 == [])
        // An error of another event is the line's.
        #expect(wire.take(event(["type": "error", "error": ["code": "sessions", "message": "full"]])).0 == [.refused("full")])
    }

    @Test func whatTheModelIsNotToSpeakOfIsNotToldIt() {
        var wire = open()
        for say in [Say.note(job: "j", "Claude Code 开始做了"), .know("项目表"), .cancel(job: "j"), .attach, .media, .microphone(true), .finished(Reply(run: .text("7"), turn: .number(1))),
            .stopped(Reply(run: .text("7"), turn: .number(1)), milliseconds: 300),
        ] {
            #expect(wire.say(say) == [], "\(say)")
        }
    }

    @Test func aResultIsCutAtItsSentences() {
        #expect(Realtime.Wire.sentences("好了。全部通过！还有问题吗？") == ["好了。", "全部通过！", "还有问题吗？"])
        #expect(Realtime.Wire.sentences("Done. 3.5 s faster\nOK") == ["Done.", " 3.5 s faster\n", "OK"])
    }
}

@Suite struct Dialling {
    @Test func aFarEndIsDialledByWhatWasKeptForIt() {
        #expect(Far(.cesium, "http://gpu.local:8000") == .cesium(URL(string: "http://gpu.local:8000")!))
        #expect(Far(.cesium, "  wss://voice.example.com  ") == .cesium(URL(string: "wss://voice.example.com")!))
        #expect(Far(.cesium, "gpu.local:8000") == nil && Far(.cesium, "http:/nohost") == nil)
        #expect(Far(.moss, "sk-0123456789abcd") == .moss(key: "sk-0123456789abcd"))
        #expect(Far(.openai, "sk-proj-0123") == .openai(key: "sk-proj-0123"))
        #expect(Far(.openai, "  ") == nil)
        #expect(Far(.moss, "sk-0123456789abcd")?.shown == "\u{2022}\u{2022}\u{2022}\u{2022}abcd")
        #expect(Far(.cesium, "http://gpu.local:8000")?.shown == "gpu.local:8000")
        #expect(Far.moss(key: "k").paid && !Far.openai(key: "k").paid && !Far.cesium(URL(string: "http://h")!).paid)
    }

    @Test func aServersAddressIsItsRealtimeLine() {
        #expect(Realtime.Server.cesium(URL(string: "http://gpu.local:8000")!).route.absoluteString == "ws://gpu.local:8000/v1/realtime")
        #expect(Realtime.Server.cesium(URL(string: "https://voice.example.com/")!).route.absoluteString == "wss://voice.example.com/v1/realtime")
        #expect(Realtime.Server.cesium(URL(string: "ws://h:1/v1/realtime")!).route.absoluteString == "ws://h:1/v1/realtime")
        #expect(Realtime.Server.cesium(URL(string: "http://h:1")!).request.value(forHTTPHeaderField: "Authorization") == nil)
        let request = openai.request
        #expect(request.url?.absoluteString == "wss://api.openai.com/v1/realtime?model=gpt-realtime")
        #expect(request.value(forHTTPHeaderField: "Authorization") == "Bearer sk-test")
    }
}

/// A line to OpenAI: the model is taco's, it says what it heard, and it is asked to answer.
@Suite struct ReadingOpenAI {
    private func open() -> Realtime.Wire {
        var wire = Realtime.Wire(openai)
        _ = wire.take(event(["type": "session.created", "session": ["id": "sess_1", "type": "realtime"]]))
        _ = wire.say(.session(prompt: "你叫 taco", names: ["taco", "塔可"], knows: "项目表：cesium"))
        _ = wire.take(event(["type": "session.updated", "session": ["id": "sess_1"]]))
        return wire
    }

    @Test func theModelIsToldWhoItIsAndWhatItHandsOffBy() {
        var wire = Realtime.Wire(openai)
        #expect(wire.take(event(["type": "session.created", "session": ["id": "sess_1"]])).0 == [.attached])
        let update = object(wire.say(.session(prompt: "你叫 taco", names: ["taco", "塔可"], knows: "项目表：cesium"))[0])
        let session = update["session"] as? [String: Any] ?? [:]
        let instructions = session["instructions"] as? String ?? ""
        #expect(instructions.hasPrefix("你叫 taco") && instructions.contains("塔可") && instructions.hasSuffix("项目表：cesium"))
        #expect(((session["tools"] as? [[String: Any]])?.first?["name"] as? String) == "delegate")
        let audio = session["audio"] as? [String: Any] ?? [:]
        #expect(((audio["input"] as? [String: Any])?["transcription"] as? [String: Any])?["model"] as? String == "gpt-4o-mini-transcribe")
        // The microphone goes at 24 kHz.
        _ = wire.take(event(["type": "session.updated", "session": ["id": "sess_1"]]))
        #expect(Data(base64Encoded: object(wire.send(Data(count: 640)) ?? "")["audio"] as? String ?? "")?.count == 2 * 480)
    }

    @Test func whatYouSayIsWhatTheServerHeard() {
        var wire = open()
        #expect(wire.take(event(["type": "input_audio_buffer.speech_started"])).0 == [.speech])
        #expect(wire.take(event(["type": "conversation.item.input_audio_transcription.delta", "delta": "帮我查"])).0 == [.hearing("帮我查")])
        #expect(wire.take(event(["type": "conversation.item.input_audio_transcription.delta", "delta": "一下天气"])).0 == [.hearing("帮我查一下天气")])
        #expect(wire.take(event(["type": "conversation.item.input_audio_transcription.completed", "transcript": "帮我查一下天气。"])).0 == [.transcript("帮我查一下天气。")])
        #expect(wire.take(event(["type": "input_audio_buffer.speech_started"])).0 == [.speech])
    }

    @Test func speakingOverAReplyCutsItAndWhatWasHeardOfItIsKept() {
        var wire = open()
        let reply = Reply(run: .text("sess_1"), turn: .number(1))
        _ = wire.take(event(["type": "response.output_audio.delta", "item_id": "item_9", "delta": Data(count: 4800).base64EncodedString()]))
        #expect(wire.take(event(["type": "input_audio_buffer.speech_started"])).0 == [.speech, .cut(reply), .ended(reply)])
        let truncate = object(wire.say(.stopped(reply, milliseconds: 640))[0])
        #expect(truncate["type"] as? String == "conversation.item.truncate" && truncate["item_id"] as? String == "item_9" && truncate["audio_end_ms"] as? Int == 640)
    }

    @Test func eachJobItHandsOffIsTheWholeCard() {
        var wire = open()
        func offer(_ id: String, _ task: String) -> [Heard] {
            let arguments = String(decoding: try! JSONSerialization.data(withJSONObject: ["task": task]), as: UTF8.self)
            let call: [String: Any] = ["type": "function_call", "name": "delegate", "call_id": id, "arguments": arguments]
            return wire.take(event(["type": "response.output_item.done", "item": call])).0
        }
        _ = wire.take(event(["type": "conversation.item.input_audio_transcription.completed", "transcript": "查一下南昌的天气。"]))
        #expect(offer("c1", "项目：无\n查南昌今天的天气") == [.offered(job: "c1", objective: "项目：无\n查南昌今天的天气", said: ["查一下南昌的天气。"])])
        _ = wire.take(event(["type": "conversation.item.input_audio_transcription.completed", "transcript": "再加上新加坡。"]))
        #expect(offer("c2", "项目：无\n查南昌和新加坡今天的天气").first == .offered(job: "c2", objective: "项目：无\n查南昌和新加坡今天的天气", said: ["查一下南昌的天气。", "再加上新加坡。"]))
    }

    @Test func whatHappensToAJobIsToldAndWhatCameOfItAnswered() {
        var wire = open()
        let note = object(wire.say(.note(job: "c1", "Claude Code 开始做了"))[0])
        #expect(note["type"] as? String == "conversation.item.create" && (note["item"] as? [String: Any])?["role"] as? String == "system")
        #expect(wire.say(.know("项目表变了")).count == 1 && wire.say(.cancel(job: "c1")).count == 1)
        let told = wire.say(.result(job: "c1", "南昌今天多云。", done: true))
        #expect(told.count == 2 && object(told[1])["type"] as? String == "response.create")
        #expect((object(told[0])["item"] as? [String: Any])?["call_id"] as? String == "c1")
        // A job of an earlier line is no function of this one's: it is told as news.
        let news = object(wire.say(.result(job: nil, "测试都过了。", done: true))[0])
        #expect((news["item"] as? [String: Any])?["type"] as? String == "message")
    }

    @Test func aKeyItDoesNotTakeIsARefusal() {
        var wire = open()
        #expect(wire.take(event(["type": "error", "error": ["code": "invalid_api_key", "message": "bad key"]])).0 == [.refused("bad key")])
        #expect(wire.refusal == .key)
    }
}

/// The whole of a job on a cesium line, as `Call` reads it: offered, sent, and what came of it said.
@Suite struct JobsOnCesium {
    @Test func aJobGoesAndWhatCameOfItIsToldToTheFunctionItWasAskedBy() {
        var wire = open()
        var call = Call()
        var sent: [String] = []
        func feed(_ heard: [Heard], at now: Double) {
            for h in heard {
                for effect in call.take(h, at: now) {
                    if case .say(let say) = effect { sent += wire.say(say) }
                }
            }
        }
        feed([.attached, .updated], at: 0)
        feed(wire.words("帮我查一下南昌今天的天气。", said: true), at: 1)
        let item: [String: Any] = ["type": "function_call", "name": "delegate", "call_id": "call_7_1", "arguments": #"{"task": "查一下南昌今天的天气"}"#]
        feed(wire.take(event(["type": "response.output_item.done", "item": item])).0, at: 2)
        #expect(call.order?.task == "查一下南昌今天的天气" && call.order?.said == ["帮我查一下南昌今天的天气。"])
        let effects = call.send(at: 3)
        guard case .hand(let order)? = effects.first else { Issue.record("nothing handed"); return }
        for effect in call.handed(order, session: "s1", "Claude Code has it", at: 4) {
            if case .say(let say) = effect { sent += wire.say(say) }
        }
        #expect(sent.allSatisfy { object($0)["type"] as? String == "session.update" })
        for effect in call.report("s1", "南昌今天多云，十八到二十四度。", at: 60) {
            if case .say(let say) = effect { sent += wire.say(say) }
        }
        let told = object(sent.last ?? "")
        #expect((told["item"] as? [String: Any])?["call_id"] as? String == "call_7_1")
    }
}
