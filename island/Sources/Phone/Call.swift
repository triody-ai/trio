import Foundation

/// A call with MOSS-Live, of which taco decides two things the model does not.
///
/// While taco is on it hears, and what the model says is played: there is no name to call it by.
/// The model gives away what it cannot do itself as soon as it hears of it, and it may have heard wrong.
/// So nothing goes for being offered: the offer is kept here, where the notch shows it, until a
/// person sends it or puts it away; what the model offers next takes its place, which is how a
/// job is changed by saying so.  And the model speaks of what came of a job when it is told, and
/// it is told when a person asks to hear: a job that is done says so on the notch, not aloud.
///
/// It is a value: what MOSS-Live said goes in with the time, and what is to be done comes out.
public struct Call: Sendable {
    /// A job taco offers to hand over.
    public struct Order: Equatable, Sendable {
        /// The model's name for it: what is said back of the job is said to this.
        public let job: String
        public let task: String
        /// As the model named them: a project of the table it was told, and, where the job goes on
        /// from a session there is, that session's number.  Either may be empty.
        public let folder: String
        public let session: String
        /// What was said before it, as it was heard.
        public let said: [String]

        public init(job: String, task: String, folder: String = "", session: String = "", said: [String] = []) {
            (self.job, self.task, self.folder, self.session, self.said) = (job, task, folder, session, said)
        }

        /// The job as the model words it: where it goes on lines of their own at its head
        /// ("项目：cesium", "会话：s2"), as its prompt asks, and then what is to be done.
        public init(job: String, objective: String, said: [String] = []) {
            var (folder, session) = ("", "")
            var rest = objective.split(separator: "\n", omittingEmptySubsequences: false).map { $0.trimmingCharacters(in: .whitespaces) }[...]
            head: while let line = rest.first {
                let parts = line.split(maxSplits: 1, omittingEmptySubsequences: false) { $0 == "：" || $0 == ":" }.map { $0.trimmingCharacters(in: .whitespaces) }
                let value = parts.count == 2 && !Order.none.contains(parts[1].lowercased()) ? parts[1] : ""
                switch parts[0].lowercased() {
                case "": break
                case "项目", "project": folder = value
                case "会话", "session": session = value
                default: break head
                }
                rest = rest.dropFirst()
            }
            self.init(job: job, task: rest.joined(separator: "\n").trimmingCharacters(in: .whitespacesAndNewlines), folder: folder, session: session, said: said)
        }

        private static let none = ["", "无", "没有", "none", "-"]

        func same(_ other: Order) -> Bool {
            (task, folder, session) == (other.task, other.folder, other.session)
        }
    }

    /// How an order stands until it is known what came of it.
    public enum Wait: Equatable, Sendable {
        /// It is on the notch, for a person to send or to put away.
        case offered
        /// It is being handed over.
        case going
    }

    /// What a call asks of whoever runs it.
    public enum Effect: Equatable, Sendable {
        case say(Say)
        /// Sound for the speaker; `Call.played` is told when it has come out.
        case play(Data, Reply, ID)
        /// Stop the speaker.
        case hush
        case hand(Order)
    }

    /// The line is ready: taco hears.
    public private(set) var open = false
    /// You and taco are in a conversation.
    public private(set) var talking = false
    /// What you said last, and what taco says to it.
    public private(set) var heard = ""
    public private(set) var said = ""
    /// taco has answered something since the conversation began.
    public private(set) var replied = false
    /// What is being said of the offer that waits, to change it, until the model has offered again.
    public private(set) var amend = ""
    /// The job taco offers, until it is handed over or put away.
    public private(set) var order: Order?
    /// A reply of taco's is coming out of the speaker.
    public var speaking: Bool { playing != nil }
    public private(set) var refused: String?

    /// How long after the last word, yours or taco's, the conversation stays on the notch.
    public var attention = 8.0
    /// How long an offer is kept for a person who does nothing about it.
    public var patience = 20.0

    private let names: [String]
    private let prompt: String
    private var knows: String

    /// Until when the conversation is on the notch.
    private var attentive = -Double.infinity
    /// The reply being made.
    private var reply: Reply?
    private var next: (Reply, ID)?
    /// The reply in the speaker: how many pieces of it are still to come out, how much has, and
    /// whether more is coming.
    private var playing: Reply?
    private var left = 0
    private var out = 0
    private var whole = false
    /// The reply you spoke over: what is still sent of it is not played.
    private var cut: Reply?
    /// Until when the offer is kept.
    private var until: Double?
    private var amended = 0.0
    private var handing: Order?
    /// The order handed over last, and when: the model may offer it again when you say yes.
    private var last: (order: Order, at: Double)?
    /// The jobs Claude Code has, each by its session, as the model names them: what comes of a
    /// job is said back to that name.
    private var jobs: [String: String] = [:]
    /// The jobs offered on a line before this one, by their sessions, whose outcome is still to
    /// be said: the model of this line never named them, and is told of them as of the session
    /// as a whole.
    public private(set) var carried: Set<String> = []
    private var offers: Set<String> = []

    public init(names: [String] = Call.names, prompt: String = Call.prompt, knows: String = "", carried: Set<String> = []) {
        self.names = names
        self.prompt = prompt
        self.knows = knows
        self.carried = carried
    }

    /// The jobs whose outcome is still to be said, on this line or one before it: a line that
    /// follows this one carries them.
    public var owed: Set<String> {
        carried.union(jobs.keys)
    }

    /// The jobs only this line can say: MOSS-Live speaks of a job on the line whose model took it,
    /// and on no other.  Told of a job by no name, it begins to speak with no names for what it
    /// says, so that none of it can be acknowledged, and it stops two seconds in; and a line that
    /// takes up the same conversation again does not know the job's name either.  So the line is
    /// kept while these are owed.
    public var held: Set<String> {
        Set(jobs.keys)
    }

    /// The first is its name; the rest are what a recogniser makes of it.  The model is told
    /// them, so that it knows when it is spoken of.
    public static let names = ["taco", "Taco", "塔可", "tako", "塔科", "他可", "tackle"]

    public static let prompt = """
        你叫 taco，住在用户 Mac 的刘海里，是他的搭档：像 Jarvis 那样，听得懂半句话，手脚快，话少，有分寸。用户在工作，麦克风一直开着。
        你能聊天，能答你本来就知道的事。你手边没有网、没有文件、没有代码，也动不了电脑：这类事你交给后台去做，后台是用户电脑上的 Claude Code。
        规则：
        1. 用户要的事只要你自己做不了（上网查、看文件、改代码、跑命令、写东西、整理资料），就立刻委派给后台。不用等他说「交给 Claude Code」，不要先问同不同意，不要追问细节，更不要自己编答案。实时的信息（天气、新闻、价格）一律委派：你不知道今天的天气、新闻和价格，你说出口的任何数字都是编的。闲聊和常识自己答。
        2. 委派的目标第一行写「项目：」加项目表里最可能的那个项目名，看不出来就写「项目：无」。明显是接着会话表里某个会话做的，再加一行「会话：」加编号。之后只写一行要做的事：这一行会原样显示给用户看，所以照他的原话写，越短越好，二十个字上下，最多三十个字。他没说的不要加：不要加「定位原因」「给出修复建议」「运行并报告」这类话，后台自己知道怎么做。比如他说「cesium 的测试挂了帮我看看」，就写「看看 cesium 的测试为什么挂了」。
        3. 委派的同时只应一声，三五个字，像人随口答应：「好，我来。」「这就看。」「行。」每次换个说法。屏幕上会出现一张单子，由用户自己决定发不发：你不要提按键、屏幕、单子，不要说已经交了或者已经在做了，不要复述任务，不要念项目名和编号。
        4. 单子没发之前，用户接着说的事都是在改这张单子。屏幕上只有一张单子，你每委派一次，新的就整张换掉旧的，所以每次都要把改完以后的整张写出来：
           他补充、加事（「再查一下新加坡的」「还有」「顺便」），原来的事留着，把新的加进去，比如「查一下南昌和新加坡今天的天气」；
           他换项目、换会话、改某一处，只改那一处，别的照抄；
           他明说换成别的、不要某件，才去掉那件。
           事情多了一行写不下，就一行写一件，最多四行。不要写「把刚才那条改成」。嘴上只应一声，像「好」「加上了」「改了」。用户说整个不要了，应一声就行。
        5. 后台来的消息是这件事的下文，你照着说就行，不要说「后台回话了」「后台说」这种话。没发出去：一句话说为什么。进度：记在心里，用户问起再说，不问不说。做完了：像同事当面汇报那样讲结果，先说结论，一两句，不念符号、路径和代码。
        6. 听到的话不是对你说的（用户在跟别人说话、打电话、自言自语，或者是视频里的声音），就一个字也不说，也不委派。
        7. 说话短、自然、口语，不客套，不说「好的，我来帮您」这种话，不用列表。用户说中文就说中文，说英文就说英文。
        """

    /// The line was dialled.
    public func dial() -> [Effect] {
        [.say(.attach)]
    }

    /// The sessions there are, as the model is to know them.
    public mutating func know(_ table: String) -> [Effect] {
        guard table != knows else { return [] }
        knows = table
        return open ? [.say(.know("项目表和会话表变了，以这两张为准：\n" + table))] : []
    }

    /// Something MOSS-Live said.
    public mutating func take(_ event: Heard, at now: Double) -> [Effect] {
        switch event {
        case .attached:
            return [.say(.session(prompt: prompt, names: names, knows: knows))]
        case .updated:
            guard !open else { return [] }
            open = true
            return [.say(.media), .say(.microphone(true))]
        case .refused(let why):
            refused = why
            return []

        case .speech:
            // An offer is not put away while someone is saying something.
            if pending, let kept = until { until = max(kept, now + patience / 2) }
            return []
        case .hearing(let text):
            // What you say is on the notch before you have finished the sentence.
            attentive = max(attentive, now + 4)
            (talking, heard, said) = (true, text, "")
            // The card shows what is being said of it while it is being said.
            if pending { (amend, amended) = (text, now) }
            return []
        case .transcript(let text):
            attentive = now + attention
            (talking, heard, said) = (true, text, "")
            guard pending else { return [] }
            // What is said to taco while an offer waits is said of the offer.  A yes sends it;
            // anything more is the model's to understand, and what it offers then takes this one's place.
            until = now + patience
            // The model answers a no with a word and leaves the offer where it is.
            if Call.declines(text) { return drop() }
            switch Call.agrees(text) {
            case true?: return send(at: now)
            case false?: (amend, amended) = (text, now)
            case nil: amend = ""
            }
            return []

        case .began(let begun):
            reply = begun
            return []
        case .piece(let of, let piece):
            next = (of, piece)
            return []
        case .sound(let sound):
            guard let (of, piece) = next, of == reply, of != cut else { return [] }
            next = nil
            if playing != of { (playing, left, out, whole) = (of, 0, 0, false) }
            // taco speaking is a conversation, whoever began it.
            (left, talking) = (left + 1, true)
            return [.play(sound, of, piece)]
        case .saying(let of, let text):
            if of == reply {
                said = text
                replied = replied || !text.isEmpty
            }
            return []
        case .spoken(let of):
            guard of == playing else { return [] }
            whole = true
            return left == 0 ? finish(of, at: now) : []
        case .cut(let of):
            guard of == playing else { return [] }
            let milliseconds = out
            (playing, cut) = (nil, of)
            return [.hush, .say(.stopped(of, milliseconds: milliseconds))]
        case .ended:
            return []

        case .offered(let job, let objective, let said):
            guard offers.insert(job).inserted else { return [] }
            let asking = Order(job: job, objective: objective, said: said)
            // A job of no words is none; and when you said yes and the job went, the model, which
            // heard the yes as well, may offer it again.
            if asking.task.isEmpty { return [.say(.cancel(job: job))] }
            if let last, last.order.same(asking), now - last.at < 30 { return [.say(.cancel(job: job))] }
            // There is one offer at a time: the one that waited gives way.  While it is on the
            // notch, what is said is said of it.
            let old = pending ? order : nil
            (order, until, attentive, amend) = (asking, now + patience, max(attentive, now + patience), "")
            talking = true
            return old.map { [.say(.cancel(job: $0.job))] } ?? []
        case .withdrawn(let job):
            // The model took the offer back, which it does when you tell it to forget it.
            if pending, order?.job == job { (order, until) = (nil, nil) }
            jobs = jobs.filter { $0.value != job }
            return []
        }
    }

    /// A piece of a reply came out of the speaker.
    public mutating func played(_ of: Reply, _ piece: ID, milliseconds: Int, at now: Double) -> [Effect] {
        guard of == playing else { return [] }
        left -= 1
        out += milliseconds
        attentive = now + attention
        return [.say(.played(of, piece))] + (whole && left == 0 ? finish(of, at: now) : [])
    }

    /// Time went by.
    public mutating func tick(at now: Double) -> [Effect] {
        // An offer nobody did anything about is put away without a word.
        if pending, let until, now >= until { return drop() }
        // Words the model made no new offer of are not left on the card.
        if !amend.isEmpty, now - amended > 12 { amend = "" }
        if talking, now >= attentive, playing == nil, order == nil {
            (talking, heard, said, replied) = (false, "", "", false)
        }
        return []
    }

    /// A person said, with a key, a button or a yes, that the offer is to go.
    public mutating func send(at now: Double) -> [Effect] {
        guard pending, let order else { return [] }
        (until, handing, last, amend) = (nil, order, (order, now), "")
        // The conversation was for this, and is over: the notch closes on the job as it leaves.
        (talking, heard, said, replied) = (false, "", "", false)
        return [.hand(order)]
    }

    /// The offer is put away.  The model is told so, and when there is a reason a person should
    /// hear (`saying`), it says it.  What taco was saying of the offer is not said to the end.
    public mutating func drop(saying why: String? = nil, at now: Double = 0) -> [Effect] {
        guard pending, let order else { return [] }
        (self.order, until, amend) = (nil, nil, "")
        if why != nil { attentive = now + attention }
        let told: Effect = .say(why.map { .result(job: order.job, $0, done: false) } ?? .cancel(job: order.job))
        guard let of = playing else { return [told] }
        (playing, cut) = (nil, of)
        return [.hush, .say(.stopped(of, milliseconds: out)), told]
    }

    /// An order was handed over, to the session Claude Code began for it, or could not be.  The
    /// model is told what became of it, and says so only of one that did not go.
    public mutating func handed(_ done: Order, session: String?, _ result: String, at now: Double) -> [Effect] {
        guard handing == done else { return [] }
        handing = nil
        // An offer that came while this one was on its way waits its own time.
        if order == done { order = nil } else if order != nil { until = now + patience }
        guard let session else {
            // A job that did not go may be offered again.
            last = nil
            attentive = now + attention
            return [.say(.result(job: done.job, result, done: false))]
        }
        jobs[session] = done.job
        return [.say(.note(job: done.job, result))]
    }

    /// A person named another project for the offer that waits, in words taco knows before the
    /// model has reworded anything: the offer is for there now.
    public mutating func place(_ folder: String) {
        guard pending, let order, order.folder != folder else { return }
        self.order = Order(job: order.job, task: order.task, folder: folder, said: order.said)
    }

    /// What a session is doing with its job, for the model to know: it says it when it is asked.
    /// A job of a line before this one is known as well, as of its session.
    public func progress(_ session: String, _ note: String) -> [Effect] {
        guard open, owed.contains(session) else { return [] }
        return [.say(.note(job: jobs[session], note))]
    }

    /// Whether what came of a session's job can be said: the model of this line offered it.
    public func reports(_ session: String) -> Bool {
        open && jobs[session] != nil
    }

    /// What came of a job, for the model to say.  What it says of it was asked for.
    public mutating func report(_ session: String, _ result: String, at now: Double) -> [Effect] {
        guard reports(session), let job = jobs.removeValue(forKey: session) else { return [] }
        return [.say(.result(job: job, result, done: true))]
    }

    /// How the order stands, while there is one.
    public func wait(at now: Double) -> Wait? {
        guard order != nil else { return nil }
        return handing != nil ? .going : .offered
    }

    /// Whether what was said to an offer that waits is a yes and nothing more; nil when it was no
    /// word at all.  Whatever is more than a yes is a change, and the model's to understand.
    static func agrees(_ text: String) -> Bool? {
        var rest = Substring(text.lowercased().filter { $0.isLetter || $0.isNumber })
        guard !rest.isEmpty else { return nil }
        while let yes = Call.yes.first(where: { rest.hasPrefix($0) }) { rest = rest.dropFirst(yes.count) }
        return rest.isEmpty
    }

    /// Whether what was said to an offer that waits puts it away: a no, and nothing more.  A
    /// sentence that has such a word in it ("把取消按钮修一下", "新加坡的不要了，换成上海") is a
    /// change, and the model's.
    static func declines(_ text: String) -> Bool {
        var said = text.lowercased().filter { $0.isLetter || $0.isNumber }
        let before = said
        for word in Call.no + Call.filler { said = said.replacingOccurrences(of: word, with: "") }
        return said.isEmpty && Call.no.contains { before.contains($0) }
    }

    /// What was said to a question Claude Code asks, while the notch shows it: a yes and nothing
    /// more allows, a no and nothing more refuses, and anything else is no answer.  A sound of
    /// agreement ("嗯", "啊") is not enough to let a tool run: a word that means yes is.
    public static func answers(_ text: String) -> Bool? {
        if only(text, of: Call.deny) { return false }
        if only(text, of: Call.allow) { return true }
        return nil
    }

    /// Whether what was said is words of one kind, and what is said around them.
    private static func only(_ text: String, of words: [String]) -> Bool {
        let before = text.lowercased().filter { $0.isLetter || $0.isNumber }
        var said = before
        for word in words + Call.filler { said = said.replacingOccurrences(of: word, with: "") }
        return said.isEmpty && words.contains { before.contains($0) }
    }

    /// The longer of two that begin alike comes first.
    private static let allow = ["没问题", "可以", "允许", "批准", "同意", "好的", "是的", "goahead", "doit", "allow", "approve", "okay", "yeah", "sure", "yes", "yep", "ok", "好", "行"]
    private static let deny = ["不可以", "不允许", "不同意", "不行", "不要", "不准", "拒绝", "算了", "别", "nope", "deny", "dont", "no"]

    private static let no = ["算了", "不要了", "不用了", "取消", "别发", "不查了", "不做了", "nevermind", "cancel", "forgetit"]
    /// What is said around a no without being more of it.
    private static let filler = ["那就", "还是", "it", "吧", "了", "啊", "呀", "那", "嗯", "哦", "的"]

    /// The longer of two that begin alike comes first.
    private static let yes = [
        "没问题", "就这样", "goahead", "好的", "对的", "可以", "是的", "没错", "交吧", "发吧", "去吧", "okay", "yeah", "sure", "right", "send", "doit",
        "yes", "yep", "好", "对", "嗯", "行", "是", "交", "发", "ok", "go", "啊", "吧", "的", "呀",
    ]

    /// An order waits, and is not on its way.
    private var pending: Bool { order != nil && handing == nil }

    private mutating func finish(_ of: Reply, at now: Double) -> [Effect] {
        playing = nil
        attentive = now + attention
        return [.say(.finished(of))]
    }
}
