"""The room: the other sessions a server holds while you use it, opened by the playground and timed as they run.

A server's claim is not that one session is fast but that many are on time at once.  The room is that claim
made visible: the page sets `want` seats and starts the room, the playground fills them with sessions against
the server, over the same API as the page's own, and says ten times a second how each is doing.

There is one kind of thing here, a session, and one thing it does, report a position: when a piece of what the
model makes arrived, and (where what it makes has a clock) how long after it was due.

    kind     a session is            a position is       its delay is
    call     a call, full duplex     a frame of voice    how long after the microphone gave its own frame it came
    speech   words to be said        a piece of audio    how long its listener had nothing to play before it came
    chat     a question              a token             none: text has no clock

The room measures delays and passes no verdict: what delay is late is the reader's to say (the page has a
control for it), so the delays of the last `LATELY` seconds are kept, counted in bins of `BIN` seconds.

The reading of a call is the benchmark's (`cesium bench personaplex`): frame k of the model's voice is due when
the microphone has given its frame k.  A call's first frames are not read: it is ringing (the model reads its
system prompt) until a frame comes within a frame of when it was due, or for `RING` seconds at most, after
which every frame counts.
"""

from __future__ import annotations

import asyncio
import base64
import gc
import json
import random
import time
from collections import deque
from dataclasses import dataclass, field

import httpx
import websockets

RATE, FRAME = 24000, 1920  # a call's audio: PCM16 mono at 24 kHz, 80 ms a frame
PERIOD = FRAME / RATE
RING = 20.0  # a call that has had no frame in time for this long is read anyway: a server that cannot keep up shows
LATELY = 30  # seconds the readings cover: the room as it is, not as it was while it filled
BIN, BINS = 0.001, 1000  # delays are counted in bins of 1 ms, to a second; the last bin is everything beyond
FADE = 0.25  # seconds in which a session that makes nothing fades to half
MOST = 256
ARRIVE = 5.0  # groups that come to a room being filled, a second

ROLES = [
    "You are a wise and friendly teacher. Answer questions or provide advice in a clear and engaging way.",
    "You work for a small bookshop and are answering its phone. Be warm, brief and helpful.",
    "You are a patient guide on a mountain trail, talking with a hiker about the day ahead.",
    "You are a calm travel agent helping a caller plan a week by the sea.",
]
QUESTIONS = [
    "Why is the sky blue? Answer in a short paragraph.",
    "Tell me a short story about a lighthouse keeper.",
    "Explain how a clock keeps time, simply.",
    "What makes bread rise? A few sentences.",
    "Describe a walk through a forest after rain.",
    "How does a sailboat sail against the wind?",
    "Give me three ideas for a quiet weekend.",
    "What is a page table? Explain it to a curious child.",
]
SAYINGS = [
    "The lighthouse keeper found a bottle on the rocks, and in it a letter with his own name.",
    "Every morning the baker opens the door before the street is awake.",
    "A clock is a promise that the next second will come when it should.",
    "She walked the whole length of the pier and did not once look back.",
]


class Lately:
    """Counts, bin by bin, of the last `seconds`.  The total is kept as counts come and as seconds leave, so
    reading it costs the same whatever was counted: a room read ten times a second by every page that watches
    must not be late with a microphone for having been read."""

    def __init__(self, bins: int, seconds: int = LATELY):
        self.total = [0] * bins
        self.seconds = seconds
        self.by: deque = deque()  # (second, {bin: count}), oldest first
        self.since = 0.0  # when the first of what is counted came

    def add(self, now: float, i: int, n: float = 1) -> None:
        self.leave(now)
        if not self.by:
            self.since = now
        if not self.by or self.by[-1][0] != int(now):
            self.by.append((int(now), {}))
        i = min(len(self.total) - 1, max(0, i))
        second = self.by[-1][1]
        second[i] = second.get(i, 0) + n
        self.total[i] += n

    def leave(self, now: float) -> None:
        while self.by and self.by[0][0] <= int(now) - self.seconds:
            for i, n in self.by.popleft()[1].items():
                self.total[i] -= n

    def clear(self) -> None:
        self.by.clear()
        self.total = [0] * len(self.total)

    def quantile(self, q: float) -> int | None:
        """The bin under which `q` of what was counted falls."""
        all_ = sum(self.total)
        if not all_:
            return None
        under = 0
        for i, n in enumerate(self.total):
            under += n
            if under >= q * all_:
                return i
        return len(self.total) - 1

    def span(self, now: float) -> float:
        """Seconds the counts cover."""
        return min(float(self.seconds), now - self.since) if self.by else 0.0


def _quiet() -> list[str]:
    """A second of a quiet room, a message a frame.  Made once: making it takes tens of milliseconds, and a
    call that made its own as it came in would hold up every call already on the line by that much."""
    noise = random.Random(0)
    return [
        json.dumps(
            {
                "type": "input_audio_buffer.append",
                "audio": base64.b64encode(
                    b"".join(noise.randrange(-64, 64).to_bytes(2, "little", signed=True) for _ in range(FRAME))
                ).decode(),
            }
        )
        for _ in range(12)
    ]


QUIET = _quiet()


def kind_of(pipelines: list[str]) -> str | None:
    """What a session of the room is, for what a server makes (`/v1/models`); None: it has no room."""
    if "realtime" in pipelines:
        return "call"
    if "speech" in pipelines:
        return "speech"
    if "text" in pipelines or "omni" in pipelines:
        return "chat"
    return None


def loudness(pcm: bytes) -> float:
    """How loud a piece of PCM16 is, 0 to 1: its peak, read from a sample in thirty-two."""
    if len(pcm) < 2:
        return 0.0
    samples = memoryview(pcm[: len(pcm) & ~1]).cast("h")
    return min(1.0, max(map(abs, samples[::32])) / 12000)


@dataclass
class Session:
    id: int
    state: str = "waiting"  # waiting (nobody sits here yet), opening, live, refused
    level: float = 0.0  # how much it was making when it last made anything, 0 to 1: what the page draws
    at: float = 0.0  # when that was: the level fades from there
    worst: float = 0.0  # its longest delay of about the last second
    worst_at: float = 0.0
    note: str = ""


def bearer(api_key: str | None) -> dict:
    """What a server that asks for a key is asked with."""
    return {"Authorization": f"Bearer {api_key}"} if api_key else {}


@dataclass
class Room:
    api_base: str
    api_key: str | None = None  # the server's, if it asks for one
    kind: str | None = None  # None: the server makes nothing a room can hold many of at once (or is not there)
    model: str = ""
    voices: list[str] = field(default_factory=list)
    want: int = 0
    sessions: dict[int, Session] = field(default_factory=dict)  # a seat each, 1 to `want`
    tasks: dict[int, asyncio.Task] = field(default_factory=dict)  # of the seats someone sits at
    running: bool = False  # whether anyone sits: a room is set up first, and started when asked
    filling: asyncio.Task | None = None  # the seats being filled, while any is empty
    delays: Lately = field(default_factory=lambda: Lately(BINS + 1))  # every delay, by the millisecond
    made: Lately = field(default_factory=lambda: Lately(1))  # what was made: tokens, seconds of audio
    lags: Lately = field(
        default_factory=lambda: Lately(101)
    )  # how late the playground itself gave each frame of microphone, by the millisecond
    said_at: tuple = (0.0, None)  # the last snapshot and when: pages that ask together are told the same
    closing: set = field(default_factory=set)  # sessions hung up on, until their lines are down
    firsts: deque = field(
        default_factory=lambda: deque(maxlen=256)
    )  # how long the last sessions waited for their first position
    said: dict[int, bytes] = field(
        default_factory=dict
    )  # a call's latest frame of voice, until the one it talks to takes it
    heard: int | None = None  # the session someone listens to
    listening: asyncio.Queue = field(default_factory=lambda: asyncio.Queue(maxsize=256))
    note: str = ""

    # ----- what the page asks -----

    async def describe(self, http: httpx.AsyncClient) -> None:
        """Ask the server what it makes: that is what a session of this room is."""
        try:
            m = (await http.get(f"{self.api_base}/v1/models")).json()["data"][0]
            kind, self.model, self.voices = kind_of(m.get("pipelines") or []), m["id"], m.get("voices") or []
        except Exception:  # noqa: BLE001  (no server there, or not one of these: a room of no kind)
            kind = None
        if kind != self.kind:  # another server at the same address: the room starts over
            self.run(False)
            self.set(0)
            self.kind = kind

    def set(self, want: int) -> None:
        """Have `want` seats, numbered from 1: the highest leave when there are too many.  A seat is a place a
        session may be; nobody sits until the room runs."""
        self.want = want = max(0, min(MOST, int(want))) if self.kind else 0
        self.said_at = (0.0, None)  # what was last said of the room is no longer so
        for seat in range(len(self.sessions), want, -1):
            self.leave(seat)
            del self.sessions[seat]
        for seat in range(len(self.sessions) + 1, want + 1):
            self.sessions[seat] = Session(seat)
        if want == 0:
            self.forget()
        self.fill()

    def run(self, on: bool) -> None:
        """Start the room, or stop it: every session hung up on, every seat kept."""
        self.running = bool(on) and self.kind is not None
        self.said_at = (0.0, None)
        self.forget()
        # Nothing is collected while the room runs.  The collector stops the whole process: a collection of the
        # second generation took 15 to 20 ms here, once a minute, and for that long every call's microphone was
        # late together, which a server reads as every caller's network failing at once.  What a session makes
        # dies when its count falls; the cycles left over are swept when the room stops.  (The benchmark's client
        # and the server do the same, for the same reason.)
        if self.running:
            gc.collect()
            gc.disable()
        else:
            gc.enable()
        if not self.running:
            for seat in list(self.tasks):
                self.leave(seat)
        self.fill()

    def again(self) -> None:
        """Every session over from the start: all hung up on, and the seats filled anew.  A call that has gone
        on long is not what it was when it began."""
        if self.running:
            self.run(False)
            self.heard = None
            self.run(True)

    def leave(self, seat: int) -> None:
        """Hang up on whoever sits at `seat`."""
        task = self.tasks.pop(seat, None)
        if task is not None:
            task.cancel()
            self.closing.add(task)
            task.add_done_callback(self.closing.discard)
        self.sessions[seat].state = "waiting"

    def forget(self) -> None:
        for counted in (self.delays, self.made, self.lags, self.firsts):
            counted.clear()
        self.note = ""

    def fill(self) -> None:
        if self.running and len(self.tasks) < len(self.sessions) and (self.filling is None or self.filling.done()):
            self.filling = asyncio.ensure_future(self.arrive())

    async def arrive(self) -> None:
        """People come to the empty seats as people come: a group at a time (a call and the call it talks to;
        one, where sessions are not calls), in no order, some `ARRIVE` groups a second.  A room that fills in
        one instant is a benchmark, not a room, and its first seconds are all of them reading their prompts."""
        if self.closing:  # the lines just hung up on come down first: the server has a slot a call, not two
            await asyncio.wait(list(self.closing), timeout=5)
        run = {"call": self.call, "speech": self.speech, "chat": self.chat}[self.kind]
        while self.running:
            empty = [seat for seat in self.sessions if seat not in self.tasks]
            if not empty:
                return
            seat = random.choice(empty)
            for sid in (seat, self.other(seat)):
                if sid is not None and sid not in self.tasks:
                    self.sessions[sid].state = "opening"
                    self.tasks[sid] = asyncio.ensure_future(self.forever(run, self.sessions[sid]))
            await asyncio.sleep(random.expovariate(ARRIVE))

    def listen(self, sid: int | None) -> None:
        self.heard = sid if sid in self.sessions else None
        self.said_at = (0.0, None)
        while not self.listening.empty():
            self.listening.get_nowait()

    def snapshot(self) -> dict:
        now = time.monotonic()
        if now - self.said_at[0] < 0.05:
            return self.said_at[1]
        for counted in (self.delays, self.made, self.lags):
            counted.leave(now)
        firsts = sorted(self.firsts)
        ms = lambda i: None if i is None else i * BIN  # noqa: E731
        span = self.made.span(now)
        said = {
            "kind": self.kind,
            "model": self.model,
            "server": self.api_base,
            "want": self.want,
            "running": self.running,
            "heard": self.heard,
            "heard_with": self.other(self.heard),
            "note": self.note,
            "sessions": [
                [
                    s.id,
                    s.state,
                    round(s.level * 0.5 ** ((now - s.at) / FADE), 3),
                    round(s.worst, 4) if now - s.worst_at < 1.0 else 0.0,
                ]
                for s in self.sessions.values()
            ],
            "live": sum(s.state == "live" for s in self.sessions.values()),
            "bin": BIN,
            "lately": LATELY,
            "delays": self.delays.total if self.kind != "chat" else None,
            "p50": ms(self.delays.quantile(0.5)),
            "p99": ms(self.delays.quantile(0.99)),
            "first": firsts[len(firsts) // 2] if firsts else None,
            # How late the playground itself was with the microphones, at the 99th percentile: when this is not
            # small the delays above are the playground's, and it wants a machine less busy.
            "lag": ms(self.lags.quantile(0.99)),
            "rate": self.made.total[0] / span if span > 0.5 else None,
        }
        self.said_at = (now, said)
        return said

    # ----- what a session reports -----

    def position(self, s: Session, level: float, delay: float | None = None, amount: float = 1.0) -> None:
        """A position of `s` arrived, `delay` seconds after it was due (None: it has no clock).  `amount` is what
        it adds to the room's rate (a token, seconds of audio)."""
        now = time.monotonic()
        s.level, s.at = max(level, s.level * 0.5 ** ((now - s.at) / FADE)), now
        if delay is not None:
            self.delays.add(now, int(max(0.0, delay) / BIN))
            if delay >= s.worst or now - s.worst_at >= 1.0:
                s.worst, s.worst_at = max(0.0, delay), now
        self.made.add(now, 0, amount)

    def first(self, seconds: float) -> None:
        """How long a session waited for the first of what it asked for: where there is no clock, the one delay."""
        self.firsts.append(seconds)

    def other(self, sid: int | None) -> int | None:
        """The call `sid` talks to: calls come in pairs, an odd one and the even one after it.  None where
        sessions are not calls, or it has not come."""
        pair = sid and (sid + 1 if sid % 2 else sid - 1)
        return pair if self.kind == "call" and pair in self.sessions else None

    def hear(self, s: Session, piece: bytes | str) -> None:
        """What `s` made, for whoever listens to it or to the call it talks to (a conversation is heard whole):
        audio as bytes, text as a string, with which side it is, 0 the one listened to and 1 the other.  A
        listener that cannot keep up misses a piece rather than hold the session."""
        if self.heard is None or self.listening.full():
            return
        if s.id == self.heard or s.id == self.other(self.heard):
            self.listening.put_nowait((int(s.id != self.heard), piece))

    # ----- the sessions -----

    async def forever(self, run, s: Session) -> None:
        """One seat in the room: a session, and when it ends another, until the seat is taken away."""
        while True:
            try:
                await run(s)
                wait = 0.5 + random.random()
            except asyncio.CancelledError:
                raise
            except Exception as err:  # noqa: BLE001  (the server refused it, or is gone: say so, and try again)
                s.state, s.note = "refused", f"{type(err).__name__}: {err}"[:200]
                self.note = s.note
                wait = 5.0
            await asyncio.sleep(wait)
            s.state = "opening"

    async def call(self, s: Session) -> None:
        url = "ws" + self.api_base[4:] + "/v1/realtime"
        # Calls come in pairs, and each hears the other: what one model says is the other's microphone, so there
        # is always someone to talk to and no recording of anyone.  A call whose other is not there, or has
        # nothing new, hears a quiet room (`QUIET`).
        other = s.id + 1 if s.id % 2 else s.id - 1  # `self.other`, whether or not it has come yet
        frames = int(random.uniform(90, 180) / PERIOD)  # a call lasts a minute and a half to three
        session = {"instructions": random.choice(ROLES)}  # in the server's own voice
        # The key rides in a header only where there is one: a websockets without the argument still calls.
        keyed = {"additional_headers": bearer(self.api_key)} if self.api_key else {}
        async with websockets.connect(url, compression=None, max_size=None, **keyed) as ws:
            await ws.send(json.dumps({"type": "session.update", "session": session}))
            while (msg := json.loads(await ws.recv())).get("type") != "session.updated":
                if msg.get("type") == "error":
                    raise RuntimeError(msg["error"]["message"])
            clock = [time.monotonic()]  # when the call's first frame starts

            given: list[float] = []  # when each frame of microphone was given, in fact

            async def speak() -> None:
                for k in range(frames):
                    due = clock[0] + (k + 1) * PERIOD  # a frame is given when it is whole
                    await asyncio.sleep(max(0.0, due - time.monotonic()))
                    given.append(time.monotonic())
                    self.lags.add(
                        given[-1], int((given[-1] - due) / BIN)
                    )  # the playground's own lateness: not the server's
                    voice = self.said.pop(other, None)
                    await ws.send(
                        QUIET[k % len(QUIET)]
                        if voice is None
                        else json.dumps(
                            {"type": "input_audio_buffer.append", "audio": base64.b64encode(voice).decode()}
                        )
                    )
                await ws.send(json.dumps({"type": "input_audio_buffer.commit"}))

            speaking = asyncio.ensure_future(speak())
            speaking.add_done_callback(
                lambda t: t.cancelled() or t.exception()
            )  # a line that dropped: the loop below says so
            try:
                heard, before = 0, 0
                async for raw in ws:
                    msg = json.loads(raw)
                    kind = msg["type"]
                    if kind == "session.updated" and "frame_early_ms" in msg.get("session", {}):
                        # The server takes every call's frame on one beat and says ours wait this long for it:
                        # start them that much later, as the page's own call does.  They are the call's frames
                        # still, and the clock they are read against moves with them.
                        clock[0] += msg["session"]["frame_early_ms"] / 1e3
                    elif kind == "session.updated" and "audio_start_ms" in msg.get("session", {}):
                        # The server put silence before the call's audio to cut it to its own beat (or let a
                        # frame of it go, after a beat the call missed): its frame k answers the call's frame
                        # k less that many.
                        before = int((-msg["session"]["audio_start_ms"] / 1e3) // PERIOD)
                    elif kind == "response.output_audio.delta":
                        now = time.monotonic()
                        k, heard = heard - before, heard + 1  # the frame of microphone this one answers
                        if k < 0:
                            continue  # the silence the server began with
                        # After the microphone gave that frame; one not given yet (the answer to silence put
                        # in where a frame came late) is due when it is given, a frame after the one before.
                        behind = now - (given[k] if k < len(given) else given[-1] + (k - len(given) + 1) * PERIOD)
                        pcm = base64.b64decode(msg["delta"])
                        if s.state != "live" and (behind <= PERIOD or now - clock[0] > RING):
                            s.state = "live"
                        if s.state == "live":
                            self.position(s, loudness(pcm), behind, amount=PERIOD)
                        self.said[s.id] = pcm
                        self.hear(s, pcm)
                    elif kind == "response.output_audio_transcript.delta":
                        self.hear(s, msg["delta"])
                    elif kind == "error":
                        raise RuntimeError(msg["error"]["message"])
                    elif kind == "response.done":
                        break
            finally:
                speaking.cancel()
                self.said.pop(s.id, None)

    async def chat(self, s: Session) -> None:
        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": random.choice(QUESTIONS)}],
            "stream": True,
            "max_tokens": 256,
        }
        asked = time.monotonic()
        async with httpx.AsyncClient(timeout=httpx.Timeout(None, connect=10), headers=bearer(self.api_key)) as http:
            async with http.stream("POST", f"{self.api_base}/v1/chat/completions", json=body) as r:
                if r.status_code != 200:
                    raise RuntimeError(refusal(await r.aread()))
                self.hear(s, "\n\n")
                async for line in r.aiter_lines():
                    if not line.startswith("data: {"):
                        continue
                    choices = json.loads(line[6:]).get("choices") or [{}]
                    text = (choices[0].get("delta") or {}).get("content") or ""
                    if not text:
                        continue
                    if s.state != "live":
                        s.state = "live"
                        self.first(time.monotonic() - asked)
                    self.position(s, min(1.0, 0.2 + len(text) / 10))  # as large as the piece of text is long
                    self.hear(s, text)

    async def speech(self, s: Session) -> None:
        body = {"model": self.model, "input": random.choice(SAYINGS), "response_format": "pcm"}
        if self.voices:
            body["voice"] = random.choice(self.voices)
        asked = time.monotonic()
        async with httpx.AsyncClient(timeout=httpx.Timeout(None, connect=10), headers=bearer(self.api_key)) as http:
            async with http.stream("POST", f"{self.api_base}/v1/audio/speech", json=body) as r:
                if r.status_code != 200:
                    raise RuntimeError(refusal(await r.aread()))
                first, made = None, 0.0  # when the listener started playing, and the seconds of audio it has had
                async for pcm in r.aiter_bytes():
                    now = time.monotonic()
                    if first is None:
                        first, s.state = now, "live"
                        self.first(now - asked)
                    seconds = len(pcm) / 2 / RATE
                    self.position(s, loudness(pcm), now - first - made, amount=seconds)  # past made: it had run out
                    made += seconds
                    self.hear(s, pcm)


def refusal(body: bytes) -> str:
    try:
        return json.loads(body)["error"]["message"]
    except (ValueError, KeyError, TypeError):  # not JSON, or not an error's shape
        return body.decode(errors="replace")[:200] or "refused"
