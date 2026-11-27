# Chapter 6 The Door, Barge-In and Full Duplex (Code Walkthrough)

This chapter reads the code in the order of a call. The call first passes the door (`door.rs`), and if it is refused the client receives a refusal (`front.py`, `server.py`); past the door its line rings (`server.py`); once it is connected, every beat takes a frame of it (`Server.beat`, `Mic`), and the scheduler dates it by when its frames are given (`keep_pace`). Then come the two ways to take back what a model is saying: closing a stream (`Line.cancel`, `Scheduler::stop`), which stops a MiniCPM-o turn, and truncation (`rewind.rs`), cesium's whole mechanism for rolling a stream back, which no server uses yet.

At the end we make the door refuse three times on a real engine, and truncate a session halfway through what it is saying.

## 1 Learning objectives

After this chapter you will be able to:

1. Read `room`, `admit`, `beat` and `round`, and work out a session's beat by hand.
2. Name every stop a refusal makes from Rust's `Refusal` to the client.
3. Read the two refusals in `Line.begin`: at the door and while ringing.
4. Read how `Server.beat` gives every call a common beat, and how `keep_pace` starts and moves each call's clock.
5. Read how `response.cancel` becomes `Engine.close` on the stream of the model's voice, and how `stop` ends a turn up the pipeline.
6. Read `truncate`, `rewindable` and `rewind`, and how an autoregressive node and a window node each roll back.
7. Watch three refusals and one truncation on a real engine, and find the door's counterpart in mini-cesium.

## 2 Where the code is

| File | Lines | What it holds |
|---|---:|---|
| `core/src/sched/door.rs` | 530 | `room`, `admit`, `beat`, `round`, `owed`, `open` itself, `keep_pace`, `close` and `stop` |
| `core/src/sched/mod.rs` | 1027 | `Refusal`, `HOLD_GUARD_NS`, `Advance::positions`, `fed`, `given`, `steady` |
| `core/src/sched/node.rs` | 370 | `NodeState`: what the parts ask of a node, whichever way it advances (`rewindable`, `rewind`, `made_of`, `made_from`) |
| `python/cesium/front.py` | 363 | What a refusal looks like, `/health`, `/ready`, `Leaving` |
| `python/cesium/server.py` | 434 | `RING_S`, `picked_up`, `beat`, `Session` |
| `python/cesium/calls.py` | 487 | The `/v1/realtime` handler, `Line`, `Mic` |
| `python/cesium/rtc.py` | 403 | `/v1/realtime/calls`: a call over WebRTC (`Ear`, `Voice`, `Call`) |
| `core/src/sched/rewind.rs` | 110 | `truncate`, `rewindable`, `rewind` (and `preempt` from Chapter 5) |
| `core/src/sched/autoregressive.rs`, `window.rs` | 829, 249 | Each kind of node's own `rewind` |
| `core/src/count.rs` | 182 | Positions handed over, positions late, reasons for refusal |

## 3 The door: `door.rs`

### 3.1 `admit`

```rust
// core/src/sched/door.rs (excerpt)
    fn admit(&self, session: &Session) -> Result<(), Refusal> {
        if self.shut {
            return Err(Refusal::Closing);
        }
        if self.room() == Some(0) {
            return Err(Refusal::Sessions);
        }
        if fed(session) {
            let open = || self.sessions.values().chain([session]);
            let owed: Vec<(ClassId, usize)> = open().flat_map(|s| self.owed(s)).collect();
            if !self.arena.fits(&owed) {
                return Err(Refusal::Memory);
            }
            let beat = open().filter_map(|s| self.beat(s)).min();
            if let (Some(beat), Some(round)) = (beat, self.round(session)) {
                if (round * 1e9) as u64 + HOLD_GUARD_NS > beat {
                    return Err(Refusal::Late);
                }
            }
        }
        Ok(())
    }
```

The whole function is the table in the concept chapter. Three details:

- `open` is a closure: the sessions already open, plus the new one. The memory account and the beat are both computed in the world "after it comes in".
- `fed` means "a stream the client gives is still open" (Chapter 5). For a session whose input is whole, the last two checks are skipped.
- If either `beat` or `round` is `None` (no input with a clock, or a cost model that cannot predict yet), the time account is not taken. The door would rather let a session in than refuse it on no evidence.

`room` is the half about the number of sessions:

```rust
// core/src/sched/door.rs (excerpt)
    pub fn room(&self) -> Option<usize> {
        let slots = self.steppers.iter().map(|s| s.spec.slots as usize);
        let most = slots.filter(|&n| n > 0).chain(self.max_sessions).min();
        match (self.shut, most) {
            (true, _) => Some(0),
            (false, most) => most.map(|most| most.saturating_sub(self.sessions.len())),
        }
    }
```

The bound is the smallest of what the door was told to hold (`hold`, which `cesium serve --sessions` sets) and the slots of every stepper that keeps slots (`Manifest::slots` greater than 0). One session more than the fewest slots would find no slot at its first step, so it is refused here instead. `None` means no bound. The server's `/ready` reads it too: 0 left means a 503, and `/metrics` shows it as `cesium:sessions_free`.

### 3.2 The beat

```rust
// core/src/sched/door.rs (excerpt)
    fn beat(&self, session: &Session) -> Option<u64> {
        given(session)
            .filter_map(|s| {
                let clock = session.streams[s].clock?;
                let positions = session
                    .pipeline
                    .readers(s)
                    .filter_map(|n| self.steppers[session.steppers[n]].spec.advance.positions())
                    .min()?;
                Some(((positions as f64 * 1e9 / clock.rate) as u64).saturating_sub(clock.lead_ns))
            })
            .min()
    }
```

For each stream the client is still giving: if it has a clock, see how many positions its readers take a step, turn that into nanoseconds, and subtract the lead. How many positions a step takes is asked of the way the reader advances (`Advance::positions` in `mod.rs`): a window takes its `stride`, an autoregressive node 1, and a denoiser `None`, because it reads a stream only once it has closed. PersonaPlex's `mic` is read by `mimi_enc` with `stride` 1, `rate` 12.5 and `lead` 10 ms, so the beat is 70 ms. MiniCPM-o's `mic` is read by `hear` with `stride` 10, `rate` 10 and `lead` 12.5 ms, so the beat is 987.5 ms.

A call's clock has no start until its first frame is given (Section 5.2), and until then its stream has no clock at all. So at the door a new call's own `beat` is `None` (the doc comment says so: "a call's is set at its first frame"), and the beat `admit` compares with comes from the calls already open, which keep the same rate. The first call on a server is let in with no time account.

### 3.3 The round

```rust
// core/src/sched/door.rs (excerpt)
    fn round(&self, session: &Session) -> Option<f64> {
        let mut rows = vec![Resource::default(); self.steppers.len()];
        for s in self.sessions.values().chain([session]) {
            for (n, node) in s.nodes.iter().enumerate().filter(|(_, node)| !node.done()) {
                rows[s.steppers[n]] += steady(&self.steppers[s.steppers[n]].spec, node);
            }
        }
        let mut through = session.steppers.clone();
        through.sort_unstable();
        through.dedup();
        let mut workers: HashMap<u32, f64> = HashMap::new();
        for stepper in through {
            let state = &self.steppers[stepper];
            *workers.entry(state.spec.worker).or_default() += state.predict(rows[stepper])?;
        }
        workers.into_values().reduce(f64::max)
    }
```

First, every unfinished node is added up by stepper: each node contributes its "usual step" (`steady`: a window's stride, a position of a conversation with its context, a step of denoising). Then, for the steppers the new session runs through, the predictions are added up by worker (`spec.worker`, the number the engine gave the stepper's worker when it was added), and the round is the largest worker's sum. Steppers of one worker take turns, so their steps add; workers run at the same time. For PersonaPlex that is `mimi_enc` plus `moshi` on the device's worker, and `mimi_dec` on a worker of its own (`own_worker`).

`predict` returns `Option<f64>`, and the `?` inside the loop returns `None` from `round` as soon as one stepper cannot predict yet: then this account is not taken.

### 3.4 How a refusal reaches the client

Rust's `Refusal` has four values, and `as_str` turns them into `closing`, `sessions`, `memory` and `late`. `open` counts the refusal (`self.counts.refused`) and returns it; `py.rs` turns it into Python's `Refused` exception, and `Engine.open` raises it as it is. `Engine.open` raises the fifth reason itself, `Refused("broken")`, once the engine cannot go on, without asking the door. An HTTP route hands it to `front.py`:

```python
# python/cesium/front.py (excerpt)
REFUSALS = {
    "closing": "the server is shutting down and opens no more sessions",
    "broken": "the server's engine has stopped",
    "sessions": "the server holds as many sessions as it was told to, and all are taken (cesium serve --sessions)",
    "memory": "the server has no memory for another session beside the ones that are open",
    "late": "with another session the ones that are open would be late",
}


def refusal(why: str) -> dict:
    """One of the door's reasons, as OpenAI's error object: `code` is the reason in a word, for a program;
    `message` the same for a person."""
    return {"message": REFUSALS[why], "type": "server_error", "code": why}


async def _refused(_: Request, refused: Refused) -> JSONResponse:
    # 503, as vLLM and SGLang answer a full queue: the client, or the balancer before it, tries another server.
    return JSONResponse({"error": refusal(refused.args[0])}, status_code=503)
```

A call is told in the same words. `server.py`'s `_error` wraps a refusal in a call's `error` event and marks it `"retryable": true`; the reasons a call ends that are its own doing (`idle`, `session_expired`) are `false`.

The refusal is also counted in `count.rs`; in `/metrics` it is a line like `cesium:sessions_refused_total{reason="late"}`.

## 4 How a call begins: `calls.py`

### 4.1 Through the door, then ringing

```python
# python/cesium/calls.py, Line.begin (excerpt)
        if server.max_session_seconds and duplex.paced:
            # A call that may last only so long says only so many frames, and the door owes it only
            # their memory, not a whole window's: a server of short calls holds more of them.
            sampling[lm]["max_new"] = math.ceil(server.max_session_seconds / period)
        # The call keeps the world's pace: its microphone comes a frame a period, and is dated when its first
        # frame is given.  The lead is the wire's (8 ms to a client beside the engine, measured): an answer is to
        # be heard by its time, not made by it.  What the model says is dated with the microphone where a frame
        # of it leaves for every frame heard; where it does not (a model that answers a second with a second of
        # sound, or with nothing), what it says is due when what it was made of is, and has no clock of its own.
        beat = Clock(None, 1 / period, lead=period / 8)
        clocks = {self.source: beat, **({_audio(self.served.duplex_pipeline): beat} if duplex.paced else {})}
        try:
            # What it may leave unread: `LAG_S` of frames, on each of the streams it reads.
            call = Session(
                server,
                self.served.duplex_pipeline,
                prompts,
                sampling,
                clocks,
                conds=conds,
                lag=round(LAG_S / period) * len(self.served.duplex_pipeline.outputs),
            )
        except Refused as refused:
            # One call more than the server keeps on time is refused here, alone: the calls that
            # are open do not hear of it.  1013, try again later: here, or at another server.
            await _say(self.wire, _error(refused.args[0]), close=1013)
            return False
        self.call = call
        call.line, self.since, self.mic = self.wire, call.began, self.microphone()
        if not await server.picked_up(call):
            # Let in, and no time found to read its prompt: it is refused after all, as late as
            # a line may ring, and the calls that are talking were not made late for it.
            call.close("late")
            self.call = None
            await _say(self.wire, _error("late"), close=1013)
            return False
```

Two refusals, one code. The first is at the door: `Session(...)` calls `Engine.open`, which raises `Refused` when the door says no. The second is while ringing: `picked_up` waits for the language model to read the prompt, at most `RING_S` seconds, and not getting there also counts as `late`.

`Line` is the same whatever wire the call comes over. A WebSocket is a wire as it is; over WebRTC, `rtc.py` makes the data channel a wire (`Channel`) and gives `Line` two functions of its own: `speak`, which puts the model's voice on an audio track (`Voice`), and `hush`, which drops what that track has not played yet.

The clocks are made here, with no start (`Clock(None, ...)`): a clock that keeps the world's pace, which the scheduler starts when the call's first frame is given (Section 5.2). `duplex.paced` is what the model says of itself: PersonaPlex says a frame for every frame it hears (`True`), so the clock is on its voice too; MiniCPM-o does not (`False`), so its voice has no clock of its own.

The first lines connect to Chapter 5's memory account: if the server sets a maximum length for a call, `max_new` is set to that many frames. `kept` takes the smaller of the window and "the prompt plus `max_new`", so a short call owes fewer pages at the door, and the same card lets in more calls. Only a paced model's frames can be counted this way.

`picked_up` does not poll each call itself: one task asks the engine about every ringing call at once, every 10 ms (`Engine.prompted`).

### 4.2 One beat

```python
# python/cesium/server.py, Server.beat (excerpt)
        n = int((time.monotonic() - self.epoch) / period) + 1
        while self.mics:
            await asyncio.sleep(max(0.0, self.epoch + n * period - time.monotonic()))
            now, given = time.monotonic(), []
            for session, mic in list(self.mics.items()):
                pcm, moved = mic.take()
                if pcm is None:
                    continue
                ...  # where the call's audio is on its clock (`audio_start_ms`), and `frame_early_ms`
                if mic.shown and now - mic.showed >= SHOWN_S - period / 2:
                    # What the camera shows goes with the microphone of the moment, the latest of it once a
                    # second: the model sees a second by the frame that came in it.
                    pcm, mic.shown, mic.showed = pcm + mic.shown, b"", now
                given.append((session, source, [(("bytes", pcm), 1)]))
            if given:
                # A call whose clocks this set (its first beat) or moved (a beat went without it) is read
                # against them from here on.
                for session, (start, slipped) in self.engine.append_all(given, at=now):
                    if (call := self.held.get(session)) is not None:
                        call.dated(start, slipped)
            n = max(n + 1, int((time.monotonic() - self.epoch) / period) + 1)
```

This one loop is Sections 4.2 and 4.3 of the concept chapter:

- `epoch` is when the server started, and a beat falls every `period` from it. Every call shares it, whenever each connected.
- On each beat, one frame is taken from each call's `Mic` (`take`); if there is none (less than half a frame), that call is skipped.
- For a model that sees, the latest camera frame goes with the microphone frame, once a second (`SHOWN_S`).
- All calls' frames go into one list, and `append_all` gives them to the engine under one lock and one wake-up, dated by one reading of the clock (`at=now`). The scheduler sees a hundred calls' frames arrive together, not a hundred single frames.
- `append_all` returns the calls whose clocks this append started or moved, each with the clock's start and the beats it slipped. `Session.dated` records them, so the server's own count of `late` and `slipped` is against the clock the scheduler set.
- The last line: if this beat was itself late (something else held up the event loop), the next beat jumps to after the current time; missed beats are not run to catch up.

The server no longer sets a call's clock. In the first version of this course `Server.beat` made a `Clock` at a call's first frame and worked out `slipped` itself; both moved into the scheduler (Section 5.2), which already knows when each frame is given.

### 4.3 The microphone buffer

`Mic.take` is about forty-five lines, and most of them handle the network's ways of keeping no time. Its skeleton:

```python
# python/cesium/calls.py, Mic.take (skeleton)
        moved = 0
        if not self.heard:
            # The first beat: what has come is short of a frame, and silence is put before it.
            ...
            n = min(self.frame, len(self.pcm) - self.margin)
            moved = self.frame - n
            pcm = bytes(moved) + bytes(self.pcm[:n])
        else:
            over = len(self.pcm) - self.frame  # in hand beyond a frame
            if over < -(self.frame // 2):
                ...  # not half a frame: this beat goes without the call, and a miss is counted
                return None, 0
            while over - self.margin >= self.frame:  # a whole frame it has no use for: a beat it missed
                del self.pcm[: self.frame]
                ...
            ...  # every 64 beats, what was held at every beat and never needed is let go
            if over < 0:  # short: made up with silence, and what was late is the call's margin from here
                ...
            n = min(self.frame, len(self.pcm))
            pcm = bytes(self.pcm[:n]) + bytes(self.frame - n)
```

Three cases: the first frame is padded with silence to line up; a little short is padded with silence and the late part kept as margin (`margin`); far short skips this beat. A backlog of whole frames it has no use for (the client sent a large burst, or a beat was missed) is dropped, so the call does not fall further and further behind. Every 64 beats (`WINDOW`, five seconds), what the call held beyond its margin at every beat of the window and never needed is dropped too. `moved` counts how many bytes this frame moved against the client's audio (silence put in, less audio dropped); the server uses it to tell the client where its audio starts on the clock (`audio_start_ms`).

Over WebRTC the bytes reach `Mic` differently but end up the same. `rtc.py`'s `Ear` puts each decoded Opus frame where its RTP timestamp says, filling a gap before it with silence (up to `HOLE_S`, half a second), so a lost packet has a place and does not move the call. aiortc's own jitter buffer gives nothing after a lost packet until sixteen more have arrived (320 ms); `rtc.py` replaces it with `Prompt`, which gives each packet as it comes.

## 5 Clocks and stopping: the rest of `door.rs`

### 5.1 Who gives, who dates

`Scheduler::append` is what `append_all` calls for each call. After pushing the elements, it asks two things: where the beat of this rate already falls (`beat_of`: the start of the clock of another open session that keeps the world's pace at the same rate), and then `keep_pace`.

### 5.2 `keep_pace`

```rust
// core/src/sched/door.rs (excerpt)
        let &(_, rate, _) = session.paced.iter().find(|&&(p, ..)| p == s)?;
        let period = 1e9 / rate;
        let due = now_ns as f64 + period;
        let paced = match session.streams[s].clock {
            None => {
                let start = due - at as f64 * period;
                let off = beat.map_or(0.0, |beat| {
                    let off = (beat as f64 - start).rem_euclid(period);
                    off - if off >= period / 2.0 { period } else { 0.0 }
                });
                Paced {
                    start_ns: (start + off).max(0.0) as u64,
                    slipped: 0,
                }
            }
            Some(clock) => {
                let slipped = ((due - clock.time_ns(at) as f64) / period).round();
                if slipped < 1.0 {
                    return None;
                }
                Paced {
                    start_ns: clock.start_ns + (slipped * period) as u64,
                    slipped: slipped as u64,
                }
            }
        };
        for &(p, rate, lead_ns) in &session.paced {
            session.streams[p].clock = Some(Clock {
                start_ns: paced.start_ns,
                rate,
                lead_ns,
            });
        }
        Some(paced)
```

A position given now is due a period later (`due`). Two cases:

- **No clock yet** (the first frame): the clock starts so that position `at` is due at `due`. If other calls of this rate keep a beat, the start is moved to the nearest point on it, by half a period at most; for a call the server gives on the beat, that is next to nothing.
- **A clock already**: compare when this position is due now with when the clock says it is due. If that is a whole beat or more (`slipped >= 1`), the call's frame came late enough that a beat went without it, and the clock moves forward by those whole beats. Otherwise nothing changes.

Either way, every paced stream of the session gets the same start, each with its own rate and lead: for PersonaPlex, `mic` and `mimi_dec.pcm`. `session.paced` is filled by `Scheduler::pace`, which the binding (`py.rs`) calls at `open` for each clock that has no start.

### 5.3 Stopping a turn: `close` and `stop`

A MiniCPM-o call's `response.cancel` reaches `Line.cancel`:

```python
# python/cesium/calls.py, Line.cancel (excerpt)
        self.server.engine.close(self.call.id, _audio(self.served.duplex_pipeline))
        self.hush()
        await self.wire.send_text(json.dumps({"type": "response.cancelled"}))
```

`_audio` is the pipeline's last output, `flow.pcm`. `Line.take` only calls `cancel` for a model that is not paced; to PersonaPlex, `response.cancel` is answered `not_supported` with the reason in `NOT_DONE`.

`Engine.close` calls `Scheduler::close`. On a stream the client gives, it means nothing more comes; on a stream the client reads, it calls `stop`:

```rust
// core/src/sched/door.rs (excerpt)
    fn stop(&mut self, id: SessionId, s: usize) {
        let session = self.sessions.get_mut(&id).unwrap();
        let Some(n) = session.pipeline.writer(s) else {
            return;
        };
        if session.pipeline.nodes[n].outputs[0] != s {
            if session.streams[s].closed().is_none() {
                session.streams[s].close();
                session.nodes[n].cut();
            }
            return;
        }
        let input = session.pipeline.nodes[n].inputs.first().copied();
        if let Some(i) = input {
            self.stop(id, i);
        }
        ...  // the writer skips the rest of its input's stretch, and its outputs close
    }
```

`stop` walks up the pipeline from the stream the client closed. For each writer whose first output this is, it first stops the writer's input, then has the writer skip what it has not read of the input's stretch and close its outputs. When it reaches a stream that is a node's second output, it closes that stream and tells the node (`cut`), and stops there. For `flow.pcm`: `flow` and then `speech` stop; `omni.hidden` is `omni`'s second output, so it closes and `omni` is told at its next step (`StepKind::Autoregressive::cut`). The backbone ends its turn as it would have ended one itself and keeps reading the microphone. A node that reads nothing, or whose input has ended, has nothing to begin again with, and finishes.

Nothing is rolled back and no page is recomputed. That is why `stop` works where `truncate` cannot: `omni` writes two streams.

## 6 Truncation: `rewind.rs`

### 6.1 Check first, then act

```rust
// core/src/sched/rewind.rs (excerpt)
    pub fn truncate(&mut self, id: SessionId, s: usize, pos: u64) -> Result<(), String> {
        let session = self.sessions.get(&id).ok_or("unknown session")?;
        let n = session
            .pipeline
            .writer(s)
            .ok_or("cannot truncate a stream the client gives")?;
        // Everything downstream is rewound too: refuse before touching anything.
        Self::rewindable(session, n)?;
        self.rewind(id, n, pos);
        Ok(())
    }

    /// Whether node `n` and everything downstream of it can be rewound.
    fn rewindable(session: &Session, n: usize) -> Result<(), String> {
        if session.pipeline.nodes[n].outputs.len() > 1 {
            return Err("cannot truncate a node that writes more than one stream".into());
        }
        session.nodes[n].rewindable()?;
        session
            .pipeline
            .downstream(n)
            .try_for_each(|m| Self::rewindable(session, m))
    }
```

A stream the client gives cannot be truncated: it has no writer to roll back. `rewindable` checks the writer and every downstream node recursively, and changes start only if all pass. This makes truncation atomic: either the whole pipeline rolls back together, or nothing changes.

What a node itself can do is asked of the node (`NodeState::rewindable` in `node.rs`), which is how the scheduler's parts ask a node anything since `node.rs` was added:

```rust
// core/src/sched/node.rs (excerpt)
    pub(super) fn rewindable(&self) -> Result<(), String> {
        match &self.0 {
            Way::Autoregressive(node) if !node.restartable() => {
                Err("cannot truncate a node that reads pages".into())
            }
            Way::Denoise(_) => Err("cannot truncate a denoising node".into()),
            _ => Ok(()),
        }
    }
```

`restartable` is true for an autoregressive node that reads no stream (`self.reading.is_none()` in `autoregressive.rs`).

### 6.2 Rolling back layer by layer

```rust
// core/src/sched/rewind.rs (excerpt)
    fn rewind(&mut self, id: SessionId, n: usize, pos: u64) {
        let session = self.sessions.get_mut(&id).unwrap();
        let spec = self.steppers[session.steppers[n]].spec.clone();
        let main = session.pipeline.nodes[n].outputs[0];
        // What a window read to make the positions it keeps, by what it has made so far: asked before they go.
        let made_of = session.nodes[n].made_of(&spec, &session.streams[main], pos);
        let dropped = session.streams[main].truncate(pos);
        let head = session.streams[main].head();
        session.lives[n] += 1;
        self.release_elements(dropped);
        ...  // the stream the node reads, if it reads one, and its reader of it
        session.nodes[n].rewind(head, made_of, &spec, &mut self.arena, input, reader);
        let downstream: Vec<(usize, u64)> = session
            .pipeline
            .downstream(n)
            .map(|m| {
                let spec = &self.steppers[session.steppers[m]].spec;
                let main = &session.streams[session.pipeline.nodes[m].outputs[0]];
                let out = session.nodes[m].made_from(spec, main, head);
                (m, out)
            })
            .collect();
        for (m, out) in downstream {
            self.rewind(id, m, out);
        }
    }
```

Three steps: truncate this node's output stream and return the pages in the dropped elements (Chapter 5); let the node roll itself back; for each downstream node, work out where its own output must roll back to (`made_from`), and recurse. Note that after truncating it uses the stream's `head`, not `pos`: as Chapter 2 explained, an element that spans the truncation point is dropped whole, so the actual position rolled back to may be earlier than `pos`. `lives[n]` counts a new life of the node, so a step already in flight for its old life is not taken for this one.

### 6.3 How the two kinds of node roll back

An autoregressive node (`Autoregressive::rewind`):

```rust
// core/src/sched/autoregressive.rs (excerpt)
        // Output position p is generated token p.
        let prompt = tokens.len() - *generated as usize;
        let keep = prompt + head as usize;
        tokens.truncate(keep);
        hashes.truncate(keep / spec.tokens_per_page as usize);
        *generated = head as u32;
        // The kept last token is re-run to regenerate its logits.
        *num_computed_tokens = (*num_computed_tokens).min(keep - 1);
        if let Some((state_class, _)) = spec.state_pages {
            // Recurrent state cannot be rewound: recompute from the start.
            *num_computed_tokens = 0;
            ...
        }
        let (class, tpp) = spec.kv();
        if *num_computed_tokens < *base || (spec.keep_prompt && *base > 0) {
            // Before what a context bound kept, or into a table that is no longer one run of positions: from
            // the start again.
            *num_computed_tokens = 0;
            *base = 0;
            ...
        }
        let need = num_computed_tokens.div_ceil(tpp as usize) - *base / tpp as usize;
        *indexed = (*indexed).min(need);
        for p in pages.drain(need..) {
            arena.free(class, p);
        }
```

Position p of the output stream is the p-th generated token, so it keeps the prompt plus `head` tokens; the hash chain is cut to the matching pages; the count of computed positions goes back to before the last kept token, which is computed again. A node with recurrent state starts over. A node with a sliding window (`base` is where its page table starts) that is rolled back to before what its window kept also starts over, and so does one that keeps its prompt beside the window once the window has moved (`keep_prompt`): its table is no longer one run of positions. KV pages are kept only as far as the computed positions need, and the rest go back to the arena.

A window node (`Window::rewind`):

```rust
// core/src/sched/window.rs (excerpt)
    pub(super) fn rewind(&mut self, made_of: u64, stride: u64, input: &mut Stream, reader: usize) {
        let held = if input.head() < self.consumed {
            input.head() / stride * stride
        } else {
            self.consumed
        };
        self.consumed = held.min(made_of);
        // The stretches it has read through are those that ended by there; it is in the one after.
        self.stretch = input.stretches_by(self.consumed);
        self.start = match self.stretch {
            0 => 0,
            i => input
                .stretch_end(i - 1)
                .expect("counted among those that ended"),
        };
        input.reread(reader, self.consumed);
        self.done = false;
    }
```

`made_of` is "how much input the kept output was made from" (`made_of` in `node.rs`, which asks the window). The window goes back there and moves its cursor on the input stream back (`reread`), so the next step reads from there again. If the upstream was truncated too and the input stream is now shorter than what it had read, it goes back to the start of the step that the upstream `head` falls in. The middle lines are new since the first version of this course: a stream may close and open again (Section 5.3), so the window also works out which stretch of its input it is in after rolling back, and where that stretch starts.

## 7 Run it: the door and truncation

`docs/zero-to-cesium/code/door_and_truncate.py` uses three steppers that do no math: `count` and `tenfold` from Chapter 2, and `enc`, which encodes one frame a step and hands over a page, like `mimi_enc`.

```bash
python docs/zero-to-cesium/code/door_and_truncate.py
```

Output:

```text
== The door: how many sessions ==
  answer 1: opened
  answer 2: opened
  answer 3: refused: sessions

== The door: a session the world feeds is counted for memory first ==
  call 1: opened
  call 2: opened
  call 3: refused: memory
  an answer (its input is whole, not counted): opened
  after the door is shut: refused: closing

== Truncation: count is cut back to position 2, and tenfold rolls back with it ==
  before count.text    got (position, data): [(0, [4]), (1, [5]), (2, [6]), (3, [7]), (4, [8])]
  before tenfold.audio got (position, data): [(0, [40, 50]), (2, [60, 70])]
  after  count.text    got (position, data): [(2, [105]), (3, [205]), (4, [305]), (5, [405])]
  after  tenfold.audio got (position, data): [(2, [1050, 2050]), (4, [3050, 4050])]

== Truncation: a node that writes two streams cannot be truncated ==
  refused: cannot truncate a node that writes more than one stream
  the refused truncation changed nothing: the session said all of [4, 5, 6, 7]
```

**Sessions.** `Engine(..., sessions=2)`, and the third is refused with `sessions`. All three are answers, not sessions the world feeds, so the other two accounts are never taken. None of these steppers keeps slots, so the bound is `sessions` alone.

**Memory.** The arena is 4 chunks of 16 pages each, 64 pages in all. A call's `enc.codes` buffer is 24, and `owed` counts 24 pages for it: two calls are 48 pages, which fit; three are 72, which do not, and the third is refused with `memory`. An answer still opens on the same arena: its input is whole, `fed` is false, and the memory account is skipped. The three calls have not used a single page yet; what the door refuses is the pages they **may need at most**.

**Shutting the door.** After `Engine.shut()`, every session is refused with `closing`, whatever it needs.

**Truncation.** The client reads both `count.text` and `tenfold.audio`. Before the truncation, `count` has said up to position 4, and `tenfold` has handed over `[0, 2)` and `[2, 4)`. Truncating `count.text` at position 2: `count` keeps `[4, 5]`, computes 5 again to get its logits back, and goes on; at this point the script changes the step to 100, so what it says next is 105, 205, and so on. `tenfold`'s `[2, 4)` was made from `count`'s positions 2 and 3, so it is discarded with them, and `tenfold` reads `count.text` again from position 2. `[0, 2)` used only positions before the truncation point, and is kept.

The client received positions 2, 3 and 4 twice. The copy handed over before the truncation is for the caller of the truncation to drop: the engine sends no event for a truncation.

**The refused truncation.** A `count` that writes two streams, `text` and `hidden`, has its truncation refused by `rewindable`; the session goes on to say 4, 5, 6 and 7, and nothing was changed.

## 8 mini-cesium: the door

mini-cesium's door has only two accounts, sessions and time (none of its steppers hands over pages, so there is no memory account):

```python
# docs/zero-to-cesium/code/mini_cesium.py, Scheduler.open (excerpt)
        if self.max_sessions is not None and len(self.sessions) >= self.max_sessions:
            raise Refused("sessions")
        ...
        if self._fed(session) and clocks:  # no clock, no beat, and nothing can be late
            # A session the world still feeds (a call) cannot wait: predict whether, with it, a round of one step
            # per stepper still fits in a beat.
            beat = min(1 / c.rate - c.lead for c in clocks.values())
            if (round_ := self._round(session)) is not None and round_ + GUARD > beat:
                raise Refused("late")
        self.sessions[sid] = session

    def _round(self, extra: Session) -> float | None:
        rows: dict[str, int] = {}
        for s in [*self.sessions.values(), extra]:
            for node, st in zip(s.pipeline.nodes, s.nodes):
                if not st.done:
                    rows[node.stepper] = rows.get(node.stepper, 0) + 1
        total = 0.0
        for name in {n.stepper for n in extra.pipeline.nodes}:
            t = self.cost[name].predict(rows[name], rows[name])
            if t is None:
                return None  # no samples yet, so no prediction: it can only be let in
            total += t
        return total
```

Two simplifications against the real door: the beat assumes every reader takes one position a step, and the round adds up every stepper, as if they all ran on one worker. Real cesium takes the longest worker's sum, so for a pipeline with a stepper on a worker of its own, mini-cesium's door is the more cautious of the two.

The last experiment in `demo()` first gives the cost models samples (`warm`), then opens one call after another until the door says no:

```text
== The door: a call that would make everyone late is not let in ==
opened 133 calls; call 134 was refused: late
```

mini-cesium's three fake models take a step whose time grows linearly with the rows; the three steps add up to 22 ms plus 0.3 ms per call. The beat is 80 ms less the 10 ms lead, 70 ms; a round plus the 8 ms margin may not exceed it, so a round may take at most 62 ms. At 133 calls a round is about 61.9 ms, which still fits; the 134th pushes it past 62 ms, and the door says no. Truncation in mini-cesium is `Scheduler.truncate` and `_rewind`, which the mini comparison in Chapter 2 already read; it has no `rewindable` check, which is an exercise in Chapter 7.

## 9 Summary and quiz

### 9.1 Summary

`admit` checks the shut door, the number of sessions, memory and time, in that order; the last two only for `fed` sessions, and both in the world "after the new session comes in". `room` bounds the number of sessions by what the door was told to hold and by the fewest slots of any stepper. `beat` is, for a stream the client gives with a clock, the positions its reader takes a step divided by the rate, less the lead, the smallest of them; `round` is the predicted step of every stepper the new session runs through, with every unfinished node in it, summed per worker, the longest worker's sum; if any stepper cannot predict, the account is not taken. A refusal goes from `Refusal` to `Refused`; over HTTP it is a 503 with an OpenAI error object, on a call an `error` and a close with 1013, and it is counted in `/metrics`. `Line.begin` makes the call's clocks with no start, passes the door, then rings; both refusals can be `late`; a maximum call length shrinks the door's memory account through `max_new`. `Server.beat` is one loop shared by all calls: on each beat it takes a frame from each `Mic` and gives them all to the engine at once with `append_all`; the scheduler's `keep_pace` starts each call's clocks at its first frame, on the beat of the calls already open, and moves them by whole beats when a frame came a beat late, returning `slipped`. `response.cancel` on a model that takes turns closes the stream of its voice, and `stop` ends the turn up to the node whose second output it reaches, which is told with `cut`; nothing is rolled back. `truncate` first checks recursively with `rewindable`, then `rewind` rolls back layer by layer: truncate the output, return its pages, let the node roll itself back, recurse into each downstream node at its converted position. An autoregressive node keeps the prompt plus `head` tokens and recomputes the last one, or starts over where its window or recurrent state cannot be rolled back; a window node moves its input cursor back to the step that made the kept positions.

### 9.2 Quiz

1. Why does `admit` check `closing` and `sessions` before memory and time? If the order were reversed, how would the reasons in `/metrics` differ?
2. A session has two streams the client gives, both with clocks: a microphone at 12.5 frames a second read by a window with `stride` 1, and a camera at 2 frames a second read by a window with `stride` 1, both with a lead of 0. What is its beat?
3. `round` adds up only the steppers the new session runs through. If the server also has sessions of another pipeline, on other steppers but on the same worker, can they be made late by the new session? Does the door see it?
4. In the memory experiment of `door_and_truncate.py`, if the buffer of `enc.codes` were 16 instead of 24, how many calls would the door let in?
5. Why is the last line of `Server.beat` `max(n + 1, ...)` and not `n + 1`?
6. `keep_pace` moves a new clock to the nearest point on the beat of the open calls of the same rate. What would go wrong for holding batches (Chapter 4) if it did not?
7. Why can `stop` end a MiniCPM-o turn at `omni.hidden` when `truncate` would refuse `omni`?
8. In the truncation experiment, if `count.text` were truncated at position 3, where would `tenfold.audio` roll back to? Why?
9. Why does `Autoregressive::rewind` truncate `hashes`? If it did not, what might happen to a session that is preempted and restarted afterwards?

## References

- [cesium `core/src/sched/door.rs`, `rewind.rs`, `node.rs`, `window.rs`](https://github.com/justkyriecai/cesium/tree/main/core/src/sched)
- [cesium `python/cesium/calls.py`](https://github.com/justkyriecai/cesium/blob/main/python/cesium/calls.py)
- [cesium `python/cesium/server.py`](https://github.com/justkyriecai/cesium/blob/main/python/cesium/server.py)
- [cesium `python/cesium/rtc.py`](https://github.com/justkyriecai/cesium/blob/main/python/cesium/rtc.py)
- [cesium `docs/serving/production.md`](https://github.com/justkyriecai/cesium/blob/main/docs/serving/production.md)
- [OpenAI Realtime API](https://platform.openai.com/docs/guides/realtime)
- [IANA WebSocket close code registry (1013 Try Again Later)](https://www.iana.org/assignments/websocket/websocket.xhtml)
