//! A stream that closes and opens again: a turn of a call is a stretch of it, and every node behind it ends
//! its own stretch there and begins again with the next.

use super::*;
use crate::page::Arena;

const MB: usize = 1 << 20;
const HEAR: StepperId = 0;
const LM: StepperId = 1;
const VOICE: StepperId = 2;
const WAV: StepperId = 3;

/// A call: `mic` -> hear (a window of 2, a page a position) -> lm (reads the pages an element at a time and
/// samples until 0; writes text, and pages for the voice) -> voice (reads those an element at a time, from
/// no prompt) -> wav (a window of 2 that looks back 1).  The client reads the text and the wav.
fn call() -> (Scheduler, ClassId, usize) {
    call_with(64, 1)
}

/// The call, with room for `heard` positions between hear and the lm, and a voice that may say `steps` codes
/// in a batch.
fn call_with(heard: u64, steps: u32) -> (Scheduler, ClassId, usize) {
    let mut arena = Arena::new(16 * MB, 2 * MB);
    let pages = arena.class("pages", 64 * 1024);
    let kv = arena.class("kv", 512 * 1024);
    let voice_kv = arena.class("voice_kv", 512 * 1024);
    let mut s = Scheduler::new(arena);
    let window = |stride, lookback| Advance::Window {
        stride,
        lookback,
        first: 0,
    };
    let manifest = |name: &str| Manifest {
        name: name.into(),
        tokens_per_page: 4,
        max_num_batched_tokens: 64,
        max_batch_size: 8,
        emit_extra: 2,
        decode_steps: 1,
        per_element: 1,
        ..Default::default()
    };
    s.register(
        Manifest {
            advance: window(2, 0),
            emit: Some(pages),
            ..manifest("hear")
        },
        KNOBS,
    );
    s.register(
        Manifest {
            kv_class: Some(kv),
            emit: Some(pages),
            per_element: 0,
            ..manifest("lm")
        },
        KNOBS,
    );
    s.register(
        Manifest {
            kv_class: Some(voice_kv),
            per_element: 0,
            decode_steps: steps,
            ..manifest("voice")
        },
        KNOBS,
    );
    s.register(
        Manifest {
            advance: window(2, 1),
            ..manifest("wav")
        },
        KNOBS,
    );
    let mut p = Pipeline::default();
    let mic = p.input("mic");
    let heard = p.add("hear", "hear", Some(mic), &["pages"], heard)[0];
    let said = p.add("lm", "lm", Some(heard), &["text", "hidden"], 64);
    let codes = p.add("voice", "voice", Some(said[1]), &["codes"], 64)[0];
    let pcm = p.add("wav", "wav", Some(codes), &["pcm"], 64)[0];
    p.outputs = vec![said[0], pcm];
    let prompts = HashMap::from([(1, Payload::Tokens(vec![5])), (2, Payload::Tokens(vec![]))]);
    let talks = |eos: &[i32]| SamplingParams {
        max_new: 1000,
        eos: eos.to_vec(),
        ..Default::default()
    };
    let sampling = HashMap::from([(1, talks(&[0])), (2, talks(&[]))]);
    s.open(
        1,
        p,
        prompts,
        sampling,
        HashMap::new(),
        HashMap::new(),
        0,
        HashMap::new(),
    )
    .unwrap();
    (s, pages, mic)
}

/// The pages of KV the voice of the call holds.
fn voice_pages(s: &Scheduler) -> usize {
    let voice = s.sessions[&1].nodes[2].tokens();
    voice.pages.len()
}

/// What the steppers of a call are scripted to make, and the steps of the two that speak, as they came.
struct Script {
    pages: ClassId,
    /// What the lm samples, step after step: a token, and whether a page for the voice goes with it, which is
    /// then the turn's last or is not.
    lm: VecDeque<(i32, Option<bool>)>,
    /// The voice's steps: (tokens, start, context, last).
    voice: Vec<(Vec<i32>, u64, Vec<i32>, bool)>,
    /// The wav's steps: (from, to, fresh, last).
    wav: Vec<(u64, u64, u64, bool)>,
}

impl Script {
    fn pages(&self, pages: &[PageId]) -> (Payload, u64) {
        let payload = Payload::Pages {
            class: self.pages,
            pages: pages.to_vec(),
        };
        (payload, pages.len() as u64)
    }

    fn answer(&mut self, stepper: StepperId, kind: &StepKind) -> StepOutput {
        match (stepper, kind) {
            (HEAR, StepKind::Window { fresh: 0, .. }) => StepOutput::nothing(),
            (HEAR, StepKind::Window { emit, .. }) => StepOutput::elements(vec![self.pages(emit)]),
            (LM, StepKind::Autoregressive { sample: false, .. }) => StepOutput::nothing(),
            (LM, StepKind::Autoregressive { emit, .. }) => {
                match self.lm.pop_front().expect("the lm was scripted this far") {
                    (token, None) => StepOutput::token(token),
                    (token, Some(last)) => StepOutput {
                        last,
                        ..StepOutput::token_and(token, vec![self.pages(&emit[..1])])
                    },
                }
            }
            (
                VOICE,
                StepKind::Autoregressive {
                    tokens,
                    start,
                    context,
                    last,
                    sample,
                    ..
                },
            ) => {
                self.voice
                    .push((tokens.clone(), *start, context.clone(), *last));
                // A code for an element it has just read; asked again, it has said its piece.
                match (*sample, tokens.contains(&-1)) {
                    (true, true) => StepOutput::token(10 + self.voice.len() as i32),
                    _ => StepOutput::nothing(),
                }
            }
            (
                WAV,
                StepKind::Window {
                    from,
                    to,
                    fresh,
                    last,
                    ..
                },
            ) => {
                self.wav.push((*from, *to, *fresh, *last));
                match *fresh {
                    0 => StepOutput::nothing(),
                    n => StepOutput::elements(vec![(Payload::Bytes(vec![0; n as usize]), n)]),
                }
            }
            _ => panic!("no such step in a call"),
        }
    }

    /// One tick: every batch that goes, answered.  Whether any did, and the events of it.
    fn tick(&mut self, s: &mut Scheduler) -> (bool, Vec<Event>) {
        let batches = s.schedule(0);
        let events = s.drain_events(0);
        let any = !batches.is_empty();
        for l in batches {
            let outs = l
                .steps
                .iter()
                .map(|step| self.answer(l.stepper, &step.kind));
            let outs = outs.collect();
            s.complete(l.id, outs, 0.001).unwrap();
        }
        (any, events)
    }

    /// Tick until nothing runs; the events of it.
    fn run(&mut self, s: &mut Scheduler) -> Vec<Event> {
        let mut events = Vec::new();
        loop {
            let (any, more) = self.tick(s);
            events.extend(more);
            if !any {
                return events;
            }
        }
    }
}

fn paused(events: &[Event], name: &str) -> usize {
    let is = |e: &&Event| matches!(e, Event::Paused { stream, .. } if stream == name);
    events.iter().filter(is).count()
}

fn positions(events: &[Event], name: &str) -> u64 {
    let len = |e: &Event| match e {
        Event::Output {
            stream, element, ..
        } if stream == name => element.len,
        _ => 0,
    };
    events.iter().map(len).sum()
}

#[test]
fn a_turn_is_a_stretch_every_node_behind_it_ends_and_begins_again_after() {
    let (mut s, pages, mic) = call();
    let mut script = Script {
        pages,
        // The first turn is two pages long, the second one; after each the lm says the stop it waits at.
        lm: VecDeque::from([
            (7, Some(false)),
            (9, Some(true)),
            (0, None),
            (8, Some(true)),
            (0, None),
        ]),
        voice: Vec::new(),
        wav: Vec::new(),
    };
    s.append(1, mic, &[(Payload::Bytes(vec![1, 2]), 2)], 0)
        .unwrap();
    let events = script.run(&mut s);
    // The voice read the turn's two elements, each as positions of its own after a prompt of nothing, said a
    // code of each and then nothing, which is its stop and no position: the second chunk follows the first
    // code, with no stop token between.  The second is the last of the stretch, and it was told so.
    assert_eq!(
        script.voice,
        vec![
            (vec![-1], 0, vec![], false),
            (vec![11], 1, vec![], false),
            (vec![-1], 2, vec![-1, 11], true),
            (vec![13], 3, vec![], true),
        ]
    );
    // Its stretch over, the wav flushed what it had of it and its output closed: the client has a turn whole.
    assert_eq!(script.wav.last().map(|w| (w.1, w.3)), Some((2, true)));
    assert_eq!(
        (positions(&events, "wav.pcm"), paused(&events, "wav.pcm")),
        (2, 1)
    );
    assert_eq!(
        paused(&events, "lm.text"),
        0,
        "the lm's own voice does not close"
    );
    assert_eq!(
        voice_pages(&s),
        0,
        "the voice went back to its prompt, of nothing"
    );
    assert!(!s.is_empty(), "the call goes on");

    // The next turn: the voice starts from its prompt again, and the wav looks back at nothing of the turn
    // before and takes what there is, short of a stride, since the stretch ends there.
    let (voiced, flushed) = (script.voice.len(), script.wav.len());
    s.append(1, mic, &[(Payload::Bytes(vec![3, 4]), 2)], 0)
        .unwrap();
    let events = script.run(&mut s);
    assert_eq!(script.voice[voiced], (vec![-1], 0, vec![], true));
    assert_eq!(script.wav[flushed].0, 2, "{:?}", &script.wav[flushed..]);
    assert_eq!(script.wav.last().map(|w| (w.1, w.3)), Some((3, true)));
    assert_eq!(
        (positions(&events, "wav.pcm"), paused(&events, "wav.pcm")),
        (1, 1)
    );

    // The caller hangs up: every node is behind a stream that has ended, with nothing left to flush.
    s.close(1, mic).unwrap();
    let events = script.run(&mut s);
    assert_eq!(
        events.last(),
        Some(&Event::Finished { session: 1 }),
        "{events:?}"
    );
    assert_eq!(
        paused(&events, "wav.pcm"),
        0,
        "what ends with the session is not a pause"
    );
    assert!(s.is_empty());
}

#[test]
fn a_stretch_that_ends_while_the_voice_still_speaks_is_ended_by_its_stop() {
    let (mut s, pages, mic) = call();
    let mut script = Script {
        pages,
        // One page for the voice and the turn is over, before the voice has taken a step.
        lm: VecDeque::from([(7, Some(true)), (0, None)]),
        voice: Vec::new(),
        wav: Vec::new(),
    };
    s.append(1, mic, &[(Payload::Bytes(vec![1, 2]), 2)], 0)
        .unwrap();
    let events = script.run(&mut s);
    assert_eq!(
        script.voice,
        vec![(vec![-1], 0, vec![], true), (vec![11], 1, vec![], true)]
    );
    assert_eq!(
        (positions(&events, "wav.pcm"), paused(&events, "wav.pcm")),
        (1, 1)
    );
    assert_eq!(voice_pages(&s), 0);
    // The call ends with the turn it was in: nothing is said twice, and nothing waits.
    s.close(1, mic).unwrap();
    let events = script.run(&mut s);
    assert_eq!(events, vec![Event::Finished { session: 1 }]);
}

/// Two streams the client gives, each read by a window of 2 whose output the client reads.
fn eyes_and_ears() -> (Scheduler, [usize; 2]) {
    let arena = Arena::new(16 * MB, 2 * MB);
    let mut s = Scheduler::new(arena);
    s.register(
        Manifest {
            name: "sense".into(),
            advance: Advance::Window {
                stride: 2,
                lookback: 0,
                first: 1,
            },
            max_num_batched_tokens: 64,
            max_batch_size: 8,
            ..Default::default()
        },
        KNOBS,
    );
    let mut p = Pipeline::default();
    let (mic, cam) = (p.input("mic"), p.input("cam"));
    let heard = p.add("hear", "sense", Some(mic), &["out"], 64)[0];
    let seen = p.add("see", "sense", Some(cam), &["out"], 64)[0];
    p.outputs = vec![heard, seen];
    s.open(
        1,
        p,
        HashMap::new(),
        HashMap::new(),
        HashMap::new(),
        HashMap::new(),
        0,
        HashMap::new(),
    )
    .unwrap();
    (s, [mic, cam])
}

/// Tick until nothing runs, every window step making a position of each it took; (node, fresh, last) of
/// each step, and the events.
fn sense(s: &mut Scheduler) -> (Vec<(usize, u64, bool)>, Vec<Event>) {
    let (mut steps, mut events) = (Vec::new(), Vec::new());
    loop {
        let batches = s.schedule(0);
        events.extend(s.drain_events(0));
        if batches.is_empty() {
            return (steps, events);
        }
        for l in batches {
            let mut outs = Vec::new();
            for step in &l.steps {
                let StepKind::Window { fresh, last, .. } = &step.kind else {
                    panic!("not a window step")
                };
                steps.push((step.node, *fresh, *last));
                outs.push(match *fresh {
                    0 => StepOutput::nothing(),
                    n => StepOutput::elements(vec![(Payload::Bytes(vec![0; n as usize]), n)]),
                });
            }
            s.complete(l.id, outs, 0.001).unwrap();
        }
    }
}

#[test]
fn a_stream_the_client_closed_opens_again_with_what_it_gives_while_another_is_open() {
    let (mut s, [mic, cam]) = eyes_and_ears();
    let frame = |n: u8| [(Payload::Bytes(vec![n; 3]), 3)];
    // The camera gives three positions and is turned off: its reader takes them as a window that starts
    // short, flushes, and its output closes.  The session goes on: the microphone is open.
    s.append(1, cam, &frame(1), 0).unwrap();
    s.close(1, cam).unwrap();
    let (steps, events) = sense(&mut s);
    assert_eq!(steps, vec![(1, 1, false), (1, 1, false), (1, 1, true)]);
    assert_eq!(paused(&events, "see.out"), 1);
    assert!(!s.is_empty());
    // Turned on again, it is read as from the start: short steps first, and nothing of before looked at.
    s.append(1, cam, &frame(2), 0).unwrap();
    let (steps, events) = sense(&mut s);
    assert_eq!(steps, vec![(1, 1, false), (1, 1, false)]);
    assert_eq!(paused(&events, "see.out"), 0);
    // The client closes all it gives: now what closed has ended, and nothing opens it again.
    s.close(1, cam).unwrap();
    s.close(1, mic).unwrap();
    assert_eq!(
        s.append(1, cam, &frame(3), 0),
        Err("stream cam is closed".into())
    );
    let (steps, events) = sense(&mut s);
    assert!(steps.contains(&(1, 1, true)), "{steps:?}");
    assert_eq!(events.last(), Some(&Event::Finished { session: 1 }));
    assert_eq!(paused(&events, "see.out") + paused(&events, "hear.out"), 0);
}

#[test]
fn what_is_said_of_an_element_is_due_when_the_element_is() {
    let (mut s, pages, mic) = call();
    // Position p of the microphone is due at p seconds, and the lm reads two of them at a time: a second
    // element is due two seconds after the first.
    let clock = Clock {
        start_ns: 0,
        rate: 1.0,
        lead_ns: 0,
    };
    s.clock(1, mic, clock).unwrap();
    let mut script = Script {
        pages,
        lm: VecDeque::from([(7, Some(false)), (9, Some(false)), (0, None)]),
        voice: Vec::new(),
        wav: Vec::new(),
    };
    s.append(1, mic, &[(Payload::Bytes(vec![1, 2]), 2)], 0)
        .unwrap();
    let due = |s: &Scheduler, node: usize| {
        let session = &s.sessions[&1];
        let head = session.streams[session.pipeline.nodes[node].outputs[0]].head();
        s.deadline(session, node, head)
    };
    // It has read the element and said a token of what it has to say of it, with more to come.  The rest is
    // an answer to what it read, due when that was: dated by the element after, which it reads only when it
    // has stopped, every step of the answer would be held back for an element's time.
    while script.lm.len() > 2 {
        script.tick(&mut s);
    }
    assert_eq!(due(&s, 1), Some(0));
    // Stopped, it waits: what it says next is of the next element, and due with that.
    script.run(&mut s);
    assert!(script.lm.is_empty());
    assert_eq!(due(&s, 1), Some(2_000_000_000));
}

#[test]
fn a_window_that_emits_pages_waits_for_room_for_a_steps_worth() {
    // Room for three positions between hear and the lm, and hear pushes two a step.
    let (mut s, pages, mic) = call_with(3, 1);
    let mut script = Script {
        pages,
        lm: VecDeque::from([(0, None), (0, None)]),
        voice: Vec::new(),
        wav: Vec::new(),
    };
    let steppers = |batches: &[Batch]| batches.iter().map(|b| b.stepper).collect::<Vec<_>>();
    let answer = |s: &mut Scheduler, script: &mut Script, batch: &Batch| {
        let outs = batch.steps.iter();
        let outs = outs.map(|step| script.answer(batch.stepper, &step.kind));
        s.complete(batch.id, outs.collect(), 0.001).unwrap();
    };
    s.append(1, mic, &[(Payload::Bytes(vec![1, 2]), 2)], 0)
        .unwrap();
    // The lm's prompt and hear's first two positions; then the lm has the element to read, and is slow to.
    loop {
        let batches = s.schedule(0);
        if steppers(&batches) == [LM] && s.sessions[&1].streams[1].head() == 2 {
            // Two more positions come while the lm is still at the first two: one position of room is left,
            // and hear's step would push two.  It waits, and the call goes on.
            s.append(1, mic, &[(Payload::Bytes(vec![3, 4]), 2)], 0)
                .unwrap();
            assert!(s.schedule(0).is_empty(), "hear has no room for its step");
            answer(&mut s, &mut script, &batches[0]);
            break;
        }
        for batch in &batches {
            answer(&mut s, &mut script, batch);
        }
    }
    // The lm has read: there is room, hear takes its step, and the call is whole.
    assert!(steppers(&s.schedule(0)).contains(&HEAR));
    assert!(s.sessions.contains_key(&1));
}

#[test]
fn a_window_may_hand_over_pages_beside_one_a_position() {
    // Hear may make three pages of a step beside the two of its positions: what a second's camera sent, say,
    // with what was heard of it.  It is given five, and what it does not hand over goes back.
    let (mut s, pages, mic) = call();
    s.steppers[HEAR].spec.emit_beside = 3;
    let mut script = Script {
        pages,
        lm: VecDeque::from([(0, None); 8]),
        voice: Vec::new(),
        wav: Vec::new(),
    };
    let slices = |a, b| [(Payload::Bytes(vec![a, b]), 2)];
    s.append(1, mic, &slices(1, 2), 0).unwrap();
    s.append(1, mic, &slices(3, 4), 0).unwrap();
    let free = s.arena.free_chunks();
    let mut given = Vec::new();
    while s.sessions[&1].streams[1].head() < 7 {
        let batches = s.schedule(0);
        assert!(!batches.is_empty(), "the call stopped short");
        for batch in batches {
            let mut outs = Vec::new();
            for step in &batch.steps {
                outs.push(match (batch.stepper, &step.kind) {
                    (HEAR, StepKind::Window { emit, .. }) => {
                        given.push(emit.len());
                        // The first second with all five, the next with the two of its positions.
                        let made = if given.len() == 1 {
                            &emit[..]
                        } else {
                            &emit[..2]
                        };
                        StepOutput::elements(vec![script.pages(made)])
                    }
                    (stepper, kind) => script.answer(stepper, kind),
                });
            }
            s.complete(batch.id, outs, 0.001).unwrap();
        }
    }
    assert_eq!(given, [5, 5]);
    assert!(s.arena.free_chunks() <= free);
    assert!(s.sessions.contains_key(&1));
}

#[test]
fn a_piece_said_several_codes_a_batch_stops_where_less_is_said_than_asked() {
    // The voice may say four codes in a batch, each the next one's input on the device.
    let (mut s, pages, mic) = call_with(64, 4);
    let mut script = Script {
        pages,
        lm: VecDeque::from([(7, Some(false)), (0, None), (8, Some(false)), (0, None)]),
        voice: Vec::new(),
        wav: Vec::new(),
    };
    // Of an element the voice says one code with the chunk, then four of four, then two of four: after
    // those it has nothing more to say.  Of the next, one and then none.
    let mut say = VecDeque::from([
        vec![11],
        vec![12, 13, 14, 15],
        vec![16, 17],
        vec![21],
        vec![],
    ]);
    // Run until nothing does: the voice's steps, as (tokens, start, codes it may say).
    let mut run = |s: &mut Scheduler, script: &mut Script| {
        let mut asked = Vec::new();
        loop {
            let batches = s.schedule(0);
            if batches.is_empty() {
                return asked;
            }
            for batch in batches {
                let mut outs = Vec::new();
                for step in &batch.steps {
                    outs.push(match (batch.stepper, &step.kind) {
                        (
                            VOICE,
                            StepKind::Autoregressive {
                                tokens,
                                start,
                                decode_steps,
                                ..
                            },
                        ) => {
                            asked.push((tokens.clone(), *start, *decode_steps));
                            let codes = say.pop_front().expect("scripted this far");
                            StepOutput::tokens(codes, Vec::new())
                        }
                        (stepper, kind) => script.answer(stepper, kind),
                    });
                }
                s.complete(batch.id, outs, 0.001).unwrap();
            }
        }
    };
    s.append(1, mic, &[(Payload::Bytes(vec![1, 2]), 2)], 0)
        .unwrap();
    assert_eq!(
        run(&mut s, &mut script),
        vec![(vec![-1], 0, 1), (vec![11], 1, 4), (vec![15], 5, 4)]
    );
    // Seven codes said and seven computed, the last among them: it was the input of the step that said
    // nothing, and is not run again.
    let voice = s.sessions[&1].nodes[2].tokens();
    assert_eq!(voice.tokens, vec![-1, 11, 12, 13, 14, 15, 16, 17]);
    assert_eq!(voice.num_computed_tokens, 8);
    // The next element is read after them, and a piece of one code and then none is a piece like any other.
    s.append(1, mic, &[(Payload::Bytes(vec![3, 4]), 2)], 0)
        .unwrap();
    assert_eq!(
        run(&mut s, &mut script),
        vec![(vec![-1], 8, 1), (vec![21], 9, 4)]
    );
    let voice = s.sessions[&1].nodes[2].tokens();
    assert_eq!((voice.tokens.len(), voice.num_computed_tokens), (10, 10));
}

#[test]
fn a_window_takes_what_a_writer_that_stopped_has_said() {
    // The wav takes two codes a step, and the voice says one of an element and stops.
    let (mut s, pages, mic) = call();
    let mut script = Script {
        pages,
        lm: VecDeque::from([(7, Some(false)), (0, None), (8, Some(false)), (0, None)]),
        voice: Vec::new(),
        wav: Vec::new(),
    };
    s.append(1, mic, &[(Payload::Bytes(vec![1, 2]), 2)], 0)
        .unwrap();
    let events = script.run(&mut s);
    // The voice has nothing more to say until the lm speaks again: the one code is all there is, and is heard
    // now, not when a second has come to fill the stride.
    assert_eq!(script.wav, vec![(0, 1, 1, false)]);
    assert_eq!(positions(&events, "wav.pcm"), 1);
    // The next is taken as it is said too, with the one before it to look back at.
    s.append(1, mic, &[(Payload::Bytes(vec![3, 4]), 2)], 0)
        .unwrap();
    script.run(&mut s);
    assert_eq!(script.wav, vec![(0, 1, 1, false), (0, 2, 1, false)]);
}

/// Stream `name` of the call.
fn stream(s: &Scheduler, name: &str) -> usize {
    s.sessions[&1].pipeline.find(name).unwrap()
}

/// The pages of KV the lm of the call holds.
fn lm_pages(s: &Scheduler) -> usize {
    s.sessions[&1].nodes[1].tokens().pages.len()
}

#[test]
fn a_stream_its_reader_closes_ends_its_stretch_as_far_as_who_began_it() {
    let (mut s, pages, mic) = call();
    let mut script = Script {
        pages,
        // A turn the lm is in the middle of: a page for the voice, and more to come.  Then, cut short, its
        // next turn, a page long.
        lm: VecDeque::from([(7, Some(false)), (0, None), (8, Some(true)), (0, None)]),
        voice: Vec::new(),
        wav: Vec::new(),
    };
    s.append(1, mic, &[(Payload::Bytes(vec![1, 2]), 2)], 0)
        .unwrap();
    let events = script.run(&mut s);
    // The voice has said a code of the turn's first page, and holds what it read and said; the wav has
    // taken the code, since the voice says no more until the lm does.
    assert_eq!(script.voice.len(), 2);
    assert!(voice_pages(&s) > 0);
    assert_eq!(script.wav, vec![(0, 1, 1, false)]);
    assert_eq!(positions(&events, "wav.pcm"), 1);
    let held = lm_pages(&s);

    // The client wants no more of what it is hearing.
    let pcm = stream(&s, "wav.pcm");
    s.close(1, pcm).unwrap();
    let events = s.drain_events(0);
    // The stretch is over all the way up to the lm's second output: the voice is back at its prompt and
    // the code it said goes unread, and the client is told the stretch it was reading is whole.
    assert_eq!(paused(&events, "wav.pcm"), 1);
    assert_eq!(voice_pages(&s), 0);
    assert!(s.schedule(0).is_empty(), "nothing is made of what was cut");
    assert!(s.sessions[&1].streams[stream(&s, "lm.hidden")]
        .closed()
        .is_some());
    // The lm is not taken back: it holds what it read and said, and reads on.
    assert_eq!(lm_pages(&s), held);
    assert!(s.sessions[&1].streams[stream(&s, "lm.text")]
        .closed()
        .is_none());
    // Closed twice, it is closed: nothing more happens.
    s.close(1, pcm).unwrap();
    assert!(s.drain_events(0).is_empty());

    // Its next step tells its stepper, once; and the turn it then begins is a stretch like any other.
    s.append(1, mic, &[(Payload::Bytes(vec![3, 4]), 2)], 0)
        .unwrap();
    let (mut told, mut events) = (Vec::new(), Vec::new());
    loop {
        let batches = s.schedule(0);
        events.extend(s.drain_events(0));
        if batches.is_empty() {
            break;
        }
        for l in batches {
            let answer = |step: &Step| {
                if let StepKind::Autoregressive { cut, .. } = &step.kind {
                    if l.stepper == LM {
                        told.push(*cut);
                    }
                }
                script.answer(l.stepper, &step.kind)
            };
            let outs = l.steps.iter().map(answer).collect();
            s.complete(l.id, outs, 0.001).unwrap();
        }
    }
    assert_eq!(told.iter().filter(|&&cut| cut).count(), 1, "{told:?}");
    assert!(told[0]);
    // The client is told where: the first token the lm said knowing it.
    let cuts: Vec<u64> = events
        .iter()
        .filter_map(|e| match e {
            Event::Cut { stream, pos, .. } if stream == "lm.text" => Some(*pos),
            _ => None,
        })
        .collect();
    let first = events.iter().find_map(|e| match e {
        Event::Output {
            stream, element, ..
        } if stream == "lm.text" => Some(element.pos),
        _ => None,
    });
    assert_eq!((cuts.len(), cuts.first().copied()), (1, first));
    assert_eq!(script.voice[2], (vec![-1], 0, vec![], true));
    assert_eq!(
        (positions(&events, "wav.pcm"), paused(&events, "wav.pcm")),
        (1, 1)
    );
    s.close(1, mic).unwrap();
    assert_eq!(script.run(&mut s), vec![Event::Finished { session: 1 }]);
}

#[test]
fn a_step_in_flight_when_its_stretch_is_cut_lands_on_nothing() {
    let (mut s, pages, mic) = call();
    let mut script = Script {
        pages,
        lm: VecDeque::from([(7, Some(false)), (0, None)]),
        voice: Vec::new(),
        wav: Vec::new(),
    };
    s.append(1, mic, &[(Payload::Bytes(vec![1, 2]), 2)], 0)
        .unwrap();
    // Run until the voice has a step out, reading the page the lm gave it; the cut comes while it is out.
    let flying = loop {
        let mut batches = s.schedule(0);
        assert!(!batches.is_empty(), "the voice never stepped");
        if let Some(at) = batches.iter().position(|l| l.stepper == VOICE) {
            break batches.swap_remove(at);
        }
        for l in batches {
            let answer = |step: &Step| script.answer(l.stepper, &step.kind);
            let outs = l.steps.iter().map(answer).collect();
            s.complete(l.id, outs, 0.001).unwrap();
        }
    };
    s.close(1, stream(&s, "wav.pcm")).unwrap();
    let answer = |step: &Step| script.answer(VOICE, &step.kind);
    let outs = flying.steps.iter().map(answer).collect();
    s.complete(flying.id, outs, 0.001).unwrap();
    // What it said was said of a turn that is over: it is not a code of the call, and the voice holds nothing.
    assert_eq!(s.sessions[&1].streams[stream(&s, "voice.codes")].head(), 0);
    assert_eq!(voice_pages(&s), 0);
    let events = script.run(&mut s);
    assert_eq!(
        (positions(&events, "wav.pcm"), paused(&events, "wav.pcm")),
        (0, 1)
    );
    assert!(!s.is_empty(), "the call goes on");
}

#[test]
fn what_a_cut_node_made_while_its_step_was_out_is_dropped() {
    let (mut s, pages, mic) = call();
    let mut script = Script {
        pages,
        // A turn begun, and a page more of it said by a step that is out when the cut comes.
        lm: VecDeque::from([
            (7, Some(false)),
            (8, Some(false)),
            (0, None),
            (0, None),
            (0, None),
        ]),
        voice: Vec::new(),
        wav: Vec::new(),
    };
    s.append(1, mic, &[(Payload::Bytes(vec![1, 2]), 2)], 0)
        .unwrap();
    let hidden = stream(&s, "lm.hidden");
    let flying = loop {
        let mut batches = s.schedule(0);
        assert!(!batches.is_empty(), "the lm never said its second page");
        let at = batches.iter().position(|l| {
            l.stepper == LM
                && l.steps
                    .iter()
                    .any(|step| matches!(step.kind, StepKind::Autoregressive { sample: true, .. }))
        });
        if let (Some(at), 1) = (at, s.sessions[&1].streams[hidden].head()) {
            break batches.swap_remove(at);
        }
        for l in batches {
            let answer = |step: &Step| script.answer(l.stepper, &step.kind);
            let outs = l.steps.iter().map(answer).collect();
            s.complete(l.id, outs, 0.001).unwrap();
        }
    };
    let free = s.arena.available(script.pages);
    s.close(1, stream(&s, "wav.pcm")).unwrap();
    let answer = |step: &Step| script.answer(LM, &step.kind);
    let outs = flying.steps.iter().map(answer).collect();
    s.complete(flying.id, outs, 0.001).unwrap();
    // The page it said belongs to a turn that is over: the voice is not given it, and the arena has it back.
    let head = s.sessions[&1].streams[hidden].head();
    assert_eq!(head, 1);
    assert!(s.sessions[&1].streams[hidden].closed().is_some());
    assert!(s.arena.available(script.pages) > free);
    // Its next step tells it, and the client hears where.
    s.append(1, mic, &[(Payload::Bytes(vec![3, 4]), 2)], 0)
        .unwrap();
    let events = script.run(&mut s);
    assert!(events
        .iter()
        .any(|e| matches!(e, Event::Cut { stream, .. } if stream == "lm.text")));
    assert_eq!(s.sessions[&1].streams[hidden].head(), 1);
}

#[test]
fn a_reader_that_wants_no_more_of_a_node_that_reads_nothing_ends_it() {
    let mut arena = Arena::new(16 * MB, 2 * MB);
    let kv = arena.class("kv", 512 * 1024);
    let mut s = Scheduler::new(arena);
    s.register(
        Manifest {
            name: "lm".into(),
            advance: Advance::Autoregressive,
            kv_class: Some(kv),
            tokens_per_page: 4,
            max_num_batched_tokens: 64,
            max_batch_size: 8,
            decode_steps: 1,
            per_element: 1,
            ..Default::default()
        },
        KNOBS,
    );
    s.register(
        Manifest {
            name: "wav".into(),
            advance: Advance::Window {
                stride: 2,
                lookback: 0,
                first: 0,
            },
            max_num_batched_tokens: 64,
            max_batch_size: 8,
            ..Default::default()
        },
        KNOBS,
    );
    let mut p = Pipeline::default();
    let text = p.add("lm", "lm", None, &["text"], 64)[0];
    let pcm = p.add("wav", "wav", Some(text), &["pcm"], 64)[0];
    p.outputs = vec![pcm];
    let sampling = SamplingParams {
        max_new: 1000,
        ..Default::default()
    };
    s.open(
        1,
        p,
        HashMap::from([(0, Payload::Tokens(vec![5]))]),
        HashMap::from([(0, sampling)]),
        HashMap::new(),
        HashMap::new(),
        0,
        HashMap::new(),
    )
    .unwrap();
    // It speaks until it is asked for no more: there is no next stretch for it to wait for, and it is over.
    for _ in 0..6 {
        for l in s.schedule(0) {
            let answer = |step: &Step| match &step.kind {
                StepKind::Autoregressive { .. } => StepOutput::token(7),
                StepKind::Window { fresh, .. } => {
                    StepOutput::elements(vec![(Payload::Bytes(vec![0; *fresh as usize]), *fresh)])
                }
                StepKind::Denoise { .. } => unreachable!(),
            };
            let outs = l.steps.iter().map(answer).collect();
            s.complete(l.id, outs, 0.001).unwrap();
        }
    }
    assert!(s
        .drain_events(0)
        .iter()
        .any(|e| matches!(e, Event::Output { .. })));
    s.close(1, pcm).unwrap();
    assert_eq!(
        s.drain_events(0).last(),
        Some(&Event::Finished { session: 1 })
    );
    assert!(s.is_empty());
}
