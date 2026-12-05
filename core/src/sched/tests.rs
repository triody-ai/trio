use super::*;
use crate::page::Arena;
use std::collections::BTreeMap;

const MB: usize = 1 << 20;

fn sched(arena_mb: usize, max_num_batched_tokens: u32) -> (Scheduler, StepperId, ClassId) {
    let mut arena = Arena::new(arena_mb * MB, 2 * MB);
    let kv = arena.class("kv", 512 * 1024);
    let mut s = Scheduler::new(arena);
    let id = s.register(
        Manifest {
            name: "ar".into(),
            kv_class: Some(kv),
            tokens_per_page: 4,
            state_bytes_per_token: 1000,
            max_num_batched_tokens,
            max_batch_size: 8,
            emit_extra: 2,
            decode_steps: 1,
            per_element: 1,
            ..Default::default()
        },
        KNOBS,
    );
    (s, id, kv)
}

fn lm_pipeline() -> Pipeline {
    let mut p = Pipeline::default();
    p.outputs = p.add("ar", "ar", None, &["tokens"], 1 << 20);
    p
}

fn open(s: &mut Scheduler, id: u64, prompt: &[i32], max_new: u32) {
    knock(s, id, prompt, max_new).unwrap();
}

/// `open`, with what the door said.
fn knock(s: &mut Scheduler, id: u64, prompt: &[i32], max_new: u32) -> Result<(), NotOpened> {
    let mut prompts = HashMap::new();
    prompts.insert(0, Payload::Tokens(prompt.to_vec()));
    let mut sampling = HashMap::new();
    sampling.insert(
        0,
        SamplingParams {
            max_new,
            eos: vec![-1],
            ..Default::default()
        },
    );
    s.open(
        id,
        lm_pipeline(),
        prompts,
        sampling,
        HashMap::new(),
        HashMap::new(),
        0,
        HashMap::new(),
    )
}

/// Run the scheduler with a fake model that always samples `tok`.
fn run(s: &mut Scheduler, tok: i32, max_ticks: usize) -> Vec<Event> {
    let mut events = Vec::new();
    for _ in 0..max_ticks {
        let batches = s.schedule(0);
        if batches.is_empty() {
            break;
        }
        for l in batches {
            let outs = l
                .steps
                .iter()
                .map(|r| match &r.kind {
                    StepKind::Autoregressive { sample: true, .. } => StepOutput::token(tok),
                    StepKind::Autoregressive { .. } => StepOutput::nothing(),
                    _ => unreachable!("the pipelines run this way are one autoregressive node"),
                })
                .collect();
            s.complete(l.id, outs, 0.001).unwrap();
        }
        events.extend(s.drain_events(0));
    }
    events
}

#[test]
fn window_steps_grow_from_first_to_stride() {
    let steps: Vec<u64> = [0, 24, 48, 96, 192, 312]
        .iter()
        .map(|&c| window_step(120, 24, c))
        .collect();
    assert_eq!(steps, vec![24, 24, 48, 96, 120, 120]);
    assert_eq!(window_step(120, 0, 0), 120);
}

#[test]
fn a_node_advances_as_its_stepper_says_and_reads_what_that_needs() {
    let mut s = window_sched();
    let mut p = Pipeline::default();
    p.outputs = p.add("window", "window", None, &["out"], 8);
    let err = s.open(
        1,
        p,
        HashMap::new(),
        HashMap::new(),
        HashMap::new(),
        HashMap::new(),
        0,
        HashMap::new(),
    );
    assert_eq!(err, Err("node window has no stream to step over".into()));
    let mut p = lm_pipeline();
    p.add("downstream", "ar", Some(0), &["tokens"], 8);
    let mut prompts = HashMap::new();
    prompts.insert(0, Payload::Tokens(vec![1]));
    let err = s.open(
        1,
        p,
        prompts,
        HashMap::new(),
        HashMap::new(),
        HashMap::new(),
        0,
        HashMap::new(),
    );
    assert_eq!(err, Err("node downstream needs a prompt of tokens".into()));
    let bad = Advance::Window {
        stride: 2,
        lookback: 0,
        first: 3,
    };
    assert!(
        bad.check().is_err()
            && Advance::Denoise {
                num_inference_steps: 0
            }
            .check()
            .is_err()
    );
}

#[test]
fn prefill_is_chunked_then_decodes() {
    let (mut s, _, kv) = sched(8, 5);
    open(&mut s, 1, &[1, 2, 3, 4, 5, 6, 7], 3);
    let l = s.schedule(0);
    assert_eq!(l.len(), 1);
    let StepKind::Autoregressive {
        tokens,
        start,
        sample,
        pages,
        ..
    } = &l[0].steps[0].kind
    else {
        panic!()
    };
    assert_eq!(
        (tokens.as_slice(), *start, *sample),
        ([1, 2, 3, 4, 5].as_slice(), 0, false)
    );
    assert_eq!(pages.len(), 2);
    s.complete(l[0].id, vec![StepOutput::nothing()], 0.001)
        .unwrap();
    let l = s.schedule(0);
    let StepKind::Autoregressive {
        tokens,
        start,
        sample,
        pages,
        ..
    } = &l[0].steps[0].kind
    else {
        panic!()
    };
    assert_eq!(
        (tokens.as_slice(), *start, *sample),
        ([6, 7].as_slice(), 5, true)
    );
    assert_eq!(pages.len(), 2);
    s.complete(l[0].id, vec![StepOutput::token(9)], 0.001)
        .unwrap();
    let l = s.schedule(0);
    let StepKind::Autoregressive {
        tokens,
        start,
        pages,
        ..
    } = &l[0].steps[0].kind
    else {
        panic!()
    };
    assert_eq!((tokens.as_slice(), *start), ([9].as_slice(), 7));
    assert_eq!(pages.len(), 2);
    s.complete(l[0].id, vec![StepOutput::token(9)], 0.001)
        .unwrap();
    let events = run(&mut s, 9, 10);
    assert_eq!(events.last(), Some(&Event::Finished { session: 1 }));
    assert_eq!(
        events
            .iter()
            .filter(|e| matches!(e, Event::Output { .. }))
            .count(),
        3
    );
    assert!(s.is_empty());
    // Everything freed except what the index holds: 10 tokens, 2 full blocks.
    assert_eq!(s.arena.available(kv), 16 - 2);
}

#[test]
fn eos_and_max_new_finish_the_request() {
    let (mut s, _, _) = sched(8, 64);
    open(&mut s, 1, &[1, 2, 3], 100);
    let ev = run(&mut s, -1, 10);
    assert_eq!(
        ev,
        vec![
            Event::Output {
                session: 1,
                stream: "ar.tokens".into(),
                element: ElementOut {
                    pos: 0,
                    len: 1,
                    payload: Payload::Tokens(vec![-1])
                }
            },
            Event::Finished { session: 1 }
        ]
    );
    open(&mut s, 2, &[1, 2, 3], 4);
    let ev = run(&mut s, 7, 10);
    assert_eq!(
        ev.iter()
            .filter(|e| matches!(e, Event::Output { .. }))
            .count(),
        4
    );
    assert_eq!(ev.last(), Some(&Event::Finished { session: 2 }));
}

#[test]
fn a_prompt_is_whole_at_submit_and_only_a_given_stream_takes_more() {
    let (mut s, _, _) = sched(8, 64);
    open(&mut s, 1, &[1, 2], 1);
    assert_eq!(
        s.append(1, 0, &[(Payload::Tokens(vec![3]), 1)], 0),
        Err("the client cannot give ar.tokens, which a node writes".into())
    );
    for prompt in [None, Some(Payload::Tokens(vec![]))] {
        let prompts: HashMap<usize, Payload> = prompt.into_iter().map(|p| (0, p)).collect();
        let err = s.open(
            2,
            lm_pipeline(),
            prompts,
            HashMap::new(),
            HashMap::new(),
            HashMap::new(),
            0,
            HashMap::new(),
        );
        assert_eq!(err, Err("node ar needs a prompt of tokens".into()));
    }
}

#[test]
fn the_door_holds_as_many_sessions_as_it_was_told_and_none_once_it_has_shut() {
    let (mut s, _, _) = sched(8, 64);
    assert_eq!(s.room(), None, "unless told, as many as come");
    s.turn(|k| k.sessions = Some(2));
    open(&mut s, 1, &[1, 2], 1);
    open(&mut s, 2, &[1, 2], 3);
    assert_eq!(s.room(), Some(0));
    assert_eq!(
        knock(&mut s, 3, &[1, 2], 1),
        Err(NotOpened::Refused(Refusal::Sessions))
    );
    // A session that cannot run is told so, full or not: that is its own to mend.
    assert_eq!(
        knock(&mut s, 3, &[], 1),
        Err("node ar needs a prompt of tokens".into())
    );
    // Refused, it left nothing behind, and the two that are open run as if it had never come.
    assert_eq!(s.len(), 2);
    let l = s.schedule(0);
    assert_eq!(l[0].steps.len(), 2);
    s.complete(l[0].id, vec![StepOutput::token(7); 2], 0.001)
        .unwrap();
    assert!(s.drain_events(0).contains(&Event::Finished { session: 1 }));
    // One ended: there is room for one.
    assert_eq!(s.room(), Some(1));
    open(&mut s, 3, &[1, 2], 1);

    s.shut();
    assert_eq!(s.room(), Some(0));
    assert_eq!(
        knock(&mut s, 4, &[1, 2], 1),
        Err(NotOpened::Refused(Refusal::Closing))
    );
    // Shut, it empties: what is open runs to its end.
    let events = run(&mut s, 7, 10);
    for id in [2, 3] {
        assert!(events.contains(&Event::Finished { session: id }));
    }
    assert!(s.is_empty());
    s.turn(|k| k.sessions = None);
    assert_eq!(
        knock(&mut s, 5, &[1, 2], 1),
        Err(NotOpened::Refused(Refusal::Closing)),
        "shut is for good"
    );
}

#[test]
fn the_door_holds_no_more_sessions_than_a_stepper_has_slots_for() {
    // A stepper that keeps a session's state in a slot of its own has only so many: told nothing, the door
    // holds that many, and one more is refused there and not failed at the step that finds no slot.
    let (mut s, _, _) = sched(8, 64);
    assert_eq!(s.room(), None);
    s.steppers[0].spec.slots = 2;
    assert_eq!(s.room(), Some(2));
    let knock = |s: &mut Scheduler, id| {
        s.open(
            id,
            lm_pipeline(),
            HashMap::from([(0, Payload::Tokens(vec![1, 2]))]),
            HashMap::new(),
            HashMap::new(),
            HashMap::new(),
            0,
            HashMap::new(),
        )
    };
    knock(&mut s, 1).unwrap();
    knock(&mut s, 2).unwrap();
    assert_eq!(knock(&mut s, 3), Err(NotOpened::Refused(Refusal::Sessions)));
    // Told to hold fewer, it holds fewer; told more, no more than there are slots.
    s.turn(|k| k.sessions = Some(1));
    assert_eq!(s.room(), Some(0));
    s.turn(|k| k.sessions = Some(9));
    assert_eq!(s.room(), Some(0));
    s.abort(2, "aborted");
    assert_eq!(s.room(), Some(1));
}

#[test]
fn what_is_handed_over_is_counted_and_what_comes_after_its_time_is_late() {
    let (mut s, _, _) = sched(8, 64);
    s.turn(|k| k.sessions = Some(2));
    // Two answers of three tokens.  One has a listener: its tokens are due at 1.0 s, 1.1, 1.2.
    let dated = |s: &mut Scheduler, id, clock: Option<Clock>| {
        s.open(
            id,
            lm_pipeline(),
            HashMap::from([(0, Payload::Tokens(vec![1, 2]))]),
            HashMap::from([(
                0,
                SamplingParams {
                    max_new: 3,
                    eos: vec![-1],
                    ..Default::default()
                },
            )]),
            clock.into_iter().map(|c| (0, c)).collect(),
            HashMap::new(),
            500_000_000, // opened at 0.5 s
            HashMap::new(),
        )
    };
    let clock = Clock {
        start_ns: 1_000_000_000,
        rate: 10.0,
        lead_ns: 0,
    };
    dated(&mut s, 1, Some(clock)).unwrap();
    dated(&mut s, 2, None).unwrap();
    assert_eq!(
        dated(&mut s, 3, None),
        Err(NotOpened::Refused(Refusal::Sessions))
    );
    // A batch a token, both sessions in each; the tokens are read at 0.9 s, 1.1 and 1.35.
    for read_at in [900_000_000, 1_100_000_000, 1_350_000_000] {
        let l = s.schedule(0);
        s.complete(l[0].id, vec![StepOutput::token(7); 2], 0.003)
            .unwrap();
        s.drain_events(read_at);
    }
    assert!(s.is_empty());
    let c = &s.counts;
    assert_eq!(c.opened, 2);
    assert_eq!(c.refused["sessions"], 1);
    assert_eq!(c.refused.values().sum::<u64>(), 1);
    assert_eq!(c.closed, BTreeMap::from([("finished".to_string(), 2)]));
    // Six tokens on the one stream.  Three had a time: two met it (on the stroke is on time), and the
    // last came 150 ms after, between 80 and 160.
    let tokens = &c.streams["ar.tokens"];
    assert_eq!((tokens.positions, tokens.late), (6, 1));
    assert_eq!(tokens.lateness.count(), 3);
    assert_eq!(
        (tokens.lateness.counts[0], tokens.lateness.counts[6]),
        (2, 1)
    );
    assert!((tokens.lateness.sum - 0.15).abs() < 1e-9);
    // A first token a session, 0.4 s after it opened.
    assert_eq!(tokens.first.count(), 2);
    assert_eq!(tokens.first.counts[4], 2, "at 0.4 s");
    // Three batches of two rows, 3 ms each.
    let ran = &c.steppers[0];
    assert_eq!((ran.rows.count(), ran.rows.counts[1]), (3, 3));
    assert_eq!(ran.seconds.counts[2], 3, "under 4 ms");
    // A session ended from outside is counted over by the word it was ended with.
    s.turn(|k| k.sessions = None);
    dated(&mut s, 4, None).unwrap();
    s.abort(4, "idle");
    s.abort(4, "idle"); // gone already: once
    assert_eq!(s.counts.closed["idle"], 1);
    assert_eq!(s.counts.preemptions, 0);
    // Counted from here, nothing has happened yet, to the same steppers.
    s.recount();
    assert_eq!(s.counts.opened, 0);
    assert!(s.counts.closed.is_empty() && s.counts.streams.is_empty());
    assert_eq!(
        (s.counts.steppers.len(), s.counts.steppers[0].rows.count()),
        (1, 0)
    );
}

#[test]
fn requests_share_a_launch_and_respect_the_budget() {
    let (mut s, _, _) = sched(8, 6);
    open(&mut s, 1, &[1, 2, 3, 4], 1);
    open(&mut s, 2, &[5, 6, 7, 8], 1);
    let l = s.schedule(0);
    assert_eq!(l[0].steps.len(), 2);
    let StepKind::Autoregressive { tokens, .. } = &l[0].steps[0].kind else {
        panic!()
    };
    assert_eq!(tokens.len(), 4);
    let StepKind::Autoregressive { tokens, .. } = &l[0].steps[1].kind else {
        panic!()
    };
    assert_eq!(tokens.len(), 2);
    assert_eq!(l[0].resource.tokens, 6);
}

#[test]
fn a_position_may_carry_several_tokens() {
    let (mut s, _, _) = sched(8, 64);
    open(&mut s, 1, &[1, 2], 2);
    let l = s.schedule(0);
    s.complete(l[0].id, vec![StepOutput::position(vec![7, 30, 31])], 0.001)
        .unwrap();
    let l = s.schedule(0);
    let StepKind::Autoregressive { tokens, .. } = &l[0].steps[0].kind else {
        panic!()
    };
    assert_eq!(
        tokens,
        &vec![7],
        "the node continues from the position's first token"
    );
    s.complete(l[0].id, vec![StepOutput::position(vec![8, 40, 41])], 0.001)
        .unwrap();
    let positions: Vec<Payload> = s
        .drain_events(0)
        .into_iter()
        .filter_map(|e| match e {
            Event::Output { element, .. } => Some(element.payload),
            _ => None,
        })
        .collect();
    assert_eq!(
        positions,
        vec![
            Payload::Tokens(vec![7, 30, 31]),
            Payload::Tokens(vec![8, 40, 41])
        ]
    );
}

#[test]
fn a_decode_row_takes_several_steps_and_stops_at_the_end() {
    let (mut s, id, _) = sched(8, 64);
    s.steppers[id].spec.decode_steps = 4;
    let mut prompts = HashMap::new();
    prompts.insert(0, Payload::Tokens(vec![5, 6, 7]));
    let mut sampling = HashMap::new();
    sampling.insert(
        0,
        SamplingParams {
            max_new: 9,
            eos: vec![99],
            ..Default::default()
        },
    );
    s.open(
        1,
        lm_pipeline(),
        prompts,
        sampling,
        HashMap::new(),
        HashMap::new(),
        0,
        HashMap::new(),
    )
    .unwrap();
    let shape = |l: &Batch| match &l.steps[0].kind {
        StepKind::Autoregressive {
            decode_steps: steps,
            start,
            pages,
            ..
        } => (*steps, *start, pages.len()),
        _ => panic!(),
    };
    // The prompt samples one token; decode then takes four a batch, with pages for all four.
    let l = s.schedule(0).remove(0);
    assert_eq!(shape(&l).0, 1);
    s.complete(l.id, vec![StepOutput::token(10)], 0.001)
        .unwrap();
    let l = s.schedule(0).remove(0);
    assert_eq!(shape(&l), (4, 3, 2)); // positions 3..7 over pages of four
    s.complete(
        l.id,
        vec![StepOutput::tokens(vec![11, 12, 13, 14], Vec::new())],
        0.001,
    )
    .unwrap();
    // Four tokens in: the next batch starts after them; nine at most, so four left.
    let l = s.schedule(0).remove(0);
    assert_eq!(shape(&l), (4, 7, 3));
    // The end in the middle finishes the answer; what came after it is dropped.
    s.complete(
        l.id,
        vec![StepOutput::tokens(vec![15, 99, 16], Vec::new())],
        0.001,
    )
    .unwrap();
    let out: Vec<i32> = s
        .drain_events(0)
        .into_iter()
        .filter_map(|e| match e {
            Event::Output { element, .. } => match element.payload {
                Payload::Tokens(t) => Some(t[0]),
                _ => None,
            },
            _ => None,
        })
        .collect();
    assert_eq!(out, [10, 11, 12, 13, 14, 15, 99]);
    assert!(s.schedule(0).is_empty());
}

#[test]
fn a_penalized_row_gets_its_distinct_tokens() {
    let (mut s, _, _) = sched(8, 64);
    let mut prompts = HashMap::new();
    prompts.insert(0, Payload::Tokens(vec![5, 3, 5, 9]));
    let mut sampling = HashMap::new();
    sampling.insert(
        0,
        SamplingParams {
            max_new: 4,
            eos: vec![-1],
            repetition_penalty: 1.1,
            ..Default::default()
        },
    );
    s.open(
        1,
        lm_pipeline(),
        prompts,
        sampling,
        HashMap::new(),
        HashMap::new(),
        0,
        HashMap::new(),
    )
    .unwrap();
    let mut seen = Vec::new();
    for tok in [3, 7, 7] {
        let l = s.schedule(0).remove(0);
        let StepKind::Autoregressive { context, .. } = &l.steps[0].kind else {
            panic!()
        };
        seen.push(context.clone());
        s.complete(l.id, vec![StepOutput::token(tok)], 0.001)
            .unwrap();
    }
    // The prompt chunk samples too; then each decode step: the set before its token, not the history.
    assert_eq!(seen, [vec![], vec![3, 5, 9], vec![3, 5, 9]]);
}

#[test]
fn deadlines_order_the_batch() {
    let (mut s, _, _) = sched(8, 64);
    open(&mut s, 1, &[1, 2], 1);
    let mut prompts = HashMap::new();
    prompts.insert(0, Payload::Tokens(vec![3, 4]));
    let mut clocks = HashMap::new();
    clocks.insert(
        0,
        Clock {
            start_ns: 1_000,
            rate: 10.0,
            lead_ns: 0,
        },
    );
    s.open(
        2,
        lm_pipeline(),
        prompts,
        HashMap::new(),
        clocks,
        HashMap::new(),
        5,
        HashMap::new(),
    )
    .unwrap();
    let l = s.schedule(0);
    assert_eq!(l[0].steps[0].session, 2);
    assert_eq!(l[0].steps[1].session, 1);
}

/// Two prompts of two tokens due at `due_ns`, on a stepper that has learned a step costs 10 ms.
fn two_dated_prompts(due_ns: u64) -> Scheduler {
    two_dated_prompts_costing(due_ns, 0.0, 0.01)
}

/// Two prompts due together, on a stepper whose step has cost `fixed + per_row * rows` seconds.
fn two_dated_prompts_costing(due_ns: u64, fixed: f64, per_row: f64) -> Scheduler {
    let (mut s, _, _) = sched(8, 64);
    for round in 0..4 {
        for k in 1..=12u64 {
            let r = Resource {
                rows: k,
                tokens: 2 * k,
                tokens_ctx: 4 * k + 2 * round * k,
                state_bytes: 0,
            };
            s.steppers[0].cost.update(r, fixed + per_row * k as f64);
        }
    }
    for id in 1..=2 {
        let mut prompts = HashMap::new();
        prompts.insert(0, Payload::Tokens(vec![3, 4]));
        let mut clocks = HashMap::new();
        clocks.insert(
            0,
            Clock {
                start_ns: due_ns,
                rate: 10.0,
                lead_ns: 0,
            },
        );
        s.open(
            id,
            lm_pipeline(),
            prompts,
            HashMap::new(),
            clocks,
            HashMap::new(),
            0,
            HashMap::new(),
        )
        .unwrap();
    }
    s
}

#[test]
fn a_batch_with_slack_but_nothing_coming_goes_now() {
    let (mut s, _, _) = sched(8, 64);
    // Two dated sessions: text due at 1 s and 2 s on the clock, each a token a second.
    for (id, start) in [(1u64, 1_000_000_000u64), (2, 2_000_000_000)] {
        let mut prompts = HashMap::new();
        prompts.insert(0, Payload::Tokens(vec![1, 2]));
        let mut sampling = HashMap::new();
        sampling.insert(
            0,
            SamplingParams {
                max_new: 4,
                eos: vec![],
                ..Default::default()
            },
        );
        let mut clocks = HashMap::new();
        clocks.insert(
            0,
            Clock {
                start_ns: start,
                rate: 1.0,
                lead_ns: 0,
            },
        );
        s.open(
            id,
            lm_pipeline(),
            prompts,
            sampling,
            clocks,
            HashMap::new(),
            0,
            HashMap::new(),
        )
        .unwrap();
    }
    // Without a prediction (no samples, no period) nothing is held: the prompts run at once.
    let l = s.schedule(0);
    assert_eq!(l.len(), 1);
    assert_eq!(l[0].steps.len(), 2);
    assert_eq!(s.wake(), None);
    s.complete(
        l[0].id,
        vec![StepOutput::token(5), StepOutput::token(5)],
        0.01,
    )
    .unwrap();
    // The prompts made position 0 of each.  With a period of 10 ms, position 1 (due at 2 s and 3 s) has
    // slack; but no stream the client gives is open, so nothing more is coming that waiting could take
    // along, and the batch goes now rather than idle the stepper until 2 s.
    s.steppers[0].spec.period = Some(0.01);
    let l = s.schedule(0);
    assert_eq!(l.len(), 1, "both steps go in one batch");
    assert_eq!(l[0].steps.len(), 2);
    assert_eq!(s.wake(), None);
    s.complete(
        l[0].id,
        vec![StepOutput::token(5), StepOutput::token(5)],
        0.01,
    )
    .unwrap();
    // An undated session beside them: the batch goes now, as before, and takes the dated along.
    open(&mut s, 3, &[7, 8, 9], 2);
    let l = s.schedule(2_000_000_000);
    assert_eq!(l.len(), 1);
    assert_eq!(l[0].steps.len(), 3);
    assert_eq!(s.wake(), None);
}

#[test]
fn a_row_that_would_make_an_on_time_batch_late_waits() {
    let mut s = two_dated_prompts(1_000_000_000 + 15_000_000); // 15 ms of slack: room for one step
    assert_eq!(s.schedule(1_000_000_000)[0].steps.len(), 1);
}

#[test]
fn steps_due_together_are_not_split_when_a_step_costs_the_same_for_one_row_as_for_two() {
    // A step is 30 ms and a millisecond a row; the two are due in 31.5 ms.  One row makes it (31 ms), two
    // would be half a millisecond late.  Split, the second waits out a 31 ms step of its own to save the
    // first that half millisecond: it rides.
    let mut s = two_dated_prompts_costing(1_000_000_000 + 31_500_000, 0.03, 0.001);
    assert_eq!(s.schedule(1_000_000_000)[0].steps.len(), 2);
}

#[test]
fn a_batch_late_anyway_still_batches() {
    let mut s = two_dated_prompts(0); // due long ago: splitting would make the second later still
    assert_eq!(s.schedule(1_000_000_000)[0].steps.len(), 2);
}

#[test]
fn admission_waits_for_memory() {
    // 2 chunks of 2 MB = 8 pages of 512 KB, 4 tokens each.
    let (mut s, _, kv) = sched(4, 64);
    open(&mut s, 1, &(0..20).collect::<Vec<i32>>(), 50);
    open(&mut s, 2, &(100..120).collect::<Vec<i32>>(), 50);
    let l = s.schedule(0);
    assert_eq!(l[0].steps.len(), 1, "second session does not fit");
    assert_eq!(l[0].steps[0].session, 1);
    s.complete(l[0].id, vec![StepOutput::token(1)], 0.001)
        .unwrap();
    assert_eq!(s.arena.available(kv), 3);
    // Session 1 keeps decoding; session 2 keeps waiting: its pages are
    // held by a running session, so nothing is evictable.
    for _ in 0..3 {
        let l = s.schedule(0);
        assert_eq!(l[0].steps.len(), 1);
        assert_eq!(l[0].steps[0].session, 1);
        s.complete(l[0].id, vec![StepOutput::token(1)], 0.001)
            .unwrap();
    }
    assert_eq!(s.arena.available(kv), 2);
}

#[test]
fn preempted_request_recovers_from_the_cache() {
    let (mut s, _, kv) = sched(4, 64);
    open(&mut s, 1, &(0..20).collect::<Vec<i32>>(), 50);
    for _ in 0..4 {
        let l = s.schedule(0);
        s.complete(l[0].id, vec![StepOutput::token(1)], 0.001)
            .unwrap();
    }
    // 23 tokens num_computed_tokens: 5 full blocks in the index plus one partial page.
    assert_eq!(s.arena.available(kv), 2);
    assert!(s.preempt(u64::MAX));
    assert_eq!(s.arena.available(kv), 3);
    assert_eq!(s.arena.index_len(), 5);
    // 24 tokens known, 20 come back from the cache, 4 are recomputed.
    let l = s.schedule(0);
    let StepKind::Autoregressive {
        tokens,
        start,
        pages,
        ..
    } = &l[0].steps[0].kind
    else {
        panic!()
    };
    assert_eq!((tokens.len(), *start, pages.len()), (4, 20, 6));
}

#[test]
fn running_request_preempts_a_newer_one_when_memory_runs_out() {
    // 8 pages.  Two 12-token sessions take 3 pages each and both decode;
    // at 16 tokens each they need a 5th page and only one can have it.
    let (mut s, _, kv) = sched(4, 64);
    open(&mut s, 1, &(0..12).collect::<Vec<i32>>(), 50);
    open(&mut s, 2, &(100..112).collect::<Vec<i32>>(), 50);
    for _ in 0..5 {
        let l = s.schedule(0);
        let outs = l[0].steps.iter().map(|_| StepOutput::token(1)).collect();
        s.complete(l[0].id, outs, 0.001).unwrap();
    }
    assert_eq!(s.arena.available(kv), 0);
    // Both need another page for token 17: session 2 is preempted and
    // session 1 takes its partial page.
    let l = s.schedule(0);
    assert_eq!(l[0].steps.len(), 1);
    assert_eq!(l[0].steps[0].session, 1);
    let StepKind::Autoregressive { pages, .. } = &l[0].steps[0].kind else {
        panic!()
    };
    assert_eq!(pages.len(), 5);
    let session = &s.sessions[&2];
    let Autoregressive {
        num_computed_tokens,
        pages,
        ..
    } = session.nodes[0].tokens();
    assert_eq!((*num_computed_tokens, pages.len()), (0, 0));
}

#[test]
fn prefix_cache_skips_computed_blocks() {
    let (mut s, _, _) = sched(8, 64);
    open(&mut s, 1, &[1, 2, 3, 4, 5, 6, 7, 8, 9], 1);
    let ev = run(&mut s, 7, 10);
    assert_eq!(ev.last(), Some(&Event::Finished { session: 1 }));
    // Same 8-token prefix: two blocks come from the cache.
    open(&mut s, 2, &[1, 2, 3, 4, 5, 6, 7, 8, 42], 1);
    let l = s.schedule(0);
    let StepKind::Autoregressive {
        tokens,
        start,
        pages,
        ..
    } = &l[0].steps[0].kind
    else {
        panic!()
    };
    assert_eq!((tokens.as_slice(), *start), ([42].as_slice(), 8));
    assert_eq!(pages.len(), 3);
    // A prompt that is exactly the cached blocks recomputes its last token.
    s.complete(l[0].id, vec![StepOutput::token(7)], 0.001)
        .unwrap();
    run(&mut s, 7, 10);
    open(&mut s, 3, &[1, 2, 3, 4, 5, 6, 7, 8], 1);
    let l = s.schedule(0);
    let StepKind::Autoregressive { tokens, start, .. } = &l[0].steps[0].kind else {
        panic!()
    };
    assert_eq!((tokens.as_slice(), *start), ([8].as_slice(), 7));
}

fn window_pipeline() -> Pipeline {
    let mut p = Pipeline::default();
    let ar = p.add("ar", "ar", None, &["tokens"], 4);
    p.outputs = p.add("window", "window", Some(ar[0]), &["out"], 1 << 20);
    p
}

fn window_sched() -> Scheduler {
    let (mut s, _, _) = sched(8, 64);
    s.register(
        Manifest {
            name: "window".into(),
            advance: Advance::Window {
                stride: 2,
                lookback: 2,
                first: 0,
            },
            max_num_batched_tokens: 64,
            max_batch_size: 8,
            period: Some(0.01),
            budget: Some(0.005),
            emit_extra: 2,
            decode_steps: 1,
            per_element: 1,
            ..Default::default()
        },
        KNOBS,
    );
    s
}

#[test]
fn a_window_consumes_in_strides_with_lookback_and_backpressure() {
    let mut s = window_sched();
    let mut prompts = HashMap::new();
    prompts.insert(0, Payload::Tokens(vec![1]));
    let mut sampling = HashMap::new();
    sampling.insert(
        0,
        SamplingParams {
            max_new: 5,
            eos: vec![],
            ..Default::default()
        },
    );
    s.open(
        1,
        window_pipeline(),
        prompts,
        sampling,
        HashMap::new(),
        HashMap::new(),
        0,
        HashMap::new(),
    )
    .unwrap();
    let mut seen: Vec<(u64, u64, u64)> = Vec::new(); // (from, to, n elements)
    let mut outputs = 0;
    for _ in 0..20 {
        let batches = s.schedule(0);
        if batches.is_empty() {
            break;
        }
        for l in batches {
            let outs = l
                .steps
                .iter()
                .map(|r| match &r.kind {
                    StepKind::Autoregressive { .. } => StepOutput::token(3),
                    StepKind::Window {
                        elements, from, to, ..
                    } => {
                        seen.push((*from, *to, elements.len() as u64));
                        StepOutput::elements(vec![(Payload::Bytes(vec![0, 0]), 2)])
                    }
                    _ => unreachable!(),
                })
                .collect();
            s.complete(l.id, outs, 0.001).unwrap();
        }
        for e in s.drain_events(0) {
            if matches!(e, Event::Output { stream, .. } if stream == "window.out") {
                outputs += 1;
            }
        }
    }
    assert_eq!(seen, vec![(0, 2, 2), (0, 4, 4), (2, 5, 3)]);
    assert_eq!(outputs, 3);
    assert!(s.is_empty());
}

#[test]
fn a_stepper_in_flight_gets_no_second_launch_while_others_run_on() {
    let mut s = window_sched();
    let mut p = window_pipeline();
    p.streams[0].buffer = 64;
    let mut prompts = HashMap::new();
    prompts.insert(0, Payload::Tokens(vec![1]));
    let mut sampling = HashMap::new();
    sampling.insert(
        0,
        SamplingParams {
            max_new: 8,
            eos: vec![],
            ..Default::default()
        },
    );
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
    // The window takes its first two tokens and stays out; the ar node goes on without it.
    let mut held = None;
    for _ in 0..8 {
        for l in s.schedule(0) {
            match &l.steps[0].kind {
                StepKind::Autoregressive { .. } => {
                    s.complete(l.id, vec![StepOutput::token(3)], 0.001).unwrap()
                }
                StepKind::Window { .. } => {
                    assert!(
                        held.is_none(),
                        "a second window batch while the first is in flight"
                    );
                    held = Some(l.id);
                }
                _ => unreachable!(),
            }
        }
    }
    let held = held.expect("the window ran");
    s.complete(
        held,
        vec![StepOutput::elements(vec![(Payload::Bytes(vec![0]), 1)])],
        0.001,
    )
    .unwrap();
    // Back from flight, it takes everything the ar node made meanwhile.
    let l = s
        .schedule(0)
        .into_iter()
        .find(|l| matches!(l.steps[0].kind, StepKind::Window { .. }));
    let Some(StepKind::Window { from, to, .. }) = l.map(|l| l.steps[0].kind.clone()) else {
        panic!("the window runs again")
    };
    assert_eq!((from, to), (0, 4));
}

#[test]
fn a_windows_steps_grow_from_its_first() {
    let mut s = window_sched();
    s.steppers[1].spec.advance = Advance::Window {
        stride: 8,
        lookback: 0,
        first: 2,
    };
    let mut p = Pipeline::default();
    let ar = p.add("ar", "ar", None, &["tokens"], 16);
    p.outputs = p.add("window", "window", Some(ar[0]), &["out"], 1 << 20);
    let mut prompts = HashMap::new();
    prompts.insert(0, Payload::Tokens(vec![1]));
    let mut sampling = HashMap::new();
    sampling.insert(
        0,
        SamplingParams {
            max_new: 22,
            eos: vec![],
            ..Default::default()
        },
    );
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
    let mut seen: Vec<(u64, u64)> = Vec::new();
    for _ in 0..40 {
        let batches = s.schedule(0);
        if batches.is_empty() {
            break;
        }
        for l in batches {
            let outs = l
                .steps
                .iter()
                .map(|r| match &r.kind {
                    StepKind::Autoregressive { .. } => StepOutput::token(3),
                    StepKind::Window { from, to, .. } => {
                        seen.push((*from, *to));
                        StepOutput::elements(vec![(Payload::Bytes(vec![0]), 1)])
                    }
                    _ => unreachable!(),
                })
                .collect();
            s.complete(l.id, outs, 0.001).unwrap();
        }
        s.drain_events(0);
    }
    // 2, then what came before (2, 4), then the stride (8), then the tail.
    assert_eq!(seen, vec![(0, 2), (2, 4), (4, 8), (8, 16), (16, 22)]);
    assert!(s.is_empty());
}

#[test]
fn a_window_flushes_when_its_input_ends_on_a_boundary() {
    // ar -> filter (stride 1) -> window (stride 2).  The filter drops the
    // final token, so the window's input closes with nothing pending.
    let mut s = window_sched();
    s.register(
        Manifest {
            name: "filter".into(),
            advance: Advance::Window {
                stride: 1,
                lookback: 0,
                first: 0,
            },
            max_num_batched_tokens: 64,
            max_batch_size: 8,
            emit_extra: 2,
            decode_steps: 1,
            per_element: 1,
            ..Default::default()
        },
        KNOBS,
    );
    s.steppers[1].spec.advance = Advance::Window {
        stride: 2,
        lookback: 0,
        first: 0,
    };
    let mut p = Pipeline::default();
    let ar = p.add("ar", "ar", None, &["tokens"], 8);
    let kept = p.add("filter", "filter", Some(ar[0]), &["tokens"], 8);
    p.outputs = p.add("window", "window", Some(kept[0]), &["out"], 1 << 20);
    let mut prompts = HashMap::new();
    prompts.insert(0, Payload::Tokens(vec![1]));
    let mut sampling = HashMap::new();
    sampling.insert(
        0,
        SamplingParams {
            max_new: 5,
            eos: vec![9],
            ..Default::default()
        },
    );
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
    let mut produced = 0;
    let mut window_launches = Vec::new();
    for _ in 0..30 {
        let ls = s.schedule(0);
        if ls.is_empty() {
            break;
        }
        for l in ls {
            let outs = l
                .steps
                .iter()
                .map(|r| match (l.stepper, &r.kind) {
                    (_, StepKind::Autoregressive { .. }) => {
                        produced += 1;
                        StepOutput::token(if produced == 5 { 9 } else { 3 })
                    }
                    (2, StepKind::Window { elements, .. }) => StepOutput::elements(
                        elements
                            .iter()
                            .filter(|e| e.payload != Payload::Tokens(vec![9]))
                            .map(|_| (Payload::Tokens(vec![3]), 1))
                            .collect(),
                    ),
                    (_, StepKind::Window { fresh, last, .. }) => {
                        window_launches.push((*fresh, *last));
                        StepOutput::elements(if *fresh > 0 {
                            vec![(Payload::Bytes(vec![0, 0]), 2)]
                        } else {
                            vec![]
                        })
                    }
                    _ => unreachable!(),
                })
                .collect();
            s.complete(l.id, outs, 0.001).unwrap();
        }
    }
    assert_eq!(window_launches, vec![(2, false), (2, false), (0, true)]);
    assert!(matches!(
        s.drain_events(0).last(),
        Some(Event::Finished { session: 1 })
    ));
    assert!(s.is_empty());
}

#[test]
fn deadline_propagates_upstream() {
    let s = window_sched();
    let mut session = Session {
        pipeline: window_pipeline(),
        steppers: vec![0, 1],
        nodes: vec![
            NodeState::from(Autoregressive {
                tokens: vec![1],
                num_computed_tokens: 1,
                pages: vec![],
                base: 0,
                state: vec![],
                indexed: 0,
                hashes: vec![],
                seed: 0,
                generated: 0,
                sampling: Default::default(),
                reading: None,
                cut: false,
                forgot: vec![],
                cond: None,
                newest: false,
                done: false,
            }),
            NodeState::from(Window {
                consumed: 0,
                stretch: 0,
                start: 0,
                beside: 0,
                cond: None,
                done: false,
                state: Vec::new(),
            }),
        ],
        streams: vec![
            Stream::new(4, 1, None),
            Stream::new(
                100,
                1,
                Some(Clock {
                    start_ns: 0,
                    rate: 1.0,
                    lead_ns: 0,
                }),
            ),
        ],
        arrival: 0,
        seq: 0,
        failed: false,
        told: vec![],
        paced: Vec::new(),
        lives: vec![],
    };
    // The window produces 2 positions per step; its period is 10 ms.
    session.streams[1]
        .push(Payload::Bytes(vec![0, 0]), 2)
        .unwrap();
    session.nodes[1].windowed_mut().consumed = 2;
    // Token 2 goes to the window's step 1, whose output starts at position 2 -> 2 s.
    assert_eq!(s.deadline(&session, 0, 2), Some(2_000_000_000 - 10_000_000));
    assert_eq!(s.deadline(&session, 0, 3), Some(2_000_000_000 - 10_000_000));
    assert_eq!(s.deadline(&session, 0, 4), Some(4_000_000_000 - 10_000_000));
}

#[test]
fn truncate_rolls_back_generation_and_consumers() {
    let mut s = window_sched();
    let mut prompts = HashMap::new();
    prompts.insert(0, Payload::Tokens(vec![1, 2, 3]));
    let mut sampling = HashMap::new();
    sampling.insert(
        0,
        SamplingParams {
            max_new: 8,
            eos: vec![],
            ..Default::default()
        },
    );
    s.open(
        1,
        window_pipeline(),
        prompts,
        sampling,
        HashMap::new(),
        HashMap::new(),
        0,
        HashMap::new(),
    )
    .unwrap();
    for _ in 0..6 {
        for l in s.schedule(0) {
            let outs = l
                .steps
                .iter()
                .map(|r| match &r.kind {
                    StepKind::Autoregressive { .. } => StepOutput::token(5),
                    StepKind::Window { .. } => {
                        StepOutput::elements(vec![(Payload::Bytes(vec![0, 0]), 2)])
                    }
                    _ => unreachable!(),
                })
                .collect();
            s.complete(l.id, outs, 0.001).unwrap();
        }
    }
    s.drain_events(0);
    let session = &s.sessions[&1];
    let generated = session.nodes[0].tokens().generated;
    assert!(generated >= 3, "generated {generated}");
    s.truncate(1, 0, 1).unwrap();
    let session = &s.sessions[&1];
    let Autoregressive {
        tokens,
        generated,
        num_computed_tokens,
        done,
        ..
    } = session.nodes[0].tokens();
    assert_eq!(
        (tokens.as_slice(), *generated, *done),
        ([1, 2, 3, 5].as_slice(), 1, false)
    );
    assert!(*num_computed_tokens <= 4);
    assert_eq!(session.streams[0].head(), 1);
    assert_eq!(session.nodes[1].windowed().consumed, 0);
    assert_eq!(session.streams[1].head(), 0);
    // Generation resumes from the kept token.
    let l = s.schedule(0);
    let StepKind::Autoregressive { tokens, start, .. } = &l[0].steps[0].kind else {
        panic!()
    };
    assert_eq!(*start + tokens.len() as u64, 4);
}

#[test]
fn a_window_rolled_back_reads_again_from_the_stride_its_input_was_cut_in() {
    // A window of two tokens a step that makes one position of each step: what it has read and what it has made
    // are not counted alike.  It reads six tokens in three steps; the tokens are cut back to five, which leaves
    // it two whole steps (four tokens, two positions).  It reads again from token 4, where its third step began.
    let mut s = window_sched();
    let prompts = HashMap::from([(0, Payload::Tokens(vec![1, 2, 3]))]);
    let sampling = HashMap::from([(
        0,
        SamplingParams {
            max_new: 8,
            eos: vec![],
            ..Default::default()
        },
    )]);
    s.open(
        1,
        window_pipeline(),
        prompts,
        sampling,
        HashMap::new(),
        HashMap::new(),
        0,
        HashMap::new(),
    )
    .unwrap();
    let read = |s: &Scheduler| s.sessions[&1].nodes[1].windowed().consumed;
    for _ in 0..32 {
        if read(&s) == 6 {
            break;
        }
        for l in s.schedule(0) {
            let outs = l
                .steps
                .iter()
                .map(|r| match &r.kind {
                    StepKind::Autoregressive { .. } => StepOutput::token(5),
                    StepKind::Window { .. } => {
                        StepOutput::elements(vec![(Payload::Bytes(vec![0]), 1)])
                    }
                    _ => unreachable!(),
                })
                .collect();
            s.complete(l.id, outs, 0.001).unwrap();
        }
    }
    assert_eq!((read(&s), s.sessions[&1].streams[1].head()), (6, 3));
    s.truncate(1, 0, 5).unwrap();
    assert_eq!((read(&s), s.sessions[&1].streams[1].head()), (4, 2));
    // Its next step is its third again: tokens 4 and 5, the one that was kept and the one made anew.
    let window = loop {
        let batches = s.schedule(0);
        assert!(!batches.is_empty(), "the window never stepped again");
        let mut found = None;
        for l in batches {
            let outs = l
                .steps
                .iter()
                .map(|r| match &r.kind {
                    StepKind::Autoregressive { .. } => StepOutput::token(5),
                    StepKind::Window { to, fresh, .. } => {
                        found.get_or_insert((*to, *fresh));
                        StepOutput::elements(vec![(Payload::Bytes(vec![0]), 1)])
                    }
                    _ => unreachable!(),
                })
                .collect();
            s.complete(l.id, outs, 0.001).unwrap();
        }
        if let Some(step) = found {
            break step;
        }
    };
    assert_eq!(window, (6, 2));
}

#[test]
fn a_denoiser_with_more_steps_to_go_is_due_sooner() {
    // Two videos on a denoiser of three steps, a step a period of 10 ms.  The first has one step left and
    // is due at 1.000 s; the second has all three and is due at 1.010 s.  By their outputs the first is
    // the earlier; by what each must still run, the second's next step is due at 0.990 s, and goes first.
    let mut arena = Arena::new(8 * MB, 2 * MB);
    let resident = arena.class("resident", MB);
    let mut s = Scheduler::new(arena);
    s.register(
        Manifest {
            name: "denoise".into(),
            advance: Advance::Denoise {
                num_inference_steps: 3,
            },
            state_pages: Some((resident, 2)),
            max_num_batched_tokens: 8,
            max_batch_size: 8,
            period: Some(0.01),
            emit_extra: 2,
            decode_steps: 1,
            per_element: 1,
            ..Default::default()
        },
        KNOBS,
    );
    let video = |s: &mut Scheduler, id: SessionId, due_ns: u64| {
        let mut p = Pipeline::default();
        p.outputs = p.add("denoise", "denoise", None, &["out"], 4);
        let mut prompts = HashMap::new();
        prompts.insert(0, Payload::Tokens(vec![207]));
        let mut clocks = HashMap::new();
        clocks.insert(
            0,
            Clock {
                start_ns: due_ns,
                rate: 1.0,
                lead_ns: 0,
            },
        );
        s.open(
            id,
            p,
            prompts,
            HashMap::new(),
            clocks,
            HashMap::new(),
            0,
            HashMap::new(),
        )
        .unwrap();
    };
    video(&mut s, 1, 1_000_000_000);
    for _ in 0..2 {
        let l = s.schedule(0).remove(0);
        s.complete(l.id, vec![StepOutput::nothing()], 0.01).unwrap();
    }
    video(&mut s, 2, 1_010_000_000);
    let l = s.schedule(0).remove(0);
    let order: Vec<SessionId> = l.steps.iter().map(|r| r.session).collect();
    assert_eq!(order, vec![2, 1]);
}

#[test]
fn denoising_runs_fixed_steps_then_emits() {
    let mut arena = Arena::new(8 * MB, 2 * MB);
    let resident = arena.class("resident", MB);
    let mut s = Scheduler::new(arena);
    s.register(
        Manifest {
            name: "denoise".into(),
            advance: Advance::Denoise {
                num_inference_steps: 3,
            },
            state_pages: Some((resident, 2)),
            max_num_batched_tokens: 8,
            max_batch_size: 8,
            emit_extra: 2,
            decode_steps: 1,
            per_element: 1,
            ..Default::default()
        },
        KNOBS,
    );
    let mut p = Pipeline::default();
    p.outputs = p.add("denoise", "denoise", None, &["out"], 4);
    let mut prompts = HashMap::new();
    prompts.insert(0, Payload::Tokens(vec![207]));
    s.open(
        1,
        p,
        prompts,
        HashMap::new(),
        HashMap::new(),
        HashMap::new(),
        0,
        HashMap::new(),
    )
    .unwrap();
    let mut steps = Vec::new();
    let mut events = Vec::new();
    for _ in 0..10 {
        let batches = s.schedule(0);
        if batches.is_empty() {
            break;
        }
        for l in batches {
            let outs = l
                .steps
                .iter()
                .map(|r| match &r.kind {
                    StepKind::Denoise {
                        denoise_step: step,
                        num_inference_steps: total,
                        pages,
                        elements,
                        cond,
                    } => {
                        assert!(elements.is_empty());
                        assert_eq!(pages.len(), 2);
                        assert_eq!(cond, &Some(Payload::Tokens(vec![207])));
                        steps.push(*step);
                        if step + 1 == *total {
                            StepOutput::elements(vec![(Payload::Bytes(vec![1]), 1)])
                        } else {
                            StepOutput::nothing()
                        }
                    }
                    _ => unreachable!(),
                })
                .collect();
            s.complete(l.id, outs, 0.001).unwrap();
        }
        events.extend(s.drain_events(0));
    }
    assert_eq!(steps, vec![0, 1, 2]);
    assert_eq!(events.len(), 2);
    assert_eq!(events[1], Event::Finished { session: 1 });
    assert_eq!(s.arena.available(resident), 8);
}

#[test]
fn failed_launch_fails_its_requests_and_frees_memory() {
    let (mut s, _, kv) = sched(8, 64);
    open(&mut s, 1, &(0..10).collect::<Vec<i32>>(), 50);
    open(&mut s, 2, &(0..3).collect::<Vec<i32>>(), 50);
    let l = s.schedule(0);
    assert_eq!(l[0].steps.len(), 2);
    s.fail_batch(l[0].id, "kernel exploded").unwrap();
    let ev = s.drain_events(0);
    assert_eq!(ev.len(), 2);
    assert!(ev
        .iter()
        .all(|e| matches!(e, Event::Failed { reason, .. } if reason == "kernel exploded")));
    assert!(s.is_empty());
    assert_eq!(s.arena.available(kv), 16);
    assert!(s.fail_batch(l[0].id, "again").is_err());
}

#[test]
fn abort_frees_everything() {
    let (mut s, _, kv) = sched(8, 64);
    open(&mut s, 1, &(0..10).collect::<Vec<i32>>(), 50);
    let l = s.schedule(0);
    s.complete(l[0].id, vec![StepOutput::token(1)], 0.001)
        .unwrap();
    s.abort(1, "aborted");
    assert!(s.is_empty());
    // Two full blocks stay in the index; the rest is free.
    assert_eq!(s.arena.available(kv), 14);
    assert!(s.arena.evict_one());
    assert!(s.arena.evict_one());
    assert_eq!(s.arena.available(kv), 16);
}

#[test]
fn block_hashes_chain_and_resume() {
    let t: Vec<i32> = (0..10).collect();
    let all = block_hashes(&t, 4, 0, &[], 0);
    assert_eq!(all.len(), 2);
    let first = block_hashes(&t[..5], 4, 0, &[], 0);
    let rest = block_hashes(&t, 4, 5, &first, 0);
    assert_eq!(first.len(), 1);
    assert_eq!(rest.len(), 1);
    assert_eq!([first, rest].concat(), all);
    let other = block_hashes(&[0, 1, 2, 3, 9, 9, 9, 9], 4, 0, &[], 0);
    assert_eq!(other[0], all[0]);
    assert_ne!(other[1], all[1]);
}

#[test]
fn a_windows_state_is_its_sessions_and_outlives_it_while_a_step_of_it_is_in_flight() {
    // A window keeping state between its steps (a causal decoder's) gets its pages at its first step and the
    // same pages at every step after; aborted while a step is out, they stay the step's until it is back.
    let mut s = window_sched();
    let state = s.arena.class("state", MB);
    s.steppers[1].spec.state_pages = Some((state, 2));
    let mut prompts = HashMap::new();
    prompts.insert(0, Payload::Tokens(vec![1]));
    let mut sampling = HashMap::new();
    sampling.insert(
        0,
        SamplingParams {
            max_new: 8,
            eos: vec![],
            ..Default::default()
        },
    );
    s.open(
        1,
        window_pipeline(),
        prompts,
        sampling,
        HashMap::new(),
        HashMap::new(),
        0,
        HashMap::new(),
    )
    .unwrap();
    let mut held: Vec<Vec<PageId>> = Vec::new();
    let mut out = None;
    for _ in 0..20 {
        for l in s.schedule(0) {
            match &l.steps[0].kind {
                StepKind::Autoregressive { .. } => {
                    s.complete(l.id, vec![StepOutput::token(3)], 0.001).unwrap()
                }
                StepKind::Window { state, .. } => {
                    held.push(state.clone());
                    if held.len() < 2 {
                        let made = StepOutput::elements(vec![(Payload::Bytes(vec![0]), 1)]);
                        s.complete(l.id, vec![made], 0.001).unwrap();
                    } else {
                        out = Some(l.id);
                    }
                }
                _ => unreachable!(),
            }
        }
        if out.is_some() {
            break;
        }
    }
    let out = out.expect("the window ran twice");
    assert_eq!(held[0].len(), 2);
    assert_eq!(held[0], held[1]);
    let refs = |s: &Scheduler| -> Vec<u32> {
        held[1]
            .iter()
            .map(|&p| s.arena.refcount(state, p))
            .collect()
    };
    assert_eq!(refs(&s), vec![2, 2]);
    s.abort(1, "aborted");
    assert_eq!(refs(&s), vec![1, 1]);
    let _ = s.complete(out, vec![StepOutput::nothing()], 0.001);
    assert_eq!(refs(&s), vec![0, 0]);
}
