//! A node conditioned on the newest element of its input: a video generator steered by its prompt as it plays.

use super::*;
use crate::page::Arena;

const MB: usize = 1 << 20;

/// prompt (given) -> gen, which reads the newest prompt and writes a block a step, and a page of latents with
/// each.  A page of KV is a block.
fn setup() -> (Scheduler, ClassId, ClassId, Pipeline) {
    setup_with(KNOBS)
}

fn setup_with(knobs: Knobs) -> (Scheduler, ClassId, ClassId, Pipeline) {
    let mut arena = Arena::new(32 * MB, 2 * MB);
    let kv = arena.class("kv", MB);
    let latents = arena.class("latents", 64 * 1024);
    let mut s = Scheduler::new(arena);
    s.register(
        Manifest {
            name: "gen".into(),
            kv_class: Some(kv),
            tokens_per_page: 1,
            max_num_batched_tokens: 8,
            max_batch_size: 8,
            emit: Some(latents),
            emit_extra: 2,
            decode_steps: 1,
            reads_newest: true,
            sliding_window: 3,
            ..Default::default()
        },
        knobs,
    );
    let mut p = Pipeline::default();
    let prompt = p.input("prompt");
    p.outputs = p.add("gen", "gen", Some(prompt), &["blocks", "latents"], 4);
    (s, kv, latents, p)
}

fn open(s: &mut Scheduler, p: &Pipeline, id: u64, blocks: u32, clocks: HashMap<usize, Clock>) {
    let prompts = HashMap::from([(0, Payload::Tokens(vec![0]))]);
    let sampling = HashMap::from([(
        0,
        SamplingParams {
            max_new: blocks,
            ..Default::default()
        },
    )]);
    s.open(
        id,
        p.clone(),
        prompts,
        sampling,
        clocks,
        HashMap::new(),
        0,
        HashMap::new(),
    )
    .unwrap();
}

/// One block made: its step's cond, start and pages, completed with a latent page of its own.
fn block(s: &mut Scheduler, latents: ClassId) -> (Option<Payload>, u64, usize) {
    let batches = s.schedule(0);
    assert_eq!(batches.len(), 1, "one batch of the generator");
    let b = &batches[0];
    let StepKind::Autoregressive {
        cond,
        start,
        pages,
        emit,
        ..
    } = &b.steps[0].kind
    else {
        panic!("an autoregressive step")
    };
    let made = (cond.clone(), *start, pages.len());
    let page = Payload::Pages {
        class: latents,
        pages: vec![emit[0]],
    };
    s.complete(b.id, vec![StepOutput::token_and(0, vec![(page, 1)])], 0.001)
        .unwrap();
    made
}

fn prompt(text: i32) -> [(Payload, u64); 1] {
    [(Payload::Tokens(vec![text]), 1)]
}

#[test]
fn each_step_is_conditioned_on_the_newest_prompt_and_waits_only_for_the_first() {
    let (mut s, _, latents, p) = setup();
    open(&mut s, &p, 1, 6, HashMap::new());
    assert!(s.schedule(0).is_empty(), "nothing to condition on yet");
    s.append(1, 0, &prompt(7), 0).unwrap();
    assert_eq!(
        block(&mut s, latents),
        (Some(Payload::Tokens(vec![7])), 0, 1)
    );
    // Nothing new: the same prompt, and no wait for one.
    assert_eq!(
        block(&mut s, latents),
        (Some(Payload::Tokens(vec![7])), 1, 2)
    );
    // Two came at once: the newest is read, the one before it passed over.
    s.append(1, 0, &prompt(8), 0).unwrap();
    s.append(1, 0, &prompt(9), 0).unwrap();
    assert_eq!(block(&mut s, latents).0, Some(Payload::Tokens(vec![9])));
    let session = &s.sessions[&1];
    assert_eq!(
        session.streams[0].oldest(),
        2,
        "what is older than the newest is let go"
    );
    // Its window of context is three blocks, its own among them: the fourth lets the first's page go.
    assert_eq!(
        block(&mut s, latents),
        (Some(Payload::Tokens(vec![9])), 3, 3)
    );
    assert_eq!(block(&mut s, latents).2, 3);
}

#[test]
fn it_is_not_preempted_but_is_rolled_back_over_what_it_keeps() {
    let (mut s, kv, latents, p) = setup();
    open(&mut s, &p, 1, 8, HashMap::new());
    s.append(1, 0, &prompt(7), 0).unwrap();
    for _ in 0..2 {
        block(&mut s, latents);
    }
    assert!(
        !s.preempt(u64::MAX),
        "what conditioned it is gone: it could not be made again"
    );
    let free = s.arena.available(kv);
    // Both of its streams are cut at the block: it says the second block again, on the prompt it has now.
    s.append(1, 0, &prompt(8), 0).unwrap();
    s.truncate(1, 2, 1).unwrap();
    let session = &s.sessions[&1];
    assert_eq!(
        (session.streams[1].head(), session.streams[2].head()),
        (1, 1)
    );
    assert_eq!(
        s.arena.available(kv),
        free + 1,
        "the second block's page went back"
    );
    assert_eq!(
        block(&mut s, latents),
        (Some(Payload::Tokens(vec![8])), 1, 2)
    );
    // Once its window has let the first block go, the fourth cannot be said again: it would attend to it.
    for _ in 0..2 {
        block(&mut s, latents);
    }
    let err = s.truncate(1, 1, 3).unwrap_err();
    assert!(err.contains("no longer keeps"), "{err}");
    assert!(s.truncate(1, 1, 4).is_ok());
}

#[test]
fn streams_that_do_not_advance_together_are_not_cut() {
    let (mut s, _, latents, p) = setup();
    open(&mut s, &p, 1, 8, HashMap::new());
    s.append(1, 0, &prompt(7), 0).unwrap();
    let batches = s.schedule(0);
    let b = &batches[0];
    // A step that made two positions of latents and one block.
    let StepKind::Autoregressive { emit, .. } = &b.steps[0].kind else {
        panic!()
    };
    assert_eq!(emit.len(), 3, "a position, and two beside it");
    let pages = |i: usize| Payload::Pages {
        class: latents,
        pages: vec![emit[i]],
    };
    s.complete(
        b.id,
        vec![StepOutput::token_and(0, vec![(pages(0), 1), (pages(1), 1)])],
        0.001,
    )
    .unwrap();
    let err = s.truncate(1, 1, 0).unwrap_err();
    assert!(err.contains("do not advance together"), "{err}");
}

#[test]
fn the_door_keeps_the_beat_a_dated_generator_says() {
    let (mut s, _, _, p) = setup();
    // A block a second, and a batch of n blocks takes n × 0.4 s: two are on time, a third is not.
    for rows in 1..=8u64 {
        for _ in 0..32 {
            let r = Resource {
                rows,
                tokens: rows,
                tokens_ctx: rows,
                ..Default::default()
            };
            s.observe(0, r, 0.4 * rows as f64);
        }
    }
    let clock = Clock {
        start_ns: 1_000_000_000,
        rate: 1.0,
        lead_ns: 0,
    };
    for id in 1..=2 {
        open(&mut s, &p, id, 8, HashMap::from([(1, clock)]));
    }
    let prompts = HashMap::from([(0, Payload::Tokens(vec![0]))]);
    let sampling = HashMap::from([(
        0,
        SamplingParams {
            max_new: 8,
            ..Default::default()
        },
    )]);
    let refused = s.open(
        3,
        p.clone(),
        prompts.clone(),
        sampling.clone(),
        HashMap::from([(1, clock)]),
        HashMap::new(),
        0,
        HashMap::new(),
    );
    assert_eq!(refused, Err(NotOpened::Refused(Refusal::Late)));
    // Undated, it has no beat of its own to keep, but its rows would make the others' late.
    let undated = s.open(
        4,
        p,
        prompts,
        sampling,
        HashMap::new(),
        HashMap::new(),
        0,
        HashMap::new(),
    );
    assert_eq!(
        undated,
        Err(NotOpened::Refused(Refusal::Late)),
        "it would make the dated ones late"
    );
}

#[test]
fn a_prompt_being_encoded_conditions_the_next_step() {
    // prompt (given) -> enc (a window of one, writes a page of each prompt) -> gen, conditioned on the newest.
    let (mut s, _, latents, _) = setup();
    let text = s.arena.class("text", 64 * 1024);
    s.register(
        Manifest {
            name: "enc".into(),
            advance: Advance::Window {
                stride: 1,
                lookback: 0,
                first: 0,
            },
            max_num_batched_tokens: 8,
            max_batch_size: 8,
            emit: Some(text),
            emit_extra: 2,
            decode_steps: 1,
            per_element: 1,
            ..Default::default()
        },
        KNOBS,
    );
    let mut p = Pipeline::default();
    let given = p.input("prompt");
    let encoded = p.add("enc", "enc", Some(given), &["text"], 2);
    p.outputs = p.add("gen", "gen", Some(encoded[0]), &["blocks", "latents"], 4);
    let prompts = HashMap::from([(1, Payload::Tokens(vec![0]))]);
    let sampling = HashMap::from([(
        1,
        SamplingParams {
            max_new: 4,
            ..Default::default()
        },
    )]);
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
    let mut conds = Vec::new();
    let mut run = |s: &mut Scheduler, given: Option<i32>| {
        if let Some(t) = given {
            s.append(1, 0, &prompt(t), 0).unwrap();
        }
        let batches = s.schedule(0);
        assert_eq!(
            batches.len(),
            1,
            "the encoder or the generator, never both: {batches:?}"
        );
        let b = &batches[0];
        let out = match &b.steps[0].kind {
            StepKind::Window { emit, .. } => {
                let page = Payload::Pages {
                    class: text,
                    pages: vec![emit[0]],
                };
                StepOutput::elements(vec![(page, 1)])
            }
            StepKind::Autoregressive { cond, emit, .. } => {
                conds.push(cond.clone());
                let page = Payload::Pages {
                    class: latents,
                    pages: vec![emit[0]],
                };
                StepOutput::token_and(0, vec![(page, 1)])
            }
            _ => unreachable!(),
        };
        s.complete(b.id, vec![out], 0.001).unwrap();
    };
    run(&mut s, Some(7)); // encoded
    run(&mut s, None); // block 0
    run(&mut s, Some(8)); // the new prompt encoded, block 1 waiting for it
    run(&mut s, None); // block 1, on it
    let pages: Vec<_> = conds
        .iter()
        .map(|c| match c {
            Some(Payload::Pages { pages, .. }) => pages[0],
            _ => panic!("a page of text"),
        })
        .collect();
    assert_eq!(pages.len(), 2);
    assert_ne!(
        pages[0], pages[1],
        "block 1 is made on the page of the prompt given after block 0"
    );
}

#[test]
fn a_block_the_world_may_still_steer_waits_until_it_has_to_start() {
    let guard = Knobs {
        guard_ns: Some(50_000_000),
        ..KNOBS
    };
    let (mut s, _, latents, p) = setup_with(guard);
    for _ in 0..32 {
        let r = Resource {
            rows: 1,
            tokens: 1,
            tokens_ctx: 1,
            ..Default::default()
        };
        s.observe(0, r, 0.4);
    }
    // A block a second, the first due at 10 s.
    let clock = Clock {
        start_ns: 10_000_000_000,
        rate: 1.0,
        lead_ns: 0,
    };
    open(&mut s, &p, 1, 4, HashMap::from([(1, clock)]));
    s.append(1, 0, &prompt(7), 0).unwrap();
    assert_eq!(
        block(&mut s, latents).1,
        0,
        "the first goes now: the client waits for it"
    );
    assert!(s.schedule(0).is_empty(), "the second waits");
    let go = s.wake().expect("woken when it has to start");
    assert!(
        go > 10_000_000_000 && go < 11_000_000_000 - 350_000_000,
        "after the first plays, and with what a block takes and its guard before its time: {go}"
    );
    // What the world gives until then steers it.
    s.append(1, 0, &prompt(8), go - 1).unwrap();
    let batches = s.schedule(go);
    let StepKind::Autoregressive {
        cond, start, emit, ..
    } = &batches[0].steps[0].kind
    else {
        panic!("an autoregressive step")
    };
    assert_eq!((cond.clone(), *start), (Some(Payload::Tokens(vec![8])), 1));
    let page = Payload::Pages {
        class: latents,
        pages: vec![emit[0]],
    };
    let id = batches[0].id;
    s.complete(id, vec![StepOutput::token_and(0, vec![(page, 1)])], 0.4)
        .unwrap();
    // Once the world gives no more, nothing can steer it, and it goes now.
    s.close(1, 0).unwrap();
    assert_eq!(s.schedule(go).len(), 1);
}

#[test]
fn a_block_is_not_held_before_its_guard_is_known() {
    let (mut s, _, latents, p) = setup();
    for _ in 0..32 {
        let r = Resource {
            rows: 1,
            tokens: 1,
            tokens_ctx: 1,
            ..Default::default()
        };
        s.observe(0, r, 0.4);
    }
    let clock = Clock {
        start_ns: 10_000_000_000,
        rate: 1.0,
        lead_ns: 0,
    };
    open(&mut s, &p, 1, 4, HashMap::from([(1, clock)]));
    s.append(1, 0, &prompt(7), 0).unwrap();
    block(&mut s, latents);
    assert_eq!(
        block(&mut s, latents).1,
        1,
        "with no batch yet missed by, the second goes now"
    );
}

#[test]
fn of_two_steppers_on_one_worker_the_batch_due_first_goes_first() {
    // prompt -> gen -> latents -> dec -> frames, a block a second; gen and dec share a worker, gen
    // registered first.
    let (mut s, _, latents, _) = setup();
    let frames = s.arena.class("frames", 64 * 1024);
    s.register(
        Manifest {
            name: "dec".into(),
            advance: Advance::Window {
                stride: 1,
                lookback: 0,
                first: 0,
            },
            max_num_batched_tokens: 8,
            max_batch_size: 8,
            emit: Some(frames),
            emit_extra: 2,
            decode_steps: 1,
            per_element: 1,
            ..Default::default()
        },
        KNOBS,
    );
    let mut p = Pipeline::default();
    let given = p.input("prompt");
    let made = p.add("gen", "gen", Some(given), &["blocks", "latents"], 4);
    p.outputs = p.add("dec", "dec", Some(made[1]), &["frames"], 4);
    let clock = |start_ns| {
        HashMap::from([(
            p.outputs[0],
            Clock {
                start_ns,
                rate: 1.0,
                lead_ns: 0,
            },
        )])
    };
    // A video of a block, decoded: what a step of dec makes is seen.
    open(&mut s, &p, 1, 1, clock(1_000_000_000));
    s.append(1, 0, &prompt(7), 0).unwrap();
    block(&mut s, latents);
    let decoded = s.schedule(0);
    let StepKind::Window { emit, .. } = &decoded[0].steps[0].kind else {
        panic!("a step of dec")
    };
    let page = Payload::Pages {
        class: frames,
        pages: vec![emit[0]],
    };
    s.complete(
        decoded[0].id,
        vec![StepOutput::elements(vec![(page, 1)])],
        0.001,
    )
    .unwrap();
    // The next video's first block is due at 10 s, its second a second later, though its own dec has made
    // nothing yet: its first block's frames are decoded first.
    open(&mut s, &p, 2, 4, clock(10_000_000_000));
    s.append(2, 0, &prompt(7), 0).unwrap();
    block(&mut s, latents);
    let batches = s.schedule(0);
    let order: Vec<_> = batches
        .iter()
        .map(|b| s.steppers[b.stepper].spec.name.clone())
        .collect();
    assert_eq!(order, ["dec", "gen"], "{batches:?}");
    assert!(batches[0].due_ns < batches[1].due_ns);
}
