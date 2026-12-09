use super::*;
use crate::page::Arena;

const MB: usize = 1 << 20;

/// upstream (writes tokens, and pages with `window` positions of room) -> downstream (reads the
/// pages).
fn setup(window: u64) -> (Scheduler, ClassId, Pipeline) {
    let mut arena = Arena::new(16 * MB, 2 * MB);
    let kv = arena.class("kv", 512 * 1024);
    let page_class = arena.class("pages", 64 * 1024);
    let mut s = Scheduler::new(arena);
    for name in ["upstream", "downstream"] {
        s.register(
            Manifest {
                name: name.into(),
                kv_class: Some(kv),
                tokens_per_page: 4,
                max_num_batched_tokens: 64,
                max_batch_size: 8,
                emit: (name == "upstream").then_some(page_class),
                emit_extra: 2,
                decode_steps: 1,
                per_element: 1,
                ..Default::default()
            },
            KNOBS,
        );
    }
    let mut p = Pipeline::default();
    let upstream = p.add("upstream", "upstream", None, &["tokens", "pages"], window);
    p.streams[upstream[0]].buffer = 1 << 20;
    let codes = p.add(
        "downstream",
        "downstream",
        Some(upstream[1]),
        &["tokens"],
        1 << 20,
    );
    p.outputs = vec![upstream[0], codes[0]];
    (s, page_class, p)
}

#[test]
fn a_prompt_of_pages_comes_from_upstream_then_one_page_per_step() {
    let (mut s, page_class, p) = setup(16);
    let mut prompts = HashMap::new();
    prompts.insert(0, Payload::Tokens(vec![1, 2, 3, 4, 5]));
    prompts.insert(1, Payload::Tokens(vec![-1; 6])); // downstream prompt: 5 prompt vectors + the first reply vector
    let mut sampling = HashMap::new();
    sampling.insert(
        0,
        SamplingParams {
            max_new: 3,
            eos: vec![],
            ..Default::default()
        },
    );
    sampling.insert(
        1,
        SamplingParams {
            max_new: 5,
            eos: vec![],
            ..Default::default()
        },
    );
    let mut conds = HashMap::new();
    conds.insert(1, Payload::Tokens(vec![42]));
    s.open(
        1,
        p,
        prompts,
        sampling,
        HashMap::new(),
        conds,
        0,
        HashMap::new(),
    )
    .unwrap();

    let mut downstream_rows: Vec<(usize, usize, bool, Vec<i32>)> = Vec::new(); // (start, embeds, sample, tokens)
    let mut events = Vec::new();
    for _ in 0..40 {
        let batches = s.schedule(0);
        if batches.is_empty() {
            break;
        }
        for l in batches {
            let mut outs = Vec::new();
            for r in &l.steps {
                let StepKind::Autoregressive {
                    tokens,
                    start,
                    embeds,
                    sample,
                    cond,
                    emit,
                    ..
                } = &r.kind
                else {
                    panic!()
                };
                if l.stepper == 0 {
                    // The upstream fills one of its pages per position; the two spare ones go back.
                    assert_eq!(emit.len(), tokens.len() + 2);
                    let pages = emit[..tokens.len()].to_vec();
                    let extra = (
                        Payload::Pages {
                            class: page_class,
                            pages,
                        },
                        tokens.len() as u64,
                    );
                    outs.push(if *sample {
                        StepOutput::token_and(7, vec![extra])
                    } else {
                        StepOutput::elements(vec![extra])
                    });
                } else {
                    assert_eq!(cond, &Some(Payload::Tokens(vec![42])));
                    downstream_rows.push((*start as usize, embeds.len(), *sample, tokens.clone()));
                    outs.push(if *sample {
                        StepOutput::token(9)
                    } else {
                        StepOutput::nothing()
                    });
                }
            }
            s.complete(l.id, outs, 0.001).unwrap();
        }
        events.extend(s.drain_events(0));
    }
    // Prefill as the upstream's pages come: its 5 prompt positions as soon as they are
    // there, then the first page after it, sampling at the end.
    assert_eq!(downstream_rows[0], (0, 5, false, vec![-1; 5]));
    assert_eq!(downstream_rows[1], (5, 1, true, vec![-1]));
    // The upstream num_computed_tokens 7 positions (5 prompt, 2 decode inputs); after the
    // 6 the prompt took, one page remains, then the downstream runs on nothing.
    let decode: Vec<(usize, usize)> = downstream_rows[2..].iter().map(|r| (r.0, r.1)).collect();
    assert_eq!(decode, vec![(6, 1), (7, 0), (8, 0), (9, 0)]);
    assert!(downstream_rows[2..].iter().all(|r| r.2 && r.3 == vec![9]));
    let upstream_out = events
        .iter()
        .filter(|e| matches!(e, Event::Output { stream, .. } if stream == "upstream.tokens"))
        .count();
    let downstream_out = events
        .iter()
        .filter(|e| matches!(e, Event::Output { stream, .. } if stream == "downstream.tokens"))
        .count();
    assert_eq!((upstream_out, downstream_out), (3, 5));
    assert_eq!(events.last(), Some(&Event::Finished { session: 1 }));
    assert!(s.is_empty());
    // Every page was consumed and freed; one chunk stays a KV slab.
    assert_eq!(s.arena.available(page_class), 16 * MB / (64 * 1024) - 32);
}

fn open(s: &mut Scheduler, p: Pipeline, id: SessionId, prompt: &[i32], upstream_new: u32) {
    let mut prompts = HashMap::new();
    prompts.insert(0, Payload::Tokens(prompt.to_vec()));
    prompts.insert(1, Payload::Tokens(vec![-1; prompt.len() + 1]));
    let mut sampling = HashMap::new();
    for (n, max_new) in [(0, upstream_new), (1, 2)] {
        sampling.insert(
            n,
            SamplingParams {
                max_new,
                eos: vec![],
                ..Default::default()
            },
        );
    }
    s.open(
        id,
        p,
        prompts,
        sampling,
        HashMap::new(),
        HashMap::new(),
        0,
        HashMap::new(),
    )
    .unwrap();
}

/// Tick until nothing batches.  Upstream steps emit one page per position when `pages`.
fn drive(s: &mut Scheduler, page_class: ClassId, pages: bool) -> Vec<Event> {
    let mut events = Vec::new();
    for _ in 0..40 {
        let batches = s.schedule(0);
        events.extend(s.drain_events(0));
        if batches.is_empty() {
            break;
        }
        for l in batches {
            let outs = l
                .steps
                .iter()
                .map(|r| {
                    let StepKind::Autoregressive {
                        tokens,
                        sample,
                        emit,
                        ..
                    } = &r.kind
                    else {
                        panic!()
                    };
                    if l.stepper != 0 {
                        return if *sample {
                            StepOutput::token(9)
                        } else {
                            StepOutput::nothing()
                        }; // a downstream chunk before its last samples nothing
                    }
                    let extras = if pages {
                        let pages = emit[..tokens.len()].to_vec();
                        vec![(
                            Payload::Pages {
                                class: page_class,
                                pages,
                            },
                            tokens.len() as u64,
                        )]
                    } else {
                        vec![]
                    };
                    if *sample {
                        StepOutput::token_and(7, extras)
                    } else {
                        StepOutput::elements(extras)
                    }
                })
                .collect();
            s.complete(l.id, outs, 0.001).unwrap();
        }
        events.extend(s.drain_events(0));
    }
    events
}

#[test]
fn a_cached_prompt_is_recomputed_for_the_node_downstream() {
    let (mut s, page_class, p) = setup(16);
    open(&mut s, p.clone(), 1, &[1, 2, 3, 4, 5], 2);
    let events = drive(&mut s, page_class, true);
    assert_eq!(events.last(), Some(&Event::Finished { session: 1 }));
    // The same prompt again: its KV is in the index, but the downstream needs every page.
    open(&mut s, p, 2, &[1, 2, 3, 4, 5], 2);
    let l = s.schedule(0);
    let StepKind::Autoregressive { tokens, start, .. } = &l[0].steps[0].kind else {
        panic!()
    };
    assert_eq!((*start, tokens.len()), (0, 5));
}

#[test]
fn pages_that_end_short_fail_the_request() {
    let (mut s, page_class, p) = setup(16);
    let before = s.arena.available(page_class);
    open(&mut s, p, 1, &[1, 2, 3, 4, 5], 1);
    let events = drive(&mut s, page_class, false);
    assert!(matches!(
        events.last(),
        Some(Event::Failed { session: 1, reason }) if reason == "node downstream got 0 of its 6 prompt positions"
    ));
    assert!(s.is_empty());
    // The pages the upstream did not use went back; one chunk stays a KV slab.
    assert_eq!(s.arena.available(page_class), before - 32);
}

#[test]
fn an_abort_in_flight_gives_the_emit_pages_back() {
    let (mut s, page_class, p) = setup(16);
    let before = s.arena.available(page_class);
    open(&mut s, p, 1, &[1, 2, 3, 4, 5], 2);
    let l = s.schedule(0).remove(0);
    let StepKind::Autoregressive { tokens, emit, .. } = &l.steps[0].kind else {
        panic!()
    };
    assert_eq!(emit.len(), tokens.len() + 2);
    let pages = emit[..tokens.len()].to_vec();
    s.abort(1, "aborted");
    let out = StepOutput::token_and(
        7,
        vec![(
            Payload::Pages {
                class: page_class,
                pages,
            },
            tokens.len() as u64,
        )],
    );
    s.complete(l.id, vec![out], 0.001).unwrap();
    assert!(s.is_empty());
    assert_eq!(
        s.arena.available(page_class),
        before - 32,
        "one chunk stays a KV slab"
    );
}

#[test]
fn a_failed_launch_gives_the_emit_pages_back() {
    let (mut s, page_class, p) = setup(16);
    let before = s.arena.available(page_class);
    open(&mut s, p, 1, &[1, 2, 3, 4, 5], 2);
    let l = s.schedule(0).remove(0);
    s.fail_batch(l.id, "kernel exploded").unwrap();
    assert!(s.is_empty());
    assert_eq!(
        s.arena.available(page_class),
        before - 32,
        "one chunk stays a KV slab"
    );
}

#[test]
fn a_refused_truncate_changes_nothing() {
    // On a live session: the downstream reads pages, so it cannot be rewound, and its stream stays put.
    let (mut s, page_class, p) = setup(16);
    open(&mut s, p, 1, &[1, 2, 3, 4, 5], 8);
    while s.sessions[&1].streams[2].head() == 0 {
        let batches = s.schedule(0);
        assert!(!batches.is_empty());
        for l in batches {
            let outs = l
                .steps
                .iter()
                .map(|r| {
                    let StepKind::Autoregressive {
                        tokens,
                        sample,
                        emit,
                        ..
                    } = &r.kind
                    else {
                        panic!()
                    };
                    if l.stepper != 0 {
                        return if *sample {
                            StepOutput::token(9)
                        } else {
                            StepOutput::nothing()
                        };
                    }
                    let pages = emit[..tokens.len()].to_vec();
                    let extras = vec![(
                        Payload::Pages {
                            class: page_class,
                            pages,
                        },
                        tokens.len() as u64,
                    )];
                    if *sample {
                        StepOutput::token_and(7, extras)
                    } else {
                        StepOutput::elements(extras)
                    }
                })
                .collect();
            s.complete(l.id, outs, 0.001).unwrap();
        }
    }
    let head = s.sessions[&1].streams[2].head();
    assert!(head > 0);
    assert_eq!(
        s.truncate(1, 2, 0),
        Err("cannot truncate a node that reads pages".into())
    );
    assert_eq!(s.sessions[&1].streams[2].head(), head);
    assert_eq!(
        s.truncate(1, 0, 0),
        Err("cannot truncate a node whose streams do not advance together".into())
    );
}

#[test]
fn out_of_memory_with_nothing_to_preempt_fails_instead_of_spinning() {
    // Two chunks: one holds the pages upstream writes, the other four KV pages of four tokens.
    let mut arena = Arena::new(4 * MB, 2 * MB);
    let kv = arena.class("kv", 512 * 1024);
    let page_class = arena.class("pages", 64 * 1024);
    let mut s = Scheduler::new(arena);
    for name in ["upstream", "downstream"] {
        s.register(
            Manifest {
                name: name.into(),
                kv_class: Some(kv),
                tokens_per_page: 4,
                max_num_batched_tokens: 64,
                max_batch_size: 8,
                emit: (name == "upstream").then_some(page_class),
                emit_extra: 2,
                decode_steps: 1,
                per_element: 1,
                ..Default::default()
            },
            KNOBS,
        );
    }
    let mut p = Pipeline::default();
    let upstream = p.add("upstream", "upstream", None, &["tokens", "pages"], 1 << 20);
    let codes = p.add(
        "downstream",
        "downstream",
        Some(upstream[1]),
        &["tokens"],
        1 << 20,
    );
    p.outputs = vec![upstream[0], codes[0]];
    open(&mut s, p.clone(), 1, &[1, 2, 3, 4, 5], 30);
    open(&mut s, p, 2, &[1, 2, 3, 4, 5], 30);
    let events = drive(&mut s, page_class, true);
    assert!(
        events
            .iter()
            .any(|e| matches!(e, Event::Failed { reason, .. } if reason == "out of memory")),
        "{events:?}"
    );
    assert!(s.is_empty(), "every session ended, none spins");
}

/// bytes (the client gives them) -> encoder (a window, emits one page per position) -> upstream (reads:
/// tokens with -1 where the encoder's pages go).
#[test]
fn a_given_stream_reaches_an_encoder_whose_pages_fill_a_prompts_placeholders() {
    let mut arena = Arena::new(16 * MB, 2 * MB);
    let kv = arena.class("kv", 512 * 1024);
    let page_class = arena.class("pages", 64 * 1024);
    let mut s = Scheduler::new(arena);
    s.register(
        Manifest {
            name: "encoder".into(),
            advance: Advance::Window {
                stride: 1 << 20,
                lookback: 0,
                first: 0,
            },
            max_num_batched_tokens: 64,
            max_batch_size: 8,
            emit: Some(page_class),
            emit_extra: 2,
            decode_steps: 1,
            per_element: 1,
            ..Default::default()
        },
        KNOBS,
    );
    s.register(
        Manifest {
            name: "upstream".into(),
            kv_class: Some(kv),
            tokens_per_page: 4,
            max_num_batched_tokens: 3,
            max_batch_size: 8,
            emit_extra: 2,
            decode_steps: 1,
            per_element: 1,
            ..Default::default()
        },
        KNOBS,
    );
    let mut p = Pipeline::default();
    let given = p.input("bytes");
    let embeds = p.add("encoder", "encoder", Some(given), &["pages"], 8);
    p.outputs = p.add(
        "upstream",
        "upstream",
        Some(embeds[0]),
        &["tokens"],
        1 << 20,
    );
    let t = 1;
    let mut prompts = HashMap::new();
    prompts.insert(t, Payload::Tokens(vec![10, -1, -1, -1, 11]));
    let mut sampling = HashMap::new();
    sampling.insert(
        t,
        SamplingParams {
            max_new: 2,
            eos: vec![],
            ..Default::default()
        },
    );
    let mut inputs = HashMap::new();
    inputs.insert(given, vec![(Payload::Bytes(vec![1, 2, 3]), 3)]); // one element, three positions
    let before = s.arena.available(page_class);
    s.open(
        1,
        p,
        prompts,
        sampling,
        HashMap::new(),
        HashMap::new(),
        0,
        inputs,
    )
    .unwrap();
    // The encoder runs once over the whole element; meanwhile upstream runs the tokens before it.
    let mut batches = s.schedule(0);
    assert_eq!(batches.len(), 2);
    let prompt = batches.pop().unwrap();
    let StepKind::Autoregressive {
        tokens,
        embeds,
        sample,
        ..
    } = &prompt.steps[0].kind
    else {
        panic!()
    };
    assert_eq!(
        (tokens.as_slice(), embeds.len(), *sample),
        (&[10][..], 0, false)
    );
    s.complete(prompt.id, vec![StepOutput::nothing()], 0.001)
        .unwrap();
    let l = batches.pop().unwrap();
    assert_eq!(l.stepper, 0);
    let StepKind::Window {
        elements,
        fresh,
        last,
        emit,
        ..
    } = &l.steps[0].kind
    else {
        panic!()
    };
    assert_eq!((elements.len(), *fresh, *last, emit.len()), (1, 3, true, 3));
    let pages = emit.clone();
    s.complete(
        l.id,
        vec![StepOutput::elements(vec![(
            Payload::Pages {
                class: page_class,
                pages: pages.clone(),
            },
            3,
        )])],
        0.001,
    )
    .unwrap();
    // Now the rest of the upstream's prefill, in chunks of three: each carries the pages of
    // its own placeholders and the tokens before it, since where a prompt's positions
    // go depends on what came before.
    let l = s.schedule(0).into_iter().next().unwrap();
    assert_eq!(l.stepper, 1);
    let StepKind::Autoregressive {
        tokens,
        embeds,
        warmup,
        sample,
        context,
        ..
    } = &l.steps[0].kind
    else {
        panic!()
    };
    assert_eq!(
        (
            tokens.as_slice(),
            embeds.as_slice(),
            *warmup,
            *sample,
            context.as_slice()
        ),
        (&[-1, -1, -1][..], &pages[..], 3, false, &[10][..])
    );
    s.complete(l.id, vec![StepOutput::nothing()], 0.001)
        .unwrap();
    let l = s.schedule(0).into_iter().next().unwrap();
    let StepKind::Autoregressive {
        tokens,
        embeds,
        sample,
        context,
        ..
    } = &l.steps[0].kind
    else {
        panic!()
    };
    assert_eq!(
        (
            tokens.as_slice(),
            embeds.as_slice(),
            *sample,
            context.as_slice()
        ),
        (&[11][..], &[][..], true, &[10, -1, -1, -1][..])
    );
    s.complete(l.id, vec![StepOutput::token(7)], 0.001).unwrap();
    // Decode: the input is finished, so steps get no page and the upstream goes on alone.
    let l = s.schedule(0).into_iter().next().unwrap();
    let StepKind::Autoregressive { tokens, embeds, .. } = &l.steps[0].kind else {
        panic!()
    };
    assert_eq!((tokens.as_slice(), embeds.len()), (&[7][..], 0));
    s.complete(l.id, vec![StepOutput::token(8)], 0.001).unwrap();
    let events = s.drain_events(0);
    assert_eq!(events.last(), Some(&Event::Finished { session: 1 }));
    assert!(s.is_empty());
    assert_eq!(
        s.arena.available(page_class),
        before - 32,
        "the pages came back; one chunk is a KV slab"
    );
}

#[test]
fn truncating_into_a_node_that_reads_pages_refuses_before_rewinding_anything() {
    let mut arena = Arena::new(16 * MB, 2 * MB);
    let kv = arena.class("kv", 512 * 1024);
    let page_class = arena.class("pages", 64 * 1024);
    let mut s = Scheduler::new(arena);
    for (name, kv_class, emit) in [
        ("encoder", None, Some(page_class)),
        ("upstream", Some(kv), None),
    ] {
        s.register(
            Manifest {
                name: name.into(),
                advance: if kv_class.is_some() {
                    Advance::Autoregressive
                } else {
                    Advance::Window {
                        stride: 1 << 20,
                        lookback: 0,
                        first: 0,
                    }
                },
                kv_class,
                tokens_per_page: 4,
                max_num_batched_tokens: 64,
                max_batch_size: 8,
                emit,
                emit_extra: 2,
                decode_steps: 1,
                per_element: 1,
                ..Default::default()
            },
            KNOBS,
        );
    }
    let mut p = Pipeline::default();
    let given = p.input("bytes");
    let embeds = p.add("encoder", "encoder", Some(given), &["pages"], 8)[0];
    p.outputs = p.add("upstream", "upstream", Some(embeds), &["tokens"], 1 << 20);
    let (e, t) = (0, 1);
    let mut prompts = HashMap::new();
    prompts.insert(t, Payload::Tokens(vec![10, -1, -1, 11]));
    let mut inputs = HashMap::new();
    inputs.insert(given, vec![(Payload::Bytes(vec![1, 2]), 2)]);
    s.open(
        1,
        p,
        prompts,
        HashMap::new(),
        HashMap::new(),
        HashMap::new(),
        0,
        inputs,
    )
    .unwrap();
    // The encoder, and upstream's tokens before the element, which sample nothing.
    let mut batches = s.schedule(0);
    let prompt = batches.pop().unwrap();
    s.complete(prompt.id, vec![StepOutput::nothing()], 0.001)
        .unwrap();
    let l = batches.pop().unwrap();
    let StepKind::Window { emit, .. } = &l.steps[0].kind else {
        panic!()
    };
    let pages = emit.clone();
    s.complete(
        l.id,
        vec![StepOutput::elements(vec![(
            Payload::Pages {
                class: page_class,
                pages,
            },
            2,
        )])],
        0.001,
    )
    .unwrap();
    assert_eq!(
        s.truncate(1, embeds, 0),
        Err("cannot truncate a node that reads pages".into())
    );
    assert_eq!(
        s.append(1, embeds, &[(Payload::Bytes(vec![1]), 1)], 0),
        Err("the client cannot give encoder.pages, which a node writes".into())
    );
    assert_eq!(
        s.close(1, given),
        Err("stream bytes is already closed".into())
    );
    // The encoder is as it was: done, its output whole; the upstream still runs.
    let session = &s.sessions[&1];
    let encoder = session.nodes[e].windowed();
    assert_eq!((encoder.consumed, encoder.done), (2, true));
    assert_eq!(session.streams[embeds].head(), 2);
    assert_eq!(s.schedule(0).len(), 1);
}

/// An encoder (a window of `stride`, emitting one page per position) over a stream the client gives.
fn encoder_sched(stride: u64) -> (Scheduler, ClassId) {
    let mut arena = Arena::new(16 * MB, 2 * MB);
    let page_class = arena.class("pages", 64 * 1024);
    let mut s = Scheduler::new(arena);
    s.register(
        Manifest {
            name: "encoder".into(),
            advance: Advance::Window {
                stride,
                lookback: 0,
                first: 0,
            },
            max_num_batched_tokens: 64,
            max_batch_size: 8,
            emit: Some(page_class),
            emit_extra: 2,
            decode_steps: 1,
            per_element: 1,
            ..Default::default()
        },
        KNOBS,
    );
    (s, page_class)
}

#[test]
fn a_given_stream_cannot_be_written_by_a_node_or_truncated() {
    let (mut s, _) = encoder_sched(1);
    let mut p = Pipeline::default();
    let given = p.input("bytes");
    p.outputs = p.add("encoder", "encoder", Some(given), &["pages"], 8);
    let mut written = HashMap::new();
    written.insert(1, vec![(Payload::Bytes(vec![0]), 2)]);
    let err = s
        .open(
            1,
            p.clone(),
            HashMap::new(),
            HashMap::new(),
            HashMap::new(),
            HashMap::new(),
            0,
            written,
        )
        .unwrap_err();
    assert_eq!(
        err,
        "the client cannot give encoder.pages, which a node writes".into()
    );
    let mut inputs = HashMap::new();
    inputs.insert(given, vec![(Payload::Bytes(vec![0]), 2)]);
    s.open(
        1,
        p,
        HashMap::new(),
        HashMap::new(),
        HashMap::new(),
        HashMap::new(),
        0,
        inputs,
    )
    .unwrap();
    assert_eq!(
        s.truncate(1, given, 0),
        Err("cannot truncate a stream the client gives".into())
    );
}

/// The encoder's output for a window step: one page per fresh position, from the pages it was given.
fn encode(page_class: ClassId, kind: &StepKind) -> StepOutput {
    let StepKind::Window { fresh, emit, .. } = kind else {
        panic!("not a window step")
    };
    if *fresh == 0 {
        return StepOutput::elements(vec![]);
    }
    StepOutput::elements(vec![(
        Payload::Pages {
            class: page_class,
            pages: emit.clone(),
        },
        *fresh,
    )])
}

#[test]
fn a_given_stream_stays_open_and_its_reader_keeps_up_until_it_closes() {
    let (mut s, page_class) = encoder_sched(1);
    let mut p = Pipeline::default();
    let mic = p.input("mic");
    p.streams[mic].buffer = 4;
    p.outputs = p.add("encoder", "encoder", Some(mic), &["pages"], 8);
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
    assert!(s.schedule(0).is_empty(), "nothing has come yet");
    for frame in 0..3u64 {
        s.append(1, mic, &[(Payload::Bytes(vec![frame as u8]), 1)], 0)
            .unwrap();
        let l = s.schedule(0).remove(0);
        let StepKind::Window { from, to, last, .. } = &l.steps[0].kind else {
            panic!()
        };
        assert_eq!((*from, *to, *last), (frame, frame + 1, false));
        let out = encode(page_class, &l.steps[0].kind);
        s.complete(l.id, vec![out], 0.001).unwrap();
        assert!(s.schedule(0).is_empty(), "it waits for the next element");
    }
    // The window bounds the client: the reader has them all, so four more fit, five do not.
    assert_eq!(
        s.append(1, mic, &[(Payload::Bytes(vec![0; 5]), 5)], 0),
        Err("stream mic has room for 4 positions, not 5".into())
    );
    s.append(1, mic, &[(Payload::Bytes(vec![0; 4]), 4)], 0)
        .unwrap();
    for _ in 0..4 {
        let l = s.schedule(0).remove(0);
        let out = encode(page_class, &l.steps[0].kind);
        s.complete(l.id, vec![out], 0.001).unwrap();
    }
    // Closing ends it: one last step flushes, and the node is done.
    s.close(1, mic).unwrap();
    assert_eq!(
        s.append(1, mic, &[(Payload::Bytes(vec![0]), 1)], 0),
        Err("stream mic is closed".into())
    );
    assert_eq!(s.close(1, mic), Err("stream mic is already closed".into()));
    let l = s.schedule(0).remove(0);
    let StepKind::Window { fresh, last, .. } = &l.steps[0].kind else {
        panic!()
    };
    assert_eq!((*fresh, *last), (0, true));
    let out = encode(page_class, &l.steps[0].kind);
    s.complete(l.id, vec![out], 0.001).unwrap();
    let events = s.drain_events(0);
    assert_eq!(events.last(), Some(&Event::Finished { session: 1 }));
    assert_eq!(
        events
            .iter()
            .filter(|e| matches!(e, Event::Output { .. }))
            .count(),
        7
    );
    assert!(s.is_empty());
}

/// mic (given, with a clock) -> encoder (window) -> lm (reads a page a step) -> out, with a clock
/// of its own: deadlines come down from the microphone and up from the listener, and the earlier
/// binds.
fn duplex_sched() -> (Scheduler, ClassId, Pipeline) {
    let (mut s, page_class) = encoder_sched(2);
    let kv = s.arena.class("kv", 512 * 1024);
    s.register(
        Manifest {
            name: "lm".into(),
            kv_class: Some(kv),
            tokens_per_page: 4,
            max_num_batched_tokens: 64,
            max_batch_size: 8,
            period: Some(0.01),
            emit_extra: 2,
            decode_steps: 1,
            per_element: 1,
            ..Default::default()
        },
        KNOBS,
    );
    let mut p = Pipeline::default();
    let mic = p.input("mic");
    let heard = p.add("encoder", "encoder", Some(mic), &["pages"], 64)[0];
    p.outputs = p.add("lm", "lm", Some(heard), &["text"], 64);
    (s, page_class, p)
}

#[test]
fn a_batch_waits_for_the_frames_the_world_is_still_to_give_and_says_when_to_wake() {
    let (mut s, _, p) = duplex_sched();
    let (mic, text) = (0, 2);
    s.steppers[0].spec.period = Some(0.01); // the encoder
    for id in 1..=2 {
        let mut prompts = HashMap::new();
        prompts.insert(1, Payload::Tokens(vec![-1]));
        let mut clocks = HashMap::new();
        // The microphone's position 0 is due at 2 s; the text much later.
        clocks.insert(
            mic,
            Clock {
                start_ns: 2_000_000_000,
                rate: 1.0,
                lead_ns: 0,
            },
        );
        clocks.insert(
            text,
            Clock {
                start_ns: 100_000_000_000,
                rate: 1.0,
                lead_ns: 0,
            },
        );
        s.open(
            id,
            p.clone(),
            prompts,
            HashMap::new(),
            clocks,
            HashMap::new(),
            0,
            HashMap::new(),
        )
        .unwrap();
    }
    // Call 1's frame is here and call 2's is not: the batch waits for it, until the frame is due less
    // the period and the guard, so that both ride in one batch.  Nothing is measured yet: no guard.
    s.append(1, mic, &[(Payload::Bytes(vec![0, 0]), 2)], 0)
        .unwrap();
    assert!(s.schedule(0).is_empty());
    assert_eq!(s.wake(), Some(2_000_000_000 - 10_000_000));
    assert!(s.schedule(1_000_000_000).is_empty());
    // Call 2's frame comes: nothing more is coming, and the batch goes now with both.
    s.append(2, mic, &[(Payload::Bytes(vec![0, 0]), 2)], 0)
        .unwrap();
    let l = s.schedule(1_000_000_000);
    assert_eq!(l.len(), 1);
    assert_eq!(l[0].steps.len(), 2);
    assert_eq!(s.wake(), None);
}

#[test]
fn a_batch_waits_only_for_what_the_world_can_give_before_it_has_to_go() {
    // As above, call 2's frame is not here.  A world that gives nothing before 3 s (a server whose next
    // beat that is) cannot bring it before the batch has to go, at 2 s less the period: the batch goes now
    // with call 1.  Told only that nothing comes before 1 s, it still waits: the frame may come by 1.99 s.
    for (quiet, waits) in [(1_000_000_000, true), (3_000_000_000, false)] {
        let (mut s, _, p) = duplex_sched();
        let (mic, text) = (0, 2);
        s.steppers[0].spec.period = Some(0.01); // the encoder
        for id in 1..=2 {
            let mut prompts = HashMap::new();
            prompts.insert(1, Payload::Tokens(vec![-1]));
            let mut clocks = HashMap::new();
            clocks.insert(
                mic,
                Clock {
                    start_ns: 2_000_000_000,
                    rate: 1.0,
                    lead_ns: 0,
                },
            );
            clocks.insert(
                text,
                Clock {
                    start_ns: 100_000_000_000,
                    rate: 1.0,
                    lead_ns: 0,
                },
            );
            s.open(
                id,
                p.clone(),
                prompts,
                HashMap::new(),
                clocks,
                HashMap::new(),
                0,
                HashMap::new(),
            )
            .unwrap();
        }
        s.append(1, mic, &[(Payload::Bytes(vec![0, 0]), 2)], 0)
            .unwrap();
        s.quiet(quiet);
        let l = s.schedule(0);
        if waits {
            assert!(l.is_empty());
            assert_eq!(s.wake(), Some(2_000_000_000 - 10_000_000));
        } else {
            assert_eq!(l.len(), 1);
            assert_eq!(
                l[0].steps.iter().map(|r| r.session).collect::<Vec<_>>(),
                vec![1]
            );
        }
    }
}

/// A call on `duplex_sched`'s pipeline whose microphone and text keep the world's pace, a position a
/// `period_ns`: (the microphone, the text).
fn paced_call(s: &mut Scheduler, p: Pipeline, period_ns: u64) -> (usize, usize) {
    let (mic, text) = (0, 2);
    let mut prompts = HashMap::new();
    prompts.insert(1, Payload::Tokens(vec![-1]));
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
    let rate = 1e9 / period_ns as f64;
    s.pace(1, mic, rate, period_ns / 8).unwrap();
    s.pace(1, text, rate, 0).unwrap();
    (mic, text)
}

#[test]
fn silence_given_before_a_calls_first_frame_dates_the_call_by_its_frame() {
    let (mut s, _, p) = duplex_sched();
    let period = 80_000_000;
    let (mic, _) = paced_call(&mut s, p, period);
    // A server puts two frames of silence before a call's first, that its frames make a step of the model
    // on the server's beat.  Given together at one second, they date the call by its frame, the last: what
    // is made of it is due a period later, and the silence was due before.
    let frame = (Payload::Bytes(vec![0, 0]), 1);
    let given = [frame.clone(), frame.clone(), frame];
    s.append(1, mic, &given, 1_000_000_000).unwrap().unwrap();
    let clock = s.sessions[&1].streams[mic].clock.unwrap();
    assert_eq!(clock.time_ns(2), 1_000_000_000 + period);
    assert_eq!(clock.time_ns(0), 1_000_000_000 - period);
}

#[test]
fn a_call_is_dated_by_when_its_first_frame_is_given() {
    let (mut s, _, p) = duplex_sched();
    let period = 80_000_000;
    let (mic, text) = paced_call(&mut s, p, period);
    // Nobody has spoken: the call has no clock, and nobody waits on it.
    assert!(s.sessions[&1].streams[mic].clock.is_none());
    // Its first frame is given at one second: what is made of it is due a period later, and a clock that
    // says so starts both streams, each with the lead it was given.
    let frame = [(Payload::Bytes(vec![0, 0]), 2)];
    let dated = s.append(1, mic, &frame, 1_000_000_000).unwrap();
    let start = 1_000_000_000 + period;
    assert_eq!(
        dated,
        Some(Paced {
            start_ns: start,
            slipped: 0
        })
    );
    let clock = |stream: usize| s.sessions[&1].streams[stream].clock.unwrap();
    assert_eq!(
        (clock(mic).start_ns, clock(mic).lead_ns),
        (start, period / 8)
    );
    assert_eq!((clock(text).start_ns, clock(text).lead_ns), (start, 0));
    // A frame that comes on its beat changes nothing, a millisecond early or late.
    for (k, jitter) in [(1u64, 1_000_000i64), (2, -1_000_000), (3, 0)] {
        let now = (1_000_000_000 + 2 * k * period) as i64 + jitter;
        assert_eq!(s.append(1, mic, &frame, now as u64), Ok(None));
    }
    assert_eq!(s.sessions[&1].streams[mic].clock.unwrap().start_ns, start);
    assert!(s.pace(1, mic, 0.0, 0).is_err());
}

#[test]
fn a_call_that_misses_a_beat_takes_its_clock_with_it() {
    let (mut s, _, p) = duplex_sched();
    let period = 80_000_000u64;
    let (mic, text) = paced_call(&mut s, p, period);
    let frame = [(Payload::Bytes(vec![0]), 1)];
    let t0 = 1_000_000_000u64;
    let mut given = Vec::new();
    let mut moved = Vec::new();
    // A frame a beat, but for the beat after the fifth, which goes without the call: its sixth frame
    // comes a beat late, and every frame after it.
    for beat in (0..12u64).filter(|&b| b != 5) {
        let now = t0 + beat * period;
        given.push(now);
        if let Some(paced) = s.append(1, mic, &frame, now).unwrap() {
            moved.push((given.len() - 1, paced));
        }
    }
    // Dated once, and moved once, by the one beat: the two streams together.
    let start = t0 + period;
    assert_eq!(
        moved,
        vec![
            (
                0,
                Paced {
                    start_ns: start,
                    slipped: 0
                }
            ),
            (
                5,
                Paced {
                    start_ns: start + period,
                    slipped: 1
                }
            ),
        ]
    );
    let session = &s.sessions[&1];
    let clock = session.streams[text].clock.unwrap();
    assert_eq!(session.streams[mic].clock.unwrap().start_ns, clock.start_ns);
    // By the clock it has now, every frame it gave since is answered a beat after it was given.
    for (f, at) in given.iter().enumerate().skip(5) {
        assert_eq!(clock.time_ns(f as u64), at + period);
    }
}

#[test]
fn calls_of_one_rate_keep_one_beat() {
    // The door lets a call in on the premise that every call's step runs once a beat, which holds while
    // they are due together.  So a call that begins out of step with the calls that are open is dated on
    // their beat, at the beat nearest to a period after its first frame was given.
    let (mut s, _, p) = duplex_sched();
    let period = 80_000_000u64;
    let frame = [(Payload::Bytes(vec![0, 0]), 2)];
    let mut start = Vec::new();
    // The first call sets the beat; the others begin 30 ms, 50 ms and three beats and a millisecond after one.
    for (id, given) in [
        (1, 0u64),
        (2, 30_000_000),
        (3, 50_000_000),
        (4, 3 * period + 1_000_000),
    ] {
        let mut prompts = HashMap::new();
        prompts.insert(1, Payload::Tokens(vec![-1]));
        s.open(
            id,
            p.clone(),
            prompts,
            HashMap::new(),
            HashMap::new(),
            HashMap::new(),
            0,
            HashMap::new(),
        )
        .unwrap();
        s.pace(id, 0, 1e9 / period as f64, 0).unwrap();
        let t0 = 1_000_000_000 + given;
        start.push(s.append(id, 0, &frame, t0).unwrap().unwrap().start_ns);
    }
    let first = 1_000_000_000 + period;
    assert_eq!(
        start,
        vec![first, first, first + period, first + 3 * period]
    );
    // A call at another rate keeps a beat of its own.
    s.abort(4, "aborted");
    let mut prompts = HashMap::new();
    prompts.insert(1, Payload::Tokens(vec![-1]));
    s.open(
        5,
        p,
        prompts,
        HashMap::new(),
        HashMap::new(),
        HashMap::new(),
        0,
        HashMap::new(),
    )
    .unwrap();
    s.pace(5, 0, 10.0, 0).unwrap();
    let alone = s.append(5, 0, &frame, 1_030_000_000).unwrap().unwrap();
    assert_eq!(alone.start_ns, 1_130_000_000);
}

#[test]
fn nobody_waits_for_a_call_that_has_not_spoken() {
    // Two calls are open.  The first is dated and its frame is here; nobody has spoken on the second,
    // so its microphone has no clock yet.  An undated stream promises nothing: the step is not held
    // for it, and goes now with the one call in it.
    let (mut s, _, p) = duplex_sched();
    let (mic, text) = (0, 2);
    s.steppers[0].spec.period = Some(0.01); // the encoder
    for id in 1..=2 {
        let mut prompts = HashMap::new();
        prompts.insert(1, Payload::Tokens(vec![-1]));
        let mut clocks = HashMap::new();
        if id == 1 {
            clocks.insert(
                mic,
                Clock {
                    start_ns: 2_000_000_000,
                    rate: 1.0,
                    lead_ns: 0,
                },
            );
            clocks.insert(
                text,
                Clock {
                    start_ns: 100_000_000_000,
                    rate: 1.0,
                    lead_ns: 0,
                },
            );
        }
        s.open(
            id,
            p.clone(),
            prompts,
            HashMap::new(),
            clocks,
            HashMap::new(),
            0,
            HashMap::new(),
        )
        .unwrap();
    }
    s.append(1, mic, &[(Payload::Bytes(vec![0, 0]), 2)], 0)
        .unwrap();
    let l = s.schedule(0);
    assert_eq!(l.len(), 1);
    assert_eq!(
        l[0].steps.iter().map(|r| r.session).collect::<Vec<_>>(),
        vec![1]
    );
    assert_eq!(s.wake(), None);
}

#[test]
fn deadlines_come_down_from_an_input_clock_and_up_from_an_output_clock() {
    let (mut s, page_class, p) = duplex_sched();
    let (mic, heard, text) = (0, 1, 2);
    let mut prompts = HashMap::new();
    prompts.insert(1, Payload::Tokens(vec![-1]));
    let mut clocks = HashMap::new();
    // Position p of the microphone is due at p seconds; of the text, at 100 + p seconds.
    clocks.insert(
        mic,
        Clock {
            start_ns: 0,
            rate: 1.0,
            lead_ns: 0,
        },
    );
    clocks.insert(
        text,
        Clock {
            start_ns: 100_000_000_000,
            rate: 1.0,
            lead_ns: 0,
        },
    );
    let mut two = p.clone();
    let hidden = two.streams.len();
    two.streams.push(crate::pipeline::Stream {
        name: "lm.hidden".into(),
        buffer: 64,
    });
    two.nodes[1].outputs.push(hidden);
    let mut bad = clocks.clone();
    bad.insert(
        hidden,
        Clock {
            start_ns: 0,
            rate: 1.0,
            lead_ns: 0,
        },
    );
    assert_eq!(
        s.open(
            1,
            two,
            prompts.clone(),
            HashMap::new(),
            bad,
            HashMap::new(),
            0,
            HashMap::new()
        ),
        Err("a clock dates lm.hidden, which is neither given nor a node's first output".into())
    );
    let _ = heard;
    s.open(
        1,
        p,
        prompts,
        HashMap::new(),
        clocks,
        HashMap::new(),
        0,
        HashMap::new(),
    )
    .unwrap();
    let (e, lm) = (0, 1);
    {
        let session = &s.sessions[&1];
        // Nothing has come: the encoder's next step consumes position 0 of the mic, due at 0; the
        // text it leads to is due far later.  Down the graph the microphone binds, both nodes.
        assert_eq!(s.deadline(session, e, 0), Some(0));
        assert_eq!(s.deadline(session, lm, 0), Some(0));
    }
    // Once the encoder has stepped, what a step makes of its stride is known (here a page a
    // position, two a step): the microphone's clock reaches the lm through it.  Text 3 reads page 3,
    // which the step over mic positions 2 and 3 makes, due when mic 2 is: at 2 s, long before the
    // listener wants the text (103 s, a period early).
    s.append(1, mic, &[(Payload::Bytes(vec![0, 0]), 2)], 0)
        .unwrap();
    let l = s.schedule(0).remove(0);
    let out = encode(page_class, &l.steps[0].kind);
    s.complete(l.id, vec![out], 0.001).unwrap();
    {
        let session = &s.sessions[&1];
        assert_eq!(s.deadline(session, lm, 3), Some(2_000_000_000));
        assert_eq!(s.deadline(session, lm, 5), Some(4_000_000_000));
        assert_eq!(s.deadline(session, lm, 0), Some(0), "text 0 reads mic 0");
    }
    // Once the microphone runs far ahead, what it says of a position is due when the listener wants
    // it: the listener's clock, less the lm's period, binds the encoder.
    let mut late = HashMap::new();
    late.insert(
        mic,
        Clock {
            start_ns: 1_000_000_000_000,
            rate: 1.0,
            lead_ns: 0,
        },
    );
    late.insert(
        text,
        Clock {
            start_ns: 100_000_000_000,
            rate: 1.0,
            lead_ns: 0,
        },
    );
    let (mut s, _, p) = duplex_sched();
    let mut prompts = HashMap::new();
    prompts.insert(1, Payload::Tokens(vec![-1]));
    s.open(
        2,
        p,
        prompts,
        HashMap::new(),
        late,
        HashMap::new(),
        0,
        HashMap::new(),
    )
    .unwrap();
    let session = &s.sessions[&2];
    assert_eq!(
        s.deadline(session, e, 0),
        Some(100_000_000_000 - 10_000_000),
        "encoder output 0 is lm's prompt, whose text 0 is due at 100 s, a period early"
    );
}

/// An encoder of `stride` over a given `mic`, and an lm that reads its pages and samples until a stop
/// token (0), up to a hundred, after a prompt.
fn talking_sched(stride: u64, prompt: &[i32]) -> (Scheduler, ClassId, ClassId, usize) {
    let (mut s, page_class) = encoder_sched(stride);
    let kv = s.arena.class("kv", 512 * 1024);
    s.register(
        Manifest {
            name: "lm".into(),
            kv_class: Some(kv),
            tokens_per_page: 4,
            max_num_batched_tokens: 64,
            max_batch_size: 8,
            emit_extra: 2,
            decode_steps: 1,
            ..Default::default()
        },
        KNOBS,
    );
    let mut p = Pipeline::default();
    let mic = p.input("mic");
    let heard = p.add("encoder", "encoder", Some(mic), &["pages"], 64)[0];
    p.outputs = p.add("lm", "lm", Some(heard), &["text"], 64);
    let mut prompts = HashMap::new();
    prompts.insert(1, Payload::Tokens(prompt.to_vec()));
    let mut sampling = HashMap::new();
    sampling.insert(
        1,
        SamplingParams {
            max_new: 100,
            eos: vec![0],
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
    (s, page_class, kv, mic)
}

/// Tick, running the encoder's batches, until the lm has one; None when nothing runs.
fn lm_launch(s: &mut Scheduler, page_class: ClassId) -> Option<Batch> {
    loop {
        let batches = s.schedule(0);
        if batches.is_empty() {
            return None;
        }
        let mut lm = None;
        for l in batches {
            if l.stepper == 1 {
                lm = Some(l);
            } else {
                let out = encode(page_class, &l.steps[0].kind);
                s.complete(l.id, vec![out], 0.001).unwrap();
            }
        }
        if lm.is_some() {
            return lm;
        }
    }
}

#[test]
fn a_reader_takes_an_element_whole_says_its_piece_and_waits_for_the_next() {
    let (mut s, page_class, _, mic) = talking_sched(3, &[5]); // a system prompt; elements follow it
                                                              // The prompt runs, reads nothing, and so says nothing.
    let l = lm_launch(&mut s, page_class).unwrap();
    let StepKind::Autoregressive { tokens, sample, .. } = &l.steps[0].kind else {
        panic!()
    };
    assert_eq!((tokens.as_slice(), *sample), (&[5][..], false));
    s.complete(l.id, vec![StepOutput::nothing()], 0.001)
        .unwrap();
    assert!(
        lm_launch(&mut s, page_class).is_none(),
        "nothing to read, nothing to say"
    );
    // An element of three positions: the encoder makes one element of three pages of it, and the lm
    // takes them whole, as three positions of its own, and samples at their end.
    s.append(1, mic, &[(Payload::Bytes(vec![1, 2, 3]), 3)], 0)
        .unwrap();
    let l = lm_launch(&mut s, page_class).unwrap();
    let StepKind::Autoregressive {
        tokens,
        embeds,
        sample,
        context,
        start,
        ..
    } = &l.steps[0].kind
    else {
        panic!()
    };
    assert_eq!(
        (
            tokens.as_slice(),
            embeds.len(),
            *sample,
            context.as_slice(),
            *start
        ),
        (&[-1, -1, -1][..], 3, true, &[5][..], 1)
    );
    s.complete(l.id, vec![StepOutput::token(7)], 0.001).unwrap();
    // It goes on sampling, no page, until it stops; then it waits for the next element.
    let l = lm_launch(&mut s, page_class).unwrap();
    let StepKind::Autoregressive { tokens, embeds, .. } = &l.steps[0].kind else {
        panic!()
    };
    assert_eq!((tokens.as_slice(), embeds.len()), (&[7][..], 0));
    s.complete(l.id, vec![StepOutput::token(0)], 0.001).unwrap();
    assert!(lm_launch(&mut s, page_class).is_none(), "its piece is said");
    assert!(!s.is_empty(), "and the session goes on");
    // The next element: the stop token and the element's positions run as one chunk, laid out from
    // everything before.
    s.append(1, mic, &[(Payload::Bytes(vec![4, 5, 6]), 3)], 0)
        .unwrap();
    let l = lm_launch(&mut s, page_class).unwrap();
    let StepKind::Autoregressive {
        tokens,
        embeds,
        sample,
        context,
        ..
    } = &l.steps[0].kind
    else {
        panic!()
    };
    assert_eq!(
        (tokens.as_slice(), embeds.len(), *sample, context.as_slice()),
        (&[0, -1, -1, -1][..], 3, true, &[5, -1, -1, -1, 7][..])
    );
    s.complete(l.id, vec![StepOutput::token(8)], 0.001).unwrap();
    // The input closes while it is still talking: it finishes its piece, and the stop ends it.
    s.close(1, mic).unwrap();
    let l = lm_launch(&mut s, page_class).unwrap();
    let StepKind::Autoregressive { tokens, .. } = &l.steps[0].kind else {
        panic!()
    };
    assert_eq!(tokens.as_slice(), &[8][..]);
    s.complete(l.id, vec![StepOutput::token(0)], 0.001).unwrap();
    assert!(lm_launch(&mut s, page_class).is_none());
    let events = s.drain_events(0);
    let text: Vec<i32> = events
        .iter()
        .filter_map(|e| match e {
            Event::Output {
                stream, element, ..
            } if stream == "lm.text" => match &element.payload {
                Payload::Tokens(t) => Some(t[0]),
                _ => None,
            },
            _ => None,
        })
        .collect();
    assert_eq!(text, vec![7, 0, 8, 0]);
    assert_eq!(
        events.last(),
        Some(&Event::Finished { session: 1 }),
        "{events:?}"
    );
    assert!(s.is_empty());
}

#[test]
fn a_context_bound_frees_the_pages_before_the_window_and_moves_the_base() {
    let (mut s, page_class) = encoder_sched(1);
    let kv = s.arena.class("kv", 512 * 1024);
    s.register(
        Manifest {
            name: "lm".into(),
            kv_class: Some(kv),
            tokens_per_page: 2,
            state_bytes_per_token: 10,
            max_num_batched_tokens: 64,
            max_batch_size: 8,
            emit_extra: 2,
            decode_steps: 1,
            per_element: 1,
            sliding_window: 6,
            ..Default::default()
        },
        KNOBS,
    );
    let mut p = Pipeline::default();
    let mic = p.input("mic");
    let heard = p.add("encoder", "encoder", Some(mic), &["pages"], 64)[0];
    p.outputs = p.add("lm", "lm", Some(heard), &["text"], 64);
    let mut prompts = HashMap::new();
    prompts.insert(1, Payload::Tokens(vec![5, 6]));
    let mut sampling = HashMap::new();
    sampling.insert(
        1,
        SamplingParams {
            max_new: 100,
            eos: vec![0],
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
    let l = lm_launch(&mut s, page_class).unwrap();
    s.complete(l.id, vec![StepOutput::nothing()], 0.001)
        .unwrap();
    // Positions 2.. come one an element.  The step at position q attends to [q - 5, q]: pages of two,
    // so the first page goes back before the step at 7, the second before the step at 9.
    let mut seen = Vec::new();
    for i in 0..9u8 {
        s.append(1, mic, &[(Payload::Bytes(vec![i]), 1)], 0)
            .unwrap();
        let l = lm_launch(&mut s, page_class).unwrap();
        let StepKind::Autoregressive {
            start, base, pages, ..
        } = &l.steps[0].kind
        else {
            panic!()
        };
        seen.push((*start, *base, pages.len() as u64));
        assert_eq!(
            pages.len() as u64,
            (*start + 1).div_ceil(2) - *base / 2,
            "the table covers base..=start"
        );
        assert_eq!(l.resource.tokens_ctx, start + 1 - base);
        assert_eq!(
            l.resource.state_bytes,
            10 * (start - base),
            "it reads the state it still has, not all it ever made"
        );
        s.complete(l.id, vec![StepOutput::token(7)], 0.001).unwrap();
    }
    let bases: Vec<u64> = seen.iter().map(|&(_, b, _)| b).collect();
    assert_eq!(bases, vec![0, 0, 0, 0, 0, 2, 2, 4, 4]);
    let starts: Vec<u64> = seen.iter().map(|&(s, _, _)| s).collect();
    assert_eq!(starts, (2..11).collect::<Vec<u64>>());
}

#[test]
fn a_prompt_that_is_kept_stays_first_in_the_table_as_the_window_moves_on() {
    let (mut s, page_class) = encoder_sched(1);
    let kv = s.arena.class("kv", 512 * 1024);
    s.register(
        Manifest {
            name: "lm".into(),
            kv_class: Some(kv),
            tokens_per_page: 2,
            max_num_batched_tokens: 64,
            max_batch_size: 8,
            emit_extra: 2,
            decode_steps: 1,
            per_element: 1,
            sliding_window: 6,
            keep_prompt: true,
            ..Default::default()
        },
        KNOBS,
    );
    let mut p = Pipeline::default();
    let mic = p.input("mic");
    let heard = p.add("encoder", "encoder", Some(mic), &["pages"], 64)[0];
    p.outputs = p.add("lm", "lm", Some(heard), &["text"], 64);
    let prompts = HashMap::from([(1, Payload::Tokens(vec![5, 6]))]);
    let talks = SamplingParams {
        max_new: 100,
        eos: vec![0],
        ..Default::default()
    };
    s.open(
        1,
        p,
        prompts,
        HashMap::from([(1, talks)]),
        HashMap::new(),
        HashMap::new(),
        0,
        HashMap::new(),
    )
    .unwrap();
    let l = lm_launch(&mut s, page_class).unwrap();
    s.complete(l.id, vec![StepOutput::nothing()], 0.001)
        .unwrap();
    // The prompt is a page of two, and of the window of six: the step at position q attends to [q - 3, q] and
    // to the prompt.  The page after the prompt's goes back before the step at 7, the next before 9, and so on;
    // the prompt's own never.  The table counts on from it: its length is still what `base` and `start` say.
    let (mut seen, mut first) = (Vec::new(), None);
    for i in 0..11u8 {
        s.append(1, mic, &[(Payload::Bytes(vec![i]), 1)], 0)
            .unwrap();
        let l = lm_launch(&mut s, page_class).unwrap();
        let StepKind::Autoregressive {
            start, base, pages, ..
        } = &l.steps[0].kind
        else {
            panic!()
        };
        seen.push((*start, *base));
        assert_eq!(pages.len() as u64, (*start + 1).div_ceil(2) - *base / 2);
        assert_eq!(l.resource.tokens_ctx, start + 1 - base);
        assert_eq!(
            *first.get_or_insert(pages[0]),
            pages[0],
            "the prompt's page"
        );
        s.complete(l.id, vec![StepOutput::token(7)], 0.001).unwrap();
    }
    let bases: Vec<u64> = seen.iter().map(|&(_, b)| b).collect();
    assert_eq!(bases, vec![0, 0, 0, 0, 0, 2, 2, 4, 4, 6, 6]);
    // And the door owes such a call its window, the prompt in it, and the page it is writing: three and one.
    let spec = s.steppers[1].spec.clone();
    assert_eq!(kv_bound(&spec, 2, 1 << 30, 0, 0), Some(3 + 1));
    // A prompt that fills the window keeps a page of the newest after it.
    assert_eq!(kv_bound(&spec, 6, 1 << 30, 0, 0), Some(3 + 1 + 1));
}

/// Calls: a microphone left open, an encoder a page a frame, a model that keeps a window of six
/// positions, two a page.  A call holds at most four pages of KV, a chunk, and its buffer of the encoder's
/// pages is two chunks: three chunks a call, of the arena's eight.
fn calls() -> (
    Scheduler,
    ClassId,
    impl Fn(&mut Scheduler, u64) -> Result<(), NotOpened>,
) {
    let (mut s, page_class) = encoder_sched(1);
    let kv = s.arena.class("kv", 512 * 1024);
    s.register(
        Manifest {
            name: "lm".into(),
            kv_class: Some(kv),
            tokens_per_page: 2,
            max_num_batched_tokens: 64,
            max_batch_size: 8,
            emit_extra: 2,
            decode_steps: 1,
            per_element: 1,
            sliding_window: 6,
            ..Default::default()
        },
        KNOBS,
    );
    let call = |s: &mut Scheduler, id: u64| {
        let mut p = Pipeline::default();
        let mic = p.input("mic");
        let heard = p.add("encoder", "encoder", Some(mic), &["pages"], 64)[0];
        p.outputs = p.add("lm", "lm", Some(heard), &["text"], 64);
        let prompts = HashMap::from([(1, Payload::Tokens(vec![5, 6]))]);
        let sampling = HashMap::from([(
            1,
            SamplingParams {
                max_new: 1 << 30,
                eos: vec![0],
                ..Default::default()
            },
        )]);
        s.open(
            id,
            p,
            prompts,
            sampling,
            HashMap::new(),
            HashMap::new(),
            0,
            HashMap::new(),
        )
    };
    (s, page_class, call)
}

/// A frame of microphone to each of `ids`, and every step it leads to; the most pages of KV a step held.
fn frame(s: &mut Scheduler, page_class: ClassId, ids: &[u64]) -> usize {
    for &id in ids {
        s.append(id, 0, &[(Payload::Bytes(vec![0]), 1)], 0).unwrap();
    }
    let mut most = 0;
    loop {
        let batches = s.schedule(0);
        if batches.is_empty() {
            return most;
        }
        for l in batches {
            let outs = l
                .steps
                .iter()
                .map(|step| match &step.kind {
                    StepKind::Window { .. } => encode(page_class, &step.kind),
                    StepKind::Autoregressive { sample, pages, .. } => {
                        most = most.max(pages.len());
                        if *sample {
                            StepOutput::token(7)
                        } else {
                            StepOutput::nothing()
                        }
                    }
                    StepKind::Denoise { .. } => unreachable!(),
                })
                .collect();
            s.complete(l.id, outs, 0.001).unwrap();
        }
    }
}

#[test]
fn a_session_the_world_feeds_is_let_in_only_with_its_memory() {
    let (mut s, page_class, call) = calls();
    call(&mut s, 1).unwrap();
    call(&mut s, 2).unwrap();
    // Neither has taken a page yet, and both are owed all of theirs: there is no third call's worth.
    assert_eq!(s.arena.free_chunks(), 8);
    assert_eq!(call(&mut s, 3), Err(NotOpened::Refused(Refusal::Memory)));
    assert_eq!(s.len(), 2);
    // What was promised is there: through a window's worth of frames and four more, neither call is
    // short of a page, and neither holds more than its bound.
    let most = (0..10)
        .map(|_| frame(&mut s, page_class, &[1, 2]))
        .max()
        .unwrap();
    assert_eq!(most, 4);
    assert!(s
        .drain_events(0)
        .iter()
        .all(|e| matches!(e, Event::Output { .. })));
    // Under way, they are owed less than at the door, and still there is no room for a third.
    assert_eq!(call(&mut s, 3), Err(NotOpened::Refused(Refusal::Memory)));
    // A session whose input is whole waits for its memory, as it always did: the door lets it in.
    let prompts = HashMap::from([(0, Payload::Tokens(vec![1, 2, 3]))]);
    let mut whole = Pipeline::default();
    whole.outputs = whole.add("lm", "lm", None, &["text"], 64);
    s.open(
        9,
        whole,
        prompts,
        HashMap::new(),
        HashMap::new(),
        HashMap::new(),
        0,
        HashMap::new(),
    )
    .unwrap();
    s.abort(9, "aborted");
    // A call hangs up, and its place is another's.
    s.abort(1, "aborted");
    call(&mut s, 3).unwrap();
    frame(&mut s, page_class, &[2, 3]);
    assert_eq!(s.len(), 2);
}

#[test]
fn a_session_the_world_feeds_is_not_let_in_when_a_round_would_no_longer_fit_the_beat() {
    let (mut s, _, call) = calls();
    call(&mut s, 1).unwrap();
    // A step of the encoder takes 10 ms and 10 a row; one of the model, 35 ms a row, each row a window.
    let learn = |s: &mut Scheduler| {
        for _ in 0..4 {
            for k in 1..=4u64 {
                let frames = Resource {
                    rows: k,
                    tokens: k,
                    ..Default::default()
                };
                s.steppers[0].cost.update(frames, 0.010 + 0.010 * k as f64);
                let positions = Resource {
                    rows: k,
                    tokens: k,
                    tokens_ctx: 6 * k,
                    state_bytes: 0,
                };
                s.steppers[1].cost.update(positions, 0.035 * k as f64);
            }
        }
    };
    let frames_a_second = |s: &mut Scheduler, rate| {
        let clock = Clock {
            start_ns: 1_000_000_000,
            rate,
            lead_ns: 10_000_000,
        };
        s.clock(1, 0, clock).unwrap();
    };
    // Ten frames a second, each ready 10 ms early: a beat of 90 ms.  But nothing is known yet of what
    // a step takes, and where nothing is foreseen nothing is refused.
    frames_a_second(&mut s, 10.0);
    call(&mut s, 2).unwrap();
    s.abort(2, "aborted");
    // Known: a round of two calls is 30 ms and 70, and does not fit.  The call that is open is not
    // touched; the one that came is told.
    assert!(s.late().is_none());
    learn(&mut s);
    assert_eq!(call(&mut s, 2), Err(NotOpened::Refused(Refusal::Late)));
    assert_eq!(s.len(), 1);
    // And it says what it foresaw: a beat of 90 ms, and a round of the two calls' rows, 30 ms and 70.
    let late = s.late().unwrap();
    assert_eq!(late.beat_ns, 90_000_000);
    let seen: Vec<(StepperId, u64, f64)> = late
        .steppers
        .iter()
        .map(|b| (b.stepper, b.once.rows, b.seconds))
        .collect();
    assert_eq!(seen.len(), 2);
    assert!(seen.iter().all(|&(_, rows, _)| rows == 2));
    assert!(
        (seen[0].2 - 0.030).abs() < 1e-6 && (seen[1].2 - 0.070).abs() < 1e-6,
        "{seen:?}"
    );
    // Asked of the call that is open, the door foresees the round as it is: that call's rows, once.
    let now = s.foreseen(1).unwrap();
    assert_eq!(now.beat_ns, 90_000_000);
    assert!(now.steppers.iter().all(|b| b.once.rows == 1 && b.then == 0));
    assert!(s.foreseen(2).is_none());
    // Measured without the door's foresight, it is let in, and is let go of again for what follows.
    s.turn(|k| k.admit_late = true);
    call(&mut s, 2).unwrap();
    s.abort(2, "aborted");
    s.turn(|k| k.admit_late = false);
    assert_eq!(call(&mut s, 2), Err(NotOpened::Refused(Refusal::Late)));
    // On a worker of its own the model runs while the encoder does: the round is the longer of the two,
    // 70 ms, and fits.
    s.steppers[1].spec.worker = 1;
    call(&mut s, 2).unwrap();
    s.abort(2, "aborted");
    s.steppers[1].spec.worker = 0;
    // A session whose input is whole is no part of the beat: it waits its turn, as it always did.
    let mut whole = Pipeline::default();
    whole.outputs = whole.add("lm", "lm", None, &["text"], 64);
    s.open(
        9,
        whole,
        HashMap::from([(0, Payload::Tokens(vec![1, 2, 3]))]),
        HashMap::new(),
        HashMap::new(),
        HashMap::new(),
        0,
        HashMap::new(),
    )
    .unwrap();
    s.abort(9, "aborted");
    // At five frames a second the beat is 190 ms, and there is time for two.
    frames_a_second(&mut s, 5.0);
    call(&mut s, 2).unwrap();
    s.abort(2, "aborted");
    // Before its first frame a call has no clock, and with no clock open there is no beat to miss.
    frames_a_second(&mut s, 10.0);
    s.abort(1, "aborted");
    call(&mut s, 2).unwrap();
    call(&mut s, 3).unwrap();
}

#[test]
fn a_batch_of_positions_takes_what_the_program_that_runs_it_takes() {
    let (mut s, _, call) = calls();
    // The model runs single positions as programs of one row and of four.
    run_as_programs(&mut s, 1, vec![1, 4]);
    let positions = |rows: u64| Resource {
        rows,
        tokens: rows,
        tokens_ctx: 6 * rows,
        state_bytes: 0,
    };
    let model = &s.steppers[1];
    let rows = |asked: u64| model.cost.as_run(positions(asked)).rows;
    assert_eq!((rows(1), rows(2), rows(4)), (1, 4, 4));
    // The rows made up read nothing: the context is the batch's own.
    assert_eq!(model.cost.as_run(positions(2)).tokens_ctx, 12);
    // More rows than any program holds run as none, and a chunk of a prompt is not a position.
    assert_eq!(model.cost.as_run(positions(5)), positions(5));
    let chunk = Resource {
        rows: 2,
        tokens: 6,
        ..Default::default()
    };
    assert_eq!(model.cost.as_run(chunk), chunk);
    // The program of one takes 10 ms and the program of four 75, whatever the rows in it; a step of the
    // encoder, 20.
    for _ in 0..4 {
        for k in 1..=4u64 {
            let frames = Resource {
                rows: k,
                tokens: k,
                ..Default::default()
            };
            s.steppers[0].cost.update(frames, 0.020);
            let ran_as = s.steppers[1].cost.as_run(positions(k));
            let took = if k == 1 { 0.010 } else { 0.075 };
            s.steppers[1].cost.update(ran_as, took);
        }
    }
    // One call is talking, ten frames a second, each ready 10 ms early: a beat of 90 ms.  A second makes
    // two rows, which a line through one row and four puts at 32 ms; they run as the program of four, a
    // round is 95 ms, and the door says so.
    call(&mut s, 1).unwrap();
    let clock = Clock {
        start_ns: 1_000_000_000,
        rate: 10.0,
        lead_ns: 10_000_000,
    };
    s.clock(1, 0, clock).unwrap();
    assert_eq!(call(&mut s, 2), Err(NotOpened::Refused(Refusal::Late)));
}

/// `stepper` made to run single positions as programs of `rows`, its cost model one of them.
fn run_as_programs(s: &mut Scheduler, stepper: usize, rows: Vec<u32>) {
    s.steppers[stepper].cost = CostModel::of_programs(0.995, &rows);
    s.steppers[stepper].spec.position_rows = rows;
}

#[test]
fn a_stall_moves_neither_the_margin_nor_the_fit() {
    let (mut s, _, _) = calls();
    let model = &mut s.steppers[1];
    let r = Resource {
        rows: 4,
        tokens: 4,
        ..Default::default()
    };
    // A batch that takes 40 ms, give or take one.
    for k in 0..200 {
        let foreseen = model.predict(r);
        model.ran(r, 0.040 + 0.001 * (k % 3) as f64, foreseen);
    }
    let (fit, margin) = (model.predict(r).unwrap(), model.jitter());
    assert!(margin < 0.003, "{margin}");
    // One stalls for 300 ms: a collection, another process on the card.
    let foreseen = model.predict(r);
    model.ran(r, 0.300, foreseen);
    assert!(model.jitter() < 0.003, "{}", model.jitter());
    assert!(model.predict(r).unwrap() - fit < 0.002);
}

#[test]
fn a_batch_is_cut_only_where_the_rest_can_wait() {
    let (mut s, _, _) = calls();
    run_as_programs(&mut s, 1, vec![1, 4, 8]);
    let positions = |rows: u64| Resource {
        rows,
        tokens: rows,
        tokens_ctx: 6 * rows,
        state_bytes: 0,
    };
    // A program costs 10 ms and 5 a row it holds, whatever is in it: one row 15 ms, four 30, eight 50.
    for _ in 0..8 {
        for k in 1..=8u64 {
            let ran_as = s.steppers[1].cost.as_run(positions(k));
            s.steppers[1]
                .cost
                .update(ran_as, 0.010 + 0.005 * ran_as.rows as f64);
        }
    }
    let now = 1_000_000_000;
    let ms = 1_000_000;
    // Four rows due in 35 ms and three due in `rest`: the seven run as the program of eight, 50 ms, 15 late.
    // Cut after four (30 ms, on time), the three run after as the program of four, done at 60 ms.
    let seven = |rest: u64| {
        let mut made = vec![(positions(1), now + 35 * ms); 4];
        made.extend(vec![(positions(1), now + rest * ms); 3]);
        made
    };
    // Asked for once and due in 100 ms, the three can wait: cut.
    assert_eq!(s.cut(1, &seven(100), false, now), 4);
    // Steps the world feeds a beat are never cut off, however long the rest could wait: they would be back
    // on the next beat with a new frame, a program of their own on every beat after.
    assert_eq!(s.cut(1, &seven(100), true, now), 7);
    assert_eq!(s.cut(1, &seven(35), true, now), 7);
}

/// `calls`, on a model that runs chunks of prompts apart, two rows at most, in programs of 2, 4 and 8
/// tokens; and a session with `tokens` of prompt and no clock.
#[allow(clippy::type_complexity)]
fn programs() -> (
    Scheduler,
    ClassId,
    impl Fn(&mut Scheduler, u64) -> Result<(), NotOpened>,
    impl Fn(&mut Scheduler, u64, usize),
) {
    let (mut s, page_class, call) = calls();
    s.steppers[1].spec.chunks = Some(Chunks {
        rows: 2,
        tokens: vec![2, 4, 8],
    });
    s.steppers[1].took = vec![None; 3];
    let prompt = |s: &mut Scheduler, id: u64, tokens: usize| {
        let mut whole = Pipeline::default();
        whole.outputs = whole.add("lm", "lm", None, &["text"], 64);
        let sampling = SamplingParams {
            max_new: 0,
            ..Default::default()
        };
        s.open(
            id,
            whole,
            // A prompt of its own: one like another's would find the other's pages (the index).
            HashMap::from([(0, Payload::Tokens(vec![id as i32; tokens]))]),
            HashMap::from([(0, sampling)]),
            HashMap::new(),
            HashMap::new(),
            0,
            HashMap::new(),
        )
        .unwrap();
    };
    (s, page_class, call, prompt)
}

/// The batch of the model in `l`, as (session, tokens) a step.
fn rows(l: &[Batch]) -> Vec<(u64, usize)> {
    let of = |step: &Step| match &step.kind {
        StepKind::Autoregressive { tokens, .. } => (step.session, tokens.len()),
        _ => unreachable!(),
    };
    let model = l.iter().find(|b| b.stepper == 1);
    model.map_or(Vec::new(), |b| b.steps.iter().map(of).collect())
}

#[test]
fn a_stepper_that_runs_chunks_apart_gets_batches_of_one_kind_and_of_a_programs_rows() {
    let (mut s, page_class, call, prompt) = programs();
    // Call 1 is under way and has a frame for the model; three sessions have just come, prompts unread.
    call(&mut s, 1).unwrap();
    frame(&mut s, page_class, &[1]);
    s.append(1, 0, &[(Payload::Bytes(vec![0]), 1)], 0).unwrap();
    let l = s.schedule(0);
    s.complete(
        l[0].id,
        vec![encode(page_class, &l[0].steps[0].kind)],
        0.001,
    )
    .unwrap();
    for id in 2..=4 {
        prompt(&mut s, id, 3);
    }
    // The frame's step first, since it came first, and alone; then prompts, two rows at a time.
    let l = s.schedule(0);
    assert_eq!(rows(&l), [(1, 1)]);
    let positions = s.steppers[1].cost.samples();
    s.complete(l[0].id, vec![StepOutput::token(7)], 0.001)
        .unwrap();
    assert_eq!(s.steppers[1].cost.samples(), positions + 1);
    let l = s.schedule(0);
    assert_eq!(rows(&l), [(2, 3), (3, 3)]);
    // What the prompts took is their program's, the one of eight tokens that holds six, and no part of
    // what a step of positions is known to take.
    s.complete(l[0].id, vec![StepOutput::nothing(); 2], 0.5)
        .unwrap();
    assert_eq!(s.steppers[1].cost.samples(), positions + 1);
    // (The call's own prompt was the program of two.)
    assert_eq!(s.took(1), [(2, Some(0.001)), (4, None), (8, Some(0.5))]);
    assert_eq!(rows(&s.schedule(0)), [(4, 3)]);
}

#[test]
fn what_a_program_took_is_believed_at_once_when_longer_and_a_little_at_a_time_when_shorter() {
    let (mut s, _, _, prompt) = programs();
    let run = |s: &mut Scheduler, id: u64, seconds: f64| {
        prompt(s, id, 8);
        let l = s.schedule(0);
        assert_eq!(rows(&l), [(id, 8)]);
        s.complete(l[0].id, vec![StepOutput::nothing()], seconds)
            .unwrap();
        s.took(1)[2].1.unwrap()
    };
    assert_eq!(run(&mut s, 1, 0.030), 0.030);
    assert_eq!(run(&mut s, 2, 0.050), 0.050);
    // One slow run (a kernel compiled, a neighbour on the device) is not what it takes for good.
    assert!((run(&mut s, 3, 0.030) - 0.048).abs() < 1e-9);
    assert!((run(&mut s, 4, 0.030) - 0.0462).abs() < 1e-9);
}

#[test]
fn a_chunk_gives_way_to_the_frame_a_call_is_about_to_give() {
    let (mut s, page_class, call, prompt) = programs();
    // Nothing is known of what a program takes: the smallest goes, which is how it is found out.
    assert_eq!((s.program(1, 0.050), s.program(1, 0.0)), (Some(2), None));
    // Call 1 is talking: ten frames a second, frame p due at 1 s and p tenths.  It has given one, and a
    // step of the model is promised in 10 ms: the next has to start that and the guard before 1.1 s.
    s.steppers[1].spec.period = Some(0.010);
    call(&mut s, 1).unwrap();
    let clock = Clock {
        start_ns: 1_000_000_000,
        rate: 10.0,
        lead_ns: 0,
    };
    s.clock(1, 0, clock).unwrap();
    frame(&mut s, page_class, &[1]);
    let (due, go) = s.ahead(1, 0).unwrap();
    assert_eq!(due, 1_100_000_000);
    assert!(go.abs_diff(due - 10_000_000) < 1_000_000); // nothing measured yet: no guard
                                                        // `at(n)`: n milliseconds before the frame's step has to start.
    let at = |before: u64| go - before * 1_000_000;
    // A session comes with twenty tokens of prompt and no clock.  The call's own prompt ran as the
    // smallest program and took 1 ms.  With 50 ms left the largest goes, taken for four of the smallest
    // until it has run; it took 30.
    prompt(&mut s, 2, 20);
    assert_eq!(s.took(1), [(2, Some(0.001)), (4, None), (8, None)]);
    // Nor does a clock of its own change anything, one that is already running: a session whose prompt
    // is unread is late of its own making, and gives way all the same.
    let running = Clock {
        start_ns: 0,
        rate: 10.0,
        lead_ns: 0,
    };
    s.clock(2, 0, running).unwrap();
    let l = s.schedule(at(50));
    assert_eq!(rows(&l), [(2, 8)]);
    s.complete(l[0].id, vec![StepOutput::nothing()], 0.030)
        .unwrap();
    // With 20 ms, then, not that one, but the one of four tokens, taken for two of the smallest.
    let l = s.schedule(at(20));
    assert_eq!(rows(&l), [(2, 4)]);
    s.complete(l[0].id, vec![StepOutput::nothing()], 0.006)
        .unwrap();
    // With half a millisecond none will be over; nor once the frame's step should have started, while
    // the frame can still be on time.  The scheduler asks to be woken when it no longer can.
    assert_eq!(rows(&s.schedule(go - 500_000)), []);
    assert_eq!(rows(&s.schedule(go + 5_000_000)), []);
    assert_eq!(s.wake(), Some(due));
    // The frame comes, and its step goes: the prompt is not put before it, nor in its batch.
    s.append(1, 0, &[(Payload::Bytes(vec![0]), 1)], 0).unwrap();
    let l = s.schedule(go - 500_000);
    s.complete(
        l[0].id,
        vec![encode(page_class, &l[0].steps[0].kind)],
        0.001,
    )
    .unwrap();
    let l = s.schedule(go - 400_000);
    assert_eq!(rows(&l), [(1, 1)]);
    s.complete(l[0].id, vec![StepOutput::token(7)], 0.010)
        .unwrap();
    // Had the frame not come by its deadline, nothing would be waited for, and the rest of the prompt
    // would go as far as the stepper takes: what is late whatever is done holds nothing up.
    assert_eq!(s.ahead(1, due + 100_000_000), None);
    assert_eq!(rows(&s.schedule(due + 100_000_000)), [(2, 8)]);
}

#[test]
fn a_call_finds_the_prompt_of_a_call_like_it_computed() {
    let (mut s, page_class, _) = calls();
    // A call with a prompt of six positions, three pages of KV, conditioned on a voice.
    let call = |s: &mut Scheduler, id: u64, voice: &[u8]| {
        let mut p = Pipeline::default();
        let mic = p.input("mic");
        let heard = p.add("encoder", "encoder", Some(mic), &["pages"], 64)[0];
        p.outputs = p.add("lm", "lm", Some(heard), &["text"], 64);
        let sampling = SamplingParams {
            max_new: 1 << 30,
            eos: vec![0],
            ..Default::default()
        };
        s.open(
            id,
            p,
            HashMap::from([(1, Payload::Tokens(vec![7; 6]))]),
            HashMap::from([(1, sampling)]),
            HashMap::new(),
            HashMap::from([(1, Payload::Bytes(voice.to_vec()))]),
            0,
            HashMap::new(),
        )
        .unwrap();
    };
    // The step of its prompt: (how many tokens, from where, on which pages).
    let prompt = |s: &mut Scheduler| {
        let l = s.schedule(0);
        let read = match &l[0].steps[0].kind {
            StepKind::Autoregressive {
                tokens,
                start,
                pages,
                ..
            } => (tokens.len(), *start, pages.clone()),
            _ => unreachable!(),
        };
        s.complete(l[0].id, vec![StepOutput::nothing()], 0.001)
            .unwrap();
        read
    };
    // The first call of a voice reads its prompt whole, and hangs up.
    call(&mut s, 1, b"alto");
    let (tokens, start, pages) = prompt(&mut s);
    assert_eq!((tokens, start, pages.len()), (6, 0, 3));
    s.abort(1, "aborted");
    // The next call of that voice finds the prompt's pages and reads its last position only (as a
    // prompt that is found whole always does); they are the first call's pages, which outlived it.
    call(&mut s, 2, b"alto");
    assert_eq!(prompt(&mut s), (1, 5, pages.clone()));
    s.abort(2, "aborted");
    // A call of another voice has the same positions and none of the pages.
    call(&mut s, 3, b"bass");
    let (tokens, start, other) = prompt(&mut s);
    assert_eq!((tokens, start), (6, 0));
    assert!(other.iter().all(|p| !pages.contains(p)));
    let _ = page_class;
}

#[test]
fn a_window_of_kv_is_bounded_by_the_window_and_a_prompt_longer_than_it() {
    let spec = |sliding_window, max_num_batched_tokens| Manifest {
        name: "lm".into(),
        kv_class: Some(0),
        tokens_per_page: 16,
        max_num_batched_tokens,
        max_batch_size: 8,
        emit_extra: 2,
        decode_steps: 1,
        per_element: 1,
        sliding_window,
        ..Default::default()
    };
    let any = 1 << 30; // a call that may go on as long as it likes
    assert_eq!(
        kv_bound(&spec(0, 4096), 300, any, 0, 0),
        None,
        "it keeps everything"
    );
    assert_eq!(kv_bound(&spec(2048, 4096), 300, any, 0, 0), Some(129));
    assert_eq!(kv_bound(&spec(2048, 4096), 2048, any, 0, 0), Some(129));
    // A call that may say only 375 frames, half a minute, never fills its window: 675 positions.
    assert_eq!(kv_bound(&spec(2048, 4096), 300, 375, 0, 0), Some(43 + 1));
    assert_eq!(kv_bound(&spec(2048, 4096), 300, 5000, 0, 0), Some(129));
    // And that is as far back as a step of it ever reads, which is what the door reckons its round with.
    assert_eq!(kept(&spec(2048, 4096), 300, 375, 0, 0), Some(675));
    assert_eq!(kept(&spec(2048, 4096), 300, any, 0, 0), Some(2048));
    assert_eq!(kept(&spec(0, 4096), 300, 375, 0, 0), None);
    // Longer than the window, a prompt runs a chunk at a time with the window before it.
    assert_eq!(
        kv_bound(&spec(2048, 4096), 3000, any, 0, 0),
        Some(2048 / 16 + 3000_usize.div_ceil(16) + 1)
    );
    assert_eq!(
        kv_bound(&spec(2048, 512), 3000, any, 0, 0),
        Some(2048 / 16 + 512 / 16 + 1)
    );
}

#[test]
fn a_reader_of_one_token_a_position_takes_its_first_element_as_a_position_after_a_whole_prompt() {
    let (mut s, page_class) = encoder_sched(1);
    let kv = s.arena.class("kv", 512 * 1024);
    s.register(
        Manifest {
            name: "lm".into(),
            kv_class: Some(kv),
            tokens_per_page: 4,
            max_num_batched_tokens: 64,
            max_batch_size: 8,
            emit_extra: 2,
            decode_steps: 1,
            per_element: 1,
            ..Default::default()
        },
        KNOBS,
    );
    let mut p = Pipeline::default();
    let mic = p.input("mic");
    let heard = p.add("encoder", "encoder", Some(mic), &["pages"], 64)[0];
    p.outputs = p.add("lm", "lm", Some(heard), &["text"], 64);
    let mut prompts = HashMap::new();
    prompts.insert(1, Payload::Tokens(vec![5, 6])); // whole: no page in it
    let mut sampling = HashMap::new();
    sampling.insert(
        1,
        SamplingParams {
            max_new: 100,
            eos: vec![0],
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
    // The prompt runs and samples nothing; the first element is a position of its own, sampled at.
    let l = lm_launch(&mut s, page_class).unwrap();
    let StepKind::Autoregressive { tokens, sample, .. } = &l.steps[0].kind else {
        panic!()
    };
    assert_eq!((tokens.as_slice(), *sample), (&[5, 6][..], false));
    s.complete(l.id, vec![StepOutput::nothing()], 0.001)
        .unwrap();
    assert!(lm_launch(&mut s, page_class).is_none());
    s.append(1, mic, &[(Payload::Bytes(vec![1]), 1)], 0)
        .unwrap();
    let l = lm_launch(&mut s, page_class).unwrap();
    let StepKind::Autoregressive {
        tokens,
        embeds,
        sample,
        context,
        ..
    } = &l.steps[0].kind
    else {
        panic!()
    };
    assert_eq!(
        (tokens.as_slice(), embeds.len(), *sample, context.as_slice()),
        (&[-1][..], 1, true, &[5, 6][..])
    );
    s.complete(l.id, vec![StepOutput::token(7)], 0.001).unwrap();
    // From then on the page rides with the token, one a step, as a talker's does.
    s.append(1, mic, &[(Payload::Bytes(vec![2]), 1)], 0)
        .unwrap();
    let l = lm_launch(&mut s, page_class).unwrap();
    let StepKind::Autoregressive {
        tokens,
        embeds,
        sample,
        context,
        ..
    } = &l.steps[0].kind
    else {
        panic!()
    };
    assert_eq!(
        (tokens.as_slice(), embeds.len(), *sample, context.len()),
        (&[7][..], 1, true, 0)
    );
    s.complete(l.id, vec![StepOutput::token(8)], 0.001).unwrap();
    assert!(
        lm_launch(&mut s, page_class).is_none(),
        "the next position has not come"
    );
}

#[test]
fn a_prompt_that_no_step_could_push_on_a_second_output_is_refused() {
    let (mut s, page_class, p) = setup(6);
    let _ = page_class;
    let mut prompts = HashMap::new();
    prompts.insert(0, Payload::Tokens(vec![1, 2, 3, 4, 5]));
    prompts.insert(1, Payload::Tokens(vec![-1; 6]));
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
    assert_eq!(
            err,
            Err("node upstream has a prompt of 5 tokens, and a step of it would push 7 positions on upstream.pages, whose buffer is 6".into())
        );
}

#[test]
fn a_reader_that_stopped_ends_when_its_input_closes() {
    let (mut s, page_class, kv, mic) = talking_sched(1, &[-1]); // the first element is the prompt
    s.append(1, mic, &[(Payload::Bytes(vec![1]), 1)], 0)
        .unwrap();
    let before = s.arena.available(kv);
    let l = lm_launch(&mut s, page_class).unwrap();
    s.complete(l.id, vec![StepOutput::token(0)], 0.001).unwrap();
    assert!(
        lm_launch(&mut s, page_class).is_none(),
        "stopped: it waits for more"
    );
    assert!(!s.is_empty());
    // Nothing more comes: with nothing to read and nothing to say, it ends, and its KV goes back.
    s.close(1, mic).unwrap();
    assert!(
        lm_launch(&mut s, page_class).is_none(),
        "the encoder flushes, and the lm settles"
    );
    let events = s.drain_events(0);
    assert_eq!(
        events.last(),
        Some(&Event::Finished { session: 1 }),
        "{events:?}"
    );
    assert!(s.is_empty());
    assert_eq!(
        s.arena.available(kv),
        before - 4,
        "one chunk stays a slab of the encoder's pages"
    );
}

#[test]
fn deadlines_inherit_through_pages_by_position() {
    let (mut s, _feed, p) = setup(16);
    let mut prompts = HashMap::new();
    prompts.insert(0, Payload::Tokens(vec![1, 2, 3, 4, 5]));
    prompts.insert(1, Payload::Tokens(vec![-1; 6]));
    let mut clocks = HashMap::new();
    clocks.insert(
        2,
        Clock {
            start_ns: 0,
            rate: 1.0,
            lead_ns: 0,
        },
    );
    s.open(
        1,
        p,
        prompts,
        HashMap::new(),
        clocks,
        HashMap::new(),
        0,
        HashMap::new(),
    )
    .unwrap();
    let session = &s.sessions[&1];
    let period = (s.period(1) * 1e9) as u64;
    // Position 8 of what the downstream reads is its output 3 (6 prompt positions yield output 0).
    assert_eq!(
        s.deadline(session, 0, 8),
        Some(3_000_000_000u64.saturating_sub(period))
    );
    assert_eq!(s.deadline(session, 0, 2), Some(0u64.saturating_sub(period)));
}

#[test]
fn a_second_outputs_window_holds_its_writer_back() {
    let (mut s, page_class, p) = setup(6);
    let mut prompts = HashMap::new();
    prompts.insert(0, Payload::Tokens(vec![1, 2, 3]));
    prompts.insert(1, Payload::Tokens(vec![-1; 4]));
    let mut sampling = HashMap::new();
    sampling.insert(
        0,
        SamplingParams {
            max_new: 20,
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
    let mut upstream_launches = 0;
    for _ in 0..10 {
        let batches = s.schedule(0);
        let Some(l) = batches.into_iter().find(|l| l.stepper == 0) else {
            break;
        };
        upstream_launches += 1;
        let outs = l
            .steps
            .iter()
            .map(|r| {
                let StepKind::Autoregressive {
                    tokens,
                    sample,
                    emit,
                    ..
                } = &r.kind
                else {
                    panic!()
                };
                let pages = emit[..tokens.len()].to_vec();
                let extra = (
                    Payload::Pages {
                        class: page_class,
                        pages,
                    },
                    tokens.len() as u64,
                );
                if *sample {
                    StepOutput::token_and(7, vec![extra])
                } else {
                    StepOutput::elements(vec![extra])
                }
            })
            .collect();
        s.complete(l.id, outs, 0.001).unwrap();
    }
    // The prefill pushes 3 of the window's 6; one decode fits its three (page, bos, eos);
    // the next must wait for room for three more.
    assert_eq!(
        upstream_launches, 2,
        "prefill plus one decode fill the window"
    );
}

/// Two calls whose microphone frames are due at 2 s, and call 1's frame given: what `knobs` decide of it.
fn one_frame_of_two(knobs: Knobs) -> Scheduler {
    let (mut s, _, p) = duplex_sched();
    let (mic, text) = (0, 2);
    s.turn(|k| *k = knobs);
    s.steppers[0].spec.period = Some(0.01); // the encoder
    for id in 1..=2 {
        let mut prompts = HashMap::new();
        prompts.insert(1, Payload::Tokens(vec![-1]));
        let mut clocks = HashMap::new();
        for (stream, start_ns) in [(mic, 2_000_000_000), (text, 100_000_000_000)] {
            let clock = Clock {
                start_ns,
                rate: 1.0,
                lead_ns: 0,
            };
            clocks.insert(stream, clock);
        }
        let (sampling, conds, inputs) = (HashMap::new(), HashMap::new(), HashMap::new());
        s.open(id, p.clone(), prompts, sampling, clocks, conds, 0, inputs)
            .unwrap();
    }
    s.append(1, mic, &[(Payload::Bytes(vec![0, 0]), 2)], 0)
        .unwrap();
    s
}

#[test]
fn greedy_and_fifo_send_what_can_go_now() {
    for release in [Release::Greedy, Release::Fifo] {
        let mut s = one_frame_of_two(Knobs { release, ..KNOBS });
        let l = s.schedule(0);
        assert_eq!(l.len(), 1, "{release:?}");
        assert_eq!(l[0].steps.len(), 1);
        assert_eq!(s.wake(), None);
    }
}

#[test]
fn a_window_waits_its_time_from_the_first_step_whatever_the_deadline() {
    let mut s = one_frame_of_two(Knobs {
        release: Release::Window(50_000_000),
        ..KNOBS
    });
    assert!(s.schedule(1_000).is_empty());
    assert_eq!(s.wake(), Some(50_001_000));
    // Asked again before then, it counts from when it first had the step, not from now.
    assert!(s.schedule(20_000_000).is_empty());
    assert_eq!(s.wake(), Some(50_001_000));
    let l = s.schedule(50_001_000);
    assert_eq!(l.len(), 1);
    assert_eq!(l[0].steps.len(), 1);
}

#[test]
fn the_guard_is_the_knobs_where_they_set_one() {
    let guard_ns = 30_000_000;
    let mut s = one_frame_of_two(Knobs {
        guard_ns: Some(guard_ns),
        ..KNOBS
    });
    assert!(s.schedule(0).is_empty());
    assert_eq!(s.wake(), Some(2_000_000_000 - 10_000_000 - guard_ns));
}

#[test]
fn the_guard_is_measured_where_the_knobs_set_none() {
    // Batches waited 5 ms to start once made, again and again: a held batch leaves itself that.  Nothing of a
    // model or a card is assumed; until enough batches have started, nothing is left.
    let mut s = one_frame_of_two(KNOBS);
    for stepper in 0..s.steppers.len() {
        for _ in 0..16 {
            s.steppers[stepper].started(0, 5_000_000);
        }
    }
    assert!(s.schedule(0).is_empty());
    assert_eq!(s.wake(), Some(2_000_000_000 - 10_000_000 - 5_000_000));
}

#[test]
fn a_stall_is_no_part_of_the_jitter() {
    // Batches foreseen at 10 ms that take 10 to 13: the jitter is their spread over the median, 2 ms.  Three that stall at 50 ms
    // (more than `clamp` times what was foreseen) move it not at all.
    let (mut s, _, _) = duplex_sched();
    let st = &mut s.steppers[0];
    for k in 0..64 {
        st.ran(
            Resource::default(),
            0.010 + (k % 4) as f64 * 0.001,
            Some(0.010),
        );
    }
    let spread = st.jitter();
    assert!((spread - 0.002).abs() < 1e-9, "{spread}");
    for _ in 0..3 {
        st.ran(Resource::default(), 0.050, Some(0.010));
    }
    assert_eq!(st.jitter(), spread);
}

#[test]
fn a_prompt_rides_with_the_calls_in_the_time_they_leave_it_and_the_rest_goes_later() {
    let (mut s, page_class, call) = calls();
    // The model, which runs prompts and positions as one batch, takes 1 ms a batch and 1 ms a position.
    for rows in 1..=4u64 {
        for tokens in [rows, rows + 8, rows + 30] {
            for ctx in [0, 600] {
                let r = Resource {
                    rows,
                    tokens,
                    tokens_ctx: ctx * tokens,
                    state_bytes: 0,
                };
                s.steppers[1].cost.update(r, 0.001 + 0.001 * tokens as f64);
            }
        }
    }
    // Call 1 is talking, ten frames a second; a session comes with forty positions of prompt.
    call(&mut s, 1).unwrap();
    let clock = Clock {
        start_ns: 1_000_000_000,
        rate: 10.0,
        lead_ns: 0,
    };
    s.clock(1, 0, clock).unwrap();
    frame(&mut s, page_class, &[1]);
    let mut whole = Pipeline::default();
    whole.outputs = whole.add("lm", "lm", None, &["text"], 64);
    let sampling = SamplingParams {
        max_new: 0,
        ..Default::default()
    };
    s.open(
        2,
        whole,
        HashMap::from([(0, Payload::Tokens(vec![2; 40]))]),
        HashMap::from([(0, sampling)]),
        HashMap::new(),
        HashMap::new(),
        0,
        HashMap::new(),
    )
    .unwrap();
    let guard = s.guard_ns(1);
    // 12 ms before the next frame's step has to start: a batch of the prompt alone, over by then.
    let (_, go) = s.ahead(1, 0).unwrap();
    let l = s.schedule(go - 12_000_000 - guard);
    let first = rows(&l);
    assert_eq!(first.len(), 1);
    assert!(
        (1..=11).contains(&first[0].1),
        "a chunk over by the frame's step: {first:?}"
    );
    let predicted = s.predict(1, l[0].resource).unwrap();
    assert!(predicted <= 0.012 + 1e-9, "{predicted}");
    s.complete(l[0].id, vec![StepOutput::nothing()], predicted)
        .unwrap();
    // The frame comes, the call's position due at 1.1 s, 10 ms ahead.  While the encoder reads it, a chunk
    // of the prompt that is foreseen to be over by when the position has to start; then the position, and
    // of the prompt what fits beside it before its deadline.
    s.append(1, 0, &[(Payload::Bytes(vec![0]), 1)], 0).unwrap();
    let due = 1_100_000_000;
    let mut now = due - 10_000_000 - guard;
    let (_, go) = s.ahead(1, now).unwrap();
    let l = s.schedule(now);
    let ear = l.iter().find(|b| b.stepper == 0).unwrap();
    s.complete(ear.id, vec![encode(page_class, &ear.steps[0].kind)], 0.0)
        .unwrap();
    let second = rows(&l);
    assert!(second.len() == 1 && second[0].0 == 2, "{second:?}");
    let model = l.iter().find(|b| b.stepper == 1).unwrap();
    let predicted = s.predict(1, model.resource).unwrap();
    assert!(now + (predicted * 1e9) as u64 <= go + 1, "{second:?}");
    // It is over in a millisecond, sooner than foreseen, which leaves time beside the position.
    s.complete(model.id, vec![StepOutput::nothing()], 0.001)
        .unwrap();
    now += 1_000_000;
    let l = s.schedule(now);
    let both = rows(&l);
    assert!(
        both.len() == 2 && both[0] == (1, 1) && both[1].0 == 2,
        "{both:?}"
    );
    let predicted = s.predict(1, l[0].resource).unwrap();
    assert!(
        now + (predicted * 1e9) as u64 <= due - guard + 1,
        "{both:?}"
    );
    s.complete(
        l[0].id,
        vec![StepOutput::token(7), StepOutput::nothing()],
        predicted,
    )
    .unwrap();
    // With nothing coming that can still be on time, the rest goes as far as the stepper takes.
    let read = first[0].1 + second[0].1 + both[1].1;
    assert_eq!(rows(&s.schedule(due + 100_000_000)), [(2, 40 - read)]);
}
