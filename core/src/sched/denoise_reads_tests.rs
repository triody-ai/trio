use super::*;
use crate::page::Arena;

const MB: usize = 1 << 20;

/// encoder (autoregressive, writes text and a page per position) -> denoiser (3 steps, reads the pages).
fn setup() -> (Scheduler, ClassId, ClassId, Pipeline) {
    let mut arena = Arena::new(16 * MB, 2 * MB);
    let kv = arena.class("kv", 512 * 1024);
    let hidden = arena.class("hidden", 64 * 1024);
    let latent = arena.class("latent", MB);
    let mut s = Scheduler::new(arena);
    s.register(Manifest {
        name: "encoder".into(),
        advance: Advance::Autoregressive,
        kv_class: Some(kv),
        tokens_per_page: 4,
        state_bytes_per_token: 0,
        state_pages: None,
        max_num_batched_tokens: 4,
        max_batch_size: 8,
        period: None,
        budget: None,
        emit: Some(hidden),
        emit_extra: 0,
        decode_steps: 1,
        per_element: 1,
        sliding_window: 0,
        chunks: None,
        position_rows: Vec::new(),
    });
    s.register(Manifest {
        name: "denoiser".into(),
        advance: Advance::Denoise {
            num_inference_steps: 3,
        },
        kv_class: None,
        tokens_per_page: 0,
        state_bytes_per_token: 0,
        state_pages: Some((latent, 1)),
        max_num_batched_tokens: 8,
        max_batch_size: 8,
        period: None,
        budget: None,
        emit: None,
        emit_extra: 2,
        decode_steps: 1,
        per_element: 1,
        sliding_window: 0,
        chunks: None,
        position_rows: Vec::new(),
    });
    let mut p = Pipeline::default();
    let encoder = p.add("encoder", "encoder", None, &["text", "hidden"], 1 << 20);
    p.outputs = p.add(
        "denoiser",
        "denoiser",
        Some(encoder[1]),
        &["latents"],
        1 << 20,
    );
    (s, hidden, latent, p)
}

fn open(s: &mut Scheduler, p: Pipeline, prompt: &[i32], max_new: u32) {
    let mut prompts = HashMap::new();
    prompts.insert(0, Payload::Tokens(prompt.to_vec()));
    let mut sampling = HashMap::new();
    sampling.insert(
        0,
        SamplingParams {
            max_new,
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
}

/// The denoiser's output on its last step: a byte.
fn a_byte(_: &StepKind) -> StepOutput {
    StepOutput::Elements(vec![(Payload::Bytes(vec![1]), 1)])
}

/// The encoder fills a page per position (sampling 7 when asked); the denoiser gives `last` on its last
/// step.  Returns the batches as (stepper, steps) and the events.
fn run(
    s: &mut Scheduler,
    hidden: ClassId,
    last: impl Fn(&StepKind) -> StepOutput,
) -> (Vec<(StepperId, Vec<StepKind>)>, Vec<Event>) {
    let (mut batches, mut events) = (Vec::new(), Vec::new());
    for _ in 0..20 {
        let ls = s.schedule(0);
        if ls.is_empty() {
            break;
        }
        for l in ls {
            let outs = l
                .steps
                .iter()
                .map(|r| match &r.kind {
                    StepKind::Autoregressive {
                        tokens,
                        sample,
                        emit,
                        ..
                    } => {
                        let extra = (
                            Payload::Pages {
                                class: hidden,
                                pages: emit[..tokens.len()].to_vec(),
                            },
                            tokens.len() as u64,
                        );
                        if *sample {
                            StepOutput::TokenAnd(7, vec![extra])
                        } else {
                            StepOutput::Elements(vec![extra])
                        }
                    }
                    StepKind::Denoise {
                        denoise_step: step,
                        num_inference_steps: steps,
                        ..
                    } if step + 1 == *steps => last(&r.kind),
                    StepKind::Denoise { .. } => StepOutput::Nothing,
                    StepKind::Window { .. } => unreachable!(),
                })
                .collect();
            batches.push((l.stepper, l.steps.iter().map(|r| r.kind.clone()).collect()));
            s.complete(l.id, outs, 0.001).unwrap();
        }
        events.extend(s.drain_events(0));
    }
    (batches, events)
}

/// The pages of every element of a denoising step's input, in order.
fn input_pages(kind: &StepKind) -> Vec<PageId> {
    let StepKind::Denoise { elements, .. } = kind else {
        panic!("not a denoising step")
    };
    elements
        .iter()
        .flat_map(|e| match &e.payload {
            Payload::Pages { pages, .. } => pages.clone(),
            _ => panic!("not pages"),
        })
        .collect()
}

#[test]
fn a_denoiser_behind_its_encoder_is_not_waited_for() {
    // Two videos wanted in 100 s, on a denoiser with a period.  The first's encoder is done and its
    // denoiser ready; the second's denoiser waits on its encoder.  The scheduler feeds that one itself,
    // so the first's step goes now rather than wait until 100 s for the second to ride along.
    let (mut s, hidden, _, p) = setup();
    s.steppers[1].spec.period = Some(0.01);
    let latents = p.nodes[1].outputs[0];
    let video = |s: &mut Scheduler, id: SessionId| {
        let mut prompts = HashMap::new();
        prompts.insert(0, Payload::Tokens(vec![1, 2, 3, 4]));
        let mut sampling = HashMap::new();
        sampling.insert(
            0,
            SamplingParams {
                max_new: 1,
                ..Default::default()
            },
        );
        let mut conds = HashMap::new();
        conds.insert(1, Payload::Tokens(vec![42]));
        let mut clocks = HashMap::new();
        clocks.insert(
            latents,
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
            sampling,
            clocks,
            conds,
            0,
            HashMap::new(),
        )
        .unwrap();
    };
    video(&mut s, 1);
    let l = s.schedule(0).remove(0);
    assert_eq!(l.stepper, 0, "the first video's encoder");
    let StepKind::Autoregressive { tokens, emit, .. } = &l.steps[0].kind else {
        unreachable!()
    };
    let pages = (
        Payload::Pages {
            class: hidden,
            pages: emit[..tokens.len()].to_vec(),
        },
        tokens.len() as u64,
    );
    s.complete(l.id, vec![StepOutput::TokenAnd(7, vec![pages])], 0.001)
        .unwrap();
    video(&mut s, 2);
    let batches = s.schedule(0);
    let steppers: Vec<StepperId> = batches.iter().map(|l| l.stepper).collect();
    assert_eq!(
        steppers,
        vec![0, 1],
        "the second's encoder, and the first's denoiser, now"
    );
    assert_eq!(batches[1].steps[0].session, 1);
    assert_eq!(s.wake(), None);
}

#[test]
fn a_denoiser_waits_for_its_stream_to_close_then_sees_all_of_it_every_step() {
    let (mut s, hidden, latent, p) = setup();
    open(&mut s, p, &[1, 2, 3, 4, 5, 6], 1);
    let (batches, events) = run(&mut s, hidden, a_byte);
    let steppers: Vec<StepperId> = batches.iter().map(|l| l.0).collect();
    // Two prefill chunks of four and two (the second samples, and the answer is over), then three steps.
    assert_eq!(steppers, vec![0, 0, 1, 1, 1]);
    let first = input_pages(&batches[2].1[0]);
    assert_eq!(first.len(), 6);
    for (_, steps) in &batches[3..] {
        assert_eq!(input_pages(&steps[0]), first);
    }
    assert_eq!(
        events.last(),
        Some(&Event::Finished { session: 1 }),
        "{events:?}"
    );
    // What it read goes back once it is done, and so do its latents.
    assert!(first.iter().all(|&p| s.arena.refcount(hidden, p) == 0));
    let StepKind::Denoise { pages, .. } = &batches[2].1[0] else {
        unreachable!()
    };
    assert!(pages.iter().all(|&p| s.arena.refcount(latent, p) == 0));
}

#[test]
fn a_denoiser_reads_several_streams_whole_one_after_another() {
    let (mut s, hidden, _, mut p) = setup();
    // The denoiser reads the encoder's hidden states, then what the client gives: say, a keyframe's bytes.
    let given = p.input("keyframes");
    p.nodes[1].inputs.push(given);
    let mut prompts = HashMap::new();
    prompts.insert(0, Payload::Tokens(vec![1, 2, 3, 4, 5, 6]));
    let mut conds = HashMap::new();
    conds.insert(1, Payload::Tokens(vec![42]));
    let mut inputs = HashMap::new();
    inputs.insert(given, vec![(Payload::Bytes(vec![9, 9]), 1)]);
    let sampling = HashMap::from([(
        0,
        SamplingParams {
            max_new: 1,
            ..Default::default()
        },
    )]);
    s.open(1, p, prompts, sampling, HashMap::new(), conds, 0, inputs)
        .unwrap();
    let (batches, events) = run(&mut s, hidden, a_byte);
    assert_eq!(
        batches.iter().map(|l| l.0).collect::<Vec<_>>(),
        vec![0, 0, 1, 1, 1]
    );
    for (_, steps) in &batches[2..] {
        let StepKind::Denoise { elements, .. } = &steps[0] else {
            unreachable!()
        };
        // Every hidden state (an element a prefill chunk, a page a position), then the bytes.
        let (bytes, hidden) = elements.split_last().unwrap();
        let pages: usize = hidden
            .iter()
            .map(|e| match &e.payload {
                Payload::Pages { pages, .. } => pages.len(),
                _ => panic!("the hidden states come first"),
            })
            .sum();
        assert_eq!(pages, 6);
        assert_eq!(bytes.payload, Payload::Bytes(vec![9, 9]));
    }
    assert_eq!(
        events.last(),
        Some(&Event::Finished { session: 1 }),
        "{events:?}"
    );
}

#[test]
fn only_a_denoiser_reads_more_than_one_stream() {
    let (mut s, _, _, mut p) = setup();
    let given = p.input("more");
    p.nodes[0].inputs = vec![given, p.find("denoiser.latents").unwrap()];
    p.nodes[1].inputs.clear();
    let err = s
        .open(
            1,
            p,
            HashMap::new(),
            HashMap::new(),
            HashMap::new(),
            HashMap::new(),
            0,
            HashMap::new(),
        )
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("only a denoising node reads more than one"),
        "{err}"
    );
}

#[test]
fn a_node_asked_for_no_tokens_stops_after_its_prompt() {
    let (mut s, hidden, _, p) = setup();
    open(&mut s, p, &[1, 2, 3, 4, 5, 6], 0);
    let (batches, events) = run(&mut s, hidden, a_byte);
    // Its prompt in two chunks, neither of which samples, and it is done: the denoiser has all six positions.
    let encoder: Vec<(usize, bool)> = batches
        .iter()
        .filter(|l| l.0 == 0)
        .map(|l| match &l.1[0] {
            StepKind::Autoregressive { tokens, sample, .. } => (tokens.len(), *sample),
            _ => unreachable!(),
        })
        .collect();
    assert_eq!(encoder, vec![(4, false), (2, false)]);
    assert_eq!(batches.len(), 2 + 3);
    assert_eq!(input_pages(&batches[2].1[0]).len(), 6);
    assert_eq!(
        events.last(),
        Some(&Event::Finished { session: 1 }),
        "{events:?}"
    );
}

#[test]
fn a_denoiser_hands_its_state_to_its_output() {
    let (mut s, hidden, latent, p) = setup();
    open(&mut s, p, &[1, 2, 3, 4, 5, 6], 0);
    let own = |kind: &StepKind| {
        let StepKind::Denoise { pages, .. } = kind else {
            unreachable!()
        };
        StepOutput::Elements(vec![(
            Payload::Pages {
                class: latent,
                pages: pages.clone(),
            },
            1,
        )])
    };
    let (batches, events) = run(&mut s, hidden, own);
    let StepKind::Denoise { pages, .. } = &batches.last().unwrap().1[0] else {
        unreachable!()
    };
    // The client gets the very page that was denoised, and once it has read it the page goes back.
    let Event::Output { element, .. } = &events[0] else {
        panic!("{events:?}")
    };
    assert_eq!(
        element.payload,
        Payload::Pages {
            class: latent,
            pages: pages.clone()
        }
    );
    assert_eq!(events[1], Event::Finished { session: 1 });
    assert!(pages.iter().all(|&p| s.arena.refcount(latent, p) == 0));
}

#[test]
fn a_denoiser_hands_on_only_its_own_state_and_only_at_the_end() {
    for early in [false, true] {
        let (mut s, hidden, latent, p) = setup();
        open(&mut s, p, &[1, 2, 3, 4, 5, 6], 0);
        let other = s.arena.alloc(latent, 1).unwrap();
        let mut events = Vec::new();
        for _ in 0..20 {
            let ls = s.schedule(0);
            if ls.is_empty() {
                break;
            }
            for l in ls {
                let outs = l
                    .steps
                    .iter()
                    .map(|r| match &r.kind {
                        StepKind::Autoregressive { tokens, emit, .. } => {
                            StepOutput::Elements(vec![(
                                Payload::Pages {
                                    class: hidden,
                                    pages: emit[..tokens.len()].to_vec(),
                                },
                                tokens.len() as u64,
                            )])
                        }
                        StepKind::Denoise {
                            denoise_step: step,
                            pages,
                            ..
                        } if early && *step == 0 => StepOutput::Elements(vec![(
                            Payload::Pages {
                                class: latent,
                                pages: pages.clone(),
                            },
                            1,
                        )]),
                        StepKind::Denoise {
                            denoise_step: step,
                            num_inference_steps: steps,
                            ..
                        } if step + 1 == *steps => StepOutput::Elements(vec![(
                            Payload::Pages {
                                class: latent,
                                pages: other.clone(),
                            },
                            1,
                        )]),
                        _ => StepOutput::Nothing,
                    })
                    .collect();
                s.complete(l.id, outs, 0.001).unwrap();
            }
            events.extend(s.drain_events(0));
        }
        let why = if early {
            "a denoiser hands its state on only at its last step"
        } else {
            "a denoiser can hand on only its own state"
        };
        assert_eq!(
            events,
            vec![Event::Failed {
                session: 1,
                reason: why.into()
            }]
        );
        // The page it did not own is untouched; its own went back with the session.
        assert_eq!(s.arena.refcount(latent, other[0]), 1);
    }
}
