//! What one model's knobs set moves that model and no other.  Two live models, each an encoder and a model
//! on a worker of its own, with memory to spare, take calls on one scheduler, run by a clock and a cost of
//! their own (`run`); every knob of the first is turned.  The second's batches (when each started, whom it
//! carried, what it took), its tokens (when each was handed over) and its door (whom it refused) are the same
//! to the nanosecond.  A recipe made for one model cannot move another.

use super::*;
use crate::page::Arena;

const MB: usize = 1 << 20;
const MS: u64 = 1_000_000;
const BEAT: u64 = 80 * MS;
const MODELS: [&str; 2] = ["a", "b"];

/// Each model an encoder (`<m>.enc`) and a model (`<m>.lm`) on worker `m`, all four run by `knobs`.
fn two(knobs: Knobs) -> (Scheduler, ClassId) {
    let mut arena = Arena::new(256 * MB, 2 * MB);
    let pages = arena.class("pages", 64 * 1024);
    let kv = arena.class("kv", 512 * 1024);
    let mut s = Scheduler::new(arena);
    for (worker, m) in MODELS.into_iter().enumerate() {
        let worker = worker as u32;
        let period = Some(BEAT as f64 / 1e9);
        let enc = Manifest {
            name: format!("{m}.enc"),
            advance: Advance::Window {
                stride: 1,
                lookback: 0,
                first: 0,
            },
            max_num_batched_tokens: 64,
            max_batch_size: 16,
            emit: Some(pages),
            emit_extra: 2,
            decode_steps: 1,
            per_element: 1,
            period,
            worker,
            ..Default::default()
        };
        let lm = Manifest {
            name: format!("{m}.lm"),
            kv_class: Some(kv),
            tokens_per_page: 4,
            max_num_batched_tokens: 64,
            max_batch_size: 16,
            emit_extra: 2,
            decode_steps: 1,
            per_element: 1,
            period,
            worker,
            ..Default::default()
        };
        s.register(enc, knobs);
        s.register(lm, knobs);
    }
    (s, pages)
}

/// What a model did: each batch's start, the sessions it carried and what it took; each token as it was
/// handed over (session, position, when); and the sessions its door refused.
#[derive(Debug, Default, PartialEq)]
struct Trace {
    batches: Vec<(u64, Vec<SessionId>, u64)>,
    tokens: Vec<(SessionId, u64, u64)>,
    refused: Vec<SessionId>,
}

/// Which model a session is a call to: odd ones b's, even ones a's.
fn model(id: SessionId) -> usize {
    (id % 2) as usize
}

/// Eight calls to each model, opened a few milliseconds apart, each giving a frame a beat on a phase of its
/// own, for two seconds.  Run on a clock of its own, waking when a call opens or gives a frame, a batch
/// lands or the scheduler asks to be woken.
fn run(s: &mut Scheduler, pages: ClassId) -> [Trace; 2] {
    let calls: Vec<(SessionId, u64)> = (1..=16).map(|id| (id, id * 7 * MS)).collect(); // (id, opens at)
    let gives =
        |id: SessionId, at: u64| (0..24).map(move |k| at + 5 * MS + k * BEAT + (id * 13 % 11) * MS);
    let mut frames: Vec<(u64, SessionId)> = calls
        .iter()
        .flat_map(|&(id, at)| gives(id, at).map(move |t| (t, id)))
        .collect();
    frames.sort_unstable();
    let mut traces: [Trace; 2] = Default::default();
    let mut flying: Vec<(u64, u64, u64)> = Vec::new(); // (ends, batch, what it took)
    let mut ran = [0u64; 2]; // batches each worker has run
    let mut free = [0u64; 2];
    let mut now = 0;
    for _ in 0..1_000_000 {
        for &(id, _) in calls.iter().filter(|&&(_, at)| at == now) {
            let m = MODELS[model(id)];
            let mut p = Pipeline::default();
            let mic = p.input("mic");
            let heard = p.add("enc", &format!("{m}.enc"), Some(mic), &["pages"], 64)[0];
            p.outputs = p.add("lm", &format!("{m}.lm"), Some(heard), &["text"], 64);
            let sampling = SamplingParams {
                max_new: 1 << 30,
                eos: vec![0],
                ..Default::default()
            };
            let opened = s.open(
                id,
                p,
                HashMap::from([(1, Payload::Tokens(vec![5, 6]))]),
                HashMap::from([(1, sampling)]),
                HashMap::new(),
                HashMap::new(),
                now,
                HashMap::new(),
            );
            match opened {
                Ok(()) => {
                    s.pace(id, 0, 1e9 / BEAT as f64, BEAT / 8).unwrap();
                    s.pace(id, 2, 1e9 / BEAT as f64, 0).unwrap();
                }
                Err(NotOpened::Refused(_)) => traces[model(id)].refused.push(id),
                Err(e) => panic!("call {id}: {e:?}"),
            }
        }
        for &(_, id) in frames.iter().filter(|&&(t, _)| t == now) {
            if s.sessions.contains_key(&id) {
                s.append(id, 0, &[(Payload::Bytes(vec![0]), 1)], now)
                    .unwrap();
            }
        }
        flying.sort_unstable();
        while flying.first().is_some_and(|&(ends, ..)| ends <= now) {
            let (_, batch, took) = flying.remove(0);
            let outputs = s.batches[&batch]
                .steps
                .iter()
                .map(|step| match &step.kind {
                    StepKind::Window { fresh, emit, .. } if *fresh > 0 => {
                        StepOutput::elements(vec![(
                            Payload::Pages {
                                class: pages,
                                pages: emit.clone(),
                            },
                            *fresh,
                        )])
                    }
                    StepKind::Window { .. } => StepOutput::elements(vec![]),
                    StepKind::Autoregressive { sample: true, .. } => StepOutput::token(7),
                    _ => StepOutput::nothing(),
                })
                .collect();
            s.complete(batch, outputs, took as f64 / 1e9).unwrap();
        }
        for e in s.drain_events(now) {
            if let Event::Output {
                session, element, ..
            } = e
            {
                traces[model(session)]
                    .tokens
                    .push((session, element.pos, now));
            }
        }
        for b in s.schedule(now) {
            let w = s.steppers[b.stepper].spec.worker as usize;
            let start = now.max(free[w]);
            s.started(b.id, start);
            let took = cost(b.steps.len(), ran[w]);
            ran[w] += 1;
            free[w] = start + took;
            let sessions = b.steps.iter().map(|r| r.session).collect();
            traces[w].batches.push((start, sessions, took));
            flying.push((free[w], b.id, took));
        }
        let next = [
            calls.iter().map(|&(_, at)| at).find(|&at| at > now),
            frames.iter().map(|&(t, _)| t).find(|&t| t > now),
            flying.iter().map(|&(ends, ..)| ends).min(),
            s.wake().map(|w| w.max(now + 1)),
        ];
        match next.into_iter().flatten().min() {
            Some(next) => now = next,
            None => return traces,
        }
    }
    panic!("the run did not end");
}

/// What a worker's `k`-th batch of `rows` takes: 2 ms and a millisecond a row, a few milliseconds more on
/// some, and every thirteenth stalls for 25.  The same in every run: a worker's own batches say which is which.
fn cost(rows: usize, k: u64) -> u64 {
    let stall = if k % 13 == 12 { 25 * MS } else { 0 };
    2 * MS + rows as u64 * MS + (k * 7919 % 5) * MS + stall
}

/// Model a's two steppers run by `knobs`, b's by the tests' own.
fn turned(knobs: Knobs) -> (Scheduler, ClassId) {
    let (mut s, pages) = two(KNOBS);
    for stepper in [0, 1] {
        s.set_knobs(stepper, knobs).unwrap();
    }
    (s, pages)
}

#[test]
fn turning_one_models_knobs_moves_no_other_model() {
    let (mut s, pages) = two(KNOBS);
    let [a, b] = run(&mut s, pages);
    assert!(a.refused.is_empty() && b.refused.is_empty());
    assert!(
        b.tokens.len() > 8 * 20,
        "b's calls were answered: {}",
        b.tokens.len()
    );
    let knobs = [
        Knobs {
            release: Release::Greedy,
            ..KNOBS
        },
        Knobs {
            release: Release::Fifo,
            ..KNOBS
        },
        Knobs {
            release: Release::Window(7 * MS),
            ..KNOBS
        },
        Knobs {
            guard_ns: Some(9 * MS),
            ..KNOBS
        },
        Knobs {
            sessions: Some(3),
            ..KNOBS
        },
        Knobs {
            samples: 8,
            least: 2,
            ..KNOBS
        },
        Knobs { least: 64, ..KNOBS },
        Knobs {
            quantile: 0.6,
            ..KNOBS
        },
        Knobs {
            forget: 0.9,
            ..KNOBS
        },
        Knobs {
            clamp: 1.0,
            ..KNOBS
        },
        Knobs {
            settle: 1.0,
            ..KNOBS
        },
        Knobs {
            scale: 3.0,
            ..KNOBS
        },
        Knobs {
            admit_late: true,
            scale: 30.0,
            ..KNOBS
        },
    ];
    let mut still = Vec::new();
    for k in knobs {
        let (mut s, pages) = turned(k);
        let [a2, b2] = run(&mut s, pages);
        assert_eq!(b2, b, "a run by {k:?} moved b");
        if a2 == a {
            still.push(k);
        }
    }
    // Not a test of knobs that do nothing: all but the one this run has no chunks for move a.
    assert_eq!(
        still,
        vec![Knobs {
            settle: 1.0,
            ..KNOBS
        }],
        "knobs that did not move a"
    );
}

#[test]
fn a_models_door_counts_its_own_calls() {
    // a holds three calls at most; b as many as memory and time allow.  a full, b still lets its own in.
    let (mut s, pages) = turned(Knobs {
        sessions: Some(3),
        ..KNOBS
    });
    let [a, b] = run(&mut s, pages);
    assert_eq!(a.refused, vec![8, 10, 12, 14, 16]);
    assert!(b.refused.is_empty());
    assert_eq!((s.room_in(0), s.room_in(2)), (Some(0), None));
}
