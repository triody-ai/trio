//! A window that reads a stream beside it: what comes beside waits for no stride, and is the next step's.

use super::*;
use crate::page::Arena;

const MB: usize = 1 << 20;
const HEAR: StepperId = 0;
const LM: StepperId = 1;

/// A call: `mic` -> hear (a window of 4, a page a position, and `told` beside it, a page of it beside those)
/// -> lm (reads the pages an element at a time and samples until 0).  The client reads the lm's text.
fn call() -> (Scheduler, ClassId, usize, usize) {
    let mut arena = Arena::new(16 * MB, 2 * MB);
    let pages = arena.class("pages", 64 * 1024);
    let kv = arena.class("kv", 512 * 1024);
    let mut s = Scheduler::new(arena);
    let manifest = |name: &str| Manifest {
        name: name.into(),
        tokens_per_page: 4,
        max_num_batched_tokens: 64,
        max_batch_size: 8,
        decode_steps: 1,
        per_element: 0,
        ..Default::default()
    };
    s.register(
        Manifest {
            advance: Advance::Window {
                stride: 4,
                lookback: 0,
                first: 0,
            },
            emit: Some(pages),
            emit_beside: 1,
            ..manifest("hear")
        },
        KNOBS,
    );
    s.register(
        Manifest {
            kv_class: Some(kv),
            ..manifest("lm")
        },
        KNOBS,
    );
    let mut p = Pipeline::default();
    let mic = p.input("mic");
    let told = p.input("told");
    let heard = p.add_reading("hear", "hear", &[mic, told], &["pages"], 64)[0];
    let text = p.add("lm", "lm", Some(heard), &["text"], 64)[0];
    p.outputs = vec![text];
    let sampling = SamplingParams {
        max_new: 1000,
        eos: vec![0],
        ..Default::default()
    };
    let mut clocks = HashMap::new();
    clocks.insert(
        mic,
        Clock {
            start_ns: 0,
            rate: 10.0,
            lead_ns: 0,
        },
    );
    s.open(
        1,
        p,
        HashMap::from([(1, Payload::Tokens(vec![5]))]),
        HashMap::from([(1, sampling)]),
        clocks,
        HashMap::new(),
        0,
        HashMap::new(),
    )
    .unwrap();
    (s, pages, mic, told)
}

/// What the call's two steppers did: hear's steps (fresh, what came beside), and the placeholders of each
/// element the lm read.
#[derive(Default)]
struct Script {
    hear: Vec<(u64, usize)>,
    read: Vec<usize>,
}

impl Script {
    fn answer(&mut self, pages: ClassId, stepper: StepperId, kind: &StepKind) -> StepOutput {
        let element = |pages_: &[PageId]| {
            let payload = Payload::Pages {
                class: pages,
                pages: pages_.to_vec(),
            };
            (payload, pages_.len() as u64)
        };
        match (stepper, kind) {
            (
                HEAR,
                StepKind::Window {
                    fresh,
                    emit,
                    beside,
                    ..
                },
            ) => {
                self.hear.push((*fresh, beside.len()));
                // What came beside first, an element of its own; then what the stride made.
                let mut made = Vec::new();
                let told: usize = beside.iter().map(|e| e.len as usize).sum();
                if told > 0 {
                    made.push(element(&emit[*fresh as usize..*fresh as usize + told]));
                }
                if *fresh > 0 {
                    made.push(element(&emit[..*fresh as usize]));
                }
                StepOutput::elements(made)
            }
            (LM, StepKind::Autoregressive { sample: false, .. }) => StepOutput::nothing(),
            (LM, StepKind::Autoregressive { tokens, .. }) => {
                let holes = tokens.iter().filter(|&&t| t < 0).count();
                if holes > 0 {
                    self.read.push(holes);
                    StepOutput::token(7)
                } else {
                    StepOutput::token(0)
                }
            }
            _ => panic!("no such step in a call"),
        }
    }

    fn run(&mut self, s: &mut Scheduler, pages: ClassId) {
        loop {
            let batches = s.schedule(0);
            if batches.is_empty() {
                return;
            }
            for b in batches {
                let outs = b
                    .steps
                    .iter()
                    .map(|step| self.answer(pages, b.stepper, &step.kind))
                    .collect();
                s.complete(b.id, outs, 0.001).unwrap();
            }
        }
    }
}

#[test]
fn what_comes_beside_a_window_is_read_at_once_and_before_the_stride_it_came_in() {
    let (mut s, pages, mic, told) = call();
    let mut script = Script::default();
    s.append(1, mic, &[(Payload::Bytes(vec![1, 2]), 2)], 0)
        .unwrap();
    script.run(&mut s, pages);
    assert_eq!(script.hear, vec![], "half a stride waits");

    // Something told, mid-stride: it is read now, as an element of its own, and the stride is not touched.
    s.append(1, told, &[(Payload::Bytes(vec![9]), 1)], 0)
        .unwrap();
    script.run(&mut s, pages);
    assert_eq!(script.hear, vec![(0, 1)]);
    assert_eq!(script.read, vec![1]);
    let session = &s.sessions[&1];
    assert_eq!(
        session.streams[told].credit(),
        1 << 20,
        "taken, it holds its writer back no more"
    );

    // The stride, whole: what was heard of it is all there, and nothing beside comes again.
    s.append(1, mic, &[(Payload::Bytes(vec![3, 4]), 2)], 0)
        .unwrap();
    script.run(&mut s, pages);
    assert_eq!(script.hear, vec![(0, 1), (4, 0)]);
    assert_eq!(script.read, vec![1, 4]);

    // Told as the stride ends: one step takes both, and what was told comes first.
    s.append(1, mic, &[(Payload::Bytes(vec![5, 6, 7, 8]), 4)], 0)
        .unwrap();
    s.append(1, told, &[(Payload::Bytes(vec![9]), 1)], 0)
        .unwrap();
    script.run(&mut s, pages);
    assert_eq!(script.hear[2..], [(4, 1)]);
    assert_eq!(script.read, vec![1, 4, 1, 4]);
}

#[test]
fn a_stream_beside_a_window_dates_nothing_and_the_window_is_on_the_world_clock() {
    // The microphone is on a clock and what is told is not: the window's steps come when the microphone's do,
    // and a batch of them may be waited for.
    let (s, _, _, _) = call();
    let session = &s.sessions[&1];
    assert!(dated_by_world(&s.steppers, session, 0));
    assert!(dated_by_world(&s.steppers, session, 1));
}

#[test]
fn a_window_reads_at_most_its_window_and_one_stream_beside_it() {
    let (mut s, _, _, _) = call();
    let mut p = s.sessions[&1].pipeline.clone();
    let more = p.input("more");
    p.nodes[0].inputs.push(more);
    let err = s
        .open(
            2,
            p,
            HashMap::from([(1, Payload::Tokens(vec![5]))]),
            HashMap::new(),
            HashMap::new(),
            HashMap::new(),
            0,
            HashMap::new(),
        )
        .unwrap_err()
        .to_string();
    assert!(err.contains("node hear reads 3 streams"), "{err}");
}
