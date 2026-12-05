//! A node that keeps a window of the elements it reads: the oldest stretch is forgotten where it is.

use super::door::{at_most, said};
use super::*;
use crate::page::Arena;

const MB: usize = 1 << 20;
const HEAR: StepperId = 0;
const LM: StepperId = 1;

/// A call: `mic` -> hear (a window of 4, a page a position, and `told` beside it) -> lm (reads an element at a
/// time, says 7 of it and then 0, which it waits on; keeps `window` elements).  The lm's prompt is [5, 6].
fn call(window: u64) -> (Scheduler, ClassId, usize, usize) {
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
            emit_beside: 2,
            ..manifest("hear")
        },
        KNOBS,
    );
    s.register(
        Manifest {
            kv_class: Some(kv),
            sliding_elements: window,
            element_context: 6,
            ..manifest("lm")
        },
        KNOBS,
    );
    let mut p = Pipeline::default();
    let mic = p.input("mic");
    let told = p.input("told");
    let heard = p.add_reading("hear", "hear", &[mic, told], &["pages"], 64)[0];
    p.outputs = p.add("lm", "lm", Some(heard), &["text"], 64);
    let sampling = SamplingParams {
        max_new: 1000,
        eos: vec![0],
        ..Default::default()
    };
    s.open(
        1,
        p,
        HashMap::from([(1, Payload::Tokens(vec![5, 6]))]),
        HashMap::from([(1, sampling)]),
        HashMap::new(),
        HashMap::new(),
        0,
        HashMap::new(),
    )
    .unwrap();
    (s, pages, mic, told)
}

/// Each step of the lm that read an element: where its positions start, what it was told was forgotten, and
/// the pages of its table.
#[derive(Default)]
struct Script {
    read: Vec<Read>,
    /// Whether what each read came beside its writer's window.
    beside: Vec<bool>,
}

type Read = (u64, (u64, u64), usize);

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
            (
                LM,
                StepKind::Autoregressive {
                    tokens,
                    start,
                    forgot,
                    pages,
                    beside,
                    ..
                },
            ) => {
                if tokens.iter().any(|&t| t < 0) {
                    self.read.push((*start, *forgot, pages.len()));
                    self.beside.push(*beside);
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

fn lm(s: &Scheduler) -> &Autoregressive {
    s.sessions[&1].nodes[1].tokens()
}

#[test]
fn past_its_window_the_oldest_stretch_is_forgotten_where_it_is_and_its_pages_go() {
    let (mut s, pages, mic, _) = call(2);
    let mut script = Script::default();
    let mut held = Vec::new();
    for _ in 0..5 {
        held = lm(&s).pages.clone();
        s.append(1, mic, &[(Payload::Bytes(vec![1; 4]), 4)], 0)
            .unwrap();
        script.run(&mut s, pages);
    }
    // A stretch is the token waited on, an element's four, and the 7 said of it: the first begins with the
    // prompt's last token.  Two are kept, and the third read beside them; the fourth is read where the
    // third ended, with the first forgotten, and the fifth with the second too.
    let starts: Vec<u64> = script.read.iter().map(|r| r.0).collect();
    assert_eq!(starts, vec![2, 7, 13, 19, 25]);
    let forgot: Vec<(u64, u64)> = script.read.iter().map(|r| r.1).collect();
    assert_eq!(forgot, vec![(0, 0), (0, 0), (0, 0), (1, 6), (1, 12)]);
    // The first stretch [1, 7) leaves no page wholly its own: the fourth's table is every page to its own.
    assert_eq!(script.read[3].2, 23usize.div_ceil(4));
    // The two [1, 13) do: positions 4 to 11 go back, and the table is the prompt's page and those after.
    let node = lm(&s);
    assert_eq!((node.num_computed_tokens, node.held()), (19, 31));
    assert_eq!(node.base, 8);
    assert_eq!(node.pages.len(), (31 - 8usize).div_ceil(4));
    let kv = s.steppers[LM].spec.kv().0;
    assert_eq!(&node.pages[..1], &held[..1]);
    assert_eq!(&node.pages[1..5], &held[3..7]);
    assert!(held[1..3].iter().all(|&p| s.arena.refcount(kv, p) == 0));
    assert_eq!(
        node.tokens[..2],
        [5, 0],
        "the prompt's own token went with the first stretch"
    );
}

#[test]
fn what_came_beside_widens_the_window_for_good_and_goes_as_the_oldest_does() {
    let (mut s, pages, mic, told) = call(2);
    let mut script = Script::default();
    let second = |s: &mut Scheduler, script: &mut Script| {
        s.append(1, mic, &[(Payload::Bytes(vec![1; 4]), 4)], 0)
            .unwrap();
        script.run(s, pages);
    };
    second(&mut s, &mut script);
    // Told two positions between the first two elements: a stretch of five of its own.
    s.append(1, told, &[(Payload::Bytes(vec![9, 9]), 2)], 0)
        .unwrap();
    script.run(&mut s, pages);
    for _ in 0..4 {
        second(&mut s, &mut script);
    }
    let read: Vec<(u64, (u64, u64))> = script.read.iter().map(|r| (r.0, r.1)).collect();
    // Stretches: the first [1, 7), what was told [7, 11), then a second each.  Three seconds and what was
    // told are kept before one goes; the oldest goes first, then what was told, then the seconds after it.
    assert_eq!(
        read,
        vec![
            (2, (0, 0)),
            (7, (0, 0)),
            (11, (0, 0)),
            (17, (0, 0)),
            (23, (1, 6)),
            (29, (1, 10)),
        ]
    );
    let r = lm(&s).reading.as_ref().unwrap();
    assert_eq!((r.widened, r.beside, r.kept.len()), (1, 2, 4));
    // Its stepper is told which it read was told and not a second: the second element it read.
    assert_eq!(script.beside, vec![false, true, false, false, false, false]);
}

#[test]
fn the_door_books_a_window_of_elements_at_the_most_each_is_and_what_came_beside_on_top() {
    let (s, _, _, _) = call(2);
    let spec = s.steppers[LM].spec.clone();
    // A prompt of two, three stretches of six (its window and the one it reads), a page of the newest, and
    // the page that ends what it forgot.
    assert_eq!(kept(&spec, 2, 1000, 0, 0), Some(2 + 3 * 6));
    assert_eq!(
        kv_bound(&spec, 2, 1000, 0, 0),
        Some(20usize.div_ceil(4) + 2)
    );
    // Told an element of two: a stretch more, of its two and as much as a stretch may be besides.
    assert_eq!(kept(&spec, 2, 1000, 1, 2), Some(2 + 4 * 6 + 2));
}

#[test]
fn a_node_that_rests_has_its_whole_prompt_again() {
    let (mut s, pages, mic, _) = call(1);
    let mut script = Script::default();
    for _ in 0..3 {
        s.append(1, mic, &[(Payload::Bytes(vec![1; 4]), 4)], 0)
            .unwrap();
        script.run(&mut s, pages);
    }
    assert_eq!(
        lm(&s).tokens[1],
        0,
        "the first stretch went with the prompt's last token"
    );
    s.close(1, mic).unwrap();
    script.run(&mut s, pages);
    let node = lm(&s);
    let r = node.reading.as_ref().unwrap();
    assert_eq!(node.tokens, vec![5, 6]);
    assert_eq!(
        node.num_computed_tokens, 2,
        "its prompt's last position is computed again, and nothing is said of it"
    );
    assert!(r.kept.is_empty() && r.forgot == 0 && node.base == 0);
}

#[test]
fn the_door_books_an_element_read_as_a_batch_and_each_position_said_after_it_as_another() {
    let (mut s, pages, mic, _) = call(2);
    let clock = Clock {
        start_ns: 0,
        rate: 1.0,
        lead_ns: 0,
    };
    s.clock(1, mic, clock).unwrap();
    let mut script = Script::default();
    for _ in 0..3 {
        s.append(1, mic, &[(Payload::Bytes(vec![1; 4]), 4)], 0)
            .unwrap();
        script.run(&mut s, pages);
    }
    for stepper in [HEAR, LM] {
        for k in 1..=8u64 {
            for t in [k, 4 * k] {
                let r = Resource {
                    rows: k,
                    tokens: t,
                    tokens_ctx: 20 * t,
                    state_bytes: 0,
                };
                s.steppers[stepper].cost.update(r, 0.001 * (k + t) as f64);
            }
        }
    }
    // An element of four and the token waited on it are read in one step, which says the 7; the 0 is a
    // step of a position after it.  A beat of the lm is the one, and one of the other.
    let foreseen = s.foreseen(1).unwrap();
    let beat = foreseen.steppers.iter().find(|b| b.stepper == LM).unwrap();
    assert_eq!((beat.once.rows, beat.once.tokens), (1, 5));
    assert_eq!((beat.each.rows, beat.each.tokens), (1, 1));
    assert_eq!(beat.then, 1);
    let state = &s.steppers[LM];
    let seconds = state.predict(beat.once).unwrap() + state.predict(beat.each).unwrap();
    assert!((beat.seconds - seconds).abs() < 1e-12);
    // The encoder steps once a beat, whatever it says.
    let hear = foreseen
        .steppers
        .iter()
        .find(|b| b.stepper == HEAR)
        .unwrap();
    assert_eq!((hear.once.rows, hear.then), (1, 0));
}

#[test]
fn the_door_books_a_batch_after_a_read_at_the_nodes_still_saying_their_piece_in_all_but_a_few_beats(
) {
    // Of the binomial: of ten, each with a tenth, four or fewer in 99 draws of a hundred and more, three in
    // fewer; none of any, all of all.
    assert_eq!(at_most(10, 0.1, 0.99), 4);
    assert_eq!(at_most(10, 0.1, 0.98), 3);
    assert_eq!((at_most(10, 0.0, 0.99), at_most(10, 1.0, 0.99)), (0, 10));
    let (mut s, pages, mic, _) = call(2);
    s.clock(
        1,
        mic,
        Clock {
            start_ns: 0,
            rate: 1.0,
            lead_ns: 0,
        },
    )
    .unwrap();
    let mut script = Script::default();
    s.append(1, mic, &[(Payload::Bytes(vec![1; 4]), 4)], 0)
        .unwrap();
    script.run(&mut s, pages);
    // Fewer pieces than the knobs read from: every node, in as many batches as the longest made.
    let state = &mut s.steppers[LM];
    state.seen.said = VecDeque::from(vec![1, 4, 2]);
    assert_eq!(said(state, 10), [10, 10, 10]);
    // Of a hundred pieces, ninety said in the step that read their element and ten of four positions: of ten
    // nodes, as many as are still saying in 99 beats of a hundred, three batches after, of four rows each.
    let pieces = std::iter::repeat_n(1, 90).chain(std::iter::repeat_n(4, 10));
    state.seen.said = pieces.collect();
    assert_eq!(said(state, 10), [4, 4, 4]);
    // One node alone says on in a tenth of beats, more than one in a hundred: a row each.
    assert_eq!(said(state, 1), [1, 1, 1]);
    // A piece of two hundred long: one node says on in fewer beats than one in a hundred, and is booked in
    // none after; of ten, one or none is still saying in all but one beat of a hundred.
    state.seen.said = std::iter::repeat_n(1, 199).chain([4]).collect();
    assert_eq!(said(state, 1), Vec::<u64>::new());
    assert_eq!(said(state, 10), [1, 1, 1]);
}
