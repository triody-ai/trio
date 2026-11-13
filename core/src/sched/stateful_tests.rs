use super::*;
use crate::page::Arena;

const MB: usize = 1 << 20;

fn pipeline() -> Pipeline {
    let mut p = Pipeline::default();
    p.outputs = p.add("ar", "recurrent", None, &["tokens"], 1 << 20);
    p
}

#[test]
fn recurrent_state_pages_follow_the_request() {
    let mut arena = Arena::new(8 * MB, 2 * MB);
    let kv = arena.class("kv", 512 * 1024);
    let state = arena.class("state", MB);
    let mut s = Scheduler::new(arena);
    s.register(Manifest {
        name: "recurrent".into(),
        advance: Advance::Autoregressive,
        kv_class: Some(kv),
        tokens_per_page: 4,
        state_bytes_per_token: 0,
        state_pages: Some((state, 2)),
        max_num_batched_tokens: 64,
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
    let mut prompts = HashMap::new();
    prompts.insert(0, Payload::Tokens((0..9).collect()));
    let mut sampling = HashMap::new();
    sampling.insert(
        0,
        SamplingParams {
            max_new: 2,
            eos: vec![],
            ..Default::default()
        },
    );
    s.open(
        1,
        pipeline(),
        prompts,
        sampling,
        HashMap::new(),
        HashMap::new(),
        0,
        HashMap::new(),
    )
    .unwrap();
    let l = s.schedule(0);
    let StepKind::Autoregressive {
        state: st, pages, ..
    } = &l[0].steps[0].kind
    else {
        panic!()
    };
    assert_eq!((st.len(), pages.len()), (2, 3));
    // One chunk became a state slab, one a KV slab; two chunks remain free.
    assert_eq!(s.arena.available(state), 4);
    s.complete(l[0].id, vec![StepOutput::Token(5)], 0.001)
        .unwrap();
    // Nothing is published to the index: cached KV could not rebuild the state.
    assert_eq!(s.arena.index_len(), 0);
    // Truncating output 0 restarts from the prompt with fresh state.
    s.truncate(1, 0, 0).unwrap();
    let l = s.schedule(0);
    let StepKind::Autoregressive {
        tokens,
        start,
        state: st,
        ..
    } = &l[0].steps[0].kind
    else {
        panic!()
    };
    assert_eq!((tokens.len(), *start, st.len()), (9, 0, 2));
    s.complete(l[0].id, vec![StepOutput::Token(5)], 0.001)
        .unwrap();
    let l = s.schedule(0);
    s.complete(l[0].id, vec![StepOutput::Token(5)], 0.001)
        .unwrap();
    s.drain_events(0);
    assert!(s.is_empty());
    // Everything is free again; the slabs stay with their classes until reclaimed.
    assert_eq!(s.arena.available(state), 6);
    assert_eq!(s.arena.available(kv), 12);
}
