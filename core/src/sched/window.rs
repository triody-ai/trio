//! A node that advances over a window of its input: a codec, a vocoder.

use super::*;

impl Window {
    /// What a step made, applied: its input read as far as the step went, and its elements pushed.
    pub(super) fn apply(
        &mut self,
        kind: &StepKind,
        out: StepOutput,
        spec: &Manifest,
        arena: &mut Arena,
        node: &Node,
        streams: &mut [Stream],
    ) -> Result<Applied, String> {
        let StepKind::Window { to, last, emit, .. } = kind else {
            return Err("step kind does not match node state".into());
        };
        let Window { consumed, done, .. } = self;
        let main = node.outputs[0];
        let mut finished = false;
        *consumed = *to;
        let elems = match out {
            StepOutput::Elements(e) => Ok(e),
            _ => Err("expected elements"),
        };
        let total: u64 = elems
            .as_ref()
            .map_or(0, |e| e.iter().map(|(_, len)| len).sum());
        let checked = elems.and_then(|e| {
            if total > streams[main].credit() {
                Err("output window full")
            } else {
                Ok(e)
            }
        });
        if let Some(class) = spec.emit {
            let used: Vec<PageId> = checked
                .as_ref()
                .map(|e| {
                    e.iter()
                        .filter_map(|(p, _)| match p {
                            Payload::Pages { pages, .. } => Some(pages.clone()),
                            _ => None,
                        })
                        .flatten()
                        .collect()
                })
                .unwrap_or_default();
            let back: Vec<PageId> = emit.iter().copied().filter(|p| !used.contains(p)).collect();
            arena.free_all(class, &back);
        }
        for (payload, len) in checked? {
            streams[main]
                .push(payload, len)
                .expect("credit was checked");
        }
        if *last {
            *done = true;
            finished = true;
            streams[main].close();
        }
        Ok(Applied {
            consumed_input: Some(*to),
            finished,
        })
    }
}
