//! A node that denoises its state a fixed number of times: a diffusion transformer.

use super::*;

impl Denoise {
    /// What a step made, applied: one step further, and at the last the state handed to the output.
    pub(super) fn apply(
        &mut self,
        kind: &StepKind,
        out: StepOutput,
        spec: &Manifest,
        arena: &mut Arena,
        node: &Node,
        streams: &mut [Stream],
    ) -> Result<Applied, String> {
        let StepKind::Denoise { .. } = kind else {
            return Err("step kind does not match node state".into());
        };
        let Denoise {
            denoise_step,
            pages,
            cond,
            done,
        } = self;
        let main = node.outputs[0];
        let mut finished = false;
        *denoise_step += 1;
        let Advance::Denoise {
            num_inference_steps,
        } = spec.advance
        else {
            unreachable!("a denoising node's stepper advances by denoising")
        };
        let last = *denoise_step >= num_inference_steps;
        let elems = out.elements;
        // The state is the output: on its last step a denoiser hands its state pages to the stream
        // rather than copying them into new ones.  Before that they are still being denoised.
        let handed: Vec<PageId> = match spec.state_pages {
            Some((class, _)) => elems
                .iter()
                .filter_map(|(p, _)| match p {
                    Payload::Pages {
                        class: c,
                        pages: ps,
                    } if *c == class => Some(ps),
                    _ => None,
                })
                .flatten()
                .copied()
                .collect(),
            None => Vec::new(),
        };
        if handed.iter().any(|p| !pages.contains(p)) {
            return Err("a denoiser can hand on only its own state".into());
        }
        if !handed.is_empty() && !last {
            return Err("a denoiser hands its state on only at its last step".into());
        }
        if elems.iter().map(|(_, len)| len).sum::<u64>() > streams[main].credit() {
            return Err("output window full".into());
        }
        // From here the stream owns what was handed: the node must not free it too.
        pages.retain(|p| !handed.contains(p));
        for (payload, len) in elems {
            streams[main]
                .push(payload, len)
                .expect("credit was checked");
        }
        if last {
            *done = true;
            finished = true;
            *cond = None;
            streams[main].end();
            free(pages, spec, arena);
        }
        Ok(Applied {
            read: None,
            said: None,
            consumed_input: None,
            consumed_beside: None,
            finished,
            cut: None,
        })
    }

    /// Whether the node has a step to take now: it has what it is conditioned on, every stream it reads has
    /// closed (it sees all of them at every step), and there is room for what it makes.
    pub(super) fn runnable(&self, session: &Session, n: usize) -> bool {
        let node = &session.pipeline.nodes[n];
        let whole = node
            .inputs
            .iter()
            .all(|&s| session.streams[s].closed().is_some());
        !self.done && self.cond.is_some() && whole && session.streams[node.outputs[0]].credit() >= 1
    }

    /// The node's next step: every stream it reads, whole, one after another, and its state's pages, taken
    /// from the arena at its first step; None if the arena has none to give.
    pub(super) fn step(
        &mut self,
        spec: &Manifest,
        arena: &mut Arena,
        pipeline: &Pipeline,
        n: usize,
        streams: &[Stream],
    ) -> Option<(StepKind, Resource)> {
        let Advance::Denoise {
            num_inference_steps,
        } = spec.advance
        else {
            unreachable!("a denoising node's stepper advances by denoising")
        };
        let elements: Vec<Element> = pipeline.nodes[n]
            .inputs
            .iter()
            .flat_map(|&s| {
                let input = &streams[s];
                input.range(input.oldest(), input.head()).cloned()
            })
            .collect();
        if let Some((class, n_pages)) = spec.state_pages {
            if self.pages.is_empty() {
                match arena.alloc_or_evict(class, n_pages as usize) {
                    Ok(p) => self.pages = p,
                    Err(OutOfMemory) => return None,
                }
            }
        }
        let kind = StepKind::Denoise {
            denoise_step: self.denoise_step,
            num_inference_steps,
            pages: self.pages.clone(),
            elements,
            cond: self.cond.clone(),
        };
        let res = Resource {
            rows: 1,
            tokens: 1,
            ..Default::default()
        };
        Some((kind, res))
    }

    /// A node as it stands before its first step: conditioned on what it was given, or on its prompt.
    pub(super) fn open(prompt: Option<&Payload>, cond: Option<Payload>) -> Self {
        Denoise {
            denoise_step: 0,
            pages: Vec::new(),
            cond: cond.or_else(|| prompt.cloned()),
            done: false,
        }
    }

    /// Batches it still runs after its next before its output is made: its steps after this one.
    pub(super) fn batches_after(&self, spec: &Manifest) -> u64 {
        match spec.advance {
            Advance::Denoise {
                num_inference_steps,
            } => num_inference_steps.saturating_sub(self.denoise_step + 1) as u64,
            _ => 0,
        }
    }

    /// The pages of its state go back to the arena.
    pub(super) fn free(&mut self, spec: &Manifest, arena: &mut Arena) {
        free(&mut self.pages, spec, arena);
    }
}

fn free(pages: &mut Vec<PageId>, spec: &Manifest, arena: &mut Arena) {
    if let Some((class, _)) = spec.state_pages {
        for p in pages.drain(..) {
            arena.free(class, p);
        }
    }
}
