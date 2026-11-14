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
            unreachable!()
        };
        let last = *denoise_step >= num_inference_steps;
        let elems = match out {
            StepOutput::Elements(elems) => elems,
            _ => Vec::new(),
        };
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
            streams[main].close();
            if let Some((class, _)) = spec.state_pages {
                for p in pages.drain(..) {
                    arena.free(class, p);
                }
            }
        }
        Ok(Applied {
            consumed_input: None,
            finished,
        })
    }
}
