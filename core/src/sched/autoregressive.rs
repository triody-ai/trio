//! A node that advances a token at a time: a decoder, of a prompt and then of what it samples.

use super::*;

impl Autoregressive {
    /// What a step made, applied: the positions computed, what was sampled pushed on the node's first output and
    /// what rides with it on its second, the blocks now whole published, and the pages no longer needed freed.
    pub(super) fn apply(
        &mut self,
        kind: &StepKind,
        out: StepOutput,
        spec: &Manifest,
        arena: &mut Arena,
        node: &Node,
        streams: &mut [Stream],
    ) -> Result<Applied, String> {
        let StepKind::Autoregressive {
            tokens: chunk,
            embeds,
            sample,
            emit,
            decode_steps: steps,
            ..
        } = kind
        else {
            return Err("step kind does not match node state".into());
        };
        let Autoregressive {
            tokens,
            num_computed_tokens,
            pages,
            base,
            state,
            indexed,
            hashes,
            seed,
            generated,
            sampling,
            reading,
            done,
            ..
        } = self;
        let (main, second) = (node.outputs[0], node.outputs.get(1).copied());
        let mut consumed_input: Option<u64> = None;
        let mut finished = false;
        // What each sampled position carries: its token first, then what rides with it.
        let (sampled, extras): (Vec<Vec<i32>>, _) = match out {
            StepOutput::Token(t) => (vec![vec![t]], Vec::new()),
            StepOutput::Position(values) if !values.is_empty() => (vec![values], Vec::new()),
            StepOutput::Position(_) => return Err("an empty position".into()),
            StepOutput::TokenAnd(t, extras) => (vec![vec![t]], extras),
            StepOutput::Tokens(ts, extras) => (ts.into_iter().map(|t| vec![t]).collect(), extras),
            StepOutput::Elements(extras) => (Vec::new(), extras),
            StepOutput::Nothing => (Vec::new(), Vec::new()),
        };
        // The step num_computed_tokens the chunk and each sampled token but the last, as the next one's input.
        *num_computed_tokens += chunk.len() + sampled.len().saturating_sub(1);
        // Until the extras are pushed, the step's emit pages are ours to give back.
        let checked = (|| -> Result<(), &'static str> {
            if *sample == sampled.is_empty() {
                return Err(if *sample {
                    "expected a token"
                } else {
                    "unexpected token"
                });
            }
            if sampled.len() > *steps as usize {
                return Err("more tokens than the step's steps");
            }
            if sampled.len() as u64 > streams[main].credit() {
                return Err("output window full");
            }
            let total: u64 = extras.iter().map(|(_, len)| len).sum();
            match second {
                None if !extras.is_empty() => {
                    return Err("node has no second output for extra elements")
                }
                Some(s) if total > streams[s].credit() => return Err("second output window full"),
                _ => {}
            }
            Ok(())
        })();
        if let Some(class) = spec.emit {
            let used: Vec<PageId> = extras
                .iter()
                .filter_map(|(p, _)| match p {
                    Payload::Pages { pages, .. } => Some(pages.clone()),
                    _ => None,
                })
                .flatten()
                .collect();
            let back: Vec<PageId> = emit
                .iter()
                .copied()
                .filter(|p| checked.is_err() || !used.contains(p))
                .collect();
            arena.free_all(class, &back);
        }
        checked?;
        for (payload, len) in extras {
            streams[second.unwrap()]
                .push(payload, len)
                .expect("credit was checked");
        }
        if let Some(f) = reading.as_mut() {
            // Every page the step took is an input position consumed, and a new piece to say.
            if !embeds.is_empty() {
                f.consumed += embeds.len() as u64;
                f.said = 0;
                f.stopped = false;
            }
            consumed_input = Some(f.consumed);
        }
        // Over when it has nothing left to say and nothing left to read: a node that reads a
        // stream stops at a stop token until the stream brings more, and ends once it closed.
        let drained = match (&node.inputs[..], reading.as_ref()) {
            ([s, ..], Some(f)) => streams[*s].closed() == Some(f.consumed),
            _ => true,
        };
        let mut over = false;
        for values in sampled {
            let t = values[0];
            tokens.push(t);
            *generated += 1;
            let tpp = spec.tokens_per_page;
            if reading.is_none() {
                let from = tokens.len() - 1;
                let more = block_hashes(tokens, tpp as usize, from, hashes, *seed);
                hashes.extend(more);
            }
            streams[main]
                .push(Payload::Tokens(values), 1)
                .map_err(|_| "output window full")?;
            let stop = sampling.eos.contains(&t);
            if let Some(f) = reading.as_mut() {
                f.said += 1;
                f.stopped |= stop;
            }
            if (stop && drained) || *generated >= sampling.max_new {
                over = true;
                break; // what a batch of several steps sampled past the end is not the answer's
            }
            if stop {
                break; // its piece is said: a batch of several steps may not go on past it
            }
        }
        // A node asked for no tokens is over once its whole prompt has run.
        over |= sampling.max_new == 0 && *num_computed_tokens == tokens.len();
        if over {
            *done = true;
            finished = true;
            for &s in &node.outputs {
                streams[s].close();
            }
        }
        // Publish newly completed blocks.
        let (class, tpp) = (spec.kv_class.unwrap(), spec.tokens_per_page);
        let full = *num_computed_tokens / tpp as usize;
        // Blocks that have a name (a node that reads a stream has them for its prompt only), and
        // while the node still holds its first page: once its window has moved, its pages are no
        // longer where their blocks say.
        while *indexed < full.min(hashes.len())
            && spec.state_pages.is_none()
            && spec.emit.is_none()
            && *base == 0
        {
            arena.insert(hashes[*indexed], class, &pages[*indexed..*indexed + 1]);
            *indexed += 1;
        }
        if *done {
            for p in pages.drain(..) {
                arena.free(class, p);
            }
            if let Some((state_class, _)) = spec.state_pages {
                for p in state.drain(..) {
                    arena.free(state_class, p);
                }
            }
        } else if spec.sliding_window > 0 {
            // The next step, at position `num_computed_tokens`, attends to the `context` positions ending
            // with its own: the pages wholly before those go back.
            let tpp = tpp as usize;
            let first =
                (*num_computed_tokens + 1).saturating_sub(spec.sliding_window as usize) / tpp;
            let have = *base / tpp;
            for p in pages.drain(..first.saturating_sub(have)) {
                arena.free(class, p);
            }
            *base = first.max(have) * tpp;
        }
        Ok(Applied {
            consumed_input,
            finished,
        })
    }
}
