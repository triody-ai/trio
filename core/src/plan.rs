//! Plan: which streams a request joins, and through which steppers.
//!
//! A plan is nodes and streams.  A node names the stepper that advances it,
//! the stream it reads, if any, and the streams it writes; a stream no node
//! writes is one the client gives.  A plan is data: it can be printed,
//! compared and transformed by passes.  Model math never appears here.

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind {
    /// Autoregressive: consumes its prompt, then feeds its own output back.
    Ar,
    /// Autoregressive over embeddings: its prompt and every later input
    /// position arrive as pages on its input stream.
    Fed,
    /// Every step takes up to `stride` new positions with `lookback` before them.  With `first`, the
    /// steps start at `first` and grow with what came before (first, first, 2 first, ...) up to
    /// `stride`: a short first step for a reader that wants its first output soon.
    Map {
        stride: u64,
        lookback: u64,
        first: u64,
    },
    /// Iterates `steps` times over resident state, then emits once.
    Diffusion { steps: u32 },
}

#[derive(Clone, Debug, PartialEq)]
pub struct Node {
    pub name: String,
    pub stepper: String,
    pub kind: Kind,
    pub device: u32,
    /// The stream it reads, if any.
    pub input: Option<usize>,
    /// The streams it writes.  The first carries its main output (tokens for
    /// an autoregressive node); the others what its stepper adds.
    pub outputs: Vec<usize>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Stream {
    /// `node.output` for a stream a node writes; the client's name for one it gives.
    pub name: String,
    /// Positions its writer may run ahead of its slowest reader.
    pub window: u64,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Plan {
    pub nodes: Vec<Node>,
    pub streams: Vec<Stream>,
    /// Streams the client reads.
    pub outputs: Vec<usize>,
}

impl Plan {
    /// A stream the client gives.
    pub fn input(&mut self, name: &str) -> usize {
        self.stream(name, 1)
    }

    /// A node reading `input` and writing a new stream, `window` wide, per name in `outputs`.  Returns those streams.
    pub fn add(
        &mut self,
        name: &str,
        stepper: &str,
        kind: Kind,
        input: Option<usize>,
        outputs: &[&str],
        window: u64,
    ) -> Vec<usize> {
        let outputs: Vec<usize> = outputs
            .iter()
            .map(|o| self.stream(&format!("{name}.{o}"), window))
            .collect();
        self.nodes.push(Node {
            name: name.into(),
            stepper: stepper.into(),
            kind,
            device: 0,
            input,
            outputs: outputs.clone(),
        });
        outputs
    }

    fn stream(&mut self, name: &str, window: u64) -> usize {
        self.streams.push(Stream {
            name: name.into(),
            window,
        });
        self.streams.len() - 1
    }

    /// The stream called `name`.
    pub fn find(&self, name: &str) -> Option<usize> {
        self.streams.iter().position(|s| s.name == name)
    }

    /// The node that writes stream `s`, if any.
    pub fn writer(&self, s: usize) -> Option<usize> {
        self.nodes.iter().position(|n| n.outputs.contains(&s))
    }

    /// The nodes that read stream `s`, in plan order.
    pub fn readers(&self, s: usize) -> impl Iterator<Item = usize> + '_ {
        (0..self.nodes.len()).filter(move |&n| self.nodes[n].input == Some(s))
    }

    /// The nodes that read what node `n` writes.
    pub fn downstream(&self, n: usize) -> impl Iterator<Item = usize> + '_ {
        self.nodes[n]
            .outputs
            .iter()
            .flat_map(move |&s| self.readers(s))
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.nodes.is_empty() {
            return Err("plan has nothing to run".into());
        }
        let missing = |s: usize| s >= self.streams.len();
        for (i, s) in self.streams.iter().enumerate() {
            if s.window == 0 {
                return Err(format!("stream {} has a zero window", s.name));
            }
            if self.streams[..i].iter().any(|t| t.name == s.name) {
                return Err(format!("two streams are called {}", s.name));
            }
            if self.nodes.iter().filter(|n| n.outputs.contains(&i)).count() > 1 {
                return Err(format!("stream {} has more than one writer", s.name));
            }
        }
        for n in &self.nodes {
            if n.input.is_some_and(missing) || n.outputs.iter().any(|&s| missing(s)) {
                return Err(format!("node {} references a missing stream", n.name));
            }
            if n.outputs.is_empty() {
                return Err(format!("node {} writes nothing", n.name));
            }
            if (1..n.outputs.len()).any(|i| n.outputs[..i].contains(&n.outputs[i])) {
                return Err(format!("node {} writes one stream twice", n.name));
            }
            match n.kind {
                Kind::Map { stride: 0, .. } => {
                    return Err(format!("node {} has a zero stride", n.name))
                }
                Kind::Map { stride, first, .. } if first > stride => {
                    return Err(format!(
                        "node {} has a first step longer than its stride",
                        n.name
                    ))
                }
                Kind::Map { .. } | Kind::Fed if n.input.is_none() => {
                    return Err(format!("node {} needs an input stream", n.name))
                }
                _ => {}
            }
        }
        if let Some(&o) = self.outputs.iter().find(|&&o| missing(o)) {
            return Err(format!("output references a missing stream {o}"));
        }
        self.topological().map(|_| ())
    }

    /// Nodes in dependency order; fails on a cycle.
    pub fn topological(&self) -> Result<Vec<usize>, String> {
        let n = self.nodes.len();
        let mut waiting: Vec<bool> = self
            .nodes
            .iter()
            .map(|node| node.input.is_some_and(|s| self.writer(s).is_some()))
            .collect();
        let mut ready: Vec<usize> = (0..n).filter(|&i| !waiting[i]).collect();
        let mut order = Vec::with_capacity(n);
        while let Some(i) = ready.pop() {
            order.push(i);
            for m in self.downstream(i) {
                if waiting[m] {
                    waiting[m] = false;
                    ready.push(m);
                }
            }
        }
        if order.len() == n {
            Ok(order)
        } else {
            Err("plan has a cycle".into())
        }
    }
}

/// A transformation that preserves what the plan computes.
pub trait Pass {
    fn name(&self) -> &str;
    fn run(&self, plan: &mut Plan) -> Result<(), String>;
}

/// Positions a map node takes in its next step, having consumed `consumed` (see `Kind::Map`).
pub fn map_step(stride: u64, first: u64, consumed: u64) -> u64 {
    if first == 0 {
        stride
    } else {
        consumed.max(first).min(stride)
    }
}

/// Put every node on one device.
pub struct Place(pub u32);

impl Pass for Place {
    fn name(&self) -> &str {
        "place"
    }
    fn run(&self, plan: &mut Plan) -> Result<(), String> {
        for n in &mut plan.nodes {
            n.device = self.0;
        }
        Ok(())
    }
}

pub fn run_passes(plan: &mut Plan, passes: &[&dyn Pass]) -> Result<(), String> {
    plan.validate()?;
    for p in passes {
        p.run(plan).map_err(|e| format!("pass {}: {e}", p.name()))?;
        plan.validate()
            .map_err(|e| format!("pass {} broke the plan: {e}", p.name()))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tts() -> Plan {
        let mut p = Plan::default();
        let text = p.add("lm", "llama", Kind::Ar, None, &["text"], 64)[0];
        let codec = Kind::Map {
            stride: 7,
            lookback: 21,
            first: 0,
        };
        let audio = p.add("codec", "snac", codec, Some(text), &["audio"], 64)[0];
        p.outputs.push(audio);
        p
    }

    #[test]
    fn map_steps_grow_from_first_to_stride() {
        let steps: Vec<u64> = [0, 24, 48, 96, 192, 312]
            .iter()
            .map(|&c| map_step(120, 24, c))
            .collect();
        assert_eq!(steps, vec![24, 24, 48, 96, 120, 120]);
        assert_eq!(map_step(120, 0, 0), 120);
    }

    #[test]
    fn validates_and_orders() {
        let p = tts();
        p.validate().unwrap();
        assert_eq!(p.topological().unwrap(), vec![0, 1]);
        assert_eq!(p.find("codec.audio"), Some(1));
        assert_eq!(p.writer(1), Some(1));
        assert_eq!(p.readers(0).collect::<Vec<_>>(), vec![1]);
    }

    #[test]
    fn rejects_cycles_two_writers_and_missing_streams() {
        let mut p = tts();
        p.nodes[0].input = Some(1);
        assert!(p.validate().unwrap_err().contains("cycle"));
        let mut q = tts();
        q.nodes[1].outputs.push(0);
        assert!(q.validate().unwrap_err().contains("more than one writer"));
        let mut r = tts();
        r.nodes[1].input = Some(5);
        assert!(r.validate().unwrap_err().contains("missing stream"));
        let mut m = Plan::default();
        m.add("codec", "snac", tts().nodes[1].kind, None, &["audio"], 8);
        assert!(m.validate().unwrap_err().contains("needs an input"));
    }

    #[test]
    fn a_plan_of_inputs_alone_is_refused() {
        let mut p = Plan::default();
        let media = p.input("media");
        p.outputs.push(media);
        assert_eq!(p.validate(), Err("plan has nothing to run".into()));
    }

    #[test]
    fn passes_run_in_order_and_revalidate() {
        let mut p = tts();
        run_passes(&mut p, &[&Place(3)]).unwrap();
        assert!(p.nodes.iter().all(|n| n.device == 3));
    }
}
