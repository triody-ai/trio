//! Pipeline: which streams a session joins, and through which steppers.
//!
//! A pipeline is nodes and streams.  A node names the stepper that advances it,
//! the streams it reads, if any, and the streams it writes; a stream no node
//! writes is one the client gives.  A pipeline is data: it can be printed,
//! compared and transformed by passes.  Model math never appears here.

#[derive(Clone, Debug, PartialEq)]
pub struct Node {
    pub name: String,
    /// The stepper that advances it, and says how.
    pub stepper: String,
    pub device: u32,
    /// The streams it reads.  At most one, which it advances over; a denoising
    /// node reads any number, each whole, one after another (`concat`).
    pub inputs: Vec<usize>,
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
pub struct Pipeline {
    pub nodes: Vec<Node>,
    pub streams: Vec<Stream>,
    /// Streams the client reads.
    pub outputs: Vec<usize>,
}

impl Pipeline {
    /// A stream the client gives, as much of it at a time as its window says (a wide one unless
    /// the pipeline narrows it: what is given whole at open fits whatever the window).
    pub fn input(&mut self, name: &str) -> usize {
        self.stream(name, 1 << 20)
    }

    /// A node reading `input` and writing a new stream, `window` wide, per name in `outputs`.  Returns those streams.
    pub fn add(
        &mut self,
        name: &str,
        stepper: &str,
        input: Option<usize>,
        outputs: &[&str],
        window: u64,
    ) -> Vec<usize> {
        self.add_reading(
            name,
            stepper,
            &input.into_iter().collect::<Vec<_>>(),
            outputs,
            window,
        )
    }

    /// `add`, for a node that reads several streams, in order.
    pub fn add_reading(
        &mut self,
        name: &str,
        stepper: &str,
        inputs: &[usize],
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
            device: 0,
            inputs: inputs.to_vec(),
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

    /// The nodes that read stream `s`, in pipeline order.
    pub fn readers(&self, s: usize) -> impl Iterator<Item = usize> + '_ {
        (0..self.nodes.len()).filter(move |&n| self.nodes[n].inputs.contains(&s))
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
            return Err("pipeline has nothing to run".into());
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
            if n.inputs.iter().any(|&s| missing(s)) || n.outputs.iter().any(|&s| missing(s)) {
                return Err(format!("node {} references a missing stream", n.name));
            }
            if (1..n.inputs.len()).any(|i| n.inputs[..i].contains(&n.inputs[i])) {
                return Err(format!("node {} reads one stream twice", n.name));
            }
            if n.outputs.is_empty() {
                return Err(format!("node {} writes nothing", n.name));
            }
            if (1..n.outputs.len()).any(|i| n.outputs[..i].contains(&n.outputs[i])) {
                return Err(format!("node {} writes one stream twice", n.name));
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
        // How many of its inputs a node still waits on a writer for.
        let mut waiting: Vec<usize> = self
            .nodes
            .iter()
            .map(|node| {
                node.inputs
                    .iter()
                    .filter(|&&s| self.writer(s).is_some())
                    .count()
            })
            .collect();
        let mut ready: Vec<usize> = (0..n).filter(|&i| waiting[i] == 0).collect();
        let mut order = Vec::with_capacity(n);
        while let Some(i) = ready.pop() {
            order.push(i);
            for m in self.downstream(i) {
                waiting[m] -= 1;
                if waiting[m] == 0 {
                    ready.push(m);
                }
            }
        }
        if order.len() == n {
            Ok(order)
        } else {
            Err("pipeline has a cycle".into())
        }
    }
}

/// A transformation that preserves what the pipeline computes.
pub trait Pass {
    fn name(&self) -> &str;
    fn run(&self, pipeline: &mut Pipeline) -> Result<(), String>;
}

/// Put every node on one device.
pub struct Place(pub u32);

impl Pass for Place {
    fn name(&self) -> &str {
        "place"
    }
    fn run(&self, pipeline: &mut Pipeline) -> Result<(), String> {
        for n in &mut pipeline.nodes {
            n.device = self.0;
        }
        Ok(())
    }
}

pub fn run_passes(pipeline: &mut Pipeline, passes: &[&dyn Pass]) -> Result<(), String> {
    pipeline.validate()?;
    for p in passes {
        p.run(pipeline)
            .map_err(|e| format!("pass {}: {e}", p.name()))?;
        pipeline
            .validate()
            .map_err(|e| format!("pass {} broke the pipeline: {e}", p.name()))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tts() -> Pipeline {
        let mut p = Pipeline::default();
        let text = p.add("lm", "llama", None, &["text"], 64)[0];
        p.outputs = p.add("codec", "snac", Some(text), &["audio"], 64);
        p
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
        p.nodes[0].inputs = vec![1];
        assert!(p.validate().unwrap_err().contains("cycle"));
        let mut q = tts();
        q.nodes[1].outputs.push(0);
        assert!(q.validate().unwrap_err().contains("more than one writer"));
        let mut r = tts();
        r.nodes[1].inputs = vec![5];
        assert!(r.validate().unwrap_err().contains("missing stream"));
    }

    #[test]
    fn a_node_reading_two_streams_waits_for_both_writers() {
        let mut p = Pipeline::default();
        let text = p.add("encoder", "llama", None, &["hidden"], 64)[0];
        let rows = p.add("conditioner", "vae", None, &["rows"], 64)[0];
        p.outputs = p.add_reading("dit", "dit", &[text, rows], &["latents"], 64);
        p.validate().unwrap();
        assert_eq!(*p.topological().unwrap().last().unwrap(), 2);
        assert_eq!(
            p.downstream(0).chain(p.downstream(1)).collect::<Vec<_>>(),
            vec![2, 2]
        );
        p.nodes[2].inputs = vec![text, text];
        assert!(p.validate().unwrap_err().contains("reads one stream twice"));
    }

    #[test]
    fn a_pipeline_of_inputs_alone_is_refused() {
        let mut p = Pipeline::default();
        let media = p.input("media");
        p.outputs.push(media);
        assert_eq!(p.validate(), Err("pipeline has nothing to run".into()));
    }

    #[test]
    fn passes_run_in_order_and_revalidate() {
        let mut p = tts();
        run_passes(&mut p, &[&Place(3)]).unwrap();
        assert!(p.nodes.iter().all(|n| n.device == 3));
    }
}
