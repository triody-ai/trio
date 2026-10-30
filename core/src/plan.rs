//! Plan: the graph a request runs on.
//!
//! Nodes are steppers, edges are streams.  A plan is data: it can be
//! printed, compared and transformed by passes.  Model math never appears
//! here; a node only names the stepper that does the math and says how its
//! steps consume input.

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind {
    /// Autoregressive: consumes its prompt, then feeds its own output back.
    Ar,
    /// Autoregressive over embeddings: its prompt and every later input
    /// position arrive as pages on its input edge (a talker fed by a
    /// thinker's hidden states).
    Fed,
    /// Each step consumes `stride` new positions and may look back `lookback`.
    /// Every step takes up to `stride` new positions with `lookback` before them.  With `first`, the
    /// steps start at `first` and grow with what came before (first, first, 2 first, ...) up to
    /// `stride`: a short first step for a sink that wants its first output soon.
    Map {
        stride: u64,
        lookback: u64,
        first: u64,
    },
    /// Iterates `steps` times over resident state, then emits once.
    Diffusion { steps: u32 },
    /// Given, not computed: its output is the request's input (elements
    /// handed over at submit), finished from the start.
    Source,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Node {
    pub name: String,
    pub stepper: String,
    pub kind: Kind,
    pub device: u32,
    /// Output streams.  Port 0 carries the node's main output (tokens for
    /// an autoregressive node); further ports carry what the stepper adds.
    pub ports: u8,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Edge {
    pub from: usize,
    pub from_port: u8,
    pub to: usize,
    pub window: u64,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Plan {
    pub nodes: Vec<Node>,
    pub edges: Vec<Edge>,
    /// Nodes whose output stream goes back to the client.
    pub outputs: Vec<usize>,
}

impl Plan {
    pub fn add(&mut self, name: &str, stepper: &str, kind: Kind) -> usize {
        self.nodes.push(Node {
            name: name.into(),
            stepper: stepper.into(),
            kind,
            device: 0,
            ports: 1,
        });
        self.nodes.len() - 1
    }

    pub fn connect(&mut self, from: usize, to: usize, window: u64) {
        self.edges.push(Edge {
            from,
            from_port: 0,
            to,
            window,
        });
    }

    pub fn connect_port(&mut self, from: usize, from_port: u8, to: usize, window: u64) {
        self.edges.push(Edge {
            from,
            from_port,
            to,
            window,
        });
    }

    /// Edges leaving `node` on `port`, in plan order.
    pub fn consumers_of(&self, node: usize, port: u8) -> impl Iterator<Item = (usize, &Edge)> {
        self.edges
            .iter()
            .enumerate()
            .filter(move |(_, e)| e.from == node && e.from_port == port)
    }

    pub fn inputs(&self, node: usize) -> impl Iterator<Item = (usize, &Edge)> {
        self.edges
            .iter()
            .enumerate()
            .filter(move |(_, e)| e.to == node)
    }

    pub fn consumers(&self, node: usize) -> impl Iterator<Item = (usize, &Edge)> {
        self.edges
            .iter()
            .enumerate()
            .filter(move |(_, e)| e.from == node)
    }

    /// Nodes with no input edge: they consume the request's own input.
    pub fn sources(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.nodes.len()).filter(|&n| self.inputs(n).next().is_none())
    }

    pub fn validate(&self) -> Result<(), String> {
        for (i, e) in self.edges.iter().enumerate() {
            if e.from >= self.nodes.len() || e.to >= self.nodes.len() {
                return Err(format!("edge {i} references a missing node"));
            }
            if e.window == 0 {
                return Err(format!("edge {i} has a zero window"));
            }
            if e.from_port >= self.nodes[e.from].ports {
                return Err(format!("edge {i} leaves a port the node does not have"));
            }
        }
        for (i, n) in self.nodes.iter().enumerate() {
            if self.inputs(i).count() > 1 {
                return Err(format!("node {} has more than one input", n.name));
            }
            if n.ports == 0 {
                return Err(format!("node {} has no output port", n.name));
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
                Kind::Map { .. } | Kind::Fed if self.inputs(i).next().is_none() => {
                    return Err(format!("node {} needs an input edge", n.name))
                }
                Kind::Source if self.inputs(i).next().is_some() || n.ports != 1 => {
                    return Err(format!(
                        "source node {} has an input or extra ports",
                        n.name
                    ))
                }
                _ => {}
            }
        }
        for &o in &self.outputs {
            if o >= self.nodes.len() {
                return Err(format!("output references a missing node {o}"));
            }
        }
        if self.nodes.iter().all(|n| n.kind == Kind::Source) {
            return Err("plan has nothing to run".into());
        }
        self.topological().map(|_| ())
    }

    /// Nodes in dependency order; fails on a cycle.
    pub fn topological(&self) -> Result<Vec<usize>, String> {
        let n = self.nodes.len();
        let mut indeg: Vec<usize> = (0..n).map(|i| self.inputs(i).count()).collect();
        let mut ready: Vec<usize> = (0..n).filter(|&i| indeg[i] == 0).collect();
        let mut order = Vec::with_capacity(n);
        while let Some(i) = ready.pop() {
            order.push(i);
            for (_, e) in self.consumers(i) {
                indeg[e.to] -= 1;
                if indeg[e.to] == 0 {
                    ready.push(e.to);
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
        let lm = p.add("lm", "llama", Kind::Ar);
        let codec = p.add(
            "codec",
            "snac",
            Kind::Map {
                stride: 7,
                lookback: 21,
                first: 0,
            },
        );
        p.connect(lm, codec, 64);
        p.outputs.push(codec);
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
        assert_eq!(p.sources().collect::<Vec<_>>(), vec![0]);
    }

    #[test]
    fn rejects_cycles_fan_in_and_dangling_edges() {
        let mut p = tts();
        p.connect(1, 0, 8);
        assert!(p.validate().unwrap_err().contains("cycle"));
        let mut q = tts();
        let other = q.add("other", "x", Kind::Ar);
        q.connect(other, 1, 8);
        assert!(q.validate().unwrap_err().contains("more than one input"));
        let mut r = Plan::default();
        let a = r.add("a", "x", Kind::Ar);
        r.connect(a, 5, 1);
        assert!(r.validate().unwrap_err().contains("missing node"));
    }

    #[test]
    fn passes_run_in_order_and_revalidate() {
        let mut p = tts();
        run_passes(&mut p, &[&Place(3)]).unwrap();
        assert!(p.nodes.iter().all(|n| n.device == 3));
    }
}
