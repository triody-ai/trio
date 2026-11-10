//! Cost model: how long a step takes as a function of what is in the batch.
//!
//! A step's cost is not an arbitrary function of the batch.  Each row
//! contributes a small resource vector and the batch cost is a function of
//! the sum.  That additivity is what makes scheduling a scan instead of a
//! search.  The function itself is fitted online with recursive least
//! squares; every executed step is a sample.

use std::ops::{Add, AddAssign};

/// What one row of a step costs, before fitting.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Resource {
    /// Tokens (or patches, samples) processed this step.
    pub tokens: u64,
    /// Tokens times context length: attention work.
    pub tokens_ctx: u64,
    /// Bytes of per-session state read: KV traffic.
    pub state_bytes: u64,
}

impl Resource {
    pub fn is_zero(&self) -> bool {
        *self == Resource::default()
    }
}

impl Add for Resource {
    type Output = Resource;
    fn add(self, o: Resource) -> Resource {
        Resource {
            tokens: self.tokens + o.tokens,
            tokens_ctx: self.tokens_ctx + o.tokens_ctx,
            state_bytes: self.state_bytes + o.state_bytes,
        }
    }
}

impl AddAssign for Resource {
    fn add_assign(&mut self, o: Resource) {
        *self = *self + o;
    }
}

const DIM: usize = 4;

fn dot(a: &[f64; DIM], b: &[f64; DIM]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn features(r: Resource) -> [f64; DIM] {
    // Scaled so typical values are O(1); keeps the covariance well conditioned.
    [
        1.0,
        r.tokens as f64 / 1e2,
        r.tokens_ctx as f64 / 1e5,
        r.state_bytes as f64 / 1e8,
    ]
}

/// Linear model `time = w . features(resource)`, fitted by recursive least
/// squares with exponential forgetting.
#[derive(Clone, Debug)]
pub struct CostModel {
    w: [f64; DIM],
    p: [[f64; DIM]; DIM],
    forget: f64,
    n: u64,
}

impl CostModel {
    pub fn new(forget: f64) -> CostModel {
        assert!(forget > 0.0 && forget <= 1.0);
        let mut p = [[0.0; DIM]; DIM];
        for (i, row) in p.iter_mut().enumerate() {
            row[i] = 1e3;
        }
        CostModel {
            w: [0.0; DIM],
            p,
            forget,
            n: 0,
        }
    }

    pub fn samples(&self) -> u64 {
        self.n
    }

    /// Record that a step with this total resource took `time` seconds.
    pub fn update(&mut self, r: Resource, time: f64) {
        let x = features(r);
        // k = P x / (forget + x' P x)
        let px: [f64; DIM] = self.p.map(|row| dot(&row, &x));
        let denom = self.forget + dot(&x, &px);
        let k = px.map(|v| v / denom);
        let err = time - self.predict_raw(&x);
        for (w, k) in self.w.iter_mut().zip(k) {
            *w += k * err;
        }
        // P = (P - k x' P) / forget
        let mut xp = [0.0; DIM];
        for (j, xp) in xp.iter_mut().enumerate() {
            *xp = (0..DIM).map(|i| x[i] * self.p[i][j]).sum();
        }
        for (row, k) in self.p.iter_mut().zip(k) {
            for (p, xp) in row.iter_mut().zip(xp) {
                *p = (*p - k * xp) / self.forget;
            }
        }
        self.n += 1;
    }

    fn predict_raw(&self, x: &[f64; DIM]) -> f64 {
        dot(&self.w, x)
    }

    /// Predicted seconds for a step, once there is enough data to trust.
    pub fn predict(&self, r: Resource) -> Option<f64> {
        if self.n < 2 * DIM as u64 {
            return None;
        }
        Some(self.predict_raw(&features(r)).max(0.0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resource_adds() {
        let a = Resource {
            tokens: 1,
            tokens_ctx: 10,
            state_bytes: 100,
        };
        let b = Resource {
            tokens: 2,
            tokens_ctx: 20,
            state_bytes: 200,
        };
        assert_eq!(
            a + b,
            Resource {
                tokens: 3,
                tokens_ctx: 30,
                state_bytes: 300
            }
        );
    }

    #[test]
    fn recovers_a_linear_cost() {
        let truth = |r: Resource| 0.002 + 1e-5 * r.tokens as f64 + 1e-9 * r.state_bytes as f64;
        let mut m = CostModel::new(1.0);
        assert_eq!(m.predict(Resource::default()), None);
        let mut seed = 7u64;
        for _ in 0..200 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let tokens = (seed >> 33) % 512 + 1;
            let r = Resource {
                tokens,
                tokens_ctx: tokens * 300,
                state_bytes: tokens * 1_000_000,
            };
            m.update(r, truth(r));
        }
        let r = Resource {
            tokens: 64,
            tokens_ctx: 64 * 300,
            state_bytes: 64_000_000,
        };
        let pred = m.predict(r).unwrap();
        assert!(
            (pred - truth(r)).abs() < 1e-4,
            "pred {pred} truth {}",
            truth(r)
        );
    }

    #[test]
    fn forgetting_tracks_a_change() {
        let mut m = CostModel::new(0.9);
        for _ in 0..50 {
            m.update(
                Resource {
                    tokens: 100,
                    ..Default::default()
                },
                0.010,
            );
        }
        for _ in 0..50 {
            m.update(
                Resource {
                    tokens: 100,
                    ..Default::default()
                },
                0.020,
            );
        }
        let pred = m
            .predict(Resource {
                tokens: 100,
                ..Default::default()
            })
            .unwrap();
        assert!((pred - 0.020).abs() < 1e-3, "pred {pred}");
    }
}
