//! Cost model: how long a step takes as a function of what is in the batch.
//!
//! A step's cost is not an arbitrary function of the batch.  Each row
//! contributes a small resource vector and the batch cost is a function of
//! the sum.  That additivity is what makes scheduling a scan instead of a
//! search.  The function itself is fitted online with recursive least
//! squares; every executed step is a sample.
//!
//! The fit follows a machine that changes, so it forgets, and it forgets
//! only along what it is shown.  A server in a steady state runs the same
//! batch for an hour and is shown nothing of any other: what it knew of
//! them it keeps.

use std::ops::{Add, AddAssign};

/// What one row of a step costs, before fitting.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Resource {
    /// Rows: a session's step is one, whatever is in it.  What a step pays a row and not a token: sampling,
    /// a second network run for what was sampled.  Without it a row of a conversation and a token of a prompt
    /// were one quantity, and a chunk of a prompt of a size not yet seen was predicted from what rows cost.
    pub rows: u64,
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
            rows: self.rows + o.rows,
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

const DIM: usize = 5;

fn dot(a: &[f64; DIM], b: &[f64; DIM]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// `a⁻¹ b` for a symmetric positive definite `a` (Cholesky).
fn solve(a: &[[f64; DIM]; DIM], b: &[f64; DIM]) -> [f64; DIM] {
    let mut l = [[0.0; DIM]; DIM];
    for i in 0..DIM {
        for j in 0..=i {
            let rest = a[i][j] - dot(&l[i], &l[j]); // the columns before j: l[i] is nothing yet from j on
            l[i][j] = if i == j { rest.sqrt() } else { rest / l[j][j] };
        }
    }
    let mut x = *b;
    for i in 0..DIM {
        x[i] = (x[i] - (0..i).map(|k| l[i][k] * x[k]).sum::<f64>()) / l[i][i];
    }
    for i in (0..DIM).rev() {
        x[i] = (x[i] - (i + 1..DIM).map(|k| l[k][i] * x[k]).sum::<f64>()) / l[i][i];
    }
    x
}

fn features(r: Resource) -> [f64; DIM] {
    // Scaled so typical values are O(1); keeps the covariance well conditioned.  But not rows: the fit starts
    // from weights of nothing and leaves them small where it can, and a row of a prompt costs milliseconds (a
    // session opened), which over a hundredth of a row is a weight it would rather give the tokens.
    [
        1.0,
        r.rows as f64,
        r.tokens as f64 / 1e2,
        r.tokens_ctx as f64 / 1e5,
        r.state_bytes as f64 / 1e8,
    ]
}

/// Linear model `time = w . features(resource)`, fitted by recursive least
/// squares with directional forgetting (Cao and Schwartz, 2000).
#[derive(Clone, Debug)]
pub struct CostModel {
    w: [f64; DIM],
    /// What the samples have said, as information: the inverse of the fit's covariance.  A sample fades what
    /// was seen along it and adds itself; what was seen across it stays.  Faded all at one rate, as the
    /// textbook has it, what is not shown again goes to nothing, and in a covariance nothing known is
    /// growth without end: ten minutes of one batch and the weights were rounding error.
    seen: [[f64; DIM]; DIM],
    forget: f64,
    n: u64,
}

impl CostModel {
    pub fn new(forget: f64) -> CostModel {
        assert!(forget > 0.0 && forget <= 1.0);
        // Next to nothing in every direction: weights of nothing, held to loosely.
        let mut seen = [[0.0; DIM]; DIM];
        for (i, row) in seen.iter_mut().enumerate() {
            row[i] = 1e-3;
        }
        CostModel {
            w: [0.0; DIM],
            seen,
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
        let err = time - self.predict_raw(&x);
        // seen = seen - (1 - forget) s s' / (x' s) + x x', with s = seen x
        let s: [f64; DIM] = self.seen.map(|row| dot(&row, &x));
        let fade = (1.0 - self.forget) / dot(&x, &s);
        for (i, row) in self.seen.iter_mut().enumerate() {
            for (j, seen) in row.iter_mut().enumerate() {
                *seen += x[i] * x[j] - fade * s[i] * s[j];
            }
        }
        // w += seen⁻¹ x err
        for (w, k) in self.w.iter_mut().zip(solve(&self.seen, &x)) {
            *w += k * err;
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
            rows: 1,
            tokens: 1,
            tokens_ctx: 10,
            state_bytes: 100,
        };
        let b = Resource {
            rows: 1,
            tokens: 2,
            tokens_ctx: 20,
            state_bytes: 200,
        };
        assert_eq!(
            a + b,
            Resource {
                rows: 2,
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
                rows: 1,
                tokens,
                tokens_ctx: tokens * 300,
                state_bytes: tokens * 1_000_000,
            };
            m.update(r, truth(r));
        }
        let r = Resource {
            rows: 1,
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
    fn a_row_of_a_conversation_and_a_token_of_a_prompt_are_told_apart() {
        // A step takes 4 ms, a quarter of a millisecond a row and 0.06 ms a token.  What a server of calls
        // sees of it: frames, a token a row, and now and then the prompts of the calls that came, 200 tokens
        // a row and always whole.
        let truth = |r: Resource| 0.004 + 0.00025 * r.rows as f64 + 0.00006 * r.tokens as f64;
        let frames = |rows: u64, context: u64| Resource {
            rows,
            tokens: rows,
            tokens_ctx: rows * context,
            state_bytes: rows * context * 500_000,
        };
        let prompts = |rows: u64, each: u64| Resource {
            rows,
            tokens: rows * each,
            tokens_ctx: rows * each * each,
            state_bytes: 0,
        };
        let mut m = CostModel::new(0.995);
        let mut learn = |r: Resource| m.update(r, truth(r));
        learn(prompts(4, 200));
        (0..125).for_each(|k| learn(frames(4, 200 + k)));
        (0..4).for_each(|_| learn(prompts(16, 200)));
        (0..125).for_each(|k| learn(frames(64, 200 + k)));
        // A chunk of a size no step has had, half of each of twenty prompts, is predicted from what a token
        // costs and not from what a row does: 130 ms, where a row's cost a token would say 520.
        let half = prompts(20, 100);
        let predicted = m.predict(half).unwrap();
        assert!(
            (predicted - truth(half)).abs() < 0.1 * truth(half),
            "predicted {predicted}, takes {}",
            truth(half)
        );
        assert!(m.predict(prompts(1, 100)) < m.predict(prompts(1, 200)));
    }

    #[test]
    fn what_a_row_costs_is_learnt_from_a_few_batches_of_rows_of_different_lengths() {
        // A batch of prompts takes 2 ms, 5 ms a row (a session opened) and 0.03 ms a token.  Ten batches, of
        // one row to thirty-two, the rows of a batch as long as each other and no two batches' the same: what
        // a server of calls runs of its own before anyone calls.
        let rows = |rows: u64, each: u64| Resource {
            rows,
            tokens: rows * each,
            tokens_ctx: rows * each * each,
            state_bytes: 0,
        };
        let truth = |r: Resource| 0.002 + 0.005 * r.rows as f64 + 0.00003 * r.tokens as f64;
        let mut m = CostModel::new(0.995);
        let lengths = [103, 163, 123, 223, 103, 143, 193, 113, 253, 133];
        for (n, each) in [1, 2, 3, 4, 6, 8, 12, 16, 24, 32].into_iter().zip(lengths) {
            m.update(rows(n, each), truth(rows(n, each)));
        }
        // Sixty-one prompts cut to six tokens each are sixty-one rows, a third of a second, and not the
        // 20 ms their tokens would be.
        let cut = rows(61, 6);
        let predicted = m.predict(cut).unwrap();
        assert!(
            (predicted - truth(cut)).abs() < 0.1 * truth(cut),
            "predicted {predicted}, takes {}",
            truth(cut)
        );
    }

    #[test]
    fn an_hour_of_one_batch_forgets_nothing_of_the_others() {
        // A step takes 14 ms and 0.15 ms a row.  A server of calls learns that from the batches of its first
        // seconds, of every size as the calls come, and then runs forty-eight calls for an hour: one batch,
        // 45000 times, taking what it takes to within a few percent.
        let truth = |r: Resource| 0.014 + 0.00015 * r.rows as f64;
        let frames = |rows: u64| Resource {
            rows,
            tokens: rows,
            tokens_ctx: rows * 2048,
            state_bytes: rows * 2048 * 600_000,
        };
        let mut m = CostModel::new(0.995);
        for rows in [1, 2, 4, 8, 16, 32, 48, 4, 24, 12] {
            m.update(frames(rows), truth(frames(rows)));
        }
        let mut seed = 7u64;
        for _ in 0..45_000 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let jitter = 1.0 + 0.05 * (((seed >> 33) % 1000) as f64 / 1000.0 - 0.5);
            m.update(frames(48), truth(frames(48)) * jitter);
        }
        // It was shown nothing of any other batch in that hour, and knows of them what it knew: a row alone
        // is still a step, 14 ms, so a batch split in two is still a step more.  Forgetting everything at one
        // rate, the fit had a row cost nothing after ten minutes, and every batch was split into its rows.
        let alone = m.predict(frames(1)).unwrap();
        assert!(
            (alone - truth(frames(1))).abs() < 0.1 * truth(frames(1)),
            "a row alone: predicted {alone}, takes {}",
            truth(frames(1))
        );
        // What it is shown it still follows: the machine slows by a fifth, and so does the batch.
        (0..1000).for_each(|_| m.update(frames(48), 1.2 * truth(frames(48))));
        let slowed = m.predict(frames(48)).unwrap();
        assert!(
            (slowed - 1.2 * truth(frames(48))).abs() < 0.02 * truth(frames(48)),
            "slowed: predicted {slowed}, takes {}",
            1.2 * truth(frames(48))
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
