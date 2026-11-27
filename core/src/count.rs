//! Counts: what the scheduler has seen since it began, for whoever watches it from outside.
//!
//! The scheduler's one job is that nothing is late, and from outside that is a number: of the positions it
//! handed over, how many came after their time.  It is counted here, where the deadline is known, and
//! nowhere on the way: a count is a few additions on a path that is already the scheduler's, and reading
//! them all (a scrape) is one call.  Every count only grows, so two readings subtract.

use std::collections::BTreeMap;

/// Seconds a position came after its time: on time is 0, the first bucket, and the last is a frame time
/// thirty times over.
pub const LATENESS: &[f64] = &[
    0.0, 0.005, 0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64, 1.28, 2.56,
];
/// Seconds from a session's opening to the first position of a stream: a first token, a first frame of a
/// call, the first clip of a video.
pub const FIRST: &[f64] = &[
    0.025, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 6.4, 12.8, 25.6, 51.2, 102.4, 204.8, 409.6,
];
/// Seconds a batch took.
pub const STEP: &[f64] = &[
    0.001, 0.002, 0.004, 0.008, 0.016, 0.032, 0.064, 0.128, 0.256, 0.512, 1.024, 2.048, 4.096,
];
/// Steps in a batch.
pub const ROWS: &[f64] = &[1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0];

/// How often a value fell at or under each bound, and over the last; and the values' sum.
#[derive(Clone, Debug, PartialEq)]
pub struct Histogram {
    pub bounds: &'static [f64],
    /// One count a bound, and one more for what is over them all.
    pub counts: Vec<u64>,
    pub sum: f64,
}

impl Histogram {
    pub fn new(bounds: &'static [f64]) -> Histogram {
        Histogram {
            bounds,
            counts: vec![0; bounds.len() + 1],
            sum: 0.0,
        }
    }

    pub fn observe(&mut self, value: f64) {
        self.counts[self.bounds.partition_point(|&b| b < value)] += 1;
        self.sum += value;
    }

    pub fn count(&self) -> u64 {
        self.counts.iter().sum()
    }
}

/// A stream the client reads: the elements handed over on it, by every session.
#[derive(Clone, Debug, PartialEq)]
pub struct StreamCounts {
    /// Elements handed over.  One of several positions (a chunk of audio) is one, and is as late as its
    /// first position: the earliest due of them.
    pub positions: u64,
    /// Those that were handed over after their time, where the stream had a clock to say it.
    pub late: u64,
    /// How long after, for every element of a stream with a clock: 0 for one on time.
    pub lateness: Histogram,
    /// For a session's first element: how long after the session opened.
    pub first: Histogram,
}

impl Default for StreamCounts {
    fn default() -> StreamCounts {
        StreamCounts {
            positions: 0,
            late: 0,
            lateness: Histogram::new(LATENESS),
            first: Histogram::new(FIRST),
        }
    }
}

impl StreamCounts {
    /// An element is handed over at `now_ns`: `due_ns` is its time by its stream's clock, if the stream has
    /// one, and `opened_ns` when its session opened, if it is the session's first on the stream.
    pub fn handed(&mut self, now_ns: u64, due_ns: Option<u64>, opened_ns: Option<u64>) {
        self.positions += 1;
        if let Some(due) = due_ns {
            self.late += (now_ns > due) as u64;
            self.lateness
                .observe(now_ns.saturating_sub(due) as f64 / 1e9);
        }
        if let Some(opened) = opened_ns {
            self.first
                .observe(now_ns.saturating_sub(opened) as f64 / 1e9);
        }
    }
}

/// A stepper: the batches it ran.
#[derive(Clone, Debug, PartialEq)]
pub struct StepperCounts {
    pub seconds: Histogram,
    pub rows: Histogram,
}

impl Default for StepperCounts {
    fn default() -> StepperCounts {
        StepperCounts {
            seconds: Histogram::new(STEP),
            rows: Histogram::new(ROWS),
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Counts {
    /// Sessions the door let in.
    pub opened: u64,
    /// Sessions it did not, by the door's reason for it, in a word.
    pub refused: BTreeMap<&'static str, u64>,
    /// Sessions that are over, by how: "finished", "failed", or the word whoever aborted one gave for it.
    pub closed: BTreeMap<String, u64>,
    /// Running sessions whose pages were taken for an older one, to be computed again.
    pub preemptions: u64,
    /// By the name of a stream the client reads.
    pub streams: BTreeMap<String, StreamCounts>,
    /// By stepper, in the order they were registered.
    pub steppers: Vec<StepperCounts>,
}

impl Counts {
    pub fn refused(&mut self, why: &'static str) {
        *self.refused.entry(why).or_default() += 1;
    }

    pub fn closed(&mut self, how: &str) {
        match self.closed.get_mut(how) {
            Some(n) => *n += 1,
            None => {
                self.closed.insert(how.to_string(), 1);
            }
        }
    }

    pub fn stream(&mut self, name: &str) -> &mut StreamCounts {
        if !self.streams.contains_key(name) {
            self.streams
                .insert(name.to_string(), StreamCounts::default());
        }
        self.streams.get_mut(name).unwrap()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_histogram_counts_a_value_under_the_first_bound_it_does_not_pass() {
        let mut h = Histogram::new(LATENESS);
        for v in [0.0, 0.004, 0.005, 0.0051, 3.0] {
            h.observe(v);
        }
        // On time; under 5 ms twice (a bound is its own bucket's); under 10 ms; over them all.
        assert_eq!(h.counts[..3], [1, 2, 1]);
        assert_eq!(h.counts[LATENESS.len()], 1);
        assert_eq!(h.count(), 5);
        assert!((h.sum - 3.0141).abs() < 1e-9);
    }

    #[test]
    fn an_element_is_late_when_it_is_handed_over_after_its_time() {
        let mut s = StreamCounts::default();
        s.handed(1_000, None, Some(400)); // no clock: counted, and nothing to be late for
        s.handed(1_000, Some(1_000), None); // on the stroke is on time
        s.handed(1_000, Some(2_000), None);
        s.handed(31_000_000, Some(1_000_000), None); // 30 ms after
        assert_eq!((s.positions, s.late), (4, 1));
        assert_eq!(s.lateness.count(), 3);
        assert_eq!(s.lateness.counts[0], 2);
        assert_eq!(s.lateness.counts[4], 1, "between 20 and 40 ms");
        assert_eq!(s.first.count(), 1);
    }
}
