//! Streams: bounded, position-stamped channels between nodes of a pipeline.
//!
//! A stream carries elements that cover a range of positions (tokens, audio
//! samples, frames).  The producer may run ahead of the slowest consumer by
//! at most `buffer` positions; that is the only flow control.  Truncation
//! drops everything from a position on, so a consumer that changes its mind
//! (barge-in, rejected speculation) needs no special machinery.
//!
//! A stream closes when nothing more comes, and what is pushed after that
//! opens it again: a turn of a conversation is a stretch of a stream from
//! where it opened to where it closed.  Where it closed is kept, each time,
//! so that a reader behind the writer still ends its stretch there.
//!
//! A stream with a clock tells time: position `p` is due at `start + p /
//! rate`.  The scheduler reads its deadlines from that time, less the
//! clock's lead, and orders by them.

use std::collections::VecDeque;

use crate::page::{ClassId, PageId};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Clock {
    /// Wall clock of position 0, nanoseconds.
    pub start_ns: u64,
    /// Positions per second consumed by the sink.
    pub rate: f64,
    /// How long before its time a position should be ready: the scheduler's margin.
    pub lead_ns: u64,
}

impl Clock {
    /// Wall clock at which position `pos` is due.
    pub fn time_ns(&self, pos: u64) -> u64 {
        self.start_ns + (pos as f64 / self.rate * 1e9) as u64
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Payload {
    Tokens(Vec<i32>),
    Pages { class: ClassId, pages: Vec<PageId> },
    Bytes(Vec<u8>),
}

#[derive(Clone, Debug)]
pub struct Element {
    pub pos: u64,
    pub len: u64,
    pub payload: Payload,
    /// What its writer made of an element that came beside its window, not of positions of its stride: no
    /// clock dates it.  A node that keeps a window of elements counts only the others (`sliding_elements`).
    pub beside: bool,
}

impl Element {
    pub fn end(&self) -> u64 {
        self.pos + self.len
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Full;

pub struct Stream {
    buf: VecDeque<Element>,
    /// Next position the producer writes.
    head: u64,
    buffer: u64,
    /// Per consumer: next position it needs.
    cursors: Vec<u64>,
    /// Per consumer: how far behind its cursor elements stay buffered (its lookback).
    keeps: Vec<u64>,
    /// Per consumer: done reading; it no longer holds anything back.
    released: Vec<bool>,
    /// Where the stream closed, each time it did, in order: the stretches it came in end there.  It is
    /// closed now when the last is its head.
    ends: Vec<u64>,
    /// It has ended: it is closed, and nothing opens it again.
    over: bool,
    pub clock: Option<Clock>,
}

impl Stream {
    pub fn new(buffer: u64, consumers: usize, clock: Option<Clock>) -> Stream {
        assert!(buffer > 0 && consumers > 0);
        Stream {
            buf: VecDeque::new(),
            head: 0,
            buffer,
            cursors: vec![0; consumers],
            keeps: vec![0; consumers],
            released: vec![false; consumers],
            ends: Vec::new(),
            over: false,
            clock,
        }
    }

    pub fn head(&self) -> u64 {
        self.head
    }

    /// Position of the slowest consumer.
    /// The slowest reader's position, among those still reading.
    pub fn tail(&self) -> u64 {
        self.cursors
            .iter()
            .zip(&self.released)
            .filter(|(_, r)| !**r)
            .map(|(c, _)| *c)
            .min()
            .unwrap_or(self.head)
    }

    pub fn consumers(&self) -> usize {
        self.cursors.len()
    }

    /// Positions the producer may still push.
    pub fn credit(&self) -> u64 {
        self.buffer - (self.head - self.tail())
    }

    /// Positions behind what is there.  On a stream that closed they open it again, a new stretch; on one that
    /// has ended there is no room for them.
    pub fn push(&mut self, payload: Payload, len: u64) -> Result<u64, Full> {
        self.push_element(payload, len, false)
    }

    /// An element made of what came beside its writer's window (`Element::beside`).
    pub fn push_beside(&mut self, payload: Payload, len: u64) -> Result<u64, Full> {
        self.push_element(payload, len, true)
    }

    fn push_element(&mut self, payload: Payload, len: u64, beside: bool) -> Result<u64, Full> {
        if self.over || len > self.credit() {
            return Err(Full);
        }
        let pos = self.head;
        self.buf.push_back(Element {
            pos,
            len,
            payload,
            beside,
        });
        self.head += len;
        Ok(pos)
    }

    /// Nothing more comes, until something does: the stretch ends at the stream's head.
    pub fn close(&mut self) {
        if self.closed().is_none() {
            self.ends.push(self.head);
        }
    }

    /// Nothing more comes, ever: the stream has ended at its head.
    pub fn end(&mut self) {
        self.close();
        self.over = true;
    }

    /// Whether the stream has ended.
    pub fn ended(&self) -> bool {
        self.over
    }

    /// Where the stream closed, while it is closed: its head.
    pub fn closed(&self) -> Option<u64> {
        self.ends.last().copied().filter(|&e| e == self.head)
    }

    /// The stretches that have ended: the times the stream closed.
    pub fn stretches(&self) -> u32 {
        self.ends.len() as u32
    }

    /// Where the stream closed for the `i`-th time, if it has: the end of its `i`-th stretch.
    pub fn stretch_end(&self, i: u32) -> Option<u64> {
        self.ends.get(i as usize).copied()
    }

    /// The stretches that have ended at or before `pos`, one that ended at the head of a closed stream aside:
    /// those a reader at `pos` has read to the end.
    pub fn stretches_by(&self, pos: u64) -> u32 {
        let through = |&&e: &&u64| e < pos || (e == pos && e < self.head);
        self.ends.iter().filter(through).count() as u32
    }

    pub fn cursor(&self, consumer: usize) -> u64 {
        self.cursors[consumer]
    }

    /// Positions produced but not yet consumed by `consumer`.
    pub fn pending(&self, consumer: usize) -> u64 {
        self.head - self.cursors[consumer]
    }

    /// Whether `consumer` has seen everything and the stream is closed.
    pub fn drained(&self, consumer: usize) -> bool {
        self.closed() == Some(self.cursors[consumer])
    }

    /// Elements that end after the consumer's cursor, oldest first.
    pub fn read(&self, consumer: usize) -> impl Iterator<Item = &Element> {
        let cursor = self.cursors[consumer];
        self.buf.iter().filter(move |e| e.end() > cursor)
    }

    /// Elements covering `[from, to)`; `from` may be behind the cursor as long
    /// as the elements are still buffered (lookback).
    pub fn range(&self, from: u64, to: u64) -> impl Iterator<Item = &Element> {
        self.buf
            .iter()
            .filter(move |e| e.end() > from && e.pos < to)
    }

    /// The last element there is, whoever has read it.
    pub fn newest(&self) -> Option<&Element> {
        self.buf.back()
    }

    /// Oldest buffered position (lookback limit).
    pub fn oldest(&self) -> u64 {
        self.buf.front().map_or(self.head, |e| e.pos)
    }

    /// Move a consumer forward.  Elements now behind every cursor and older
    /// than `keep` positions are dropped and returned so their pages can be
    /// freed.
    pub fn advance(&mut self, consumer: usize, to: u64, keep: u64) -> Vec<Element> {
        assert!(to <= self.head && to >= self.cursors[consumer]);
        self.cursors[consumer] = to;
        self.keeps[consumer] = keep;
        self.drop_behind()
    }

    /// A consumer reads again from `from`, if it had read past it: what the stream still holds of it.
    pub fn reread(&mut self, consumer: usize, from: u64) {
        self.cursors[consumer] = self.cursors[consumer].min(from);
    }

    /// A consumer that is done: it reads nothing more and holds nothing back.
    pub fn release(&mut self, consumer: usize) -> Vec<Element> {
        self.released[consumer] = true;
        self.drop_behind()
    }

    /// Drop what no reader will look at again: every reader's lookback holds, not just the one that moved.
    fn drop_behind(&mut self) -> Vec<Element> {
        let limit = self
            .cursors
            .iter()
            .zip(&self.keeps)
            .zip(&self.released)
            .filter(|(_, r)| !**r)
            .map(|((c, k), _)| c.saturating_sub(*k))
            .min()
            .unwrap_or(self.head);
        let mut dropped = Vec::new();
        while let Some(e) = self.buf.front() {
            if e.end() > limit {
                break;
            }
            dropped.push(self.buf.pop_front().unwrap());
        }
        dropped
    }

    /// Drop everything from `pos` on.  An element straddling `pos` is dropped
    /// whole and the stream rewinds to its start.  Returns the dropped
    /// elements.
    pub fn truncate(&mut self, pos: u64) -> Vec<Element> {
        let mut dropped = Vec::new();
        while let Some(e) = self.buf.back() {
            if e.end() <= pos {
                break;
            }
            dropped.push(self.buf.pop_back().unwrap());
        }
        self.head = dropped
            .last()
            .map_or(self.head.min(pos), |e| e.pos.min(pos));
        // What closed at or after the cut closed something that is no longer there.
        let head = self.head;
        self.ends.retain(|&e| e < head);
        self.over = false;
        for c in &mut self.cursors {
            *c = (*c).min(self.head);
        }
        dropped.reverse();
        dropped
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tokens(v: &[i32]) -> Payload {
        Payload::Tokens(v.to_vec())
    }

    #[test]
    fn buffer_bounds_the_producer() {
        let mut s = Stream::new(4, 1, None);
        assert_eq!(s.push(tokens(&[1, 2, 3]), 3), Ok(0));
        assert_eq!(s.credit(), 1);
        assert_eq!(s.push(tokens(&[4, 5]), 2), Err(Full));
        assert_eq!(s.push(tokens(&[4]), 1), Ok(3));
        assert_eq!(s.credit(), 0);
        s.advance(0, 2, 0);
        assert_eq!(s.credit(), 2);
    }

    #[test]
    fn slowest_consumer_governs_credit_and_retention() {
        let mut s = Stream::new(10, 2, None);
        s.push(tokens(&[1]), 1).unwrap();
        s.push(tokens(&[2]), 1).unwrap();
        assert!(s.advance(0, 2, 0).is_empty());
        assert_eq!(s.credit(), 8);
        assert_eq!(s.read(1).count(), 2);
        let dropped = s.advance(1, 1, 0);
        assert_eq!(dropped.len(), 1);
        assert_eq!(dropped[0].pos, 0);
        assert_eq!(s.credit(), 9);
    }

    #[test]
    fn a_released_consumer_holds_nothing_back() {
        let mut s = Stream::new(4, 2, None);
        for i in 0..4 {
            s.push(Payload::Tokens(vec![i]), 1).unwrap();
        }
        assert_eq!(s.credit(), 0);
        s.advance(1, 4, 0);
        assert_eq!(s.credit(), 0, "consumer 0 still reads");
        let dropped = s.release(0);
        assert_eq!(dropped.len(), 4);
        assert_eq!(s.credit(), 4);
    }

    #[test]
    fn one_consumers_lookback_survives_another_advancing_without() {
        let mut s = Stream::new(16, 2, None);
        for i in 0..4 {
            s.push(Payload::Tokens(vec![i]), 1).unwrap();
        }
        s.advance(0, 3, 2);
        let dropped = s.advance(1, 4, 0);
        assert_eq!(dropped.len(), 1);
        assert_eq!(s.oldest(), 1);
        assert_eq!(s.range(1, 3).count(), 2);
    }

    #[test]
    fn lookback_keeps_consumed_elements() {
        let mut s = Stream::new(100, 1, None);
        for i in 0..5 {
            s.push(tokens(&[i]), 1).unwrap();
        }
        let dropped = s.advance(0, 5, 2);
        assert_eq!(dropped.len(), 3);
        assert_eq!(s.oldest(), 3);
        let got: Vec<u64> = s.range(3, 5).map(|e| e.pos).collect();
        assert_eq!(got, vec![3, 4]);
    }

    #[test]
    fn truncate_rewinds_to_element_boundary() {
        let mut s = Stream::new(100, 2, None);
        s.push(tokens(&[1, 2]), 2).unwrap();
        s.push(tokens(&[3, 4]), 2).unwrap();
        s.push(tokens(&[5]), 1).unwrap();
        s.advance(0, 5, 0);
        s.close();
        let dropped = s.truncate(3);
        assert_eq!(
            dropped.iter().map(|e| e.pos).collect::<Vec<_>>(),
            vec![2, 4]
        );
        assert_eq!(s.head(), 2);
        assert_eq!(s.cursor(0), 2);
        assert_eq!(s.cursor(1), 0);
        assert_eq!(s.closed(), None);
        assert_eq!(s.push(tokens(&[9]), 1), Ok(2));
    }

    #[test]
    fn truncate_behind_released_elements_rewinds_logically() {
        let mut s = Stream::new(8, 1, None);
        for i in 0..4 {
            s.push(tokens(&[i]), 1).unwrap();
        }
        // Consumer released positions 0 and 1; only 2 and 3 are buffered.
        s.advance(0, 2, 0);
        let dropped = s.truncate(1);
        assert_eq!(
            dropped.iter().map(|e| e.pos).collect::<Vec<_>>(),
            vec![2, 3]
        );
        assert_eq!(s.head(), 1);
        assert_eq!(s.cursor(0), 1);
    }

    #[test]
    fn truncate_past_head_is_a_noop() {
        let mut s = Stream::new(8, 1, None);
        s.push(tokens(&[1]), 1).unwrap();
        assert!(s.truncate(5).is_empty());
        assert_eq!(s.head(), 1);
    }

    #[test]
    fn a_closed_stream_reports_drained() {
        let mut s = Stream::new(8, 1, None);
        s.push(tokens(&[1]), 1).unwrap();
        s.close();
        assert_eq!(s.closed(), Some(1));
        assert!(!s.drained(0));
        s.advance(0, 1, 0);
        assert!(s.drained(0));
    }

    #[test]
    fn a_push_opens_a_closed_stream_again_and_where_it_closed_is_kept() {
        let mut s = Stream::new(8, 1, None);
        s.push(tokens(&[1, 2]), 2).unwrap();
        s.close();
        s.close();
        assert_eq!(
            (s.stretch_end(0), s.stretch_end(1)),
            (Some(2), None),
            "closed once, however often it is said"
        );
        assert_eq!(s.push(tokens(&[3]), 1), Ok(2));
        assert_eq!(s.closed(), None, "open again");
        assert_eq!(
            s.stretch_end(0),
            Some(2),
            "a reader behind still ends its stretch there"
        );
        s.close();
        assert_eq!((s.stretch_end(1), s.closed()), (Some(3), Some(3)));
        // A reader at 2 has read the first stretch through; one at 3 has not read the second through
        // until it takes the step that ends it.
        assert_eq!(
            (s.stretches_by(1), s.stretches_by(2), s.stretches_by(3)),
            (0, 1, 1)
        );
    }

    #[test]
    fn truncation_forgets_where_the_stream_closed_after_the_cut() {
        let mut s = Stream::new(8, 1, None);
        s.push(tokens(&[1, 2]), 2).unwrap();
        s.close();
        s.push(tokens(&[3]), 1).unwrap();
        s.push(tokens(&[4]), 1).unwrap();
        s.close();
        s.truncate(3);
        assert_eq!(
            (s.stretch_end(0), s.stretch_end(1), s.closed()),
            (Some(2), None, None)
        );
    }

    #[test]
    fn a_clock_tells_time() {
        let c = Clock {
            start_ns: 1_000_000_000,
            rate: 24_000.0,
            lead_ns: 10_000_000,
        };
        assert_eq!(c.time_ns(0), 1_000_000_000);
        assert_eq!(c.time_ns(24_000), 2_000_000_000);
    }
}
