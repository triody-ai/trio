//! cesium-core: the data structures of the cesium inference engine.
//!
//! Four things and nothing else:
//! - `page`:   memory is pages in one arena per device
//! - `stream`: data flow is bounded, position-stamped channels
//! - `pipeline`:   a session is a graph of steppers joined by streams
//! - `sched`:  per-device scheduling of steps under deadlines and a cost model
//!
//! No device code lives here.  Execution happens in Python on top of these.
//!
//! Beside them, what the scheduler learns (`cost`: what a step takes) and what it tells (`count`: what it
//! has seen, for whoever watches from outside).

pub mod cost;
pub mod count;
pub mod page;
pub mod pipeline;
pub mod sched;
pub mod stream;

#[cfg(feature = "python")]
mod py;
