//! cesium-core: the data structures of the cesium inference engine.
//!
//! Four things and nothing else:
//! - `page`:   memory is pages in one arena per device
//! - `stream`: data flow is bounded, position-stamped channels
//! - `pipeline`:   a session is a graph of steppers joined by streams
//! - `sched`:  per-device scheduling of steps under deadlines and a cost model
//!
//! No device code lives here.  Execution happens in Python on top of these.

pub mod cost;
pub mod page;
pub mod pipeline;
pub mod sched;
pub mod stream;

#[cfg(feature = "python")]
mod py;
