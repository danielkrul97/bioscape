//! GPU compute scaffolding for batch brain forward + the wider per-tick
//! pipeline (sensor gather, motor, brownian, predate, step, hebbian, …).
//!
//! Gated behind the `gpu` feature flag so machines without the wgpu stack
//! get a slim build.
//!
//! Each subsystem here owns a wgpu pipeline, persistent storage buffers
//! sized to `capacity` cells, and a per-call `compute` / `dispatch_*`
//! entrypoint. The full-GPU path (`CellsGpu`) keeps state resident on the
//! device across ticks; the legacy upload/readback path (`forward_batch`,
//! etc.) is kept for tests and partial-GPU configurations.

mod bind_cache;
mod brain;
mod brownian;
mod cells;
mod collision;
mod context;
mod cppn;
mod eat_food;
mod excitability;
mod field;
mod food_spawn;
mod hebbian;
mod izhikevich;
mod motor;
mod populate_inputs;
mod predate;
mod profiler;
mod row_mirror;
mod scratch;
mod sensor_gather;
mod spatial_hash;
mod stats;
mod stdp;
mod step;
mod synaptic_scale;

#[cfg(test)]
mod field_tests;
#[cfg(test)]
mod plasticity_tests;
#[cfg(test)]
mod populate_tests;
#[cfg(test)]
mod predate_tests;
#[cfg(test)]
mod state_sync_tests;
#[cfg(test)]
mod tests;

#[cfg(test)]
mod pipeline_collision_tests;
#[cfg(test)]
mod pipeline_trophic_tests;
#[cfg(test)]
mod seam_tests;

pub use bind_cache::*;
pub use brain::*;
pub use brownian::*;
pub use cells::*;
pub use collision::*;
pub use context::*;
pub use cppn::*;
pub use eat_food::*;
pub use excitability::*;
pub use field::*;
pub use food_spawn::*;
pub use hebbian::*;
pub use izhikevich::*;
pub use motor::*;
pub use populate_inputs::*;
pub use predate::*;
pub use profiler::*;
pub use row_mirror::*;
pub use scratch::*;
pub use sensor_gather::*;
pub use spatial_hash::*;
pub use stats::*;
pub use stdp::*;
pub use step::*;
pub use synaptic_scale::*;
