use bevy::diagnostic::{
    Diagnostic, Diagnostics, DiagnosticsStore, FrameTimeDiagnosticsPlugin, RegisterDiagnostic,
};
use bevy::prelude::*;
use std::time::Instant;

use super::components::{EpochEnded, GenerationEnded};
use super::config::*;
use super::resources::{Clock, SimWorld, TickCounter};

pub(super) fn tick_start(mut counter: ResMut<TickCounter>) {
    counter.tick_start = Some(Instant::now());
}

pub(super) fn tick_end(
    mut counter: ResMut<TickCounter>,
    mut fixed: ResMut<Time<Fixed>>,
    virtual_time: Res<Time<Virtual>>,
) {
    if let Some(t0) = counter.tick_start.take() {
        counter.sim_ms_this_frame += t0.elapsed().as_secs_f64() * 1000.0;
    }
    counter.ticks_this_frame += 1;
    // Bevy's fixed loop keeps running while overstep ≥ period; a tick slower
    // than the period would otherwise stack up to max_delta / period ticks
    // per frame (and `relative_speed` multiplies that). Spend at most the
    // frame budget, then drop the remaining overstep.
    if counter.sim_ms_this_frame >= SIM_BUDGET_MS_PER_FRAME {
        let overstep = fixed.overstep();
        fixed.discard_overstep(overstep);
    } else if virtual_time.relative_speed() <= 1.0 && fixed.overstep() >= fixed.timestep() {
        // A catch-up tick makes this frame long, which owes the next frames
        // another one: a single hiccup locks into 30 ms / 3 ms frames. Skip it
        // and keep half a period, so vsync jitter neither drops nor adds ticks.
        let excess = fixed.overstep() - fixed.timestep() / 2;
        fixed.discard_overstep(excess);
    }
}

/// Frames per second over the diagnostic history (~2 s). Bevy's smoothed FPS
/// is effectively the last frame's `1 / dt` at 60 Hz.
pub(super) fn average_fps(store: &DiagnosticsStore) -> f64 {
    store
        .get(&FrameTimeDiagnosticsPlugin::FRAME_TIME)
        .and_then(|d| d.average())
        .filter(|ms| *ms > 0.0)
        .map_or(0.0, |ms| 1000.0 / ms)
}

/// Run condition for the per-frame visual mirror of `world.cells`: true when
/// the sim advanced or its population changed (god-mode spawn, restart) since
/// the last frame it fired, so paused frames skip the copy and the
/// transform / visibility writes that would dirty every entity.
pub(super) fn sim_view_stale(
    sim_world: Res<SimWorld>,
    mut last: Local<Option<(u64, usize)>>,
) -> bool {
    let now = (sim_world.0.clock.tick, sim_world.0.cells.len());
    if *last == Some(now) {
        return false;
    }
    *last = Some(now);
    true
}

pub(super) fn advance_clock(
    mut clock: ResMut<Clock>,
    mut generation_ended: MessageWriter<GenerationEnded>,
    mut epoch_ended: MessageWriter<EpochEnded>,
) {
    let transitions = clock.0.advance();
    if let Some(generation) = transitions.generation_ended {
        generation_ended.write(GenerationEnded { generation });
    }
    if let Some(epoch) = transitions.epoch_ended {
        epoch_ended.write(EpochEnded { epoch });
    }
}

pub(super) fn report_frame_diagnostics(
    mut counter: ResMut<TickCounter>,
    diag_store: Res<DiagnosticsStore>,
    mut diag: Diagnostics,
) {
    let ticks = counter.ticks_this_frame;
    let sim_ms = counter.sim_ms_this_frame;
    counter.ticks_this_frame = 0;
    counter.sim_ms_this_frame = 0.0;
    diag.add_measurement(&DIAG_TICKS_PER_FRAME, || ticks as f64);
    let frame_ms = diag_store
        .get(&FrameTimeDiagnosticsPlugin::FRAME_TIME)
        .and_then(|d| d.value())
        .unwrap_or(0.0);
    if frame_ms > 0.0 {
        diag.add_measurement(&DIAG_RENDER_OVERHEAD, || (frame_ms - sim_ms).max(0.0));
    }
}

pub(super) fn register_diagnostics(app: &mut App) {
    app.register_diagnostic(Diagnostic::new(DIAG_CELL_COUNT).with_suffix(" cells"))
        .register_diagnostic(Diagnostic::new(DIAG_FOOD_COUNT).with_suffix(" food"))
        .register_diagnostic(Diagnostic::new(DIAG_BRAIN_ACT).with_suffix(" ms"))
        .register_diagnostic(Diagnostic::new(DIAG_BRAIN_GPU_RT).with_suffix(" ms"))
        .register_diagnostic(Diagnostic::new(DIAG_BROWNIAN).with_suffix(" ms"))
        .register_diagnostic(Diagnostic::new(DIAG_BROWNIAN_GPU_RT).with_suffix(" ms"))
        .register_diagnostic(Diagnostic::new(DIAG_COLLISIONS).with_suffix(" ms"))
        .register_diagnostic(Diagnostic::new(DIAG_PREDATION).with_suffix(" ms"))
        .register_diagnostic(Diagnostic::new(DIAG_EAT_FOOD).with_suffix(" ms"))
        .register_diagnostic(Diagnostic::new(DIAG_SMELL).with_suffix(" ms"))
        .register_diagnostic(Diagnostic::new(DIAG_PHEROMONE).with_suffix(" ms"))
        .register_diagnostic(Diagnostic::new(DIAG_VIBRATION).with_suffix(" ms"))
        .register_diagnostic(Diagnostic::new(DIAG_GRID_REBUILD).with_suffix(" ms"))
        .register_diagnostic(Diagnostic::new(DIAG_SYNC_TRANSFORMS).with_suffix(" ms"))
        .register_diagnostic(Diagnostic::new(DIAG_TICKS_PER_FRAME).with_suffix(" ticks"))
        .register_diagnostic(Diagnostic::new(DIAG_RENDER_OVERHEAD).with_suffix(" ms"));
}
