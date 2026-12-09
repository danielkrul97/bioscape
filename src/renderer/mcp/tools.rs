//! Main-thread side: drains the listener's inbox once per frame, runs each
//! tool against the ECS, and resolves replies that had to wait for a later
//! frame (generation waits, screenshots, rebuilds).

use bevy::diagnostic::DiagnosticsStore;
use bevy::ecs::system::SystemParam;
use bevy::prelude::*;
use bioscape::mcp::{find_tool, ToolResult};
use bioscape::sim::summary::clock_value;
use serde_json::{json, Value};
use std::time::Instant;

use super::super::components::{StatsRoot, WorldMapOverlay};
use super::super::gizmos::ShowVibration;
use super::super::inspector::SelectedCell;
use super::super::resources::{
    CameraFollow, Clock, GenHistory, OrbitCamera, SimRng, SimWorld, UiRequests,
};
use super::super::sim_config::SimConfig;
use super::super::systems::ShowWhiskers;
use super::super::visual::ShowFood;
use super::super::visual::theme::VisualTheme;
use super::args::unknown_keys;
use super::{
    control, edit, observe, view, Deferred, McpServer, McpStatus, PendingReplies, PendingReply,
};

#[derive(SystemParam)]
pub(super) struct SimAccess<'w> {
    pub world: ResMut<'w, SimWorld>,
    pub rng: ResMut<'w, SimRng>,
    pub vtime: ResMut<'w, Time<Virtual>>,
    pub clock: ResMut<'w, Clock>,
    pub config: ResMut<'w, SimConfig>,
    pub history: ResMut<'w, GenHistory>,
    pub requests: ResMut<'w, UiRequests>,
}

#[derive(SystemParam)]
pub(super) struct ViewAccess<'w, 's> {
    pub orbit: ResMut<'w, OrbitCamera>,
    pub lens: Query<'w, 's, &'static mut Projection, With<Camera3d>>,
    pub follow: ResMut<'w, CameraFollow>,
    pub selected: ResMut<'w, SelectedCell>,
    pub theme: ResMut<'w, VisualTheme>,
    pub vibration: ResMut<'w, ShowVibration>,
    pub whiskers: ResMut<'w, ShowWhiskers>,
    pub food: ResMut<'w, ShowFood>,
    pub stats_root: Query<'w, 's, &'static mut Node, With<StatsRoot>>,
    pub map_overlay: Query<'w, 's, &'static mut Visibility, With<WorldMapOverlay>>,
    pub diagnostics: Res<'w, DiagnosticsStore>,
}

/// Everything a tool may touch. Each system parameter keeps its own
/// lifetimes; mutable references are invariant, so sharing one would not
/// compile.
pub(super) struct Ctx<'a, 'w1, 'w2, 's2, 'w3, 's3> {
    pub sim: &'a mut SimAccess<'w1>,
    pub view: &'a mut ViewAccess<'w2, 's2>,
    pub commands: &'a mut Commands<'w3, 's3>,
    pub status: &'a McpStatus,
    pub pending: usize,
}

pub(super) enum Outcome {
    Done(ToolResult),
    Deferred(Deferred),
}

impl From<ToolResult> for Outcome {
    fn from(result: ToolResult) -> Self {
        Outcome::Done(result)
    }
}

impl From<Result<Value, String>> for Outcome {
    fn from(result: Result<Value, String>) -> Self {
        match result {
            Ok(v) => Outcome::Done(ToolResult::json(&v)),
            Err(e) => Outcome::Done(ToolResult::error(e)),
        }
    }
}

pub(super) fn execute(name: &str, args: &Value, ctx: &mut Ctx) -> Outcome {
    let Some(def) = find_tool(name) else {
        return ToolResult::error(format!("unknown tool `{name}`")).into();
    };
    let unknown = unknown_keys(args, &def.input_schema);
    if !unknown.is_empty() {
        return ToolResult::error(format!(
            "`{name}` does not take {}; see its schema",
            unknown.join(", ")
        ))
        .into();
    }
    observe::handle(name, args, ctx)
        .or_else(|| control::handle(name, args, ctx))
        .or_else(|| edit::handle(name, args, ctx))
        .or_else(|| view::handle(name, args, ctx))
        .unwrap_or_else(|| {
            ToolResult::error(format!("tool `{name}` is listed but not implemented")).into()
        })
}

/// At most this many calls per frame, so a chatty client cannot starve
/// rendering.
const CALLS_PER_FRAME: usize = 64;

pub(super) fn mcp_dispatch(
    server: Res<McpServer>,
    mut status: ResMut<McpStatus>,
    mut pending: ResMut<PendingReplies>,
    mut sim: SimAccess,
    mut view: ViewAccess,
    mut commands: Commands,
) {
    let Some(inbox) = server.inbox.as_ref() else {
        return;
    };
    for _ in 0..CALLS_PER_FRAME {
        let incoming = {
            let Ok(rx) = inbox.lock() else {
                return;
            };
            match rx.try_recv() {
                Ok(incoming) => incoming,
                Err(_) => return,
            }
        };
        status.calls += 1;
        let pending_count = pending.0.len();
        let outcome = {
            let mut ctx = Ctx {
                sim: &mut sim,
                view: &mut view,
                commands: &mut commands,
                status: &status,
                pending: pending_count,
            };
            execute(&incoming.name, &incoming.arguments, &mut ctx)
        };
        match outcome {
            Outcome::Done(result) => {
                let _ = incoming.reply.send(result);
            }
            Outcome::Deferred(deferred) => pending.0.push(PendingReply {
                reply: incoming.reply,
                deferred,
            }),
        }
    }
}

pub(super) fn mcp_resolve_pending(
    mut pending: ResMut<PendingReplies>,
    sim_world: Res<SimWorld>,
    vtime: Res<Time<Virtual>>,
    requests: Res<UiRequests>,
) {
    if pending.0.is_empty() {
        return;
    }
    let now = Instant::now();
    let world = &sim_world.0;
    let mut still_waiting = Vec::with_capacity(pending.0.len());
    for item in pending.0.drain(..) {
        let result = match &item.deferred {
            Deferred::WaitGeneration {
                target,
                deadline,
                started,
                resumed,
            } => {
                let reached = world.clock.generation >= *target;
                if reached || now >= *deadline {
                    Some(ToolResult::json(&json!({
                        "reached": reached,
                        "target_generation": target,
                        "clock": clock_value(world),
                        "cells": world.cells.len(),
                        "elapsed_s": bioscape::sim::summary::round(started.elapsed().as_secs_f64()),
                        "paused": vtime.is_paused(),
                        "resumed_by_call": resumed,
                        "note": if reached { "target reached" } else { "timeout; the sim keeps running, call again" },
                    })))
                } else {
                    None
                }
            }
            Deferred::Screenshot {
                rx,
                path,
                inline,
                deadline,
            } => {
                let received = rx.lock().ok().and_then(|rx| rx.try_recv().ok());
                match received {
                    Some(Ok(png)) => {
                        let mut result = ToolResult::json(&json!({
                            "path": path.display().to_string(),
                            "bytes": png.len(),
                            "clock": clock_value(world),
                        }));
                        if *inline {
                            result = result.with_image_png(&observe::inline_png(&png));
                        }
                        Some(result)
                    }
                    Some(Err(e)) => Some(ToolResult::error(format!("screenshot failed: {e}"))),
                    None if now >= *deadline => Some(ToolResult::error(
                        "screenshot timed out (no frame captured within 10 s)",
                    )),
                    None => None,
                }
            }
            Deferred::Restart {
                ticket,
                deadline,
                label,
            } => {
                if requests.restart_done >= *ticket {
                    Some(match &requests.last_restart_error {
                        Some(e) => ToolResult::error(format!("{label} failed: {e}")),
                        None => ToolResult::json(&json!({
                            "ok": true,
                            "action": label,
                            "clock": clock_value(world),
                            "cells": world.cells.len(),
                            "food": world.foods.len(),
                        })),
                    })
                } else if now >= *deadline {
                    Some(ToolResult::error(format!(
                        "{label} did not complete within 120 s"
                    )))
                } else {
                    None
                }
            }
            Deferred::Maze { ticket, deadline } => {
                if requests.maze_done >= *ticket {
                    Some(ToolResult::json(&json!({
                        "ok": true,
                        "maze": bioscape::sim::summary::events_summary(world, 0)["maze"],
                    })))
                } else if now >= *deadline {
                    Some(ToolResult::error("set_maze did not complete within 60 s"))
                } else {
                    None
                }
            }
        };
        match result {
            Some(result) => {
                let _ = item.reply.send(result);
            }
            None => still_waiting.push(item),
        }
    }
    pending.0 = still_waiting;
}
