//! Time, parameters, configuration, rebuilds and persistence.

use bevy::prelude::*;
use bioscape::mcp::ToolResult;
use bioscape::sim::summary::{clock_value, parse_shock_kind, shock_event_value};
use bioscape::{MazeDifficulty, ShockEvent, TICKS_PER_GENERATION};
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use super::super::resources::{MazeRequest, RestartRequest};
use super::super::sim_config::{SimConfig, CONFIG_FILENAME};
use super::super::systems::finish_generation;
use super::args::{
    bool_or, center_xy, f32_or, f32_req, obj_opt, obj_req, str_opt, str_req, u64_opt, usize_or,
};
use super::params;
use super::tools::{Ctx, Outcome};
use super::Deferred;

#[cfg(test)]
pub(super) const NAMES: &[&str] = &[
    "pause",
    "resume",
    "set_speed",
    "step",
    "wait_for_generation",
    "set_params",
    "set_config",
    "restart",
    "set_maze",
    "trigger_shock",
    "save_checkpoint",
    "load_checkpoint",
];

pub(super) fn handle(name: &str, args: &Value, ctx: &mut Ctx) -> Option<Outcome> {
    Some(match name {
        "pause" => {
            ctx.sim.vtime.pause();
            Ok(json!({"paused": true, "clock": clock_value(&ctx.sim.world.0)})).into()
        }
        "resume" => {
            ctx.sim.vtime.unpause();
            Ok(json!({"paused": false, "speed": ctx.sim.vtime.relative_speed()})).into()
        }
        "set_speed" => set_speed(args, ctx).into(),
        "step" => step(args, ctx).into(),
        "wait_for_generation" => wait_for_generation(args, ctx),
        "set_params" => set_params(args, ctx).into(),
        "set_config" => set_config(args, ctx).into(),
        "restart" => restart(args, ctx),
        "set_maze" => set_maze(args, ctx),
        "trigger_shock" => trigger_shock(args, ctx).into(),
        "save_checkpoint" => save_checkpoint(args, ctx).into(),
        "load_checkpoint" => load_checkpoint(args, ctx),
        _ => return None,
    })
}

pub(super) const SPEED_MIN: f32 = 0.0625;
pub(super) const SPEED_MAX: f32 = 1000.0;
pub(super) const STEP_MAX_TICKS: usize = TICKS_PER_GENERATION as usize;
pub(super) const WAIT_DEFAULT_S: f64 = 60.0;
pub(super) const WAIT_MAX_S: f64 = 600.0;

fn set_speed(args: &Value, ctx: &mut Ctx) -> Result<Value, String> {
    let requested = f32_req(args, "multiplier")?;
    let speed = requested.clamp(SPEED_MIN, SPEED_MAX);
    ctx.sim.vtime.set_relative_speed(speed);
    ctx.sim.vtime.unpause();
    Ok(json!({"speed": speed, "paused": false, "requested": requested}))
}

fn step(args: &Value, ctx: &mut Ctx) -> Result<Value, String> {
    let ticks = usize_or(args, "ticks", 1)?;
    if ticks == 0 || ticks > STEP_MAX_TICKS {
        return Err(format!("`ticks` must be 1..={STEP_MAX_TICKS}"));
    }
    ctx.sim.vtime.pause();
    let started = Instant::now();
    let world = &mut ctx.sim.world.0;
    let rng = &mut ctx.sim.rng.0;
    let mut ended = Vec::new();
    // A tick submitted by the last FixedUpdate counts once it is drained.
    let mut advanced = 0usize;
    if world.has_pending_tick() {
        if let Some(g) = world.finish_pending_tick(rng) {
            finish_generation(world, &mut ctx.sim.history, g);
            ended.push(g);
        }
        advanced += 1;
    }
    while advanced < ticks {
        if let Some(g) = world.tick(rng) {
            finish_generation(world, &mut ctx.sim.history, g);
            ended.push(g);
        }
        advanced += 1;
    }
    ctx.sim.clock.0 = world.clock;
    Ok(json!({
        "ticks_advanced": advanced,
        "generations_ended": ended,
        "clock": clock_value(world),
        "cells": world.cells.len(),
        "elapsed_ms": bioscape::sim::summary::round(started.elapsed().as_secs_f64() * 1000.0),
        "paused": true,
    }))
}

fn wait_for_generation(args: &Value, ctx: &mut Ctx) -> Outcome {
    let parsed = (|| -> Result<(u64, Duration, bool), String> {
        let current = ctx.sim.world.0.clock.generation;
        let target = match u64_opt(args, "target_generation")? {
            Some(t) => t,
            None => current + u64_opt(args, "generations")?.unwrap_or(1).max(1),
        };
        let timeout = f32_or(args, "timeout_s", WAIT_DEFAULT_S as f32)? as f64;
        if timeout <= 0.0 {
            return Err("`timeout_s` must be positive".into());
        }
        let resume = bool_or(args, "resume", true)?;
        Ok((
            target,
            Duration::from_secs_f64(timeout.min(WAIT_MAX_S)),
            resume,
        ))
    })();
    let (target, timeout, resume) = match parsed {
        Ok(v) => v,
        Err(e) => return ToolResult::error(e).into(),
    };
    let world = &ctx.sim.world.0;
    if world.clock.generation >= target {
        return Ok(json!({
            "reached": true,
            "target_generation": target,
            "clock": clock_value(world),
            "cells": world.cells.len(),
            "elapsed_s": 0.0,
            "paused": ctx.sim.vtime.is_paused(),
            "resumed_by_call": false,
        }))
        .into();
    }
    let mut resumed = false;
    if ctx.sim.vtime.is_paused() {
        if !resume {
            return ToolResult::error(
                "simulation is paused and `resume` is false; it would never reach the target",
            )
            .into();
        }
        ctx.sim.vtime.unpause();
        resumed = true;
    }
    let now = Instant::now();
    Outcome::Deferred(Deferred::WaitGeneration {
        target,
        deadline: now + timeout,
        started: now,
        resumed,
    })
}

fn set_params(args: &Value, ctx: &mut Ctx) -> Result<Value, String> {
    let patch = obj_req(args, "params")?;
    if patch.is_empty() {
        return Err("`params` is empty".into());
    }
    // Validate every name first so a typo cannot half-apply the batch.
    for name in patch.keys() {
        if params::find(name).is_none() {
            return Err(format!("unknown parameter `{name}` (see get_params)"));
        }
    }
    let rng = &mut ctx.sim.rng.0;
    let world = &mut ctx.sim.world.0;
    world.finish_pending_tick(rng);
    let mut applied = Map::new();
    for (name, value) in patch {
        applied.insert(name.clone(), params::set_value(world, name, value)?);
    }
    Ok(json!({"applied": applied, "generation": world.clock.generation}))
}

/// Merge a JSON patch into the startup config through its serde form, so
/// validation and defaults stay those of `bioscape.json`.
pub(super) fn patch_config(
    config: &mut SimConfig,
    patch: &Map<String, Value>,
) -> Result<Value, String> {
    let mut current = serde_json::to_value(&*config).map_err(|e| e.to_string())?;
    let obj = current
        .as_object_mut()
        .ok_or_else(|| "config did not serialize to an object".to_string())?;
    for (key, value) in patch {
        if !obj.contains_key(key) {
            let known: Vec<&String> = obj.keys().collect();
            return Err(format!(
                "unknown config key `{key}`; known: {}",
                known
                    .iter()
                    .map(|k| k.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
        }
        if value.is_null() {
            obj.remove(key);
        } else {
            obj.insert(key.clone(), value.clone());
        }
    }
    let next: SimConfig =
        serde_json::from_value(current.clone()).map_err(|e| format!("invalid config: {e}"))?;
    if let Some(m) = next.maze.as_deref() {
        if MazeDifficulty::parse(m).is_none() {
            return Err(format!(
                "`maze` must be easy|medium|hard or null, got {m:?}"
            ));
        }
    }
    if let Some(g) = next.size_gate.as_deref() {
        if !params::SIZE_GATE_NAMES
            .iter()
            .any(|n| n.eq_ignore_ascii_case(g))
        {
            return Err(format!(
                "`size_gate` must be tissue|cell|symmetric, got {g:?}"
            ));
        }
    }
    if let Some(t) = next.theme.as_deref() {
        if super::super::visual::theme::VisualTheme::parse(t).is_none() {
            return Err(format!("`theme` must be dark|light, got {t:?}"));
        }
    }
    if !(0.0..=1.0).contains(&next.initial_izhikevich_frac) {
        return Err("`initial_izhikevich_frac` must be within 0..=1".into());
    }
    if next.initial_cells == Some(0) || next.max_population == Some(0) {
        return Err("`initial_cells` and `max_population` must be at least 1".into());
    }
    if next.mating_radius.is_some_and(|r| r <= 0.0) {
        return Err("`mating_radius` must be positive".into());
    }
    *config = next;
    serde_json::to_value(&*config).map_err(|e| e.to_string())
}

fn set_config(args: &Value, ctx: &mut Ctx) -> Result<Value, String> {
    let patch = obj_req(args, "config")?;
    let persist = bool_or(args, "persist", false)?;
    let merged = patch_config(&mut ctx.sim.config, patch)?;
    let mut written = None;
    if persist {
        let text = serde_json::to_string_pretty(&merged).map_err(|e| e.to_string())?;
        std::fs::write(CONFIG_FILENAME, text + "\n")
            .map_err(|e| format!("cannot write {CONFIG_FILENAME}: {e}"))?;
        written = Some(CONFIG_FILENAME);
    }
    Ok(json!({
        "config": merged,
        "written": written,
        "note": "applies at the next restart",
    }))
}

fn restart(args: &Value, ctx: &mut Ctx) -> Outcome {
    let prepared = (|| -> Result<(), String> {
        if let Some(patch) = obj_opt(args, "config")? {
            patch_config(&mut ctx.sim.config, patch)?;
        }
        if let Some(seed) = u64_opt(args, "seed")? {
            ctx.sim.config.seed = seed;
        }
        Ok(())
    })();
    if let Err(e) = prepared {
        return ToolResult::error(e).into();
    }
    let ticket = ctx.sim.requests.request_restart(RestartRequest::Fresh);
    Outcome::Deferred(Deferred::Restart {
        ticket,
        deadline: Instant::now() + Duration::from_secs(120),
        label: "restart",
    })
}

fn set_maze(args: &Value, ctx: &mut Ctx) -> Outcome {
    let parsed = (|| -> Result<MazeRequest, String> {
        let text = str_req(args, "difficulty")?;
        let difficulty = match text.trim().to_ascii_lowercase().as_str() {
            "off" | "none" | "false" => None,
            other => Some(MazeDifficulty::parse(other).ok_or_else(|| {
                format!("`difficulty` must be off|easy|medium|hard, got {text:?}")
            })?),
        };
        Ok(MazeRequest {
            difficulty,
            seed: u64_opt(args, "seed")?,
        })
    })();
    let request = match parsed {
        Ok(r) => r,
        Err(e) => return ToolResult::error(e).into(),
    };
    let ticket = ctx.sim.requests.request_maze(request);
    Outcome::Deferred(Deferred::Maze {
        ticket,
        deadline: Instant::now() + Duration::from_secs(60),
    })
}

fn trigger_shock(args: &Value, ctx: &mut Ctx) -> Result<Value, String> {
    let kind_text = str_req(args, "kind")?;
    let kind = parse_shock_kind(kind_text).ok_or_else(|| {
        format!("`kind` must be hazard_pulse|climate_shift|food_crash, got {kind_text:?}")
    })?;
    let duration = u64_opt(args, "duration_gens")?
        .unwrap_or(10)
        .clamp(1, 100_000) as u32;
    let ramp = u64_opt(args, "ramp_gens")?
        .unwrap_or(2)
        .min(u64::from(duration)) as u32;
    let intensity = f32_or(args, "intensity", 1.0)?.max(0.0);
    let center = center_xy(args)?;
    let radius = match center {
        Some(_) => Some(f32_or(args, "radius", 200.0)?.max(1.0)),
        None => None,
    };
    let world = &mut ctx.sim.world.0;
    let event = ShockEvent {
        kind,
        start_gen: world.clock.generation,
        duration_gen: duration,
        ramp_gens: ramp,
        intensity,
        center_xy: center.map(|(x, y)| [x, y]),
        radius,
    };
    world.events.events.push(event);
    // Keep `active()` iteration stable and the per-tick event cursor on a
    // monotone calendar (same as the god-mode hazard pulse).
    world.events.events.sort_by_key(|e| e.start_gen);
    world.first_live_event_idx = 0;
    world.refresh_active_events();
    Ok(json!({
        "scheduled": shock_event_value(&event, world.clock.generation),
        "active_now": world.active_hazard_events.len() + world.active_climate_events.len(),
    }))
}

fn save_checkpoint(args: &Value, ctx: &mut Ctx) -> Result<Value, String> {
    let rng = &mut ctx.sim.rng.0;
    let world = &mut ctx.sim.world.0;
    let path = match str_opt(args, "path")? {
        Some(p) => PathBuf::from(p),
        None => PathBuf::from(format!(
            "data/checkpoints/mcp_gen{}_tick{}.bin",
            world.clock.generation, world.clock.tick
        )),
    };
    if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir)
            .map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    }
    world.finish_pending_tick(rng);
    world
        .save_checkpoint(&path)
        .map_err(|e| format!("checkpoint save failed: {e}"))?;
    let bytes = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
    info!("mcp: checkpoint saved to {}", path.display());
    Ok(json!({
        "path": path.display().to_string(),
        "bytes": bytes,
        "clock": clock_value(world),
        "cells": world.cells.len(),
    }))
}

fn load_checkpoint(args: &Value, ctx: &mut Ctx) -> Outcome {
    let path = match str_req(args, "path") {
        Ok(p) => PathBuf::from(p),
        Err(e) => return ToolResult::error(e).into(),
    };
    if !Path::new(&path).is_file() {
        return ToolResult::error(format!("{} is not a file", path.display())).into();
    }
    let ticket = ctx
        .sim
        .requests
        .request_restart(RestartRequest::Checkpoint(path));
    Outcome::Deferred(Deferred::Restart {
        ticket,
        deadline: Instant::now() + Duration::from_secs(120),
        label: "load_checkpoint",
    })
}
