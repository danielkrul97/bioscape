//! Read-only tools: status, statistics, cells, history, screenshot.

use bevy::prelude::*;
use bevy::render::view::screenshot::{Screenshot, ScreenshotCaptured};
use bioscape::json_export;
use bioscape::mcp::ToolResult;
use bioscape::sim::summary::{
    cell_detail, cell_row, cell_summary, clock_value, events_summary, lineage_breakdown,
    population_summary, round, species_breakdown,
};
use serde_json::{json, Value};
use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::mpsc;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use super::args::{bool_or, str_opt, u64_req, usize_or};
use super::filters::CellFilter;
use super::tools::{Ctx, Outcome};
use super::{genes, params, Deferred};

#[cfg(test)]
pub(super) const NAMES: &[&str] = &[
    "get_status",
    "get_stats",
    "get_history",
    "get_params",
    "list_cells",
    "get_cell",
    "get_selected_cell",
    "get_species",
    "get_lineages",
    "get_events",
    "screenshot",
];

pub(super) fn handle(name: &str, args: &Value, ctx: &mut Ctx) -> Option<Outcome> {
    Some(match name {
        "get_status" => status(ctx).into(),
        "get_stats" => stats(args, ctx).into(),
        "get_history" => history(args, ctx).into(),
        "get_params" => get_params(ctx).into(),
        "list_cells" => list_cells(args, ctx).into(),
        "get_cell" => get_cell(args, ctx),
        "get_selected_cell" => selected_cell(ctx).into(),
        "get_species" => usize_or(args, "limit", 20)
            .map(|limit| species_breakdown(&ctx.sim.world.0, limit))
            .into(),
        "get_lineages" => usize_or(args, "limit", 20)
            .map(|limit| lineage_breakdown(&ctx.sim.world.0, limit))
            .into(),
        "get_events" => usize_or(args, "upcoming", 10)
            .map(|n| events_summary(&ctx.sim.world.0, n))
            .into(),
        "screenshot" => screenshot(args, ctx),
        _ => return None,
    })
}

fn status(ctx: &Ctx) -> Result<Value, String> {
    let world = &ctx.sim.world.0;
    let vtime = &ctx.sim.vtime;
    let fps = crate::renderer::diagnostics::average_fps(&ctx.view.diagnostics);
    let species: HashSet<u32> = world.cells.iter().map(|c| c.species_id).collect();
    let lineages: HashSet<u64> = world.cells.iter().map(|c| c.lineage_id).collect();
    Ok(json!({
        "clock": clock_value(world),
        "paused": vtime.is_paused(),
        "speed": vtime.relative_speed(),
        "fps": round(fps),
        "cells": world.cells.len(),
        "food": world.foods.len(),
        "species": species.len(),
        "lineages": lineages.len(),
        "max_population": world.max_population,
        "gpu_slot_capacity": params::gpu_capacity(world),
        "seed": ctx.sim.config.seed,
        "maze": world.obstacles.as_ref().map(|o| o.difficulty.label()),
        "regrowth_enabled": world.regrowth_enabled,
        "density_factor": round(world.density_factor as f64),
        "shocks_active": world.active_hazard_events.len() + world.active_climate_events.len(),
        "selected_cell": ctx.view.selected.cell_id,
        "camera_follow": ctx.view.follow.0,
        "pending_waits": ctx.pending,
        "history_rows": ctx.sim.history.len(),
        "mcp": {
            "port": ctx.status.port,
            "uptime_s": round(ctx.status.started_at.elapsed().as_secs_f64()),
            "calls": ctx.status.calls,
        },
    }))
}

fn stats(args: &Value, ctx: &mut Ctx) -> Result<Value, String> {
    let include_brain = bool_or(args, "include_brain", false)?;
    if include_brain {
        let rng = &mut ctx.sim.rng.0;
        ctx.sim.world.0.finish_pending_tick(rng);
        ctx.sim.world.0.sync_brains_from_gpu();
    }
    Ok(population_summary(&ctx.sim.world.0, include_brain))
}

fn history(args: &Value, ctx: &Ctx) -> Result<Value, String> {
    let last = usize_or(args, "last", 20)?.clamp(1, 2000);
    let every = usize_or(args, "every", 1)?.max(1);
    let rows = ctx.sim.history.tail(last, every);
    Ok(json!({
        "rows_total": ctx.sim.history.len(),
        "returned": rows.len(),
        "note": "each row describes the generation `gen` that ended; flows (births, deaths, …) are that generation's totals",
        "rows": rows,
    }))
}

fn get_params(ctx: &Ctx) -> Result<Value, String> {
    let world = &ctx.sim.world.0;
    let config = serde_json::to_value(&*ctx.sim.config).map_err(|e| e.to_string())?;
    Ok(json!({
        "live": params::describe(world),
        "genes": genes::describe(),
        "config": config,
        "notes": {
            "live": "set_params(params: {name: value}); `mutation.*` entries are per-birth sigmas / rates",
            "genes": "set_genes(filter, genes: {name: value}); edits are heritable",
            "config": "set_config(config: {key: value}) applies at the next restart; null removes an override",
        },
    }))
}

fn sort_key(cell: &bioscape::Cell, key: &str) -> f64 {
    match key {
        "energy" => cell.energy as f64,
        "age" => cell.age as f64,
        "hidden_n" => cell.genome.brain.hidden_n as f64,
        "cppn_nodes" => cell.genome.cppn.num_nodes as f64,
        "carnivore" => cell.genome.carnivore_score as f64,
        "speed" => cell.genome.max_speed as f64,
        "vision" => cell.genome.vision_radius as f64,
        "bonds" => cell.n_bonds() as f64,
        "x" => cell.position[0] as f64,
        "y" => cell.position[1] as f64,
        "z" => cell.position[2] as f64,
        "species" => cell.species_id as f64,
        "lineage" => cell.lineage_id as f64,
        "sexual_pref" => cell.genome.sexual_pref as f64,
        "align_gain" => cell.genome.align_gain as f64,
        _ => 0.0,
    }
}

const SORT_KEYS: [&str; 16] = [
    "energy",
    "age",
    "hidden_n",
    "cppn_nodes",
    "carnivore",
    "speed",
    "vision",
    "bonds",
    "x",
    "y",
    "z",
    "species",
    "lineage",
    "random",
    "sexual_pref",
    "align_gain",
];

fn list_cells(args: &Value, ctx: &Ctx) -> Result<Value, String> {
    let world = &ctx.sim.world.0;
    let filter = CellFilter::parse(args.get("filter"))?;
    let sort_by = str_opt(args, "sort_by")?.unwrap_or("energy");
    if !SORT_KEYS.contains(&sort_by) {
        return Err(format!("`sort_by` must be one of {}", SORT_KEYS.join(", ")));
    }
    let descending = bool_or(args, "descending", true)?;
    let limit = usize_or(args, "limit", 20)?.clamp(1, 500);
    let mut selected = filter.select(world);
    let matched = selected.len();
    if sort_by == "random" {
        use rand::seq::SliceRandom;
        selected.shuffle(&mut rand::rng());
    } else {
        selected.sort_by(|&a, &b| {
            let (ka, kb) = (
                sort_key(&world.cells[a], sort_by),
                sort_key(&world.cells[b], sort_by),
            );
            let ord = ka.partial_cmp(&kb).unwrap_or(std::cmp::Ordering::Equal);
            if descending {
                ord.reverse()
            } else {
                ord
            }
        });
    }
    let rows: Vec<Value> = selected
        .iter()
        .take(limit)
        .map(|&i| cell_row(&world.cells[i]))
        .collect();
    Ok(json!({
        "generation": world.clock.generation,
        "matched": matched,
        "returned": rows.len(),
        "sort_by": sort_by,
        "rows": rows,
    }))
}

fn get_cell(args: &Value, ctx: &mut Ctx) -> Outcome {
    let (id, full) = match (u64_req(args, "cell_id"), bool_or(args, "full", false)) {
        (Ok(id), Ok(full)) => (id, full),
        (Err(e), _) | (_, Err(e)) => return ToolResult::error(e).into(),
    };
    let Some(idx) = ctx.sim.world.0.find_cell_idx_by_id(id) else {
        return ToolResult::error(format!("cell {id} is not alive")).into();
    };
    if full {
        ctx.sim.world.0.sync_cell_brain_from_gpu(idx);
        return match json_export::serialize_cell(&ctx.sim.world.0.cells[idx]) {
            Ok(text) => ToolResult::text(text).into(),
            Err(e) => ToolResult::error(format!("serialization failed: {e}")).into(),
        };
    }
    Ok(cell_summary(&ctx.sim.world.0, idx)).into()
}

fn selected_cell(ctx: &Ctx) -> Result<Value, String> {
    let selected = &ctx.view.selected;
    let Some(id) = selected.cell_id else {
        return Ok(json!({"selected": null}));
    };
    let world = &ctx.sim.world.0;
    let detail = match world.find_cell_idx_by_id(id) {
        Some(idx) => cell_summary(world, idx),
        None => match selected.snapshot.as_ref() {
            Some(snapshot) => cell_detail(snapshot, None),
            None => Value::Null,
        },
    };
    Ok(json!({
        "selected": detail,
        "deceased": selected.deceased || world.find_cell_idx_by_id(id).is_none(),
    }))
}

/// Inline copies are shrunk so the model sees the view without paying for
/// a full-resolution PNG; the file on disk keeps the original size.
pub(super) const INLINE_MAX_WIDTH: u32 = 1280;

pub(super) fn inline_png(png: &[u8]) -> Vec<u8> {
    let Ok(img) = image::load_from_memory_with_format(png, image::ImageFormat::Png) else {
        return png.to_vec();
    };
    if img.width() <= INLINE_MAX_WIDTH {
        return png.to_vec();
    }
    let scale = INLINE_MAX_WIDTH as f32 / img.width() as f32;
    let small = img.thumbnail(
        INLINE_MAX_WIDTH,
        (img.height() as f32 * scale).round() as u32,
    );
    let mut out = Vec::new();
    if small
        .write_to(&mut std::io::Cursor::new(&mut out), image::ImageFormat::Png)
        .is_ok()
    {
        out
    } else {
        png.to_vec()
    }
}

fn screenshot(args: &Value, ctx: &mut Ctx) -> Outcome {
    let inline = match bool_or(args, "inline", true) {
        Ok(v) => v,
        Err(e) => return ToolResult::error(e).into(),
    };
    let path = match str_opt(args, "path") {
        Ok(Some(p)) => PathBuf::from(p),
        Ok(None) => {
            let clock = &ctx.sim.world.0.clock;
            PathBuf::from(format!(
                "screenshots/mcp_gen{}_tick{}.png",
                clock.generation, clock.tick
            ))
        }
        Err(e) => return ToolResult::error(e).into(),
    };
    if path.extension().and_then(|e| e.to_str()) != Some("png") {
        return ToolResult::error("screenshot path must end with .png").into();
    }
    if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        if let Err(e) = std::fs::create_dir_all(dir) {
            return ToolResult::error(format!("cannot create {}: {e}", dir.display())).into();
        }
    }
    let (tx, rx) = mpsc::channel::<Result<Vec<u8>, String>>();
    let file_path = path.clone();
    ctx.commands.spawn(Screenshot::primary_window()).observe(
        move |captured: On<ScreenshotCaptured>| {
            let encoded = (|| -> Result<Vec<u8>, String> {
                let dynamic = captured
                    .image
                    .clone()
                    .try_into_dynamic()
                    .map_err(|e| e.to_string())?;
                let rgba = dynamic.into_rgba8();
                let mut bytes = Vec::new();
                rgba.write_to(
                    &mut std::io::Cursor::new(&mut bytes),
                    image::ImageFormat::Png,
                )
                .map_err(|e| e.to_string())?;
                std::fs::write(&file_path, &bytes).map_err(|e| e.to_string())?;
                Ok(bytes)
            })();
            let _ = tx.send(encoded);
        },
    );
    Outcome::Deferred(Deferred::Screenshot {
        rx: Mutex::new(rx),
        path,
        inline,
        deadline: Instant::now() + Duration::from_secs(10),
    })
}
