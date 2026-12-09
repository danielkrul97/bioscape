//! Interventions in the world: food, cells, energy, genes, pheromone, export.

use bevy::prelude::*;
use bioscape::json_export;
use bioscape::sim::found_new_lineage;
use bioscape::sim::summary::round;
use bioscape::{min_image_delta, Cell, CoopFood, Food, FoodKind, Genome, WORLD_HALF};
use rand::RngExt;
use serde_json::{json, Map, Value};
use std::path::PathBuf;

use super::args::{
    bool_or, center_xy, f32_opt, f32_or, f32_req, obj_req, str_opt, u64_opt, u64_req, usize_or,
};
use super::filters::CellFilter;
use super::genes;
use super::tools::{Ctx, Outcome};

#[cfg(test)]
pub(super) const NAMES: &[&str] = &[
    "spawn_food",
    "clear_food",
    "spawn_cells",
    "set_energy",
    "kill_cells",
    "set_genes",
    "spawn_coop_food",
    "pheromone_burst",
    "export_cell",
];

pub(super) fn handle(name: &str, args: &Value, ctx: &mut Ctx) -> Option<Outcome> {
    Some(match name {
        "spawn_food" => spawn_food(args, ctx).into(),
        "clear_food" => clear_food(args, ctx).into(),
        "spawn_cells" => spawn_cells(args, ctx).into(),
        "set_energy" => set_energy(args, ctx).into(),
        "kill_cells" => kill_cells(args, ctx).into(),
        "set_genes" => set_genes(args, ctx).into(),
        "spawn_coop_food" => spawn_coop_food(args, ctx).into(),
        "pheromone_burst" => pheromone_burst(args, ctx).into(),
        "export_cell" => export_cell(args, ctx).into(),
        _ => return None,
    })
}

pub(super) const FOOD_MAX: usize = 5000;
pub(super) const SPAWN_CELLS_MAX: usize = 500;

fn clamp_to_world(p: [f32; 3]) -> [f32; 3] {
    [
        p[0].clamp(-WORLD_HALF[0], WORLD_HALF[0]),
        p[1].clamp(-WORLD_HALF[1], WORLD_HALF[1]),
        p[2].clamp(-WORLD_HALF[2], WORLD_HALF[2]),
    ]
}

fn scatter(rng: &mut impl RngExt, center: Option<(f32, f32, f32)>, radius: f32) -> [f32; 3] {
    match center {
        Some((x, y, z)) => clamp_to_world([
            x + rng.random_range(-radius..=radius),
            y + rng.random_range(-radius..=radius),
            z + rng.random_range(-2.0..=2.0),
        ]),
        None => [
            rng.random_range(-WORLD_HALF[0]..WORLD_HALF[0]),
            rng.random_range(-WORLD_HALF[1]..WORLD_HALF[1]),
            rng.random_range(-WORLD_HALF[2]..WORLD_HALF[2]),
        ],
    }
}

/// Interventions draw from the thread RNG, like the god-mode menu, so the
/// sim's own seeded stream stays untouched.
fn intervention_rng() -> rand::rngs::ThreadRng {
    rand::rng()
}

fn edit_filter(args: &Value) -> Result<CellFilter, String> {
    let filter = CellFilter::parse(args.get("filter"))?;
    if filter.is_unbounded() {
        return Err("`filter` selects nothing specific; narrow it or pass `all: true`".into());
    }
    Ok(filter)
}

fn spawn_food(args: &Value, ctx: &mut Ctx) -> Result<Value, String> {
    let count = usize_or(args, "count", 20)?.clamp(1, FOOD_MAX);
    let radius = f32_or(args, "radius", 30.0)?.max(0.0);
    let kind = match str_opt(args, "kind")?.unwrap_or("plant") {
        "plant" => FoodKind::Plant,
        "carrion" => FoodKind::Carrion,
        other => return Err(format!("`kind` must be plant|carrion, got {other:?}")),
    };
    let center = center_xy(args)?.map(|(x, y)| (x, y, 0.0));
    let center = match (center, f32_opt(args, "z")?) {
        (Some((x, y, _)), Some(z)) => Some((x, y, z)),
        (c, _) => c,
    };
    let rng_ctx = &mut ctx.sim.rng.0;
    let world = &mut ctx.sim.world.0;
    world.finish_pending_tick(rng_ctx);
    let mut rng = intervention_rng();
    let before = world.foods.len();
    for _ in 0..count {
        world.foods.push(Food {
            position: scatter(&mut rng, center, radius),
            age_ticks: 0,
            kind,
        });
    }
    world.clamp_foods_to_gpu_capacity();
    let added = world.foods.len().saturating_sub(before);
    Ok(
        json!({"added": added, "food": world.foods.len(), "kind": format!("{kind:?}").to_lowercase()}),
    )
}

fn clear_food(args: &Value, ctx: &mut Ctx) -> Result<Value, String> {
    let fraction = f32_or(args, "fraction", 1.0)?.clamp(0.0, 1.0);
    let region = match center_xy(args)? {
        Some((x, y)) => Some((x, y, f32_req(args, "radius")?.max(0.0))),
        None => None,
    };
    let rng_ctx = &mut ctx.sim.rng.0;
    let world = &mut ctx.sim.world.0;
    world.finish_pending_tick(rng_ctx);
    let mut rng = intervention_rng();
    let before = world.foods.len();
    world.foods.retain(|f| {
        let inside = match region {
            Some((x, y, r)) => {
                let d = min_image_delta(f.position, [x, y, f.position[2]], WORLD_HALF);
                d[0] * d[0] + d[1] * d[1] <= r * r
            }
            None => true,
        };
        !(inside && rng.random::<f32>() < fraction)
    });
    Ok(json!({"removed": before - world.foods.len(), "food": world.foods.len()}))
}

fn spawn_cells(args: &Value, ctx: &mut Ctx) -> Result<Value, String> {
    let count = usize_or(args, "count", 1)?.clamp(1, SPAWN_CELLS_MAX);
    let center = center_xy(args)?.map(|(x, y)| (x, y, 0.0));
    let center = match (center, f32_opt(args, "z")?) {
        (Some((x, y, _)), Some(z)) => Some((x, y, z)),
        (c, _) => c,
    };
    let radius = f32_or(args, "radius", 20.0)?.max(0.0);
    let source = u64_opt(args, "from_cell_id")?;
    let mutate = bool_or(args, "mutate", false)?;
    let energy = f32_opt(args, "energy")?;
    let rng_ctx = &mut ctx.sim.rng.0;
    let world = &mut ctx.sim.world.0;
    world.finish_pending_tick(rng_ctx);
    let template: Option<Genome> = match source {
        Some(id) => {
            let idx = world
                .find_cell_idx_by_id(id)
                .ok_or_else(|| format!("cell {id} is not alive"))?;
            world.sync_cell_brain_from_gpu(idx);
            Some(world.cells[idx].genome)
        }
        None => None,
    };
    let mut rng = intervention_rng();
    let generation = world.clock.generation;
    let mut spawned = Vec::with_capacity(count);
    let mut refused = 0usize;
    for _ in 0..count {
        let genome = match template {
            Some(g) if mutate => g.mutate(&mut rng, &world.mutation_config),
            Some(g) => g,
            None => Genome::random(&mut rng),
        };
        let cell_id = world.next_cell_id;
        world.next_cell_id += 1;
        let mut cell =
            Cell::from_genome(&mut rng, genome, WORLD_HALF, cell_id, generation, cell_id);
        found_new_lineage(&mut cell, generation);
        cell.position = scatter(&mut rng, center, radius);
        if let Some(e) = energy {
            cell.energy = e.clamp(0.0, cell.phenotype.max_energy_capacity());
        }
        if world.spawn_cell(cell) {
            spawned.push(cell_id);
        } else {
            refused += 1;
            break;
        }
    }
    Ok(json!({
        "spawned": spawned.len(),
        "cell_ids": spawned,
        "refused_capacity": refused,
        "cells": world.cells.len(),
        "brain": match (source, mutate) {
            (Some(_), false) => "learned_copy",
            (Some(_), true) => "from_cppn_mutated",
            (None, _) => "random",
        },
    }))
}

fn set_energy(args: &Value, ctx: &mut Ctx) -> Result<Value, String> {
    let filter = edit_filter(args)?;
    let value = f32_opt(args, "value")?;
    let delta = f32_opt(args, "delta")?;
    if value.is_none() && delta.is_none() {
        return Err("give `value` or `delta`".into());
    }
    let rng = &mut ctx.sim.rng.0;
    let world = &mut ctx.sim.world.0;
    world.finish_pending_tick(rng);
    let selected = filter.select(world);
    let mut sum = 0.0_f64;
    for &i in &selected {
        let cell = &mut world.cells[i];
        let cap = cell.phenotype.max_energy_capacity();
        let next = match (value, delta) {
            (Some(v), _) => v,
            (None, Some(d)) => cell.energy + d,
            (None, None) => cell.energy,
        };
        cell.energy = next.clamp(0.0, cap);
        sum += cell.energy as f64;
    }
    Ok(json!({
        "cells_changed": selected.len(),
        "energy_mean_after": if selected.is_empty() { 0.0 } else { round(sum / selected.len() as f64) },
    }))
}

fn kill_cells(args: &Value, ctx: &mut Ctx) -> Result<Value, String> {
    let filter = edit_filter(args)?;
    let rng = &mut ctx.sim.rng.0;
    let world = &mut ctx.sim.world.0;
    world.finish_pending_tick(rng);
    let selected = filter.select(world);
    for &i in &selected {
        world.cells[i].energy = 0.0;
    }
    Ok(
        json!({"killed": selected.len(), "note": "cells die at the next tick's death pass and leave carrion"}),
    )
}

fn set_genes(args: &Value, ctx: &mut Ctx) -> Result<Value, String> {
    let filter = edit_filter(args)?;
    let patch = obj_req(args, "genes")?;
    if patch.is_empty() {
        return Err("`genes` is empty".into());
    }
    let mut defs = Vec::with_capacity(patch.len());
    for (name, value) in patch {
        let def =
            genes::find(name).ok_or_else(|| format!("unknown gene `{name}` (see get_params)"))?;
        defs.push((def, value));
    }
    let rng = &mut ctx.sim.rng.0;
    let world = &mut ctx.sim.world.0;
    world.finish_pending_tick(rng);
    let selected = filter.select(world);
    let mut applied = Map::new();
    for &i in &selected {
        for (def, value) in &defs {
            let stored = genes::set_gene(&mut world.cells[i].genome, def, value)?;
            if let Some(sync) = def.phenotype {
                sync(&mut world.cells[i]);
            }
            applied.entry(def.name.to_string()).or_insert(stored);
        }
        genes::finish_cell_edit(world, i);
    }
    Ok(json!({"cells_changed": selected.len(), "applied": applied}))
}

fn spawn_coop_food(args: &Value, ctx: &mut Ctx) -> Result<Value, String> {
    let (x, y) = (f32_req(args, "x")?, f32_req(args, "y")?);
    let z = f32_or(args, "z", 0.0)?;
    let rng = &mut ctx.sim.rng.0;
    let world = &mut ctx.sim.world.0;
    world.finish_pending_tick(rng);
    let pos = clamp_to_world([x, y, z]);
    let tick = world.clock.tick;
    world.coop_foods.push(CoopFood::new(pos, tick));
    Ok(json!({"position": pos, "coop_foods": world.coop_foods.len()}))
}

fn pheromone_burst(args: &Value, ctx: &mut Ctx) -> Result<Value, String> {
    let (x, y) = (f32_req(args, "x")?, f32_req(args, "y")?);
    let z = f32_or(args, "z", 0.0)?;
    let strength = f32_or(args, "strength", 8.0)?.max(0.0);
    let world = &mut ctx.sim.world.0;
    let Some(gpu) = world.gpu_full.as_mut() else {
        return Err("GPU pipeline not initialised".into());
    };
    let pos = clamp_to_world([x, y, z]);
    // 3×3 stencil, 6-unit spacing: visible after one decay tick; diffusion
    // smooths it on the next (same as the god-mode burst).
    let mut sources = 0;
    for dx in -1..=1 {
        for dy in -1..=1 {
            let p = [pos[0] + dx as f32 * 6.0, pos[1] + dy as f32 * 6.0, pos[2]];
            gpu.pheromone.add_source(p, strength);
            sources += 1;
        }
    }
    Ok(json!({"position": pos, "sources": sources, "strength": strength, "channel": 0}))
}

fn export_cell(args: &Value, ctx: &mut Ctx) -> Result<Value, String> {
    let id = u64_req(args, "cell_id")?;
    let rng = &mut ctx.sim.rng.0;
    let world = &mut ctx.sim.world.0;
    let idx = world
        .find_cell_idx_by_id(id)
        .ok_or_else(|| format!("cell {id} is not alive"))?;
    world.finish_pending_tick(rng);
    world.sync_cell_brain_from_gpu(idx);
    let cell = &world.cells[idx];
    let path = match str_opt(args, "path")? {
        Some(p) => PathBuf::from(p),
        None => PathBuf::from("data/cells").join(json_export::stable_filename(cell)),
    };
    if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir)
            .map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    }
    let text = json_export::serialize_cell(cell).map_err(|e| e.to_string())?;
    std::fs::write(&path, &text).map_err(|e| format!("cannot write {}: {e}", path.display()))?;
    info!("mcp: cell {id} exported to {}", path.display());
    Ok(json!({"path": path.display().to_string(), "bytes": text.len(), "cell_id": id}))
}
