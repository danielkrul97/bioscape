//! JSON views of a `World` for tooling (the MCP server, dumps). Pure reads;
//! callers that want GPU-resident brain weights must sync them first.

use serde_json::{json, Map, Value};
use std::collections::HashMap;

use crate::sim::stats::{
    attack_entropy, behavioral_entropy, bond_cluster_roots, cluster_sizes, mean_std,
    normalized_shannon, saturation_frac, w1_effective_rank_avg, ALTRUIST_STATE_THRESHOLD,
};
use crate::sim::{World, EDGE_FRAC_THRESHOLD};
use crate::{
    food_density_shock_multiplier, shock_ramp_factor, Cell, FoodKind, NeuronModel, ShockEvent,
    ShockKind, ADHESION_TYPE_COUNT, PREY_CARNIVORE_SPLIT, TICKS_PER_GENERATION, WORLD_HALF,
};

/// Grid cells with resource below this count as depleted.
pub const REGROWTH_DEPLETED_THRESHOLD: f32 = 0.2;
/// Clusters at least this big count as "organisms" in the structure block.
pub const BIG_CLUSTER_MIN: u32 = 8;

fn stat(cells: &[Cell], f: impl Fn(&Cell) -> f64) -> Value {
    let (mean, std) = mean_std(cells.iter().map(f));
    json!({"mean": round(mean), "std": round(std)})
}

fn mean(cells: &[Cell], f: impl Fn(&Cell) -> f64) -> f64 {
    if cells.is_empty() {
        0.0
    } else {
        round(cells.iter().map(f).sum::<f64>() / cells.len() as f64)
    }
}

fn frac(cells: &[Cell], f: impl Fn(&Cell) -> bool) -> f64 {
    if cells.is_empty() {
        0.0
    } else {
        round(cells.iter().filter(|c| f(c)).count() as f64 / cells.len() as f64)
    }
}

/// Four significant decimals keep the JSON short without hiding trends.
pub fn round(v: f64) -> f64 {
    if !v.is_finite() {
        return 0.0;
    }
    (v * 10_000.0).round() / 10_000.0
}

fn r32(v: f32) -> f64 {
    round(v as f64)
}

pub fn shock_kind_name(kind: ShockKind) -> &'static str {
    match kind {
        ShockKind::HazardPulse => "hazard_pulse",
        ShockKind::ClimateShift => "climate_shift",
        ShockKind::FoodCrash => "food_crash",
    }
}

pub fn parse_shock_kind(s: &str) -> Option<ShockKind> {
    match s.trim().to_ascii_lowercase().as_str() {
        "hazard_pulse" | "hazard" => Some(ShockKind::HazardPulse),
        "climate_shift" | "climate" => Some(ShockKind::ClimateShift),
        "food_crash" | "food" => Some(ShockKind::FoodCrash),
        _ => None,
    }
}

pub fn neuron_model_name(model: NeuronModel) -> &'static str {
    match model {
        NeuronModel::Perceptron => "perceptron",
        NeuronModel::Izhikevich => "izhikevich",
    }
}

pub fn parse_neuron_model(s: &str) -> Option<NeuronModel> {
    match s.trim().to_ascii_lowercase().as_str() {
        "perceptron" | "0" => Some(NeuronModel::Perceptron),
        "izhikevich" | "1" => Some(NeuronModel::Izhikevich),
        _ => None,
    }
}

pub fn shock_event_value(event: &ShockEvent, generation: u64) -> Value {
    let envelope = if generation >= event.start_gen
        && generation < event.start_gen + u64::from(event.duration_gen)
    {
        event.intensity * shock_ramp_factor(event, generation)
    } else {
        0.0
    };
    json!({
        "kind": shock_kind_name(event.kind),
        "start_gen": event.start_gen,
        "end_gen": event.start_gen + u64::from(event.duration_gen),
        "duration_gens": event.duration_gen,
        "ramp_gens": event.ramp_gens,
        "intensity": r32(event.intensity),
        "envelope_now": r32(envelope),
        "center_xy": event.center_xy.map(|c| json!([r32(c[0]), r32(c[1])])),
        "radius": event.radius.map(r32),
    })
}

pub fn clock_value(world: &World) -> Value {
    let c = &world.clock;
    json!({
        "tick": c.tick,
        "generation": c.generation,
        "epoch": c.epoch,
        "tick_in_generation": c.tick % c.ticks_per_generation.max(1),
        "ticks_per_generation": c.ticks_per_generation,
    })
}

fn maze_value(world: &World) -> Value {
    let n = world.cells.len().max(1) as f64;
    match world.obstacles.as_ref() {
        None => json!({"active": false}),
        Some(field) => json!({
            "active": true,
            "difficulty": field.difficulty.label(),
            "goal_position": [r32(field.goal_position[0]), r32(field.goal_position[1])],
            "resolution": [field.resolution[0], field.resolution[1]],
            "in_goal_frac_this_gen": round(
                world.goal_zone_ticks_gen as f64 / (TICKS_PER_GENERATION as f64 * n)
            ),
            "unique_reachers_this_gen": world.goal_unique_reachers_gen.len(),
            "first_reach_total": world.goal_first_reach_tick.len(),
        }),
    }
}

/// Per-generation flow counters as accumulated since the current generation
/// started (the renderer and headless reset them at each boundary).
pub fn flows_value(world: &World) -> Value {
    let brain_cost_avg = if world.brain_cost_cell_secs_gen > 0.0 {
        world.brain_cost_energy_gen / world.brain_cost_cell_secs_gen
    } else {
        0.0
    };
    let xover_match_frac = if world.xover_links_gen > 0 {
        world.xover_matched_gen as f64 / world.xover_links_gen as f64
    } else {
        0.0
    };
    json!({
        "ticks_elapsed": world.clock.tick % world.clock.ticks_per_generation.max(1),
        "births": world.births_gen,
        "births_no_space": world.births_no_space_gen,
        "deaths": world.deaths_gen,
        "age_deaths": world.age_deaths_gen,
        "lesion": {
            "fraction": world.lesion_fraction,
            "cell_ticks": world.lesion.cell_ticks,
            "births": world.lesion.births,
            "deaths": world.lesion.deaths,
            "relative_fecundity": world.lesion.relative_fecundity(),
            "relative_mortality": world.lesion.relative_mortality(),
        },
        "fertile_ticks": world.fertile_ticks_gen,
        "predation_events": world.predation_events_gen,
        "attack_victims": world.attack_victims_gen,
        "swarm_attacks": world.swarm_attacks_gen,
        "pack_attacks": world.pack_attacks_gen,
        "flank_attacks": world.flank_attacks_gen,
        "pred_gain_energy": round(world.pred_gain_energy_gen),
        "pred_drain_energy": round(world.pred_drain_energy_gen),
        "bonds_formed": world.bonds_formed_gen,
        "bonds_broken": world.bonds_broken_gen,
        "xover_count": world.xover_count_gen,
        "xover_match_frac": round(xover_match_frac),
        "reinject_count": world.reinject_count_gen,
        "coop_food_solved": world.coop_food_solved_gen,
        "coop_food_failed": world.coop_food_failed_gen,
        "brain_cost_avg": round(brain_cost_avg),
        "goal_zone_ticks": world.goal_zone_ticks_gen,
    })
}

pub fn price_value(world: &World) -> Value {
    let term = |i: usize| {
        let t = &world.price_terms[i];
        json!({
            "sel_surv": round(t.sel_surv),
            "sel_repro": round(t.sel_repro),
            "trans": round(t.trans),
            "trans_reinject": round(t.trans_reinject),
            "total": round(t.total()),
        })
    };
    json!({"hidden_n": term(0), "cppn_nodes": term(1), "align_gain": term(2)})
}

fn shocks_value(world: &World, upcoming: usize) -> Value {
    let gen = world.clock.generation;
    let active: Vec<Value> = world
        .events
        .active(gen, world.clock.tick)
        .map(|e| shock_event_value(e, gen))
        .collect();
    let mut future: Vec<&ShockEvent> = world
        .events
        .events
        .iter()
        .filter(|e| e.start_gen > gen)
        .collect();
    future.sort_by_key(|e| e.start_gen);
    let upcoming: Vec<Value> = future
        .iter()
        .take(upcoming)
        .map(|e| shock_event_value(e, gen))
        .collect();
    let hazard_max = active
        .iter()
        .filter(|e| e["kind"] == "hazard_pulse")
        .filter_map(|e| e["envelope_now"].as_f64())
        .fold(0.0, f64::max);
    json!({
        "active": active,
        "active_count": world.active_hazard_events.len() + world.active_climate_events.len(),
        "hazard_intensity_max": round(hazard_max),
        "food_factor_from_shocks": r32(food_density_shock_multiplier(&world.events.events, gen)),
        "upcoming": upcoming,
        "scheduled_total": world.events.events.len(),
    })
}

/// Everything about the current environment: shocks, food density, maze.
pub fn events_summary(world: &World, upcoming: usize) -> Value {
    json!({
        "generation": world.clock.generation,
        "density_factor": r32(world.density_factor),
        "food_factor_mult": r32(world.food_factor_mult),
        "shocks": shocks_value(world, upcoming),
        "maze": maze_value(world),
    })
}

fn structure_value(world: &World) -> Value {
    let cells = &world.cells;
    let roots = bond_cluster_roots(cells);
    let sizes = cluster_sizes(&roots);
    let largest = sizes.iter().copied().max().unwrap_or(0);
    let big_clusters = sizes.iter().filter(|&&s| s >= BIG_CLUSTER_MIN).count();
    let cells_in_big: u32 = sizes.iter().filter(|&&s| s >= BIG_CLUSTER_MIN).sum();
    let mut adhesion_hist = vec![0_u64; ADHESION_TYPE_COUNT as usize];
    for c in cells {
        if let Some(slot) = adhesion_hist.get_mut(c.genome.adhesion_type as usize) {
            *slot += 1;
        }
    }
    json!({
        "mean_bonds": mean(cells, |c| c.n_bonds() as f64),
        "bonded_frac": frac(cells, |c| c.n_bonds() > 0),
        "largest_cluster": largest,
        "clusters_ge8": big_clusters,
        "cells_in_clusters_ge8_frac": round(cells_in_big as f64 / cells.len().max(1) as f64),
        "adhesion_entropy": round(normalized_shannon(&adhesion_hist)),
        "cell_state_mean": mean(cells, |c| c.cell_state as f64),
        "altruist_frac": frac(cells, |c| c.cell_state > ALTRUIST_STATE_THRESHOLD),
    })
}

fn diversity_value(world: &World) -> Value {
    let cells = &world.cells;
    let species: std::collections::HashSet<u32> = cells.iter().map(|c| c.species_id).collect();
    let lineages: std::collections::HashSet<u64> = cells.iter().map(|c| c.lineage_id).collect();
    let kin: std::collections::HashSet<u64> = cells.iter().map(|c| c.kin_key).collect();
    json!({
        "species": species.len(),
        "lineages": lineages.len(),
        "kin_keys": kin.len(),
        "speciation_threshold": r32(world.speciation_threshold),
        "behavioral_entropy": round(behavioral_entropy(cells)),
        "attack_entropy": round(attack_entropy(cells)),
        "elite_archive_size": world.elite_archive.len(),
    })
}

fn genes_value(cells: &[Cell]) -> Value {
    json!({
        "max_speed": stat(cells, |c| c.genome.max_speed as f64),
        "vision_radius": stat(cells, |c| c.genome.vision_radius as f64),
        "turn_rate": stat(cells, |c| c.genome.turn_rate as f64),
        "body_length": stat(cells, |c| c.genome.body_length as f64),
        "body_width": stat(cells, |c| c.genome.body_width as f64),
        "body_height": stat(cells, |c| c.genome.body_height as f64),
        "shell_thickness": stat(cells, |c| c.genome.shell_thickness as f64),
        "spike_count": stat(cells, |c| c.genome.spike_count as f64),
        "carnivore_score": stat(cells, |c| c.genome.carnivore_score as f64),
        "predator_frac": frac(cells, |c| c.genome.carnivore_score >= PREY_CARNIVORE_SPLIT),
        "sexual_pref": stat(cells, |c| c.genome.sexual_pref as f64),
        "bond_inherit_pref": stat(cells, |c| c.genome.bond_inherit_pref as f64),
        "altruism_share_frac": stat(cells, |c| c.genome.altruism_share_frac as f64),
        "defense_contribution": stat(cells, |c| c.genome.defense_contribution as f64),
        "attack_gate": stat(cells, |c| c.genome.attack_gate as f64),
        "predation_size_ratio": stat(cells, |c| c.genome.predation_size_ratio as f64),
        "align_gain": stat(cells, |c| c.genome.align_gain as f64),
        "reproduce_at_energy": stat(cells, |c| c.genome.reproduce_at_energy as f64),
        "birth_energy": stat(cells, |c| c.genome.birth_energy as f64),
        "learning_rate": stat(cells, |c| c.genome.learning_rate as f64),
        "trace_decay_per_sec": stat(cells, |c| c.genome.trace_decay_per_sec as f64),
        "bond_stiffness": stat(cells, |c| c.genome.bond_stiffness as f64),
        "bond_damping": stat(cells, |c| c.genome.bond_damping as f64),
    })
}

fn brain_value(cells: &[Cell], include_rank: bool) -> Value {
    let mut v = json!({
        "hidden_n_avg": mean(cells, |c| c.genome.brain.hidden_n as f64),
        "hidden_n_max": cells.iter().map(|c| c.genome.brain.hidden_n).max().unwrap_or(0),
        "cppn_nodes_avg": mean(cells, |c| c.genome.cppn.num_nodes as f64),
        "cppn_links_avg": mean(cells, |c| c.genome.cppn.num_links as f64),
        "functional_links_avg": mean(cells, |c| c.genome.cppn.functional_link_count() as f64),
        "izhikevich_frac": frac(cells, |c| c.genome.neuron_model == NeuronModel::Izhikevich),
        "saturation_frac": round(saturation_frac(cells)),
    });
    if include_rank {
        v["w1_rank_avg"] = json!(round(w1_effective_rank_avg(cells)));
    }
    v
}

fn space_value(cells: &[Cell]) -> Value {
    let (hx, hy) = (WORLD_HALF[0], WORLD_HALF[1]);
    json!({
        "mean_x": mean(cells, |c| c.position[0] as f64),
        "mean_y": mean(cells, |c| c.position[1] as f64),
        "mean_z": mean(cells, |c| c.position[2] as f64),
        "edge_frac": frac(cells, |c| {
            (c.position[0] / hx).abs() > EDGE_FRAC_THRESHOLD
                || (c.position[1] / hy).abs() > EDGE_FRAC_THRESHOLD
        }),
        "mean_speed": mean(cells, |c| {
            let v = c.velocity;
            ((v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) as f64).sqrt()
        }),
    })
}

/// The full picture. `include_brain` adds the W1 effective rank, which is
/// only meaningful after `sync_brains_from_gpu`.
pub fn population_summary(world: &World, include_brain: bool) -> Value {
    let cells = &world.cells;
    let plant = world
        .foods
        .iter()
        .filter(|f| f.kind == FoodKind::Plant)
        .count();
    let energies: Vec<f64> = cells.iter().map(|c| c.energy as f64).collect();
    let (e_mean, e_std) = mean_std(energies.iter().copied());
    let gpu_capacity = world.gpu_full.as_ref().map(|g| g.cells.capacity());
    let current_gen = world.clock.generation;
    json!({
        "clock": clock_value(world),
        "population": {
            "cells": cells.len(),
            "food": world.foods.len(),
            "food_plant": plant,
            "food_carrion": world.foods.len() - plant,
            "coop_foods": world.coop_foods.len(),
            "ripening_foods": world.ripening_foods.len(),
            "max_population": world.max_population,
            "gpu_slot_capacity": gpu_capacity,
        },
        "energy": {
            "mean": round(e_mean),
            "std": round(e_std),
            "min": round(energies.iter().copied().fold(f64::INFINITY, f64::min)),
            "max": round(energies.iter().copied().fold(f64::NEG_INFINITY, f64::max)),
            "total": round(energies.iter().sum()),
        },
        "age": {
            "mean_ticks": mean(cells, |c| c.age as f64),
            "max_ticks": cells.iter().map(|c| c.age).max().unwrap_or(0),
            "oldest_lineage_gens": cells
                .iter()
                .map(|c| current_gen.saturating_sub(c.lineage_birth_gen))
                .max()
                .unwrap_or(0),
        },
        "genes": genes_value(cells),
        "brain": brain_value(cells, include_brain),
        "structure": structure_value(world),
        "diversity": diversity_value(world),
        "space": space_value(cells),
        "flows_this_generation": flows_value(world),
        "price_last_generation": price_value(world),
        "ecology": {
            "density_factor": r32(world.density_factor),
            "food_factor_mult": r32(world.food_factor_mult),
            "regrowth_enabled": world.regrowth_enabled,
            "resource": {
                "mean": r32(world.resource.mean()),
                "min": r32(world.resource.min()),
                "depleted_frac": r32(world.resource.frac_below(REGROWTH_DEPLETED_THRESHOLD)),
            },
            "shocks": shocks_value(world, 3),
            "maze": maze_value(world),
        },
    })
}

/// One compact row per finished generation for trend history. `generation`
/// is the generation that just ended; the flow counters describe it.
pub fn gen_record(world: &World, generation: u64) -> Value {
    let cells = &world.cells;
    let roots = bond_cluster_roots(cells);
    let largest = cluster_sizes(&roots).into_iter().max().unwrap_or(0);
    let species: std::collections::HashSet<u32> = cells.iter().map(|c| c.species_id).collect();
    let lineages: std::collections::HashSet<u64> = cells.iter().map(|c| c.lineage_id).collect();
    let shocks = world.active_hazard_events.len() + world.active_climate_events.len();
    json!({
        "gen": generation,
        "tick": world.clock.tick,
        "cells": cells.len(),
        "food": world.foods.len(),
        "energy_avg": mean(cells, |c| c.energy as f64),
        "births": world.births_gen,
        "births_no_space": world.births_no_space_gen,
        "deaths": world.deaths_gen,
        "age_deaths": world.age_deaths_gen,
        "lesion_cell_ticks": world.lesion.cell_ticks,
        "lesion_births": world.lesion.births,
        "lesion_deaths": world.lesion.deaths,
        "lesion_rel_fecundity": world.lesion.relative_fecundity(),
        "predation_events": world.predation_events_gen,
        "pred_gain_energy": round(world.pred_gain_energy_gen),
        "bonds_formed": world.bonds_formed_gen,
        "bonds_broken": world.bonds_broken_gen,
        "bonded_frac": frac(cells, |c| c.n_bonds() > 0),
        "largest_cluster": largest,
        "species": species.len(),
        "lineages": lineages.len(),
        "speciation_threshold": r32(world.speciation_threshold),
        "hidden_n_avg": mean(cells, |c| c.genome.brain.hidden_n as f64),
        "cppn_nodes_avg": mean(cells, |c| c.genome.cppn.num_nodes as f64),
        "functional_links_avg": mean(cells, |c| c.genome.cppn.functional_link_count() as f64),
        "izhikevich_frac": frac(cells, |c| c.genome.neuron_model == NeuronModel::Izhikevich),
        "speed_avg": mean(cells, |c| c.genome.max_speed as f64),
        "vision_avg": mean(cells, |c| c.genome.vision_radius as f64),
        "body_volume_avg": mean(cells, |c| c.phenotype.volume() as f64),
        "carnivore_avg": mean(cells, |c| c.genome.carnivore_score as f64),
        "sexual_pref_avg": mean(cells, |c| c.genome.sexual_pref as f64),
        "align_gain_avg": mean(cells, |c| c.genome.align_gain as f64),
        "altruism_avg": mean(cells, |c| c.genome.altruism_share_frac as f64),
        "xover_count": world.xover_count_gen,
        "reinject_count": world.reinject_count_gen,
        "density_factor": r32(world.density_factor),
        "resource_mean": r32(world.resource.mean()),
        "shocks_active": shocks,
    })
}

/// Compact listing row.
pub fn cell_row(cell: &Cell) -> Value {
    json!({
        "id": cell.cell_id,
        "x": r32(cell.position[0]),
        "y": r32(cell.position[1]),
        "z": r32(cell.position[2]),
        "energy": r32(cell.energy),
        "age": cell.age,
        "lineage": cell.lineage_id,
        "species": cell.species_id,
        "kin": cell.kin_key,
        "bonds": cell.n_bonds(),
        "speed": r32(cell.genome.max_speed),
        "vision": r32(cell.genome.vision_radius),
        "carnivore": r32(cell.genome.carnivore_score),
        "sexual_pref": r32(cell.genome.sexual_pref),
        "align_gain": r32(cell.genome.align_gain),
        "hidden_n": cell.genome.brain.hidden_n,
        "cppn_nodes": cell.genome.cppn.num_nodes,
        "model": neuron_model_name(cell.genome.neuron_model),
    })
}

pub fn genome_value(cell: &Cell) -> Value {
    let g = &cell.genome;
    json!({
        "max_speed": r32(g.max_speed),
        "vision_radius": r32(g.vision_radius),
        "turn_rate": r32(g.turn_rate),
        "body_length": r32(g.body_length),
        "body_width": r32(g.body_width),
        "body_height": r32(g.body_height),
        "shell_thickness": r32(g.shell_thickness),
        "spike_count": g.spike_count,
        "spike_lengths": g.spikes[..g.spike_count as usize].iter().map(|s| r32(s.length)).collect::<Vec<_>>(),
        "adhesion_type": g.adhesion_type,
        "bond_stiffness": r32(g.bond_stiffness),
        "bond_damping": r32(g.bond_damping),
        "carnivore_score": r32(g.carnivore_score),
        "learning_rate": r32(g.learning_rate),
        "trace_decay_per_sec": r32(g.trace_decay_per_sec),
        "neuron_model": neuron_model_name(g.neuron_model),
        "stdp_a_plus": r32(g.stdp_a_plus),
        "stdp_a_minus": r32(g.stdp_a_minus),
        "stdp_tau_ticks": r32(g.stdp_tau_ticks),
        "reproduce_at_energy": r32(g.reproduce_at_energy),
        "birth_energy": r32(g.birth_energy),
        "altruism_share_frac": r32(g.altruism_share_frac),
        "attack_gate": r32(g.attack_gate),
        "predation_size_ratio": r32(g.predation_size_ratio),
        "defense_contribution": r32(g.defense_contribution),
        "sexual_pref": r32(g.sexual_pref),
        "bond_inherit_pref": r32(g.bond_inherit_pref),
        "division_angle": r32(g.division_angle),
        "align_gain": r32(g.align_gain),
        "reward_weights": g.reward_weights.iter().map(|w| r32(*w)).collect::<Vec<_>>(),
        "color_hue": r32(g.color_hue),
        "hidden_n": g.brain.hidden_n,
        "cppn_nodes": g.cppn.num_nodes,
        "cppn_links": g.cppn.num_links,
        "functional_links": g.cppn.functional_link_count(),
    })
}

/// Detailed single-cell view (no brain weights; see `json_export` for those).
pub fn cell_summary(world: &World, idx: usize) -> Value {
    cell_detail(&world.cells[idx], Some(idx))
}

/// `cell_summary` for a cell that may no longer be in the world (a frozen
/// inspector snapshot).
pub fn cell_detail(cell: &Cell, slot: Option<usize>) -> Value {
    let v = cell.velocity;
    let partners: Vec<u64> = cell
        .bonds
        .iter()
        .flatten()
        .map(|b| b.other_cell_id)
        .collect();
    let active_hidden = cell.last_hidden[..cell.genome.brain.hidden_n as usize]
        .iter()
        .filter(|h| h.abs() > 0.1)
        .count();
    json!({
        "id": cell.cell_id,
        "slot": slot,
        "lineage_id": cell.lineage_id,
        "lineage_birth_gen": cell.lineage_birth_gen,
        "species_id": cell.species_id,
        "kin_key": cell.kin_key,
        "age_ticks": cell.age,
        "age_generations": round(cell.age as f64 / TICKS_PER_GENERATION as f64),
        "energy": r32(cell.energy),
        "energy_capacity": r32(cell.phenotype.max_energy_capacity()),
        "energy_frac_of_reproduce": r32(cell.energy / cell.genome.reproduce_at_energy.max(1.0)),
        "position": [r32(cell.position[0]), r32(cell.position[1]), r32(cell.position[2])],
        "velocity": [r32(v[0]), r32(v[1]), r32(v[2])],
        "speed": round(((v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) as f64).sqrt()),
        "heading": r32(cell.heading),
        "pitch": r32(cell.pitch),
        "damage_accum": r32(cell.damage_accum),
        "cell_state": r32(cell.cell_state),
        "reproduce_cooldown_ticks": cell.reproduce_cooldown_ticks,
        "under_attack_streak": cell.under_attack_streak,
        "bonds": partners,
        "genome": genome_value(cell),
        "phenotype": {
            "body_length": r32(cell.phenotype.body_length),
            "body_width": r32(cell.phenotype.body_width),
            "body_height": r32(cell.phenotype.body_height),
            "shell_thickness": r32(cell.phenotype.shell_thickness),
            "spike_count": cell.phenotype.spike_count,
            "primary_spike_length": r32(cell.phenotype.primary_spike_length()),
            "effective_radius": r32(cell.phenotype.effective_radius()),
            "mass": r32(cell.phenotype.mass()),
            "volume": r32(cell.phenotype.volume()),
        },
        "brain": {
            "last_outputs": cell.last_outputs.iter().map(|o| r32(*o)).collect::<Vec<_>>(),
            "active_hidden": active_hidden,
            "last_emit": cell.last_emit.iter().map(|e| r32(*e)).collect::<Vec<_>>(),
        },
    })
}

struct Group {
    count: usize,
    energy: f64,
    age: f64,
    hidden_n: f64,
    cppn_nodes: f64,
    carnivore: f64,
    sexual_pref: f64,
    representative: u64,
    oldest_age: u64,
    birth_gen: u64,
    members: std::collections::HashSet<u64>,
}

impl Group {
    fn new(cell: &Cell, member_key: u64) -> Self {
        let mut members = std::collections::HashSet::new();
        members.insert(member_key);
        Self {
            count: 1,
            energy: cell.energy as f64,
            age: cell.age as f64,
            hidden_n: cell.genome.brain.hidden_n as f64,
            cppn_nodes: cell.genome.cppn.num_nodes as f64,
            carnivore: cell.genome.carnivore_score as f64,
            sexual_pref: cell.genome.sexual_pref as f64,
            representative: cell.cell_id,
            oldest_age: cell.age,
            birth_gen: cell.lineage_birth_gen,
            members,
        }
    }

    fn add(&mut self, cell: &Cell, member_key: u64) {
        self.count += 1;
        self.energy += cell.energy as f64;
        self.age += cell.age as f64;
        self.hidden_n += cell.genome.brain.hidden_n as f64;
        self.cppn_nodes += cell.genome.cppn.num_nodes as f64;
        self.carnivore += cell.genome.carnivore_score as f64;
        self.sexual_pref += cell.genome.sexual_pref as f64;
        if cell.age > self.oldest_age {
            self.oldest_age = cell.age;
            self.representative = cell.cell_id;
        }
        self.birth_gen = self.birth_gen.min(cell.lineage_birth_gen);
        self.members.insert(member_key);
    }

    fn to_value(&self, key_name: &str, key: u64, members_name: &str) -> Value {
        let n = self.count as f64;
        let mut m = Map::new();
        m.insert(key_name.into(), json!(key));
        m.insert("count".into(), json!(self.count));
        m.insert("energy_avg".into(), json!(round(self.energy / n)));
        m.insert("age_avg".into(), json!(round(self.age / n)));
        m.insert("hidden_n_avg".into(), json!(round(self.hidden_n / n)));
        m.insert("cppn_nodes_avg".into(), json!(round(self.cppn_nodes / n)));
        m.insert("carnivore_avg".into(), json!(round(self.carnivore / n)));
        m.insert("sexual_pref_avg".into(), json!(round(self.sexual_pref / n)));
        m.insert("oldest_cell_id".into(), json!(self.representative));
        m.insert("oldest_age".into(), json!(self.oldest_age));
        m.insert("first_gen".into(), json!(self.birth_gen));
        m.insert(members_name.into(), json!(self.members.len()));
        Value::Object(m)
    }
}

fn breakdown(
    world: &World,
    limit: usize,
    key: impl Fn(&Cell) -> u64,
    member: impl Fn(&Cell) -> u64,
    key_name: &str,
    members_name: &str,
) -> Value {
    let mut groups: HashMap<u64, Group> = HashMap::new();
    for cell in &world.cells {
        let k = key(cell);
        match groups.get_mut(&k) {
            Some(g) => g.add(cell, member(cell)),
            None => {
                groups.insert(k, Group::new(cell, member(cell)));
            }
        }
    }
    let total = groups.len();
    let mut rows: Vec<(u64, Group)> = groups.into_iter().collect();
    rows.sort_by(|a, b| b.1.count.cmp(&a.1.count).then(a.0.cmp(&b.0)));
    let listed: Vec<Value> = rows
        .iter()
        .take(limit)
        .map(|(k, g)| g.to_value(key_name, *k, members_name))
        .collect();
    json!({
        "generation": world.clock.generation,
        "total_groups": total,
        "cells": world.cells.len(),
        "groups": listed,
    })
}

pub fn species_breakdown(world: &World, limit: usize) -> Value {
    breakdown(
        world,
        limit,
        |c| u64::from(c.species_id),
        |c| c.lineage_id,
        "species_id",
        "lineages",
    )
}

pub fn lineage_breakdown(world: &World, limit: usize) -> Value {
    breakdown(
        world,
        limit,
        |c| c.lineage_id,
        |c| u64::from(c.species_id),
        "lineage_id",
        "species",
    )
}

#[cfg(test)]
#[path = "summary_tests.rs"]
mod tests;
