//! Registry of live-tunable `World` fields (and mutation sigmas) so an agent
//! can discover, read and set them by name with the same clamping the CLI
//! flags apply.

use bioscape::sim::World;
use bioscape::{
    FOOD_FACTOR_MULT_MAX, MAX_BOND_ALIGN_GAIN, N_REWARD_KINDS, SPECIATION_THRESHOLD_MAX,
    SPECIATION_THRESHOLD_MIN,
};
use serde_json::{json, Value};

pub(super) enum Kind {
    F32 {
        get: fn(&World) -> f32,
        set: fn(&mut World, f32),
        min: f32,
        max: f32,
    },
    Bool {
        get: fn(&World) -> bool,
        set: fn(&mut World, bool),
    },
    /// Optional pin; `null` releases it.
    OptF32 {
        get: fn(&World) -> Option<f32>,
        set: fn(&mut World, Option<f32>),
        min: f32,
        max: f32,
    },
    /// Capped by the GPU slot capacity allocated at startup.
    MaxPopulation,
    SizeGate,
    F32Array {
        get: fn(&World) -> Vec<f32>,
        set: fn(&mut World, &[f32]),
        len: usize,
        min: f32,
        max: f32,
    },
}

pub(super) struct ParamDef {
    pub name: &'static str,
    pub description: &'static str,
    pub kind: Kind,
}

const fn f32p(
    name: &'static str,
    description: &'static str,
    min: f32,
    max: f32,
    get: fn(&World) -> f32,
    set: fn(&mut World, f32),
) -> ParamDef {
    ParamDef {
        name,
        description,
        kind: Kind::F32 { get, set, min, max },
    }
}

const fn boolp(
    name: &'static str,
    description: &'static str,
    get: fn(&World) -> bool,
    set: fn(&mut World, bool),
) -> ParamDef {
    ParamDef {
        name,
        description,
        kind: Kind::Bool { get, set },
    }
}

macro_rules! sigma {
    ($field:ident, $desc:expr, $max:expr) => {
        f32p(
            concat!("mutation.", stringify!($field)),
            $desc,
            0.0,
            $max,
            |w| w.mutation_config.$field,
            |w, v| w.mutation_config.$field = v,
        )
    };
}

pub(super) const SIZE_GATE_NAMES: [&str; 3] = ["tissue", "cell", "symmetric"];

pub(super) fn definitions() -> Vec<ParamDef> {
    vec![
        f32p("predation_gain_mult", "Multiplier on energy an attacker gains per predation tick (1 = baseline).", 0.0, 100.0, |w| w.predation_gain_mult, |w, v| w.predation_gain_mult = v),
        f32p("predation_drain_mult", "Multiplier on energy a victim loses per predation tick (1 = baseline).", 0.0, 100.0, |w| w.predation_drain_mult, |w, v| w.predation_drain_mult = v),
        f32p("food_factor_mult", "Multiplier on the food influx and its standing target (1 = baseline; <1 scarcity, >1 abundance).", 0.0, FOOD_FACTOR_MULT_MAX, |w| w.food_factor_mult, |w, v| w.food_factor_mult = v),
        f32p("brain_cost_per_util", "Energy per unit of hidden-neuron utilization per second; 0 = brains are free.", 0.0, 10.0, |w| w.brain_cost_per_util, |w, v| w.brain_cost_per_util = v),
        f32p("basal_drain_per_sec", "Brain-independent energy drain per cell per second (drives turnover).", 0.0, 100.0, |w| w.basal_drain_per_sec, |w, v| w.basal_drain_per_sec = v),
        f32p("lifespan_median_gens", "Median lifespan in generations under the age hazard (death chance rises with age, independent of energy); 0 = off.", 0.0, 10000.0, |w| w.lifespan_median_gens, |w, v| w.lifespan_median_gens = v),
        f32p("lesion_fraction", "Lesion assay: share of cells run with the hidden layer off (picked by cell id, not heritable); get_stats `lesion` compares their births and deaths with the rest. 0 = off.", 0.0, 1.0, |w| w.lesion_fraction, |w, v| w.lesion_fraction = v),
        f32p("birth_body_cost", "Energy a birth locks into the newborn's body on top of birth_energy (a dividing parent pays all of it, mating parents half each); the default equals what a death returns as carrion. 0 = bodies are free.", 0.0, 1000.0, |w| w.birth_body_cost, |w, v| w.birth_body_cost = v),
        f32p("elite_reinject_fraction", "Share of mating births replaced by a mutated MAP-Elites archive genome.", 0.0, 1.0, |w| w.elite_reinject_fraction, |w, v| w.elite_reinject_fraction = v),
        boolp("regrowth_enabled", "Depletable plant-food resource field: eating depletes a grid cell, it regrows logistically and gates spawning.", |w| w.regrowth_enabled, |w, v| w.regrowth_enabled = v),
        f32p("regrowth_rate_per_sec", "Logistic regrowth rate of the resource field (1/s).", 0.0, 10.0, |w| w.regrowth_rate_per_sec, |w, v| w.regrowth_rate_per_sec = v),
        f32p("regrowth_depletion_per_food", "Resource removed from a grid cell per plant eaten.", 0.0, 10.0, |w| w.regrowth_depletion_per_food, |w, v| w.regrowth_depletion_per_food = v),
        f32p("food_patch_drift", "Drift of the fertile/barren patch pattern, radians per generation (applied at generation boundaries).", -10.0, 10.0, |w| w.food_patch_drift, |w, v| w.food_patch_drift = v),
        f32p("food_patch_contrast", "Desert strength of the patch pattern: 0 uniform food, 1 barren regions spawn nothing.", 0.0, 1.0, |w| w.food_patch_contrast, |w, v| w.food_patch_contrast = v),
        f32p("food_sink_rate", "Units per second all food sinks at (8 = baseline, gathers on the floor; 0 = floats where it spawned).", 0.0, 50.0, |w| w.food_sink_rate, |w, v| w.food_sink_rate = v),
        f32p("pack_flank_bonus", "Energy bonus for attacks hitting a victim from two sides in one tick; 0 disables.", 0.0, 10.0, |w| w.pack_flank_bonus, |w, v| w.pack_flank_bonus = v),
        ParamDef { name: "size_gate_mode", description: "Predation size-gate operands: tissue (attacker tissue vs victim cell), cell (cell vs cell) or symmetric (tissue vs tissue).", kind: Kind::SizeGate },
        f32p("defense_floor", "Floor of the bonded-defense multiplier on predation damage; 1 switches partner defense off.", 0.0, 1.0, |w| w.defense_floor, |w, v| w.defense_floor = v),
        f32p("spike_cost_per_sec", "Spine maintenance energy per unit length per second.", 0.0, 10.0, |w| w.spike_cost_per_sec, |w, v| w.spike_cost_per_sec = v),
        f32p("spike_defense_gain", "A victim spine aimed at the attacker scales the bite by 1/(1 + gain × aimed length); 0 disables.", 0.0, 10.0, |w| w.spike_defense_gain, |w, v| w.spike_defense_gain = v),
        boolp("birth_needs_space", "Newborns are placed only into free space; refused births refund the parents.", |w| w.birth_needs_space, |w, v| w.birth_needs_space = v),
        f32p("birth_space_fraction", "Free = no occupant closer than this fraction of the contact distance.", 0.0, 10.0, |w| w.birth_space_fraction, |w, v| w.birth_space_fraction = v),
        boolp("kin_filter", "Bonded food sharing restricted to the donor's family (kin_key).", |w| w.kin_filter, |w, v| w.kin_filter = v),
        f32p("mating_radius", "Distance within which fertile cells can mate (world units).", 1.0, 2000.0, |w| w.mating_radius, |w, v| w.mating_radius = v),
        ParamDef { name: "max_population", description: "Population cap for births; cannot exceed the GPU slot capacity allocated at startup (raise it via set_config + restart).", kind: Kind::MaxPopulation },
        f32p("speciation_threshold", "CPPN compatibility distance below which cells share a species. Adapted every generation toward the species target, so a set value only seeds the next adaptation.", SPECIATION_THRESHOLD_MIN, SPECIATION_THRESHOLD_MAX, |w| w.speciation_threshold, |w, v| w.speciation_threshold = v),
        f32p("density_factor", "Current food density factor (seasonal × shocks × scarcity); recomputed at every generation boundary, so a set value lasts the current generation.", 0.0, 10.0, |w| w.density_factor, |w, v| w.density_factor = v),
        ParamDef { name: "sexual_pref_lock", description: "Pin sexual_pref of every cell and newborn: 1 obligate sex, 0 obligate division; null releases the pin.", kind: Kind::OptF32 { get: |w| w.sexual_pref_lock, set: |w, v| w.set_sexual_pref_lock(v), min: 0.0, max: 1.0 } },
        f32p("bond_align_gain", "Heading coupling along bonds (rad/s per unit sin Δθ) written into every living cell's align_gain gene; mutation keeps drifting it afterwards.", 0.0, MAX_BOND_ALIGN_GAIN, |w| w.bond_align_gain, |w, v| w.set_bond_align_gain(v)),
        sigma!(sigma_speed, "Mutation sigma of max_speed per birth.", 100.0),
        sigma!(sigma_hue, "Mutation sigma of color_hue.", 360.0),
        sigma!(sigma_vision, "Mutation sigma of vision_radius.", 100.0),
        sigma!(sigma_turn_rate, "Mutation sigma of turn_rate.", 10.0),
        sigma!(sigma_body_length, "Mutation sigma of body_length.", 5.0),
        sigma!(sigma_body_width, "Mutation sigma of body_width.", 5.0),
        sigma!(sigma_body_height, "Mutation sigma of body_height.", 5.0),
        sigma!(sigma_spike_length, "Mutation sigma of the primary spike length.", 5.0),
        sigma!(sigma_shell, "Mutation sigma of shell_thickness.", 5.0),
        sigma!(sigma_brain, "Mutation sigma of CPPN link weights (brain template).", 10.0),
        sigma!(adhesion_flip_rate, "Per-child probability of flipping adhesion_type.", 1.0),
        sigma!(sigma_bond_stiffness, "Mutation sigma of bond_stiffness.", 1000.0),
        sigma!(sigma_bond_damping, "Mutation sigma of bond_damping.", 1000.0),
        sigma!(hidden_n_step_rate, "Per-child probability of a ±1 step in hidden neuron count (0 freezes topology).", 1.0),
        sigma!(sigma_vision_fov, "Mutation sigma of vision_fov (gene currently unused by the GPU sensor path).", 10.0),
        sigma!(sigma_thermal_optimum, "Mutation sigma of thermal_optimum (gene currently unused by the GPU path).", 100.0),
        sigma!(sigma_carnivore_score, "Mutation sigma of carnivore_score (diet).", 1.0),
        sigma!(sigma_sensor_gain, "Mutation sigma of per-category sensor gains (gene currently unused by the GPU path).", 10.0),
        sigma!(spike_count_mutation_rate, "Per-child probability of spike_count stepping ±1.", 1.0),
        sigma!(sigma_spike_orientation, "Mutation sigma of spike azimuth/elevation (rad).", 10.0),
        sigma!(sigma_spike_complexity, "Mutation sigma of spike complexity.", 1.0),
        sigma!(sigma_spike_length_secondary, "Mutation sigma of secondary spike lengths.", 5.0),
        sigma!(sigma_learning_rate, "Mutation sigma of the Hebbian learning_rate.", 1.0),
        sigma!(sigma_trace_decay, "Mutation sigma of trace_decay_per_sec.", 10.0),
        sigma!(model_flip_rate, "Per-child probability of flipping neuron_model (perceptron ↔ izhikevich).", 1.0),
        sigma!(sigma_stdp_a, "Mutation sigma of STDP magnitudes.", 1.0),
        sigma!(sigma_stdp_tau, "Mutation sigma of the STDP time window (ticks).", 100.0),
        sigma!(sigma_reproduce_at_energy, "Mutation sigma of reproduce_at_energy.", 100.0),
        sigma!(sigma_birth_energy, "Mutation sigma of birth_energy.", 100.0),
        sigma!(sigma_altruism_share_frac, "Mutation sigma of altruism_share_frac.", 10.0),
        sigma!(sigma_sexual_pref, "Mutation sigma of sexual_pref.", 1.0),
        sigma!(sigma_bond_inherit_pref, "Mutation sigma of bond_inherit_pref.", 1.0),
        sigma!(sigma_division_angle, "Mutation sigma of division_angle (rad).", 10.0),
        sigma!(sigma_cluster_share_bonus, "Mutation sigma of cluster_share_bonus (vestigial gene).", 1.0),
        sigma!(sigma_attack_gate, "Mutation sigma of attack_gate.", 1.0),
        sigma!(sigma_predation_size_ratio, "Mutation sigma of predation_size_ratio.", 5.0),
        sigma!(sigma_defense_contribution, "Mutation sigma of defense_contribution.", 1.0),
        sigma!(sigma_align_gain, "Mutation sigma of align_gain (0 freezes the gene).", 10.0),
        ParamDef {
            name: "mutation.sigma_reward_weights",
            description: "Per-kind mutation sigmas of reward_weights (9 values: eat_food, novelty, predation, escaped_attack, damage, bond_formed, mate_signal_accepted, hazard_avoided, threat_escaped).",
            kind: Kind::F32Array {
                get: |w| w.mutation_config.sigma_reward_weights.to_vec(),
                set: |w, v| {
                    for (slot, x) in w.mutation_config.sigma_reward_weights.iter_mut().zip(v) {
                        *slot = *x;
                    }
                },
                len: N_REWARD_KINDS,
                min: 0.0,
                max: 10.0,
            },
        },
    ]
}

pub(super) fn find(name: &str) -> Option<ParamDef> {
    definitions().into_iter().find(|d| d.name == name)
}

pub(super) fn gpu_capacity(world: &World) -> Option<usize> {
    world.gpu_full.as_ref().map(|g| g.cells.capacity())
}

pub(super) fn get_value(world: &World, def: &ParamDef) -> Value {
    match &def.kind {
        Kind::F32 { get, .. } => json!(get(world)),
        Kind::Bool { get, .. } => json!(get(world)),
        Kind::OptF32 { get, .. } => json!(get(world)),
        Kind::MaxPopulation => json!(world.max_population),
        Kind::SizeGate => json!(SIZE_GATE_NAMES
            .get(world.size_gate_mode as usize)
            .copied()
            .unwrap_or("tissue")),
        Kind::F32Array { get, .. } => json!(get(world)),
    }
}

fn number(value: &Value, name: &str) -> Result<f32, String> {
    match value.as_f64() {
        Some(x) if x.is_finite() => Ok(x as f32),
        _ => Err(format!("`{name}` expects a number, got {value}")),
    }
}

/// Apply one parameter; returns the value actually stored (after clamping).
pub(super) fn set_value(world: &mut World, name: &str, value: &Value) -> Result<Value, String> {
    let def = find(name)
        .ok_or_else(|| format!("unknown parameter `{name}` (see get_params for the list)"))?;
    match &def.kind {
        Kind::F32 { set, min, max, .. } => {
            let x = number(value, name)?.clamp(*min, *max);
            set(world, x);
            Ok(json!(x))
        }
        Kind::Bool { set, .. } => {
            let b = value
                .as_bool()
                .ok_or_else(|| format!("`{name}` expects true/false, got {value}"))?;
            set(world, b);
            Ok(json!(b))
        }
        Kind::OptF32 { set, min, max, .. } => {
            let x = if value.is_null() {
                None
            } else {
                Some(number(value, name)?.clamp(*min, *max))
            };
            set(world, x);
            Ok(json!(x))
        }
        Kind::MaxPopulation => {
            let requested = value
                .as_u64()
                .or_else(|| {
                    value
                        .as_f64()
                        .filter(|x| x.fract() == 0.0 && *x >= 0.0)
                        .map(|x| x as u64)
                })
                .ok_or_else(|| format!("`{name}` expects a non-negative integer, got {value}"))?
                as usize;
            let cap = gpu_capacity(world).unwrap_or(usize::MAX);
            let applied = requested.clamp(1, cap);
            world.max_population = applied;
            Ok(json!(applied))
        }
        Kind::SizeGate => {
            let mode = match value {
                Value::String(s) => SIZE_GATE_NAMES
                    .iter()
                    .position(|n| n.eq_ignore_ascii_case(s))
                    .ok_or_else(|| format!("`{name}` expects tissue|cell|symmetric, got {s:?}"))?,
                other => other
                    .as_u64()
                    .filter(|m| *m < 3)
                    .map(|m| m as usize)
                    .ok_or_else(|| {
                        format!("`{name}` expects tissue|cell|symmetric or 0..2, got {other}")
                    })?,
            };
            world.size_gate_mode = mode as u32;
            Ok(json!(SIZE_GATE_NAMES[mode]))
        }
        Kind::F32Array {
            set, len, min, max, ..
        } => {
            let items = value
                .as_array()
                .ok_or_else(|| format!("`{name}` expects an array of {len} numbers"))?;
            if items.len() != *len {
                return Err(format!(
                    "`{name}` expects exactly {len} numbers, got {}",
                    items.len()
                ));
            }
            let mut out = Vec::with_capacity(*len);
            for item in items {
                out.push(number(item, name)?.clamp(*min, *max));
            }
            set(world, &out);
            Ok(json!(out))
        }
    }
}

/// Every parameter with its current value and range, for `get_params`.
pub(super) fn describe(world: &World) -> Vec<Value> {
    definitions()
        .iter()
        .map(|def| {
            let mut v = json!({
                "name": def.name,
                "value": get_value(world, def),
                "description": def.description,
            });
            match &def.kind {
                Kind::F32 { min, max, .. } | Kind::OptF32 { min, max, .. } => {
                    v["type"] = json!("number");
                    v["min"] = json!(min);
                    v["max"] = json!(max);
                }
                Kind::Bool { .. } => v["type"] = json!("boolean"),
                Kind::MaxPopulation => {
                    v["type"] = json!("integer");
                    v["min"] = json!(1);
                    v["max"] = json!(gpu_capacity(world));
                }
                Kind::SizeGate => {
                    v["type"] = json!("string");
                    v["choices"] = json!(SIZE_GATE_NAMES);
                }
                Kind::F32Array { len, min, max, .. } => {
                    v["type"] = json!(format!("array[{len}]"));
                    v["min"] = json!(min);
                    v["max"] = json!(max);
                }
            }
            if matches!(def.kind, Kind::OptF32 { .. }) {
                v["nullable"] = json!(true);
            }
            v
        })
        .collect()
}
