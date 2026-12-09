//! Registry of genome genes an agent may overwrite on living cells, with the
//! same clamps mutation applies, the phenotype fields that mirror them and
//! the per-slot GPU copies that must follow an edit.

use bioscape::sim::summary::{neuron_model_name, parse_neuron_model};
use bioscape::sim::World;
use bioscape::{
    Cell, Genome, ADHESION_TYPE_COUNT, HUE_RANGE, MAX_ALTRUISM_SHARE_FRAC, MAX_ATTACK_GATE,
    MAX_BIRTH_ENERGY, MAX_BODY_HEIGHT, MAX_BODY_LENGTH, MAX_BODY_WIDTH, MAX_BOND_ALIGN_GAIN,
    MAX_BOND_DAMPING, MAX_BOND_STIFFNESS, MAX_DEFENSE_CONTRIBUTION, MAX_LEARNING_RATE,
    MAX_PREDATION_SIZE_RATIO, MAX_REPRODUCE_AT_ENERGY, MAX_SHELL_THICKNESS, MAX_SPEED,
    MAX_SPIKE_LENGTH, MAX_TRACE_DECAY_PER_SEC, MIN_ALTRUISM_SHARE_FRAC, MIN_ATTACK_GATE,
    MIN_BIRTH_ENERGY, MIN_BODY_HEIGHT, MIN_BODY_LENGTH, MIN_BODY_WIDTH, MIN_BOND_DAMPING,
    MIN_BOND_STIFFNESS, MIN_DEFENSE_CONTRIBUTION, MIN_LEARNING_RATE, MIN_PREDATION_SIZE_RATIO,
    MIN_REPRODUCE_AT_ENERGY, MIN_SHELL_THICKNESS, MIN_SPEED, MIN_SPIKE_LENGTH,
    MIN_TRACE_DECAY_PER_SEC, MIN_TURN_RATE, MIN_VISION, REPRODUCE_BIRTH_SAFETY_MARGIN,
};
use serde_json::{json, Value};

pub(super) enum GeneKind {
    F32(fn(&mut Genome, f32)),
    U8(fn(&mut Genome, u8)),
    Model,
}

pub(super) struct GeneDef {
    pub name: &'static str,
    pub description: &'static str,
    pub min: f32,
    pub max: f32,
    pub kind: GeneKind,
    /// Copies the gene into the living phenotype (body genes); `None` for
    /// genes the sim reads straight from the genome.
    pub phenotype: Option<fn(&mut Cell)>,
}

const fn f32g(
    name: &'static str,
    description: &'static str,
    min: f32,
    max: f32,
    set: fn(&mut Genome, f32),
) -> GeneDef {
    GeneDef {
        name,
        description,
        min,
        max,
        kind: GeneKind::F32(set),
        phenotype: None,
    }
}

const fn body(
    name: &'static str,
    description: &'static str,
    min: f32,
    max: f32,
    set: fn(&mut Genome, f32),
    phenotype: fn(&mut Cell),
) -> GeneDef {
    GeneDef {
        name,
        description,
        min,
        max,
        kind: GeneKind::F32(set),
        phenotype: Some(phenotype),
    }
}

pub(super) fn definitions() -> Vec<GeneDef> {
    vec![
        f32g("max_speed", "Top speed; thrust scales with its square.", MIN_SPEED, MAX_SPEED, |g, v| g.max_speed = v),
        f32g("vision_radius", "Sensing radius for cells and food (world units).", MIN_VISION, f32::INFINITY, |g, v| g.vision_radius = v),
        f32g("turn_rate", "Angular acceleration gain for turning and pitching.", MIN_TURN_RATE, f32::INFINITY, |g, v| g.turn_rate = v),
        body("body_length", "Ellipsoid length (also set on the living phenotype).", MIN_BODY_LENGTH, MAX_BODY_LENGTH, |g, v| g.body_length = v, |c| c.phenotype.body_length = c.genome.body_length),
        body("body_width", "Ellipsoid width (also set on the living phenotype).", MIN_BODY_WIDTH, MAX_BODY_WIDTH, |g, v| g.body_width = v, |c| c.phenotype.body_width = c.genome.body_width),
        body("body_height", "Ellipsoid height (also set on the living phenotype).", MIN_BODY_HEIGHT, MAX_BODY_HEIGHT, |g, v| g.body_height = v, |c| c.phenotype.body_height = c.genome.body_height),
        body("shell_thickness", "Passive damage absorber with a maintenance cost (also set on the living phenotype).", MIN_SHELL_THICKNESS, MAX_SHELL_THICKNESS, |g, v| g.shell_thickness = v, |c| c.phenotype.shell_thickness = c.genome.shell_thickness),
        body("spike_length", "Primary spike length (also set on the living phenotype).", MIN_SPIKE_LENGTH, MAX_SPIKE_LENGTH, |g, v| g.spikes[0].length = v, |c| c.phenotype.spikes[0].length = c.genome.spikes[0].length),
        f32g("carnivore_score", "Diet: 0 pure herbivore, 1 pure carnivore.", 0.0, 1.0, |g, v| g.carnivore_score = v),
        f32g("sexual_pref", "Probability a fertile cell seeks a mate (1) instead of dividing (0). Overridden while sexual_pref_lock is set.", 0.0, 1.0, |g, v| g.sexual_pref = v),
        f32g("bond_inherit_pref", "Probability a division daughter stays bonded to its parent.", 0.0, 1.0, |g, v| g.bond_inherit_pref = v),
        f32g("altruism_share_frac", "Food share rate toward bonded partners.", MIN_ALTRUISM_SHARE_FRAC, MAX_ALTRUISM_SHARE_FRAC, |g, v| g.altruism_share_frac = v),
        f32g("defense_contribution", "Defense donated to bonded partners against predation.", MIN_DEFENSE_CONTRIBUTION, MAX_DEFENSE_CONTRIBUTION, |g, v| g.defense_contribution = v),
        f32g("attack_gate", "Brain attack output must exceed this to predate (low = trigger-happy).", MIN_ATTACK_GATE, MAX_ATTACK_GATE, |g, v| g.attack_gate = v),
        f32g("predation_size_ratio", "Attacker must be at least this many times the victim's size.", MIN_PREDATION_SIZE_RATIO, MAX_PREDATION_SIZE_RATIO, |g, v| g.predation_size_ratio = v),
        f32g("align_gain", "Heading coupling toward bonded partners (rad/s).", 0.0, MAX_BOND_ALIGN_GAIN, |g, v| g.align_gain = v),
        f32g("reproduce_at_energy", "Energy threshold for reproduction (r/K axis).", MIN_REPRODUCE_AT_ENERGY, MAX_REPRODUCE_AT_ENERGY, |g, v| g.reproduce_at_energy = v),
        f32g("birth_energy", "Energy each parent gives one offspring (kept ≤ (reproduce_at_energy − safety margin)/2).", MIN_BIRTH_ENERGY, MAX_BIRTH_ENERGY, |g, v| g.birth_energy = v),
        f32g("learning_rate", "Hebbian learning rate of the living brain.", MIN_LEARNING_RATE, MAX_LEARNING_RATE, |g, v| g.learning_rate = v),
        f32g("trace_decay_per_sec", "Eligibility-trace decay (1/s).", MIN_TRACE_DECAY_PER_SEC, MAX_TRACE_DECAY_PER_SEC, |g, v| g.trace_decay_per_sec = v),
        f32g("bond_stiffness", "Spring stiffness this cell brings to new bonds.", MIN_BOND_STIFFNESS, MAX_BOND_STIFFNESS, |g, v| g.bond_stiffness = v),
        f32g("bond_damping", "Spring damping this cell brings to new bonds.", MIN_BOND_DAMPING, MAX_BOND_DAMPING, |g, v| g.bond_damping = v),
        f32g("division_angle", "Budding angle of inheriting division daughters (rad, relative to heading).", -std::f32::consts::PI, std::f32::consts::PI, |g, v| g.division_angle = v),
        f32g("color_hue", "Pigment hue in degrees (visual only).", 0.0, HUE_RANGE, |g, v| g.color_hue = v),
        GeneDef {
            name: "adhesion_type",
            description: "Cadherin-like token 0..7: same-type cells attract and may bond, cross-type repel.",
            min: 0.0,
            max: (ADHESION_TYPE_COUNT - 1) as f32,
            kind: GeneKind::U8(|g, v| g.adhesion_type = v),
            phenotype: None,
        },
        GeneDef {
            name: "neuron_model",
            description: "Hidden-layer model: perceptron or izhikevich (spiking + STDP).",
            min: 0.0,
            max: 1.0,
            kind: GeneKind::Model,
            phenotype: None,
        },
    ]
}

pub(super) fn find(name: &str) -> Option<GeneDef> {
    definitions().into_iter().find(|d| d.name == name)
}

pub(super) fn describe() -> Vec<Value> {
    definitions()
        .iter()
        .map(|d| {
            let ty = match d.kind {
                GeneKind::F32(_) => "number",
                GeneKind::U8(_) => "integer",
                GeneKind::Model => "string",
            };
            let mut v = json!({"name": d.name, "type": ty, "description": d.description});
            if d.min.is_finite() {
                v["min"] = json!(d.min);
            }
            if d.max.is_finite() {
                v["max"] = json!(d.max);
            }
            if matches!(d.kind, GeneKind::Model) {
                v["choices"] = json!(["perceptron", "izhikevich"]);
            }
            v
        })
        .collect()
}

/// Write one gene into `genome`; returns the stored (clamped) value.
pub(super) fn set_gene(genome: &mut Genome, def: &GeneDef, value: &Value) -> Result<Value, String> {
    match &def.kind {
        GeneKind::F32(set) => {
            let x = value
                .as_f64()
                .filter(|x| x.is_finite())
                .ok_or_else(|| format!("gene `{}` expects a number, got {value}", def.name))?;
            let x = (x as f32).clamp(def.min, def.max);
            set(genome, x);
            Ok(json!(x))
        }
        GeneKind::U8(set) => {
            let x = value
                .as_f64()
                .filter(|x| x.is_finite())
                .ok_or_else(|| format!("gene `{}` expects an integer, got {value}", def.name))?;
            let x = x.round().clamp(f64::from(def.min), f64::from(def.max)) as u8;
            set(genome, x);
            Ok(json!(x))
        }
        GeneKind::Model => {
            let model = match value {
                Value::String(s) => parse_neuron_model(s),
                other => other
                    .as_u64()
                    .and_then(|m| parse_neuron_model(&m.to_string())),
            }
            .ok_or_else(|| {
                format!("gene `neuron_model` expects perceptron|izhikevich, got {value}")
            })?;
            genome.neuron_model = model;
            Ok(json!(neuron_model_name(model)))
        }
    }
}

/// Re-establish the genome invariants and push the per-slot GPU copies of
/// the genes the shaders keep resident after an edit of cell `idx`.
pub(super) fn finish_cell_edit(world: &mut World, idx: usize) {
    let cell = &mut world.cells[idx];
    let birth_cap = ((cell.genome.reproduce_at_energy - REPRODUCE_BIRTH_SAFETY_MARGIN) * 0.5)
        .max(MIN_BIRTH_ENERGY);
    cell.genome.birth_energy = cell.genome.birth_energy.min(birth_cap);
    let genome = cell.genome;
    if let Some(gpu) = world.gpu_full.as_ref() {
        gpu.cells.upload_turn_rate_at(idx, genome.turn_rate);
        gpu.cells
            .upload_rates_at(idx, genome.learning_rate, genome.trace_decay_per_sec);
        gpu.cells
            .upload_reproduce_at_energy_at(idx, genome.reproduce_at_energy);
        gpu.cells
            .upload_neuron_model_at(idx, genome.neuron_model.as_u32());
    }
}
