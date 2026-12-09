//! Headless harness — pure simulation loop, no Bevy renderer.
//!
//! Usage: `cargo run --release --bin headless -- [seed] [max_gens] [out_path]`
//! Defaults: seed=0, max_gens=500, out_path=run_seed{seed}.csv
//!
//! Logs per-generation stats (cell_count, mean/dev for max_speed/vision/body_size,
//! food count, density factor) to CSV. Reproducible: same seed → identical run.

use super::price::{PriceTerms, PriceWindow, PRICE_TRAITS};
use crate::{
    gpu::{
        generate_curl_flow_field, BrainGpu, BrownianGpu, CellsGpu, CollisionGpu, CppnGpu,
        EatFoodGpu, EatFoodParamsGpu, ExcitabilityGpu, FieldGpu, FoodSpawnGpu, FoodSpawnParamsGpu,
        GpuContext, GpuFullScratch, GpuProfiler, HebbianGpu, IzhikevichGpu, MotorGpu,
        PopulateInputsGpu, PopulateInputsParams, PredateGpu, PredateParamsGpu, SensorGatherGpu,
        SensorParamsGpu, SpatialHashGpu, StdpApplyGpu, StdpEncodePreGpu, StdpStepGpu, StepGpu,
        StepParamsGpu, SynapticScaleGpu,
    },
    FlushMode, RewardAccumulator, RewardKind, ACTIVITY_EMA_ALPHA, AGE_DECAY_PER_SEC,
    ATTACK_COST_PER_SEC, BRAIN_INPUTS_SENSORY, BRAIN_OUTPUTS, CARRION_FOOD_VALUE,
    DAMAGE_NORMALIZATION_GAIN, DEFAULT_STDP_A_MINUS, DEFAULT_STDP_A_PLUS, DENSITY_NORM_COUNT,
    DRAG_COEFFICIENT, ESCAPE_COOLDOWN_TICKS, ESCAPE_STREAK_THRESHOLD, EXCITABILITY_DRIFT_PER_TICK,
    FLOW_MAGNITUDE, FLOW_SCALE, FOOD_DECAY_PER_SEC, GRAM_SCHMIDT_STRENGTH, GRAVITY as PHYS_GRAVITY,
    GS_PERIOD_TICKS, LATERAL_INHIBITION_ALPHA, PHEROMONE_NORMALIZATION_GAIN, PLANT_FOOD_VALUE,
    PREDATION_REWARD_MAX, SCALING_PERIOD_TICKS, SCARCITY_FLOOR, SCARCITY_RAMP_END_GEN,
    SHELL_COST_PER_SEC, SMELL_NORMALIZATION_GAIN, THERMAL_NOISE,
    THERMAL_PERTURBATION_AMP, THERMAL_PERTURBATION_SOURCES_PER_GEN, VELOCITY_CAP_FACTOR,
    WEIGHT_DECAY_PER_TICK, W_NORM_CAP, W_NORM_FLOOR,
};
use crate::{
    reject_food_for_richness, Bond, Cell, CoopFood, EventCalendar, Food, MazeDifficulty,
    ObstacleField, ResourceField, RipeningFood, ShockEvent, ShockKind, SimClock, SmellField,
    SpatialGrid, WorldMap, BOND_BREAK_THRESHOLD, BOND_FORMATION_COST, BOND_FORM_THRESHOLD,
    BOND_FORM_TICKS, BOND_MAINTENANCE_PER_SEC, BRAIN_RECURRENT, CARRION_FOOD_COUNT, CELL_RADIUS,
    CONTACT_DECAY_TICKS, COOP_FOOD_MAX_CONCURRENT, COOP_FOOD_SPAWN_RATE_PER_TICK, CYCLE_AMPLITUDE,
    CYCLE_GEN_PERIOD, EAT_RADIUS, FIXED_TIMESTEP_HZ, FOOD_SPAWN_RATE, GENERATIONS_PER_EPOCH,
    GRID_CELL_SIZE, HAZARD_AMP, HAZARD_DRAIN_PER_SEC, HAZARD_FLOOR, MATING_COOLDOWN_TICKS,
    MATING_PHEROMONE_THRESHOLD, MAX_BONDS_PER_CELL, MAX_SPAWN_ATTEMPTS, N_PHEROMONE_CHANNELS,
    PHEROMONE_BASELINE_EMIT, PHEROMONE_BRAIN_MOD, PHEROMONE_COST_PER_RATE, PHEROMONE_DECAY_PER_CH,
    PHEROMONE_DIFFUSION_PER_CH, PHEROMONE_GRID_RES, PHEROMONE_GRID_RES_Z, PHEROMONE_SAMPLE_EPSILON,
    PHYSICS_CONFIG, SMELL_DECAY, SMELL_DIFFUSION, SMELL_GRID_RES, SMELL_GRID_RES_Z, SMELL_PER_FOOD,
    SMELL_SAMPLE_EPSILON, TICKS_PER_GENERATION, VIBRATION_DECAY, VIBRATION_DIFFUSION,
    VIBRATION_GRID_RES, VIBRATION_GRID_RES_Z, VIBRATION_SAMPLE_EPSILON, WORLD_HALF,
    WORLD_MAP_BASE_RES, WORLD_MAP_BASE_RES_Z, WORLD_MAP_FOOD_AMP, WORLD_MAP_FOOD_FLOOR,
    WORLD_MAP_RES, WORLD_MAP_RES_Z, WORLD_UNITS_PER_FOOD,
};
use crate::{BRAIN_HIDDEN, BRAIN_INPUTS};
use rand::RngExt;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::io::Write;
use std::path::Path;
use std::time::Instant;

/// Sprint 48: versioned binary header pro checkpoint files.
/// Sprint 66 bump: Cell rozšířen o `cell_id` + `bonds`, BRAIN_OUTPUTS 9→10.
/// Sprint 68 bump: Genome rozšířen o `bond_stiffness` + `bond_damping`,
/// Bond rozšířen o `stiffness` + `damping`. Starší V1/V2 už nelze
/// deserializovat — load vrací error.
/// Sprint 103 bump: BRAIN_HIDDEN 32→50, BRAIN_INPUTS 53→71. Brain weight
/// arrays resize → V3 savefiles incompatible.
/// Sprint 126 bump: multi-channel pheromones (3 fields), BRAIN_INPUTS_SENSORY
/// 21→27, BRAIN_INPUTS 71→77, BRAIN_OUTPUTS 10→12. V4 savefiles incompatible.
const CHECKPOINT_MAGIC: &[u8; 8] = b"BIOSCP01";
/// V6: Cell.last_best_food_d2 added. `serde(default)` zajistí backward-compat
/// při deserializaci V5 dat (default = f32::MAX → eat_food skip vždy v 1. ticku
/// po loadu, neutral, brain_act nastaví v 1. ticku).
/// V7: vibration sensing — new `vibration` SmellField, BRAIN_INPUTS_SENSORY
/// 29→33, BRAIN_INPUTS 74→78, `Genome.sensor_gains` 3→4 (Mechano added). V6
/// savefiles incompatible (brain weight matrices resize).
/// V8: per-cell `xoshiro_state` added to `Cell` for unified CPU/GPU brownian
/// RNG stream. V7 saves would deserialize via `serde(default)` to identical
/// sentinel state across cells — that would make every cell move in noise
/// lockstep, so we force-fail the version mismatch instead.
/// V10: brain-controlled vibration emit — `BRAIN_OUTPUTS 14→15` resizes
/// `Brain.w2`, `b2`, `trace_w2`, and `Cell.last_outputs`. V9 weight matrices
/// don't match the new shape; force version mismatch rather than silently
/// truncate / pad.
// S203: removed 2 symbiont brain-input slots → BRAIN_INPUTS 86→84, w1 reshaped.
// S213+: added 1 coop-call sensory slot → BRAIN_INPUTS 84→85, w1 reshaped again.
// Bonds dropped their stored rest length (they target the touching distance).
// V17: depletable plant-food `ResourceField` persisted.
const CHECKPOINT_VERSION: u32 = 18;

/// Sprint 48: serializovatelný snapshot sim state. Skip fields:
/// - SpatialGrid (rebuild from cells/foods on load)
/// - bench_timings (per-tick diagnostic, ne state)
/// - GPU subsystémy (re-init on load)
/// - scratch Vecs (re-alloc lazily)
/// RNG state se NEUKLÁDÁ — load resetuje RNG ze --seed argument. Pro full
/// reproducibility add chacha state serializace v pozdějším sprintu.
#[derive(Serialize, Deserialize)]
pub struct Checkpoint {
    pub version: u32,
    pub cells: Vec<Cell>,
    pub foods: Vec<Food>,
    pub clock: SimClock,
    pub density_factor: f32,
    pub smell: SmellField,
    /// Sprint 126: multi-channel pheromone fields. Backward-compat: starší
    /// V4 checkpointy s `pheromone: SmellField` (ch0 only) už nelze
    /// deserializovat — version bump.
    pub pheromone_fields: Vec<SmellField>,
    /// V7: motion-driven mechanosensory field. Same 3D scalar SmellField
    /// type, different decay/diffusion constants. Persisted because the
    /// field carries state across the generation boundary (it does not
    /// reset).
    pub vibration: SmellField,
    pub map: WorldMap,
    pub births_gen: u64,
    pub deaths_gen: u64,
    pub fertile_ticks_gen: u64,
    pub predation_events_gen: u64,
    pub mating_radius: f32,
    pub max_population: usize,
    /// Maze layout is a function of `(seed, difficulty)`, so storing the pair
    /// restores the identical obstacle field on resume.
    pub maze: Option<(MazeDifficulty, u64)>,
    pub maze_seed_step: u64,
    pub maze_base_seed: u64,
    /// Adaptive speciation threshold (see `SPECIES_TARGET`).
    pub speciation_threshold: f32,
    /// Saved even when regrowth is off so a resume with `--regrowth` picks
    /// up the depletion state it was saved with.
    pub resource: ResourceField,
}

impl Checkpoint {
    /// A world saved with another height keeps its floor: life stays as far
    /// above it as it was, and the water column changes at the top. The grids
    /// stretch, so their bottom layer remains the bottom layer.
    fn fit_world_height(&mut self) {
        let half = WORLD_HALF[2];
        let shift = self.map.world_half[2] - half;
        if shift == 0.0 {
            return;
        }
        let cells = self.cells.iter_mut().map(|c| &mut c.position);
        for position in cells.chain(self.foods.iter_mut().map(|f| &mut f.position)) {
            position[2] = (position[2] + shift).clamp(-half, half);
        }
        self.map.world_half[2] = half;
        for field in self.pheromone_fields.iter_mut().chain([&mut self.smell, &mut self.vibration]) {
            field.world_half[2] = half;
        }
    }
}

/// Sprint 43: per-fáze accumulator (mikrosekundy). World::tick zvyšuje každou
/// dobu a main je čte/resetuje per generation. Default je all-zero.
#[derive(Debug, Default, Clone, Copy)]
pub struct PhaseTimings {
    pub update_smell: f64,
    pub update_pheromone: f64,
    pub update_vibration: f64,
    pub brain_act: f64,
    pub emit_pheromones: f64,
    pub apply_morph: f64,
    pub apply_brownian: f64,
    pub step: f64,
    pub apply_food_gravity: f64,
    pub apply_hazards: f64,
    pub resolve_collisions: f64,
    pub predate: f64,
    pub eat_food: f64,
    pub spawn_food: f64,
    pub reproduce: f64,
    pub die_and_drop_carrion: f64,
}

mod fused;

pub struct World {
    pub cells: Vec<Cell>,
    pub foods: Vec<Food>,
    /// Sprint 128: cooperative food nodes. Lifecycle waiting → triggered/expired
    /// (separate od regular `Food` — odlišný spawn rate, žádný eat-by-cell,
    /// reward distribuovaný up-front při dosažení threshold).
    pub coop_foods: Vec<CoopFood>,
    /// Sprint 209: single-cell multi-step ripening nodes (see `RipeningFood`).
    /// Separate from `coop_foods` and regular `Food` — its own spawn/decay
    /// subsystem, never uploaded to the GPU.
    pub ripening_foods: Vec<RipeningFood>,
    /// Sprint 128: per-gen counters pro CSV diagnostiku. Reset v end-of-gen
    /// stejně jako `bonds_formed_gen`.
    pub coop_food_solved_gen: u64,
    pub coop_food_failed_gen: u64,
    /// Sprint 128: suma arrivals.len() přes všechny coop nodes ke konci jejich
    /// lifecyklu (trigger nebo expire) — dělená total events daň mean per gen.
    pub coop_food_arrivals_sum_gen: u64,
    pub coop_food_events_gen: u64,
    pub clock: SimClock,
    pub density_factor: f32,
    pub smell: SmellField,
    /// Sprint 126: multi-channel pheromone fields (3 nezávislých polí).
    /// ch0 = slow (mating-friendly, decay 0.3), ch1 medium (1.5),
    /// ch2 fast (5.0, bursty). GPU path používá pouze ch0 ve `gpu.pheromone`,
    /// ch1/ch2 vždy CPU step.
    pub pheromone_fields: [SmellField; N_PHEROMONE_CHANNELS],
    /// V7: motion-driven mechanosensory field. Each cell deposits an
    /// amplitude proportional to its kinetic + rotational activity (see
    /// `crate::vibration_emit_for_cell`); the field then diffuses + decays
    /// every tick. Brain reads gradient + amplitude as inputs [29..32]. CPU
    /// only — no GPU shader counterpart in this cut.
    pub vibration: SmellField,
    pub map: WorldMap,
    // Sprint 43: spatial hashes pro broad-phase. Rebuild před fází, která
    // neighbors používá — `cell_grid` před brain_act/resolve_collisions/predate,
    // `food_grid` před brain_act/eat_food.
    pub cell_grid: SpatialGrid<usize, f32>,
    pub food_grid: SpatialGrid<usize, crate::FoodKind>,
    // Persistent scratch — reused per tick to avoid hot-loop allocations.
    pub deltas_scratch: Vec<[f32; 3]>,
    /// Sprint 65: collision velocity damping (inelastic) — per pair, closing
    /// velocity podél separation normal je halved. Cell i sees pair (i, j),
    /// computes own delta; symmetric (Newton 3rd law) když j visits i.
    pub velocity_deltas_scratch: Vec<[f32; 3]>,
    pub eaten_scratch: Vec<bool>,
    /// Persistent cell_id → idx scratch. Built once at the start of each tick
    /// (`rebuild_id_to_idx`) and consumed by pool_bonded_hidden, brain_act,
    /// resolve_collisions, eat_food. Avoids fresh FxHashMap allocations per tick.
    pub id_to_idx_scratch: rustc_hash::FxHashMap<u64, usize>,
    /// Axis C morphogenesis: per-cell morphogen concentration keyed by
    /// `cell_id` (interiority ∈ [0, MORPHOGEN_MAX]). Diffuses over the bond
    /// graph each tick; rebuilt fresh per tick from the surviving cells so dead
    /// cells are pruned automatically. `_next` is the double-buffer scratch.
    pub morphogen: rustc_hash::FxHashMap<u64, f32>,
    morphogen_next: rustc_hash::FxHashMap<u64, f32>,
    /// Persistent contact-list scratch — outer index = cell idx, inner Vec
    /// drží `cell_id_j` (>i, dedupe). Pre-fix: `Vec<Vec<u64>>` collected per
    /// tick → 1+N alloc/tick. Persistent reuse zachová capacity inner Vecs.
    pub contact_lists_scratch: Vec<Vec<u64>>,
    /// Phase 2 scratch — pozice po Phase-1 apply. Pre-fix: fresh
    /// `Vec<[f32;3]>` per tick.
    pub positions_snapshot_scratch: Vec<[f32; 3]>,
    /// Phase 2 scratch — set párů viděných v aktuálním ticku. Pre-fix: fresh
    /// FxHashSet per tick.
    pub seen_pairs_scratch: rustc_hash::FxHashSet<(u64, u64)>,
    /// Phase 2 scratch — bond-formation candidate pairs. Pre-fix: fresh Vec
    /// collected per tick.
    pub bond_candidates_scratch: Vec<(u64, u64)>,
    /// Phase 2 scratch — set of canonicalized (min_id, max_id) párů, které
    /// jsou už bonded. O(1) lookup namísto lineárního scanu Cell.bonds per
    /// kandidáta.
    pub bonded_pairs_scratch: rustc_hash::FxHashSet<(u64, u64)>,
    /// Scratch for `die_and_drop_carrion` Phase 3 — surviving cell_ids,
    /// used to prune bonds whose partner was just swap-removed. Rebuilt
    /// only on ticks where a death occurred.
    pub survivor_ids_scratch: rustc_hash::FxHashSet<u64>,
    pub hidden_snapshot_scratch: Vec<[f32; BRAIN_HIDDEN]>,
    pub inputs_scratch: Vec<[f32; BRAIN_INPUTS]>,
    pub births_gen: u64,
    /// Births refused for lack of free space this generation (space lever).
    pub births_no_space_gen: u64,
    /// Deaths rolled by the age hazard this generation (subset of `deaths_gen`).
    pub age_deaths_gen: u64,
    pub deaths_gen: u64,
    pub fertile_ticks_gen: u64,
    pub predation_events_gen: u64,
    /// Sprint 66: monotonic counter pro stable Cell.cell_id přidělování.
    /// Initial population uses 0..INITIAL_CELLS, takže start = INITIAL_CELLS.
    pub next_cell_id: u64,
    /// Sprint 66: per-pair (min_id, max_id) → consecutive contact ticks.
    /// Vstupy se přidávají v `resolve_collisions` Phase 2 (sequential merge),
    /// odebírají při decay timeout. Sparse — pouze dvojice s aktuálním kontaktem.
    pub contact_progress: rustc_hash::FxHashMap<(u64, u64), u32>,
    /// Sprint 66 diagnostic counter — počet bondů vytvořených v aktuální generaci.
    /// Zatím log-only, future může být CSV column.
    pub bonds_formed_gen: u64,
    /// Sprint 66 diagnostic — počet bondů přervaných v aktuální generaci.
    pub bonds_broken_gen: u64,
    // Pack-hunting diagnostics. Per-gen totals — main.rs resetuje na gen end.
    // `bonded_*` / `solo_*` rozlišuje útoky podle attacker.n_bonds() ≥ 1
    // (selekční signál: bonded vs solo per-attack gain efficiency).
    // `swarm_attacks_gen` = oběti zasažené ≥2 distinct attackery v 1 ticku;
    // `pack_attacks_gen` = z toho subset, kde aspoň jedna dvojice attackerů
    // je vzájemně bonded (behavioral signal: bondovaná koordinace, ne
    // náhodný cluster overlap). `attack_victims_gen` = celkový počet
    // distinct (victim, tick) párů — denominator pro swarm/pack fraction.
    pub bonded_attacks_gen: u64,
    pub solo_attacks_gen: u64,
    pub bonded_attack_gain_sum_gen: f64,
    pub solo_attack_gain_sum_gen: f64,
    pub swarm_attacks_gen: u64,
    pub pack_attacks_gen: u64,
    /// 2026-10: victims hit from ≥2 sides in one tick (flank bonus fired).
    pub flank_attacks_gen: u64,
    /// Energy credited to attackers / debited from victims by predation this
    /// generation. Their difference is energy the predation rules create.
    pub pred_gain_energy_gen: f64,
    pub pred_drain_energy_gen: f64,
    pub attack_victims_gen: u64,
    pub mating_radius: f32,
    // Sprint 43: runtime override `MAX_POPULATION` consts. Default = const, CLI
    // může nastavit výš (potřeba pro bench při N > 1000).
    pub max_population: usize,
    /// Sprint 109: deterministicky vygenerovaný kalendář environmentálních
    /// shocků. Default empty (no-op) — sim loop ho zatím nečte; integrace
    /// efektů přijde v Sprintu 110+.
    pub events: EventCalendar,
    /// Active `HazardPulse` events at the current generation. Refreshed
    /// once per tick by `refresh_active_events`. Without this scratch,
    /// `hazard_shock_multiplier` would scan all ~50k calendar events per
    /// cell per tick (200 cells × 60 Hz × 50k = 600M iter/s).
    pub active_hazard_events: Vec<ShockEvent>,
    /// Active `ClimateShift` events at the current generation. Same
    /// rationale as `active_hazard_events`.
    pub active_climate_events: Vec<ShockEvent>,
    /// Cursor into `events.events` — the first index that hasn't yet
    /// fully ended. Monotonically non-decreasing across ticks; advanced
    /// in `refresh_active_events` past events whose
    /// `start_gen + duration_gen <= generation`. Reset to 0 only at
    /// `World` construction (fresh ctor or checkpoint load — both rebuild
    /// the whole struct).
    pub first_live_event_idx: usize,
    // Sprint 87 Hamilton-rule sweep: runtime overrides pro food share. Default
    // = pre-sweep behavior (BOND_FOOD_SHARE_FRAC, no kin filter).
    pub share_frac: f32,
    pub kin_filter: bool,
    /// Current CPPN speciation threshold, adapted every generation toward
    /// `SPECIES_TARGET` species (`adapt_speciation_threshold`).
    pub speciation_threshold: f32,
    // Runtime multiplikátory pro intra-species predation experiment sweep.
    // Default 1.0 = baseline behavior. Násobí se na site of use.
    pub predation_gain_mult: f32,
    pub predation_drain_mult: f32,
    pub food_factor_mult: f32,
    pub bench_timings: PhaseTimings,
    /// Static voxel maze. `Some` when started with `--maze[=easy|medium|hard]`.
    /// When set, the world bounds become hard XY walls (no toroidal wrap),
    /// cells push out of occupied voxels, smell/pheromone/vibration diffuse
    /// with Neumann boundaries on walls, vision raycast checks LOS, and
    /// per-gen navigation metrics (goal-zone visits, time-to-goal) are
    /// recorded.
    pub obstacles: Option<ObstacleField>,
    /// Per-grid Neumann masks derived from `obstacles` at allocation time.
    /// All `None` when `obstacles` is `None` — fast path stays byte-identical
    /// to pre-maze behavior.
    pub smell_mask: Option<Vec<bool>>,
    pub pheromone_masks: [Option<Vec<bool>>; N_PHEROMONE_CHANNELS],
    pub vibration_mask: Option<Vec<bool>>,
    /// Wave 3 curriculum: ramp schedule. Each entry `(MazeDifficulty,
    /// end_gen)` means "use this difficulty up through `end_gen` (exclusive
    /// upper bound)". The last entry's `end_gen` is `u64::MAX` (run forever
    /// at the final difficulty). Empty when `--maze-stages` not passed —
    /// the world stays on the single difficulty given by `--maze`.
    pub maze_curriculum: Vec<(MazeDifficulty, u64)>,
    /// Wave 3: monotonic seed offset bumped each curriculum rebuild so
    /// successive maze topologies for the same `map_seed` differ.
    pub maze_seed_step: u64,
    /// Seed the curriculum derives per-stage maze seeds from (`map_seed` of
    /// the original run); survives checkpoint resume.
    pub maze_base_seed: u64,
    /// Per-gen sum of (cells in goal zone) accumulated each tick. Divide by
    /// (`TICKS_PER_GENERATION × cells.len()`) for mean fraction-time-at-goal.
    pub goal_zone_ticks_gen: u64,
    /// `cell_id`s of cells that touched the goal zone in the current
    /// generation. Cleared at gen end. `len() / cells.len()` = unique
    /// reachers fraction this gen.
    pub goal_unique_reachers_gen: rustc_hash::FxHashSet<u64>,
    /// `cell_id` → tick of first goal entry. Lifelong record (never reset),
    /// used for the time-to-goal histogram. New entries appear only when a
    /// cell first touches the goal.
    pub goal_first_reach_tick: rustc_hash::FxHashMap<u64, u64>,
    // Sprint 44: pokud `Some`, brain_act offloaduje forward pass na GPU.
    // Sensor gather + populate_brain_inputs + apply_brain_motor zůstává CPU.
    pub gpu: Option<BrainGpu>,
    // Sprint 51: full-GPU brain pipeline. Když Some, drží brain weights
    // persistent na GPU mezi ticky (eliminuje 30 MB/tick upload Sprintu 44),
    // GPU Hebbian replace CPU brain.hebbian_update, GPU Brownian replace
    // CPU apply_brownian. Sensor/motor/step/collision/predate zůstávají CPU
    // rayon (Sprint 50 standalone shadery jsou ready, integrace je Sprint 52+).
    pub gpu_full: Option<GpuFullState>,
    /// Sprint 206: MAP-Elites archive — grid key (`elite_grid_key`) → the
    /// longest-lived genome ever seen in that behavioural cell plus its age.
    /// Accumulates across generations and never shrinks (stepping stones
    /// persist even when their niche empties). Runtime-only — rebuilt from the
    /// live population, so it is intentionally not part of `Checkpoint`.
    pub elite_archive: rustc_hash::FxHashMap<u32, (crate::Genome, u64)>,
    /// Whether the per-tick GPU batch readback includes `last_inputs`
    /// (510 KB at the population cap). Only the renderer inspector reads it
    /// live; headless pulls it once per generation via
    /// `sync_last_inputs_from_gpu` before the CSV/dump pass.
    pub download_inputs_each_tick: bool,
    /// Fused-tick switch (`BIOSCAPE_TICK_PIPELINE`, default on): the whole GPU
    /// chain is submitted first and waited on once; see `world/fused.rs`.
    pub tick_pipeline: bool,
    /// GPU work submitted by `tick_begin` and not yet consumed by `tick_end`.
    pending_tick: Option<fused::PendingTick>,
    /// `(dst, src)` slot pairs collected by the death pass for one batched
    /// GPU swap submit.
    swap_pairs_scratch: Vec<(usize, usize)>,
    /// Cells running `NeuronModel::Izhikevich`, counted each tick in
    /// `brain_act_gpu_full`. Gates the Izhikevich / STDP dispatches, which are
    /// per-lane no-ops for perceptron cells.
    pub izhikevich_count: usize,
    /// Pins `sexual_pref` on every cell and newborn (sex-vs-division A/B arms).
    /// Set through `set_sexual_pref_lock` so the live population follows.
    pub sexual_pref_lock: Option<f32>,
    /// Per-gen CPPN crossover homology census over matings whose child keeps
    /// the crossover genome (division self-crosses are trivially homologous,
    /// elite reinjections discard the crossover).
    pub xover_matched_gen: u64,
    pub xover_links_gen: u64,
    pub xover_count_gen: u64,
    pub reinject_count_gen: u64,
    /// Price decomposition of `price_traits` for the generation window in
    /// progress; `price_terms` holds the last closed window.
    pub price_window: PriceWindow,
    pub price_terms: [PriceTerms; PRICE_TRAITS],
    /// Runtime `BRAIN_COST_PER_UTIL` (headless `--brain-cost-per-util`).
    pub brain_cost_per_util: f32,
    /// Runtime `BASAL_DRAIN_PER_SEC` (headless `--basal-drain`).
    pub basal_drain_per_sec: f32,
    /// Runtime `LIFESPAN_MEDIAN_GENS` (headless `--lifespan-median-gens`).
    pub lifespan_median_gens: f32,
    /// Runtime `LESION_FRACTION` (headless `--lesion-fraction`).
    pub lesion_fraction: f32,
    /// Runtime `BIRTH_BODY_COST` (headless `--birth-body-cost`).
    pub birth_body_cost: f32,
    pub lesion: crate::sim::stats::LesionTally,
    /// Runtime `ELITE_REINJECT_FRACTION` (headless `--elite-reinject-fraction`).
    pub elite_reinject_fraction: f32,
    /// Energy drained by brain metabolism this generation and the cell-seconds
    /// it was drained over, so the CSV can report the mean per-cell rate.
    pub brain_cost_energy_gen: f64,
    pub brain_cost_cell_secs_gen: f64,
    /// Depletable plant-food resource: eating lowers it, it regrows
    /// logistically, and `food_spawn.wgsl` accepts spawns with probability r.
    /// Persists across generations by design.
    pub resource: ResourceField,
    pub regrowth_enabled: bool,
    pub regrowth_rate_per_sec: f32,
    pub regrowth_depletion_per_food: f32,
    /// Patch-pattern drift in radians per generation; the shader moves the
    /// pattern only at generation boundaries, never within one.
    pub food_patch_drift: f32,
    /// Desert rejection strength of the patch pattern (1 = barren regions spawn nothing).
    pub food_patch_contrast: f32,
    /// Units per second all food sinks at; 0 = it floats where it spawned.
    pub food_sink_rate: f32,
    /// Founders' `Genome::align_gain` (heading coupling along bonds, rad/s per
    /// unit of sin(Δθ)); the live gene is what the alignment phase reads.
    pub bond_align_gain: f32,
    /// Per-run mutation sigmas. Flags edit it before the first tick so a sweep
    /// arm can unfreeze one gene without a rebuild.
    pub mutation_config: crate::MutationConfig,
    /// `PACK_FLANK_BONUS` override; 0 disables the flank pass.
    pub pack_flank_bonus: f32,
    /// `SIZE_GATE_MODE` override (0 tissue vs cell, 1 cell vs cell, 2 tissue vs tissue).
    pub size_gate_mode: u32,
    /// `DEFENSE_FLOOR` override; 1.0 switches partner defense off.
    pub defense_floor: f32,
    /// `SPIKE_COST_PER_SEC` override: spine maintenance per unit length per second.
    pub spike_cost_per_sec: f32,
    /// `SPIKE_DEFENSE_GAIN` override; 0 switches spine defense off.
    pub spike_defense_gain: f32,
    /// `BIRTH_NEEDS_SPACE` override: newborns need free space.
    pub birth_needs_space: bool,
    /// `BIRTH_SPACE_FRACTION` override.
    pub birth_space_fraction: f32,
}

/// Traits decomposed by `PriceWindow`, in `PRICE_TRAITS` order.
pub fn price_traits(c: &Cell) -> [f64; PRICE_TRAITS] {
    [
        c.genome.brain.hidden_n as f64,
        c.genome.cppn.num_nodes as f64,
        c.genome.align_gain as f64,
    ]
}

// `GpuFullScratch` přesunut do `crate::gpu::scratch` (lib) — sdílen mezi
// headless `--gpu-full` pathem a renderer `BIOSCAPE_GPU_FULL=1` pathem.

pub struct GpuFullState {
    pub cells: CellsGpu,
    pub brain: BrainGpu,
    pub hebbian: HebbianGpu,
    pub brownian: BrownianGpu,
    /// Wave H: GPU collision broad-phase (position depenetration + velocity
    /// damping + soft adhesion + spring-bond forces + contact events).
    /// CPU side keeps Phase 2 (apply deltas), Phase 3 (bond pruning) and
    /// Phase 4 (contact_progress / bond formation) — sparse / variable-
    /// allocation work that does not fit the GPU pair loop.
    pub collision: CollisionGpu,
    /// Wave H: GPU predation (herd count + per-pair attack with atomic
    /// energy/damage accumulation). Pack-hunting CSV diagnostics
    /// (`bonded_attacks_gen` etc.) stay zero on this path — extending the
    /// shader to emit per-event tuples is follow-up work.
    pub predate: PredateGpu,
    /// Wave J: GPU food spawn rejection sampling. K-attempts per dispatch;
    /// CPU consumes valid candidates up to the per-tick budget. CPU still
    /// owns `World::foods: Vec<Food>` (variable allocation = control
    /// plane); GPU just does the rejection work.
    pub food_spawn: FoodSpawnGpu,
    /// GPU eat_food candidate selection. Mirrors `World::eat_food` Pass 1:
    /// per cell, walk `food_hash` buckets within `EAT_RADIUS × max_axis`
    /// and return the first food whose center lies inside the pose-rotated
    /// ellipsoid. CPU does Pass 2 (first-cell-wins race + cluster share +
    /// Hebbian reward) on the returned `(food_idx, value)` arrays. Cuts
    /// the largest CPU hotspot (`SpatialGrid::for_each_in_radius`, ~27 %
    /// of total CPU pre-fix).
    pub eat_food: EatFoodGpu,
    /// Sprint 59: GPU smell + pheromone field (3D 7-point Jacobi).
    /// Sprint 60: po wire SensorGatherGpu už NEČTE CPU SmellField shadow —
    /// sensor shader bere field grid storage buffer direct. Per-tick readback
    /// eliminován; CPU `World.smell` / `pheromone` zůstávají jen pro
    /// checkpoint serialization (po `--gpu-full` jsou CPU shadows out-of-date).
    pub smell: FieldGpu,
    pub pheromone: FieldGpu,
    /// Wave L: per-channel pheromone fields. ch0 = `pheromone` (above);
    /// ch1 and ch2 here. All three step independently with the per-channel
    /// `PHEROMONE_DIFFUSION_PER_CH` / `PHEROMONE_DECAY_PER_CH` constants
    /// and feed sensor_gather binding 16 / 17 for brain-input gradients.
    pub pheromone_ch1: FieldGpu,
    pub pheromone_ch2: FieldGpu,
    /// V7: motion-driven mechanosensory field on GPU. Deposit + step inline
    /// each tick; sensor_gather shader binds the current grid buffer at
    /// binding 12. CPU `World.vibration` shadow is not synced on the
    /// `--gpu-full` path (kept only for checkpoint round-trip).
    pub vibration: FieldGpu,
    /// Sprint 202 — thermal perturbation field. Diffuses + advects with the
    /// same flow as smell / pheromone / vibration. Sampled by `step.wgsl`
    /// and added on top of the analytic `temperature_at_z` base so warm
    /// currents propagate spatially instead of being a pure function of z.
    pub thermal_perturbation: FieldGpu,
    /// Sprint 60: GPU spatial hashes pro sensor broad-phase. Per-tick
    /// `dispatch()` (no readback) + sensor shader čte `offsets_buffer()` /
    /// `sorted_buffer()` přes binding group.
    pub cell_hash: SpatialHashGpu,
    pub food_hash: SpatialHashGpu,
    pub sensor: SensorGatherGpu,
    /// Sprint 61: GPU populate_brain_inputs shader fuze sensor output + cell
    /// metadata → brain inputs buffer. Eliminuje sensor 60 KB readback round-trip.
    pub populate: PopulateInputsGpu,
    /// Sprint 62: motor on GPU (apply brain outputs → velocity/ang_vel/pitch_vel).
    /// Fused s brownian dispatch v brain_act → single batch readback eliminuje
    /// round-trip #2 (hidden+outputs) i round-trip #3 (velocities).
    pub motor: MotorGpu,
    /// Sprint 63: step on GPU (kinematics + drag + energy + bounce).
    /// Fused do brain_act batch readback. Skip CPU `step` fáze v `--gpu-full`.
    pub step: StepGpu,
    /// CPPN substrate query on GPU — dispatched per reproduce phase to
    /// materialise child brain weights directly into `cells.brain_weights_buf`,
    /// skipping per-child CPU `Brain::from_cppn`.
    pub cppn: CppnGpu,
    /// Sprint 147: per-tick Izhikevich forward (overlay on top of the
    /// shared `BrainGpu` output — Perceptron cells are filtered out inside
    /// the shader). Runs immediately after `BrainGpu::forward_persistent`.
    pub izhikevich: IzhikevichGpu,
    /// Sprint 165-S167: STDP go-live pipeline. Pre-spike encoder marks
    /// `pre_spike_times` from sensory inputs; `stdp_step` decays + bumps
    /// per-neuron traces; `stdp_apply` mutates `w1` on reward events.
    pub stdp_encode_pre: StdpEncodePreGpu,
    pub stdp_step: StdpStepGpu,
    pub stdp_apply: StdpApplyGpu,
    /// Sprint 138: homeostatic synaptic scaling. Dispatched every
    /// `SCALING_PERIOD_TICKS` against `cells.brain_weights_buf` so runaway
    /// Hebbian growth doesn't saturate tanh and lock the brain into a
    /// single action over a long lineage.
    pub synaptic_scale: SynapticScaleGpu,
    /// Sprint 139: intrinsic excitability regulator. Per-tick linear
    /// drift of `b1[h]` toward `-DRIFT × activity_avg[h]`, where
    /// `activity_avg` is a per-cell, per-neuron signed EMA of `last_hidden`.
    /// Pulls saturated neurons back into the responsive tanh zone without
    /// disturbing the Hebbian weight matrix.
    pub excitability: ExcitabilityGpu,
    /// Persistent CPU snapshots — reused per tick, zachovává kapacitu.
    pub scratch: GpuFullScratch,
    /// Serialize-and-time per-shader GPU profiler. Disabled unless
    /// `init_gpu_full_profiled(true)` — then every method is a no-op.
    pub profiler: GpuProfiler,
}

impl World {
    #[allow(dead_code)]
    pub fn new(
        rng: &mut impl RngExt,
        map_seed: u64,
        mating_radius: f32,
        initial_cells: usize,
        max_population: usize,
        events: EventCalendar,
    ) -> Self {
        Self::new_with_maze(
            rng,
            map_seed,
            mating_radius,
            initial_cells,
            max_population,
            events,
            None,
        )
    }

    pub fn new_with_maze(
        rng: &mut impl RngExt,
        map_seed: u64,
        mating_radius: f32,
        initial_cells: usize,
        max_population: usize,
        events: EventCalendar,
        maze_difficulty: Option<MazeDifficulty>,
    ) -> Self {
        // Sprint 53: WorldMap a SmellField/Pheromone jsou plně 3D volumetric.
        // Food richness sampling používá z=0 (canonical surface depth) aby
        // food clustery zůstaly xy-stratifikované (consistent s pre-Sprint-53
        // biome semantikou); hazards samplují full 3D pozici.
        let map = WorldMap::new(
            [WORLD_MAP_RES, WORLD_MAP_RES, WORLD_MAP_RES_Z],
            [WORLD_MAP_BASE_RES, WORLD_MAP_BASE_RES, WORLD_MAP_BASE_RES_Z],
            WORLD_HALF,
            map_seed,
        );
        // Maze obstacles seeded from `map_seed` so the same `--seed N`
        // reproduces the same maze across runs.
        let obstacles = maze_difficulty.map(|d| ObstacleField::new_maze(WORLD_HALF, map_seed, d));
        let smell_mask = obstacles
            .as_ref()
            .map(|o| o.mask_for_grid([SMELL_GRID_RES, SMELL_GRID_RES, SMELL_GRID_RES_Z]));
        let pheromone_masks: [Option<Vec<bool>>; N_PHEROMONE_CHANNELS] =
            std::array::from_fn(|_| {
                obstacles.as_ref().map(|o| {
                    o.mask_for_grid([PHEROMONE_GRID_RES, PHEROMONE_GRID_RES, PHEROMONE_GRID_RES_Z])
                })
            });
        let vibration_mask = obstacles.as_ref().map(|o| {
            o.mask_for_grid([VIBRATION_GRID_RES, VIBRATION_GRID_RES, VIBRATION_GRID_RES_Z])
        });
        // Initial cells: in maze mode reject spawn positions inside walls
        // (rejection sampling against the obstacle field). Non-maze path
        // unchanged.
        let cells: Vec<Cell> = (0..initial_cells)
            .map(|i| {
                if let Some(field) = obstacles.as_ref() {
                    for _ in 0..MAX_SPAWN_ATTEMPTS {
                        let c = Cell::random(rng, WORLD_HALF, i as u64, 0, i as u64);
                        if !field.sample(c.position) {
                            return c;
                        }
                    }
                    Cell::random(rng, WORLD_HALF, i as u64, 0, i as u64)
                } else {
                    Cell::random(rng, WORLD_HALF, i as u64, 0, i as u64)
                }
            })
            .collect();
        let target = food_target(1.0);
        let foods = (0..target)
            .map(|_| {
                for _ in 0..MAX_SPAWN_ATTEMPTS {
                    let candidate = Food::random(rng, WORLD_HALF);
                    let richness = map.sample(candidate.position);
                    if reject_food_for_richness(rng, richness) {
                        continue;
                    }
                    if let Some(field) = obstacles.as_ref() {
                        if field.sample(candidate.position) {
                            continue;
                        }
                    }
                    return candidate;
                }
                Food::random(rng, WORLD_HALF)
            })
            .collect();
        let mut world = Self {
            cells,
            foods,
            coop_foods: Vec::new(),
            ripening_foods: Vec::new(),
            coop_food_solved_gen: 0,
            coop_food_failed_gen: 0,
            coop_food_arrivals_sum_gen: 0,
            coop_food_events_gen: 0,
            clock: SimClock::new(TICKS_PER_GENERATION, GENERATIONS_PER_EPOCH),
            density_factor: 1.0,
            smell: SmellField::new(
                [SMELL_GRID_RES, SMELL_GRID_RES, SMELL_GRID_RES_Z],
                WORLD_HALF,
            ),
            pheromone_fields: std::array::from_fn(|_| {
                SmellField::new(
                    [PHEROMONE_GRID_RES, PHEROMONE_GRID_RES, PHEROMONE_GRID_RES_Z],
                    WORLD_HALF,
                )
            }),
            vibration: SmellField::new(
                [VIBRATION_GRID_RES, VIBRATION_GRID_RES, VIBRATION_GRID_RES_Z],
                WORLD_HALF,
            ),
            map,
            cell_grid: SpatialGrid::new(GRID_CELL_SIZE, WORLD_HALF),
            food_grid: SpatialGrid::new(GRID_CELL_SIZE, WORLD_HALF),
            deltas_scratch: Vec::new(),
            velocity_deltas_scratch: Vec::new(),
            eaten_scratch: Vec::new(),
            id_to_idx_scratch: rustc_hash::FxHashMap::default(),
            morphogen: rustc_hash::FxHashMap::default(),
            morphogen_next: rustc_hash::FxHashMap::default(),
            contact_lists_scratch: Vec::new(),
            positions_snapshot_scratch: Vec::new(),
            seen_pairs_scratch: rustc_hash::FxHashSet::default(),
            bond_candidates_scratch: Vec::new(),
            bonded_pairs_scratch: rustc_hash::FxHashSet::default(),
            survivor_ids_scratch: rustc_hash::FxHashSet::default(),
            hidden_snapshot_scratch: Vec::new(),
            inputs_scratch: Vec::new(),
            births_gen: 0,
            births_no_space_gen: 0,
            age_deaths_gen: 0,
            deaths_gen: 0,
            fertile_ticks_gen: 0,
            predation_events_gen: 0,
            next_cell_id: initial_cells as u64,
            contact_progress: rustc_hash::FxHashMap::default(),
            bonds_formed_gen: 0,
            bonds_broken_gen: 0,
            bonded_attacks_gen: 0,
            solo_attacks_gen: 0,
            bonded_attack_gain_sum_gen: 0.0,
            solo_attack_gain_sum_gen: 0.0,
            swarm_attacks_gen: 0,
            pack_attacks_gen: 0,
            flank_attacks_gen: 0,
            pred_gain_energy_gen: 0.0,
            pred_drain_energy_gen: 0.0,
            attack_victims_gen: 0,
            mating_radius,
            max_population,
            events,
            active_hazard_events: Vec::new(),
            active_climate_events: Vec::new(),
            first_live_event_idx: 0,
            share_frac: crate::BOND_FOOD_SHARE_FRAC,
            kin_filter: false,
            speciation_threshold: crate::CPPN_SPECIATION_THRESHOLD,
            predation_gain_mult: 1.0,
            predation_drain_mult: 1.0,
            food_factor_mult: 1.0,
            bench_timings: PhaseTimings::default(),
            obstacles,
            smell_mask,
            pheromone_masks,
            vibration_mask,
            maze_curriculum: Vec::new(),
            maze_seed_step: 0,
            maze_base_seed: map_seed,
            goal_zone_ticks_gen: 0,
            goal_unique_reachers_gen: rustc_hash::FxHashSet::default(),
            goal_first_reach_tick: rustc_hash::FxHashMap::default(),
            gpu: None,
            gpu_full: None,
            elite_archive: rustc_hash::FxHashMap::default(),
            download_inputs_each_tick: true,
            tick_pipeline: fused::tick_pipeline_from_env(),
            pending_tick: None,
            swap_pairs_scratch: Vec::new(),
            izhikevich_count: 0,
            sexual_pref_lock: None,
            xover_matched_gen: 0,
            xover_links_gen: 0,
            xover_count_gen: 0,
            reinject_count_gen: 0,
            price_window: PriceWindow::default(),
            price_terms: [PriceTerms::default(); PRICE_TRAITS],
            brain_cost_per_util: crate::BRAIN_COST_PER_UTIL,
            basal_drain_per_sec: crate::BASAL_DRAIN_PER_SEC,
            lifespan_median_gens: crate::LIFESPAN_MEDIAN_GENS,
            lesion_fraction: crate::LESION_FRACTION,
            birth_body_cost: crate::BIRTH_BODY_COST,
            lesion: Default::default(),
            elite_reinject_fraction: crate::ELITE_REINJECT_FRACTION,
            brain_cost_energy_gen: 0.0,
            brain_cost_cell_secs_gen: 0.0,
            resource: ResourceField::new(WORLD_HALF[0], WORLD_HALF[1]),
            regrowth_enabled: crate::REGROWTH_ENABLED_DEFAULT,
            regrowth_rate_per_sec: crate::REGROWTH_RATE_PER_SEC,
            regrowth_depletion_per_food: crate::REGROWTH_DEPLETION_PER_FOOD,
            food_patch_drift: crate::FOOD_PATCH_DRIFT,
            food_patch_contrast: crate::FOOD_PATCH_CONTRAST,
            food_sink_rate: crate::FOOD_SINK_RATE,
            bond_align_gain: crate::BOND_ALIGN_GAIN,
            mutation_config: crate::MUTATION_CONFIG,
            pack_flank_bonus: crate::PACK_FLANK_BONUS,
            size_gate_mode: crate::SIZE_GATE_MODE,
            defense_floor: crate::DEFENSE_FLOOR,
            spike_cost_per_sec: crate::SPIKE_COST_PER_SEC,
            spike_defense_gain: crate::SPIKE_DEFENSE_GAIN,
            birth_needs_space: crate::BIRTH_NEEDS_SPACE,
            birth_space_fraction: crate::BIRTH_SPACE_FRACTION,
        };
        // Fitness sharing reads `species_id` from tick 1; without this the whole
        // founder generation is one pseudo-species at maximum share penalty.
        world.classify_species();
        world.price_window = world.open_price_window();
        world
    }

    /// Allocate and wire the full GPU pipeline that the post-Wave-N tick
    /// hard-depends on. Mirrors `main.rs`'s GPU init: builds a shared
    /// `GpuContext`, allocates every per-subsystem pipeline at a capacity
    /// covering the initial population, max population, and a 64-cell
    /// floor, uploads the starting brain weights / xoshiro seeds / turn
    /// rates, and finally uploads maze occupancy masks if obstacles are
    /// already present.
    ///
    /// Returns the wgpu adapter error verbatim on failure so the test
    /// helper that calls this can panic with a meaningful message. Tests
    /// expect a GPU to be present; if you want a CPU-only path you'd have
    /// to revive the legacy code that Wave N deleted.
    pub fn init_gpu_full(&mut self) -> Result<(), String> {
        self.init_gpu_full_profiled(false)
    }

    /// Same as `init_gpu_full`, but `gpu_profile = true` arms the
    /// serialize-and-time per-shader `GpuProfiler` on the resulting
    /// `GpuFullState`. Off, the profiler is inert.
    pub fn init_gpu_full_profiled(&mut self, gpu_profile: bool) -> Result<(), String> {
        let cap = self.cells.len().max(self.max_population).max(64);
        let field_sources_cap = (food_target(1.0 + CYCLE_AMPLITUDE) + self.max_population) * 2;
        let ctx = GpuContext::new()?;
        let cells_gpu = CellsGpu::with_context(&ctx, cap);
        cells_gpu.upload_brains(self.cells.iter().map(|c| &c.genome.brain));
        cells_gpu.upload_xoshiro_seeds(self.cells.iter().map(|c| c.cell_id));
        cells_gpu.upload_recurrent_state(self.cells.iter());
        let brain = BrainGpu::with_context(&ctx, cap)?;
        let hebbian = HebbianGpu::with_context(&ctx, cap)?;
        let brownian = BrownianGpu::with_context(&ctx, cap)?;
        let smell = FieldGpu::with_context(
            &ctx,
            [SMELL_GRID_RES, SMELL_GRID_RES, SMELL_GRID_RES_Z],
            WORLD_HALF,
            field_sources_cap,
        )?;
        let pheromone = FieldGpu::with_context(
            &ctx,
            [PHEROMONE_GRID_RES, PHEROMONE_GRID_RES, PHEROMONE_GRID_RES_Z],
            WORLD_HALF,
            field_sources_cap,
        )?;
        let pheromone_ch1 = FieldGpu::with_context(
            &ctx,
            [PHEROMONE_GRID_RES, PHEROMONE_GRID_RES, PHEROMONE_GRID_RES_Z],
            WORLD_HALF,
            field_sources_cap,
        )?;
        let pheromone_ch2 = FieldGpu::with_context(
            &ctx,
            [PHEROMONE_GRID_RES, PHEROMONE_GRID_RES, PHEROMONE_GRID_RES_Z],
            WORLD_HALF,
            field_sources_cap,
        )?;
        let vibration = FieldGpu::with_context(
            &ctx,
            [VIBRATION_GRID_RES, VIBRATION_GRID_RES, VIBRATION_GRID_RES_Z],
            WORLD_HALF,
            cap,
        )?;
        // Fresh worlds carry zero shadows (no-op); a resumed world carries the
        // grids the checkpoint pulled back from the previous GPU.
        smell.upload_grid(self.smell.grid_ref());
        pheromone.upload_grid(self.pheromone_fields[0].grid_ref());
        pheromone_ch1.upload_grid(self.pheromone_fields[1].grid_ref());
        pheromone_ch2.upload_grid(self.pheromone_fields[2].grid_ref());
        vibration.upload_grid(self.vibration.grid_ref());
        // Sprint 202 — thermal perturbation field. Same resolution as smell
        // so the same flow vector field can be reused without resampling.
        // Sources are sparse (`THERMAL_PERTURBATION_SOURCES_PER_GEN`); the
        // capacity matches that.
        let thermal_perturbation = FieldGpu::with_context(
            &ctx,
            [SMELL_GRID_RES, SMELL_GRID_RES, SMELL_GRID_RES_Z],
            WORLD_HALF,
            THERMAL_PERTURBATION_SOURCES_PER_GEN.max(1) * thermal_patch_stencil().len(),
        )?;
        let cell_hash = SpatialHashGpu::with_context(
            &ctx,
            cap,
            GRID_CELL_SIZE,
            [WORLD_HALF[0], WORLD_HALF[1]],
        )?;
        let food_capacity = field_sources_cap;
        let food_hash = SpatialHashGpu::with_context(
            &ctx,
            food_capacity,
            GRID_CELL_SIZE,
            [WORLD_HALF[0], WORLD_HALF[1]],
        )?;
        let sensor = SensorGatherGpu::with_context(&ctx, cap, food_capacity)?;
        let populate = PopulateInputsGpu::with_context(&ctx, cap)?;
        let motor = MotorGpu::with_context(&ctx, cap)?;
        let step = StepGpu::with_context(&ctx, cap)?;
        let predate = PredateGpu::with_context(&ctx, cap)?;
        let food_spawn_cap = food_spawn_quota(crate::FOOD_FACTOR_MULT_MAX) * MAX_SPAWN_ATTEMPTS;
        let world_map_size =
            (crate::WORLD_MAP_RES * crate::WORLD_MAP_RES * crate::WORLD_MAP_RES_Z) as u64;
        let obstacle_mask_cap: u64 = 256 * 256 * 4;
        let food_spawn = FoodSpawnGpu::with_context(
            &ctx,
            food_spawn_cap,
            cap,
            world_map_size,
            obstacle_mask_cap,
            self.resource.as_slice().len() as u64,
        )?;
        food_spawn.upload_world_map(self.map.field());
        if let Some(obs) = self.obstacles.as_ref() {
            food_spawn.upload_obstacle(&obs.packed_for_gpu());
        }
        let collision = CollisionGpu::with_context(
            &ctx,
            cap,
            GRID_CELL_SIZE,
            CELL_RADIUS,
            crate::COLLISION_RESTITUTION,
            crate::gpu::AdhesionParams {
                strength: crate::ADHESION_STRENGTH,
                cross_type: crate::ADHESION_CROSS_TYPE,
                range_factor: crate::ADHESION_RANGE_FACTOR,
            },
            crate::gpu::BondParams {
                bonds_per_cell: MAX_BONDS_PER_CELL as u32,
                break_factor: crate::BOND_BREAK_FACTOR,
            },
            crate::MAX_COLLISION_CONTACTS_PER_CELL,
            [WORLD_HALF[0], WORLD_HALF[1]],
        )?;
        let cppn = CppnGpu::with_context(&ctx, cap);
        let synaptic_scale = SynapticScaleGpu::with_context(&ctx)?;
        let excitability = ExcitabilityGpu::with_context(&ctx, cap)?;
        let izhikevich = IzhikevichGpu::with_context(&ctx)?;
        let stdp_encode_pre = StdpEncodePreGpu::with_context(&ctx)?;
        let stdp_step = StdpStepGpu::with_context(&ctx)?;
        let stdp_apply = StdpApplyGpu::with_context(&ctx)?;
        // GPU eat_food candidate selection. `food_capacity` matches the
        // worst-case live food count = `food_target(1 + CYCLE_AMPLITUDE)`
        // padded by max_population (carrion drops), already computed as
        // `field_sources_cap` above and stored as the food_hash capacity.
        let eat_food = EatFoodGpu::with_context(&ctx, cap, field_sources_cap, world_map_size)?;
        eat_food.upload_world_map(self.map.field());
        let turn_rates: Vec<f32> = self.cells.iter().map(|c| c.genome.turn_rate).collect();
        cells_gpu.upload_turn_rates(&turn_rates);
        let headings: Vec<f32> = self.cells.iter().map(|c| c.heading).collect();
        let pitches: Vec<f32> = self.cells.iter().map(|c| c.pitch).collect();
        cells_gpu.upload_heading_pitch(&headings, &pitches);
        // Sprint 137: initial population may carry loaded-checkpoint or
        // sigma-drifted rates that differ from the buffer's default fill.
        let learning_rates: Vec<f32> = self.cells.iter().map(|c| c.genome.learning_rate).collect();
        let trace_decays: Vec<f32> = self
            .cells
            .iter()
            .map(|c| c.genome.trace_decay_per_sec)
            .collect();
        cells_gpu.upload_learning_rates(&learning_rates);
        cells_gpu.upload_trace_decays(&trace_decays);
        let reproduce_at_energies: Vec<f32> = self
            .cells
            .iter()
            .map(|c| c.genome.reproduce_at_energy)
            .collect();
        cells_gpu.upload_reproduce_at_energies(&reproduce_at_energies);
        // Sprint 147: initial neuron-model assignment. Default population
        // is all-Perceptron, but a loaded checkpoint may carry Izhikevich
        // lineages.
        let neuron_models: Vec<u32> = self
            .cells
            .iter()
            .map(|c| c.genome.neuron_model.as_u32())
            .collect();
        cells_gpu.upload_neuron_models(&neuron_models);

        self.gpu_full = Some(GpuFullState {
            cells: cells_gpu,
            brain,
            hebbian,
            brownian,
            collision,
            predate,
            food_spawn,
            eat_food,
            smell,
            pheromone,
            pheromone_ch1,
            pheromone_ch2,
            vibration,
            thermal_perturbation,
            cell_hash,
            food_hash,
            sensor,
            populate,
            motor,
            step,
            cppn,
            izhikevich,
            stdp_encode_pre,
            stdp_step,
            stdp_apply,
            synaptic_scale,
            excitability,
            scratch: GpuFullScratch::default(),
            profiler: GpuProfiler::new(ctx.device.clone(), gpu_profile),
        });

        if let Some(field) = self.obstacles.as_ref() {
            let packed = field.packed_for_gpu();
            let smell_mask =
                field.mask_for_grid([SMELL_GRID_RES, SMELL_GRID_RES, SMELL_GRID_RES_Z]);
            let phero_mask =
                field.mask_for_grid([PHEROMONE_GRID_RES, PHEROMONE_GRID_RES, PHEROMONE_GRID_RES_Z]);
            let vib_mask =
                field.mask_for_grid([VIBRATION_GRID_RES, VIBRATION_GRID_RES, VIBRATION_GRID_RES_Z]);
            if let Some(gpu) = self.gpu_full.as_mut() {
                gpu.step.upload_maze(&packed);
                gpu.sensor.upload_maze(&packed);
                gpu.smell.upload_obstacle_mask(&smell_mask);
                gpu.pheromone.upload_obstacle_mask(&phero_mask);
                gpu.pheromone_ch1.upload_obstacle_mask(&phero_mask);
                gpu.pheromone_ch2.upload_obstacle_mask(&phero_mask);
                gpu.vibration.upload_obstacle_mask(&vib_mask);
            }
        }

        // Sprint 202 — generate the static curl-noise flow field once and
        // share it across smell, pheromone (3 channels), vibration. All five
        // fields use the same grid resolution + world bounds so a single
        // sample table covers them.
        if FLOW_MAGNITUDE > 0.0 {
            let flow = generate_curl_flow_field(
                [SMELL_GRID_RES, SMELL_GRID_RES, SMELL_GRID_RES_Z],
                WORLD_HALF,
                FLOW_MAGNITUDE,
                FLOW_SCALE,
            );
            if let Some(gpu) = self.gpu_full.as_mut() {
                gpu.smell.upload_flow_field(&flow);
                gpu.pheromone.upload_flow_field(&flow);
                gpu.pheromone_ch1.upload_flow_field(&flow);
                gpu.pheromone_ch2.upload_flow_field(&flow);
                gpu.vibration.upload_flow_field(&flow);
                gpu.thermal_perturbation.upload_flow_field(&flow);
            }
        }

        // Sprint 202 — seed the thermal perturbation field with one initial
        // round of warm patches so the smoke run sees thermal advection from
        // tick 0. Subsequent ticks refresh sources in `step_thermal_field`.
        if let Some(gpu) = self.gpu_full.as_mut() {
            for s in 0..THERMAL_PERTURBATION_SOURCES_PER_GEN {
                let frac = (s as f32 + 0.5) / THERMAL_PERTURBATION_SOURCES_PER_GEN as f32;
                let x = (frac * 2.0 - 1.0) * WORLD_HALF[0] * 0.9;
                let y = (frac * 6.28).sin() * WORLD_HALF[1] * 0.9;
                add_thermal_patch(&mut gpu.thermal_perturbation, [x, y, 0.0], THERMAL_PERTURBATION_AMP);
            }
            gpu.thermal_perturbation.step(
                crate::THERMAL_PERTURBATION_DIFFUSION,
                crate::THERMAL_PERTURBATION_DECAY,
                1.0 / crate::FIXED_TIMESTEP_HZ,
            );
        }
        Ok(())
    }

    /// Sprint 48: snapshot sim state do versioned binary blob. Format:
    /// `MAGIC[8] | bincode(Checkpoint)`. Idempotent — caller může volat
    /// průběžně i na konci.
    pub fn save_checkpoint(&mut self, path: &Path) -> std::io::Result<()> {
        // The GPU owns fields, weights and inputs; pull them into the CPU
        // shadows so the serialized state is what the sim actually ran on.
        self.sync_fields_from_gpu();
        self.sync_brains_from_gpu();
        self.sync_last_inputs_from_gpu();
        let chk = Checkpoint {
            version: CHECKPOINT_VERSION,
            cells: self.cells.clone(),
            foods: self.foods.clone(),
            clock: self.clock,
            density_factor: self.density_factor,
            smell: self.smell.clone(),
            pheromone_fields: self.pheromone_fields.iter().cloned().collect(),
            vibration: self.vibration.clone(),
            map: self.map.clone(),
            births_gen: self.births_gen,
            deaths_gen: self.deaths_gen,
            fertile_ticks_gen: self.fertile_ticks_gen,
            predation_events_gen: self.predation_events_gen,
            mating_radius: self.mating_radius,
            max_population: self.max_population,
            maze: self.obstacles.as_ref().map(|o| (o.difficulty, o.seed)),
            maze_seed_step: self.maze_seed_step,
            maze_base_seed: self.maze_base_seed,
            speciation_threshold: self.speciation_threshold,
            resource: self.resource.clone(),
        };
        let mut f = std::fs::File::create(path)?;
        f.write_all(CHECKPOINT_MAGIC)?;
        bincode::serialize_into(&mut f, &chk)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;
        Ok(())
    }

    /// Sprint 48: rekonstrukce World z binary checkpointu. Magic + version
    /// validace. RNG, grids, scratch a GPU se re-inicializují (NE z checkpointu).
    pub fn load_checkpoint(path: &Path) -> std::io::Result<Self> {
        let data = std::fs::read(path)?;
        if data.len() < 8 || &data[..8] != CHECKPOINT_MAGIC {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "bad checkpoint magic",
            ));
        }
        let mut chk: Checkpoint = bincode::deserialize(&data[8..])
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        if chk.version != CHECKPOINT_VERSION {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!(
                    "checkpoint version {} expected {}",
                    chk.version, CHECKPOINT_VERSION
                ),
            ));
        }
        chk.fit_world_height();
        // Sprint 66: re-derive next_cell_id z max(cell.cell_id) + 1. Contact
        // progress se neukládá (per-tick state); restartuje prázdný.
        let next_cell_id = chk
            .cells
            .iter()
            .map(|c| c.cell_id)
            .max()
            .map(|m| m + 1)
            .unwrap_or(0);
        // Sprint 126: deserialize multi-channel pheromone_fields. Délka
        // checkpoint pole se musí shodovat s build-time `N_PHEROMONE_CHANNELS`.
        if chk.pheromone_fields.len() != N_PHEROMONE_CHANNELS {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!(
                    "checkpoint pheromone_fields len {} expected {}",
                    chk.pheromone_fields.len(),
                    N_PHEROMONE_CHANNELS
                ),
            ));
        }
        let mut pheromone_iter = chk.pheromone_fields.into_iter();
        let pheromone_fields: [SmellField; N_PHEROMONE_CHANNELS] =
            std::array::from_fn(|_| pheromone_iter.next().expect("checked length above"));
        let obstacles = chk
            .maze
            .map(|(difficulty, seed)| ObstacleField::new_maze(WORLD_HALF, seed, difficulty));
        let smell_mask = obstacles
            .as_ref()
            .map(|o| o.mask_for_grid([SMELL_GRID_RES, SMELL_GRID_RES, SMELL_GRID_RES_Z]));
        let pheromone_masks: [Option<Vec<bool>>; N_PHEROMONE_CHANNELS] =
            std::array::from_fn(|_| {
                obstacles.as_ref().map(|o| {
                    o.mask_for_grid([PHEROMONE_GRID_RES, PHEROMONE_GRID_RES, PHEROMONE_GRID_RES_Z])
                })
            });
        let vibration_mask = obstacles.as_ref().map(|o| {
            o.mask_for_grid([VIBRATION_GRID_RES, VIBRATION_GRID_RES, VIBRATION_GRID_RES_Z])
        });
        let mut world = Self {
            cells: chk.cells,
            foods: chk.foods,
            coop_foods: Vec::new(),
            ripening_foods: Vec::new(),
            coop_food_solved_gen: 0,
            coop_food_failed_gen: 0,
            coop_food_arrivals_sum_gen: 0,
            coop_food_events_gen: 0,
            clock: chk.clock,
            density_factor: chk.density_factor,
            smell: chk.smell,
            pheromone_fields,
            vibration: chk.vibration,
            map: chk.map,
            cell_grid: SpatialGrid::new(GRID_CELL_SIZE, WORLD_HALF),
            food_grid: SpatialGrid::new(GRID_CELL_SIZE, WORLD_HALF),
            deltas_scratch: Vec::new(),
            velocity_deltas_scratch: Vec::new(),
            eaten_scratch: Vec::new(),
            id_to_idx_scratch: rustc_hash::FxHashMap::default(),
            morphogen: rustc_hash::FxHashMap::default(),
            morphogen_next: rustc_hash::FxHashMap::default(),
            contact_lists_scratch: Vec::new(),
            positions_snapshot_scratch: Vec::new(),
            seen_pairs_scratch: rustc_hash::FxHashSet::default(),
            bond_candidates_scratch: Vec::new(),
            bonded_pairs_scratch: rustc_hash::FxHashSet::default(),
            survivor_ids_scratch: rustc_hash::FxHashSet::default(),
            hidden_snapshot_scratch: Vec::new(),
            inputs_scratch: Vec::new(),
            births_gen: chk.births_gen,
            births_no_space_gen: 0,
            age_deaths_gen: 0,
            deaths_gen: chk.deaths_gen,
            fertile_ticks_gen: chk.fertile_ticks_gen,
            predation_events_gen: chk.predation_events_gen,
            next_cell_id,
            contact_progress: rustc_hash::FxHashMap::default(),
            bonds_formed_gen: 0,
            bonds_broken_gen: 0,
            bonded_attacks_gen: 0,
            solo_attacks_gen: 0,
            bonded_attack_gain_sum_gen: 0.0,
            solo_attack_gain_sum_gen: 0.0,
            swarm_attacks_gen: 0,
            pack_attacks_gen: 0,
            flank_attacks_gen: 0,
            pred_gain_energy_gen: 0.0,
            pred_drain_energy_gen: 0.0,
            attack_victims_gen: 0,
            mating_radius: chk.mating_radius,
            max_population: chk.max_population,
            // Sprint 109: kalendář není v checkpointu (per-tick state je
            // deterministicky odvozen z World seed). Resume CLI musí znovu
            // předat `--shocks-mean-gens`; jinak fresh empty.
            events: EventCalendar::default(),
            active_hazard_events: Vec::new(),
            active_climate_events: Vec::new(),
            first_live_event_idx: 0,
            share_frac: crate::BOND_FOOD_SHARE_FRAC,
            kin_filter: false,
            speciation_threshold: chk.speciation_threshold,
            predation_gain_mult: 1.0,
            predation_drain_mult: 1.0,
            food_factor_mult: 1.0,
            bench_timings: PhaseTimings::default(),
            obstacles,
            smell_mask,
            pheromone_masks,
            vibration_mask,
            // The curriculum is CLI state; the resume command passes it again.
            maze_curriculum: Vec::new(),
            maze_seed_step: chk.maze_seed_step,
            maze_base_seed: chk.maze_base_seed,
            goal_zone_ticks_gen: 0,
            goal_unique_reachers_gen: rustc_hash::FxHashSet::default(),
            goal_first_reach_tick: rustc_hash::FxHashMap::default(),
            gpu: None,
            gpu_full: None,
            elite_archive: rustc_hash::FxHashMap::default(),
            download_inputs_each_tick: true,
            tick_pipeline: fused::tick_pipeline_from_env(),
            pending_tick: None,
            swap_pairs_scratch: Vec::new(),
            izhikevich_count: 0,
            sexual_pref_lock: None,
            xover_matched_gen: 0,
            xover_links_gen: 0,
            xover_count_gen: 0,
            reinject_count_gen: 0,
            price_window: PriceWindow::default(),
            price_terms: [PriceTerms::default(); PRICE_TRAITS],
            brain_cost_per_util: crate::BRAIN_COST_PER_UTIL,
            basal_drain_per_sec: crate::BASAL_DRAIN_PER_SEC,
            lifespan_median_gens: crate::LIFESPAN_MEDIAN_GENS,
            lesion_fraction: crate::LESION_FRACTION,
            birth_body_cost: crate::BIRTH_BODY_COST,
            lesion: Default::default(),
            elite_reinject_fraction: crate::ELITE_REINJECT_FRACTION,
            brain_cost_energy_gen: 0.0,
            brain_cost_cell_secs_gen: 0.0,
            resource: chk.resource,
            regrowth_enabled: crate::REGROWTH_ENABLED_DEFAULT,
            regrowth_rate_per_sec: crate::REGROWTH_RATE_PER_SEC,
            regrowth_depletion_per_food: crate::REGROWTH_DEPLETION_PER_FOOD,
            food_patch_drift: crate::FOOD_PATCH_DRIFT,
            food_patch_contrast: crate::FOOD_PATCH_CONTRAST,
            food_sink_rate: crate::FOOD_SINK_RATE,
            bond_align_gain: crate::BOND_ALIGN_GAIN,
            mutation_config: crate::MUTATION_CONFIG,
            pack_flank_bonus: crate::PACK_FLANK_BONUS,
            size_gate_mode: crate::SIZE_GATE_MODE,
            defense_floor: crate::DEFENSE_FLOOR,
            spike_cost_per_sec: crate::SPIKE_COST_PER_SEC,
            spike_defense_gain: crate::SPIKE_DEFENSE_GAIN,
            birth_needs_space: crate::BIRTH_NEEDS_SPACE,
            birth_space_fraction: crate::BIRTH_SPACE_FRACTION,
        };
        world.price_window = world.open_price_window();
        Ok(world)
    }

    /// Rebuild `active_hazard_events` / `active_climate_events` from the
    /// full calendar. Called at the top of each `tick` so the per-cell
    /// shock callers iterate only the small active window instead of the
    /// full ~50k-event calendar.
    ///
    /// Cost is amortised by `first_live_event_idx`, a monotone cursor past
    /// events whose `[start_gen, start_gen + duration_gen)` window is
    /// fully behind us, and by `partition_point` for the not-yet-started
    /// upper bound (events are sorted by `start_gen` ascending). With
    /// 50k events sparsely distributed across 1M generations, each tick
    /// touches only the handful of events overlapping the current gen.
    ///
    /// `FoodCrash` events are skipped — they're a global per-gen scalar
    /// consumed once per generation boundary, not per cell.
    ///
    /// Tests that mutate `events.events` directly (instead of going
    /// through `tick`) must call this manually to keep the scratch in
    /// sync with the calendar.
    /// Sprint 202: clear row + column `slot` of `cell.bond_rest_cos` so that
    /// a future bond reusing this slot doesn't pick up stale rest-cosines
    /// from the previous occupant. Called from bond pruning paths.
    fn clear_bond_rest_cos_slot(cell: &mut Cell, slot: usize) {
        for t in 0..MAX_BONDS_PER_CELL {
            cell.bond_rest_cos[slot][t] = 0.0;
            cell.bond_rest_cos[t][slot] = 0.0;
        }
    }

    pub fn refresh_active_events(&mut self) {
        let gen = self.clock.generation;
        let events = &self.events.events;
        self.active_hazard_events.clear();
        self.active_climate_events.clear();
        if events.is_empty() {
            return;
        }
        while self.first_live_event_idx < events.len() {
            let e = &events[self.first_live_event_idx];
            let end = e.start_gen.saturating_add(e.duration_gen as u64);
            if end <= gen {
                self.first_live_event_idx += 1;
            } else {
                break;
            }
        }
        let upper = events.partition_point(|e| e.start_gen <= gen);
        for e in &events[self.first_live_event_idx..upper] {
            let end = e.start_gen.saturating_add(e.duration_gen as u64);
            if gen >= end {
                // Already ended, but an earlier event with longer duration
                // is still live so we can't advance the cursor past it.
                continue;
            }
            match e.kind {
                ShockKind::HazardPulse => self.active_hazard_events.push(*e),
                ShockKind::ClimateShift => self.active_climate_events.push(*e),
                ShockKind::FoodCrash => {}
            }
        }
    }

    /// Sprint 204: assign every cell a `species_id` by greedy CPPN-compatibility
    /// clustering. The first representative within `CPPN_SPECIATION_THRESHOLD`
    /// claims a cell; otherwise the cell founds a new species. Recomputed fresh
    /// each generation — ids are dense `0..k` but not stable across gens, which
    /// is all the fitness-sharing gate (S205) and the `species_count` diagnostic
    /// need. Reads cppns, writes only `species_id`; touches nothing the sim
    /// integrates, so the simulation stays byte-identical to pre-S204.
    pub fn classify_species(&mut self) -> usize {
        let t0 = Instant::now();
        let n = self.cells.len();
        // Index every genome once (sorted, innovation-unique link keys); from
        // here on a comparison is an allocation-free merge-join. The greedy
        // first-match rule below is unchanged, so species ids come out exactly
        // as before — only the cost per generation drops from seconds to
        // milliseconds at hundreds of species.
        let index = crate::CppnPopulationIndex::build(self.cells.iter().map(|c| &c.genome.cppn));
        let thr = self.speciation_threshold;
        // Representative of each species = index of its founding cell.
        let mut reps: Vec<usize> = Vec::new();
        // Exact shortcut: a genome identical (for the metric) to an already
        // classified cell has identical distances to every representative, so
        // it lands in that cell's species without a single comparison.
        let mut seen: rustc_hash::FxHashMap<u64, (usize, u32)> = rustc_hash::FxHashMap::default();
        let within = |cell: usize, rep: usize| -> bool {
            index.lower_bound(cell, rep) < thr && index.distance(cell, rep) < thr
        };
        // Below this many representatives the rayon fan-out costs more than
        // the comparisons it parallelises.
        const PAR_MIN_REPS: usize = 64;
        for ci in 0..n {
            let h = index.content_hash(ci);
            if let Some(&(cj, sid)) = seen.get(&h) {
                if index.same_content(ci, cj) {
                    self.cells[ci].species_id = sid;
                    continue;
                }
            }
            // `position_first` keeps the sequential semantics: the lowest
            // representative index within the threshold wins.
            let found = if reps.len() >= PAR_MIN_REPS {
                reps.par_iter()
                    .with_min_len(16)
                    .position_first(|&r| within(ci, r))
            } else {
                reps.iter().position(|&r| within(ci, r))
            };
            let sid = match found {
                Some(s) => s as u32,
                None => {
                    reps.push(ci);
                    (reps.len() - 1) as u32
                }
            };
            seen.entry(h).or_insert((ci, sid));
            self.cells[ci].species_id = sid;
        }
        let dt = t0.elapsed();
        if dt.as_millis() >= 100 {
            eprintln!(
                "classify_species: {n} cells -> {} species in {:.0} ms (gen {})",
                reps.len(),
                dt.as_secs_f64() * 1e3,
                self.clock.generation
            );
        }
        reps.len()
    }

    fn open_price_window(&self) -> PriceWindow {
        PriceWindow::open(self.cells.iter().map(|c| (c.cell_id, price_traits(c))))
    }

    /// Pin (or release) `sexual_pref` for the whole population, effective
    /// immediately for live cells and for every later birth.
    pub fn set_sexual_pref_lock(&mut self, lock: Option<f32>) {
        self.sexual_pref_lock = lock.map(|x| x.clamp(0.0, 1.0));
        if let Some(x) = self.sexual_pref_lock {
            for c in &mut self.cells {
                c.genome.sexual_pref = x;
            }
        }
    }

    /// Zero the per-generation flow counters once their consumer (CSV row,
    /// HUD, MCP history) has read them, so the next generation starts clean.
    pub fn reset_generation_counters(&mut self) {
        self.births_gen = 0;
        self.births_no_space_gen = 0;
        self.age_deaths_gen = 0;
        self.lesion = Default::default();
        self.deaths_gen = 0;
        self.xover_matched_gen = 0;
        self.xover_links_gen = 0;
        self.xover_count_gen = 0;
        self.reinject_count_gen = 0;
        self.brain_cost_energy_gen = 0.0;
        self.brain_cost_cell_secs_gen = 0.0;
        self.fertile_ticks_gen = 0;
        self.predation_events_gen = 0;
        self.bonds_formed_gen = 0;
        self.bonds_broken_gen = 0;
        self.bonded_attacks_gen = 0;
        self.solo_attacks_gen = 0;
        self.bonded_attack_gain_sum_gen = 0.0;
        self.solo_attack_gain_sum_gen = 0.0;
        self.swarm_attacks_gen = 0;
        self.pack_attacks_gen = 0;
        self.flank_attacks_gen = 0;
        self.pred_gain_energy_gen = 0.0;
        self.pred_drain_energy_gen = 0.0;
        self.attack_victims_gen = 0;
        self.coop_food_solved_gen = 0;
        self.coop_food_failed_gen = 0;
        self.coop_food_arrivals_sum_gen = 0;
        self.coop_food_events_gen = 0;
        self.goal_zone_ticks_gen = 0;
        self.goal_unique_reachers_gen.clear();
        for cell in &mut self.cells {
            cell.burst_accum = [0.0; N_PHEROMONE_CHANNELS];
        }
    }

    /// Sprint 206: fold the live population into the MAP-Elites archive. For
    /// each behavioural cell keep the genome of the longest-lived (highest
    /// `age`) individual ever seen there — survival is the implicit fitness, so
    /// the archive maps strategy space to its most viable occupant. Only copies
    /// a genome when a cell beats its incumbent, so steady-state cost is a few
    /// copies per generation, not one per cell.
    pub fn update_elite_archive(&mut self) {
        for c in &self.cells {
            let key = elite_grid_key(c, WORLD_HALF);
            let age = c.age;
            // `or_insert_with`: the eager form copied every 44 KB genome
            // (66 MB per generation) even when the entry already existed.
            self.elite_archive
                .entry(key)
                .and_modify(|e| {
                    if age > e.1 {
                        *e = (c.genome, age);
                    }
                })
                .or_insert_with(|| (c.genome, age));
        }
    }


    /// Set the founders' heading-coupling gain. The live population's genes
    /// are overwritten so a frozen gene (`sigma_align_gain` 0) reproduces the
    /// global-gain behaviour exactly; with drift on, this is only the start.
    /// The Price window restarts so the override is not booked as selection.
    pub fn set_bond_align_gain(&mut self, gain: f32) {
        self.bond_align_gain = gain.clamp(0.0, crate::MAX_BOND_ALIGN_GAIN);
        for c in &mut self.cells {
            c.genome.align_gain = self.bond_align_gain;
        }
        self.price_window = self.open_price_window();
    }

    /// Kuramoto-style heading coupling along bonds: every bonded cell turns
    /// toward its partners at `align_gain · Σ sin(θ_j − θ_i)` rad/s, with its
    /// own heritable gain. This gives a bonded cluster a way to agree on one
    /// direction; with random headings the members' thrusts cancel and the
    /// cluster can only spin. Headings are GPU-resident between ticks, so the
    /// edited mirror is pushed back on the next upload; an all-zero gene
    /// touches nothing.
    pub fn apply_bond_alignment(&mut self, dt: f32) {
        if !bond_align_active(&self.cells) {
            return;
        }
        let n = self.cells.len();
        let headings: Vec<f32> = self.cells.iter().map(|c| c.heading).collect();
        let mut partner_idx = Vec::with_capacity(n * MAX_BONDS_PER_CELL);
        for cell in &self.cells {
            for slot in cell.bonds.iter() {
                let j = slot
                    .and_then(|b| self.id_to_idx_scratch.get(&b.other_cell_id).copied())
                    .filter(|&j| j < n && self.cells[j].cell_id == slot.unwrap().other_cell_id)
                    .map_or(-1, |j| j as i32);
                partner_idx.push(j);
            }
        }
        let deltas = bond_alignment_deltas(&headings, &partner_idx, MAX_BONDS_PER_CELL);
        for (cell, d) in self.cells.iter_mut().zip(deltas) {
            cell.heading += (cell.genome.align_gain * dt) * d;
        }
    }

    /// Sprint 208: drain each cell's energy by its utilization-weighted brain
    /// metabolism cost. CPU-side — energy and
    /// `last_hidden` round-trip to the CPU every tick in `--gpu-full`, so no
    /// shader is involved. Silent neurons are free; computation that carries
    /// signal pays a little, giving complexity a cost/benefit gradient.
    pub fn apply_brain_metabolism(&mut self, dt: f32) {
        let basal = self.basal_drain_per_sec * dt;
        for cell in &mut self.cells {
            let cost = brain_metabolism_cost(
                cell.genome.neuron_model,
                &cell.last_hidden,
                cell.genome.brain.hidden_n as usize,
                crate::BRAIN_UTIL_EPSILON,
                self.brain_cost_per_util,
                dt,
            );
            cell.energy -= cost + basal;
            self.brain_cost_energy_gen += cost as f64;
        }
        self.brain_cost_cell_secs_gen += self.cells.len() as f64 * dt as f64;
    }

    /// Sprint 203 — clamp each cell's energy to its volume-scaled storage
    /// ceiling (`Phenotype::max_energy_capacity`). Single end-of-tick
    /// chokepoint that catches every gain (eat, predation, coop, ripening,
    /// share); `cell.energy` is authoritative at the tick boundary and is
    /// re-uploaded to the GPU each tick, so the clamp propagates.
    fn apply_storage_cap(&mut self) {
        for cell in &mut self.cells {
            let cap = cell.phenotype.max_energy_capacity();
            cell.energy = cell.energy.min(cap);
        }
    }

    /// Sprint 210: negative frequency-dependent selection on the defence
    /// phenotype — a coevolutionary arms-race proxy. Common defence bins pay a
    /// per-tick energy penalty proportional to their population fraction, so a
    /// dominant defence becomes a liability and the trait distribution cycles
    /// instead of converging. CPU-side.
    pub fn apply_redqueen_pressure(&mut self, dt: f32) {
        let n = self.cells.len();
        if n == 0 || crate::REDQUEEN_PHENO_BINS == 0 {
            return;
        }
        let bins = crate::REDQUEEN_PHENO_BINS;
        let inv_n = 1.0 / n as f32;
        let mut freq = vec![0.0_f32; bins];
        for c in &self.cells {
            freq[bin_unit(c.genome.defense_contribution, bins)] += inv_n;
        }
        for cell in &mut self.cells {
            let b = bin_unit(cell.genome.defense_contribution, bins);
            cell.energy -= crate::REDQUEEN_FREQ_STRENGTH * freq[b] * dt;
            // Handshake signalling tax (folded into this per-tick energy pass to
            // avoid a second sweep): charge for raw A+B emission so signalling is
            // conditional — see `HANDSHAKE_SIGNAL_COST`.
            let sig = cell.last_outputs[crate::HANDSHAKE_A_OUTPUT].max(0.0)
                + cell.last_outputs[crate::HANDSHAKE_B_OUTPUT].max(0.0);
            cell.energy -= crate::HANDSHAKE_SIGNAL_COST * sig * dt;
        }
    }

    pub fn step_resource_regrowth(&mut self, dt: f32) {
        if self.regrowth_enabled {
            self.resource.step(dt, self.regrowth_rate_per_sec);
        }
    }

    /// Rebuild persistent `id_to_idx_scratch` from current `cells` order.
    /// Cell layout je stable v rámci fází 3–17 (před `reproduce` / `die_*`),
    /// takže build raz per tick stačí. `clear()` zachovává hashmap kapacity.
    fn rebuild_id_to_idx(&mut self) {
        self.id_to_idx_scratch.clear();
        self.id_to_idx_scratch.reserve(self.cells.len());
        for (i, c) in self.cells.iter().enumerate() {
            self.id_to_idx_scratch.insert(c.cell_id, i);
        }
    }

    pub fn tick(&mut self, rng: &mut impl RngExt) -> Option<u64> {
        if self.fused_tick_enabled() {
            self.tick_begin(rng);
            return self.tick_end(rng);
        }
        self.tick_legacy(rng)
    }

    /// Per-tick work that precedes any GPU dispatch: clock, events, maze
    /// curriculum, generation-boundary bookkeeping, field diffusion and the
    /// CPU-side pooling that feeds the brain inputs. Shared by both tick paths.
    fn tick_prologue(&mut self, dt: f32) -> Option<u64> {
        self.clamp_foods_to_gpu_capacity();
        let transitions = self.clock.advance();
        // Filter the calendar down to events overlapping the current
        // generation so per-cell shock callers (`apply_hazards`,
        // `climate_offset_at`, the CPU `step` body) iterate O(active) not
        // O(events). At `mean_gens_between=20` over 1M gens the full
        // calendar is ~50k events but typically <10 overlap any given gen.
        self.refresh_active_events();
        // Wave 3 curriculum: check ramp on generation roll-over. Rebuild
        // obstacles + masks when the active stage's difficulty differs from
        // what's currently allocated (and seed walks via maze_seed_step so
        // each stage gets a fresh maze layout).
        if transitions.generation_ended.is_some() && !self.maze_curriculum.is_empty() {
            let target = self.difficulty_for_generation(self.clock.generation);
            let current = self.obstacles.as_ref().map(|o| o.difficulty);
            if target != current {
                match target {
                    Some(diff) => {
                        let base_seed = self.maze_base_seed;
                        self.rebuild_maze(diff, base_seed);
                        eprintln!(
                            "curriculum: gen {} → maze {}",
                            self.clock.generation,
                            diff.label()
                        );
                    }
                    None => {
                        self.clear_maze();
                        eprintln!("curriculum: gen {} → maze off", self.clock.generation);
                    }
                }
            }
        }
        if transitions.generation_ended.is_some() {
            let phase =
                (self.clock.generation as f32 / CYCLE_GEN_PERIOD as f32) * std::f32::consts::TAU;
            let seasonal = 1.0 + CYCLE_AMPLITUDE * phase.sin();
            // Sprint 113: FoodCrash multiplikátor (1.0 default). Compound
            // přes všechny aktivní FoodCrash, clamp na FOOD_CRASH_MIN_FACTOR.
            let shock_mult =
                crate::food_density_shock_multiplier(&self.events.events, self.clock.generation);
            let scarcity = scarcity_factor(self.clock.generation);
            self.density_factor = seasonal * shock_mult * scarcity;
            // Sprint 204: re-cluster into CPPN-compatibility species before this
            // tick's reproduce reads `species_id` (S205 fitness sharing) and the
            // per-gen CSV write counts species. O(N × species), once per gen.
            let species = self.classify_species();
            self.speciation_threshold = adapt_speciation_threshold(
                self.speciation_threshold,
                species,
                crate::SPECIES_TARGET,
            );
            // Sprint 206: refresh the MAP-Elites archive before this tick's
            // reproduce reads it for stepping-stone reinjection.
            self.update_elite_archive();
            self.price_terms = self
                .price_window
                .close(self.cells.iter().map(|c| (c.cell_id, price_traits(c))));
            self.price_window = self.open_price_window();
        }

        self.update_fields(dt);
        // Persistent cell_id → idx — built once per tick, consumed v pool_bonded_hidden,
        // brain_act, resolve_collisions, eat_food. Cell layout je stable
        // od tady přes eat_food; reproduce/die_and_drop_carrion na konci ticku
        // mapu invalidují, ale ta se rebuilduje další tick.
        self.rebuild_id_to_idx();
        // Axis C: diffuse the bond-graph morphogen + positional differentiation
        // before any per-cell work this tick reads cell_state.
        self.step_morphogenesis(dt);
        // Sprint 94: pool last_hidden across bond network → cluster cells share
        // recurrent state. Must run before brain_act (which reads pooled_hidden).
        self.pool_bonded_hidden();
        self.pool_bond_messages();
        // Wave 2: whisker raycast against the maze. Stores per-cell results
        // on `cell.last_whisker_distances` so the sensor gather closure can
        // read them without an extra `&ObstacleField` capture.
        self.update_whiskers();
        // S213+ social call-response: recompute the perceived unanswered-handshake
        // signal (brain input slot 39) before the brain reads it.
        self.compute_coop_call_signals();
        transitions.generation_ended
    }

    fn tick_legacy(&mut self, rng: &mut impl RngExt) -> Option<u64> {
        let dt = 1.0 / FIXED_TIMESTEP_HZ;
        let generation_ended = self.tick_prologue(dt);

        macro_rules! timed {
            ($field:ident, $call:expr) => {{
                let _t = Instant::now();
                $call;
                self.bench_timings.$field += _t.elapsed().as_secs_f64() * 1e6;
            }};
        }

        timed!(brain_act, self.run_brain_act(dt));
        // Wave 3: per-tick eligibility-trace decay+accumulate — runs once
        // brain_act has populated this tick's last_inputs/last_hidden/last_outputs.
        // Wave 7: GPU full pipeline runs the equivalent on-device, mutating
        // `cells.brain_traces` in place. Skip CPU pass to avoid double-decay
        // and to keep per-cell `genome.brain.trace_w*` matching the GPU
        // until next-gen sync (`sync_brains_from_gpu`).
        // GPU pipeline runs the equivalent on-device; skip CPU Hebbian
        // to avoid double-decay (CPU `genome.brain.trace_w*` stays stale
        // until next-gen `sync_brains_from_gpu`).
        self.dispatch_plasticity_step(dt);
        timed!(emit_pheromones, self.emit_pheromones(dt));
        timed!(apply_morph, self.apply_morph(dt));
        timed!(apply_brownian, self.apply_brownian(rng, dt));
        timed!(step, self.step(dt));
        // Sprint 208: utilization-weighted brain metabolism (CPU, mirrors the
        // symbiont energy pattern — energy round-trips to the GPU each tick).
        self.apply_brain_metabolism(dt);
        self.apply_bond_alignment(dt);
        // Sprint 210: Red Queen frequency-dependent pressure on defence (CPU).
        self.apply_redqueen_pressure(dt);
        self.step_resource_regrowth(dt);
        timed!(apply_food_gravity, self.apply_food_gravity(dt));
        timed!(apply_hazards, self.apply_hazards(dt));
        timed!(resolve_collisions, self.resolve_collisions());
        // eat_food's GPU candidate pass reads only positions / pose / body /
        // foods, none of which predation changes, so it is submitted first
        // and predate's readback poll drains both.
        let eat_dispatched: bool;
        timed!(eat_food, eat_dispatched = self.eat_food_dispatch());
        timed!(predate, self.predate());
        let n_dispatched = self.cells.len();
        timed!(eat_food, self.eat_food(eat_dispatched, n_dispatched));
        timed!(spawn_food, self.spawn_food(rng));
        self.tick_epilogue(rng);
        generation_ended
    }

    /// Per-tick eligibility-trace decay/accumulate and the excitability
    /// regulator, both on-device readers of this tick's `last_*` buffers.
    /// Submits, never waits.
    fn dispatch_plasticity_step(&mut self, dt: f32) {
        if let Some(gpu) = self.gpu_full.as_mut() {
            let n = self.cells.len();
            gpu.profiler
                .count("izhikevich_cells", self.izhikevich_count);
            gpu.profiler.resume();
            gpu.hebbian.dispatch_step_persistent(
                &gpu.cells,
                n,
                dt,
                crate::HEBBIAN_TRACE_DECAY_PER_SEC,
            );
            gpu.profiler.mark("hebbian_step");
            // Sprint 139: per-tick excitability regulator. Reads
            // `last_hidden` (already populated by brain_act above), updates
            // its private activity EMA buffer, and slides `b1` slots of
            // `cells.brain_weights_buf` toward the responsive tanh zone.
            gpu.excitability.dispatch(
                &gpu.cells,
                n,
                ACTIVITY_EMA_ALPHA,
                EXCITABILITY_DRIFT_PER_TICK,
            );
            gpu.profiler.mark("excitability");
        }
    }

    /// Everything after the trophic phases: coop/ripening food, reproduction,
    /// deaths, storage cap, novelty reward, synaptic scaling, goal metrics.
    /// Shared by both tick paths.
    fn tick_epilogue(&mut self, rng: &mut impl RngExt) {
        macro_rules! timed {
            ($field:ident, $call:expr) => {{
                let _t = Instant::now();
                $call;
                self.bench_timings.$field += _t.elapsed().as_secs_f64() * 1e6;
            }};
        }
        self.spawn_coop_food(rng);
        self.update_coop_food();
        // Sprint 209: single-cell multi-step ripening nodes (CPU subsystem).
        self.spawn_ripening_food(rng);
        self.update_ripening_food();
        timed!(reproduce, self.reproduce(rng));
        timed!(die_and_drop_carrion, self.die_and_drop_carrion(rng));
        // Sprint 203 — volume-scaled energy storage cap. After all per-tick
        // energy gains so no cell carries more than its capacity into the
        // next tick.
        self.apply_storage_cap();
        // Wave 2: episodic novelty reward — runs after position updates so
        // the cell's voxel reflects this tick's motor outcome. Always-on
        // (independent of maze toggle); for a homogeneous world this rewards
        // any exploration. Helps cells break out of local minima.
        self.apply_episodic_novelty();
        // Sprint 138: periodic homeostatic synaptic scaling. Runs after the
        // tick's Hebbian dispatches so this period's weight growth gets
        // capped before the next decay window opens.
        if self.clock.tick % SCALING_PERIOD_TICKS == 0 {
            if let Some(gpu) = self.gpu_full.as_mut() {
                let n = self.cells.len();
                // Slots were reordered by this tick's deaths/births; the
                // hidden_n uploaded at brain-forward time is stale for them.
                gpu.scratch.hidden_ns.clear();
                gpu.scratch
                    .hidden_ns
                    .extend(self.cells.iter().map(|c| gpu_hidden_n(c, self.lesion_fraction)));
                gpu.brain.upload_hidden_n(&gpu.scratch.hidden_ns);
                // Cap/decay/floor run every tick; the O(hidden_n²) GS pass is
                // throttled to every GS_PERIOD_TICKS with its per-application
                // strength scaled up by the same factor, so the time-averaged
                // decorrelation rate stays at GRAM_SCHMIDT_STRENGTH. gs = 0 on
                // off-ticks makes the shader branch past the GS block.
                let gs_strength = if self.clock.tick % GS_PERIOD_TICKS == 0 {
                    GRAM_SCHMIDT_STRENGTH * GS_PERIOD_TICKS as f32
                } else {
                    0.0
                };
                gpu.synaptic_scale.dispatch(
                    &gpu.cells,
                    n,
                    W_NORM_CAP,
                    WEIGHT_DECAY_PER_TICK,
                    gs_strength,
                    W_NORM_FLOOR,
                    gpu.brain.hidden_n_buffer(),
                );
                gpu.profiler.mark(if gs_strength > 0.0 {
                    "synaptic_scale_gs"
                } else {
                    "synaptic_scale"
                });
            }
        }
        // Maze navigation tracker — no-op when obstacles is None, so the
        // homogeneous-world tick stays byte-identical with pre-maze runs.
        self.track_goal_metrics();
    }

    /// Sprint 128: per-tick spawn pokud pod cap. Poisson-like Bernoulli draw
    /// — drobná pravděpodobnost na každý tick než hard quota per gen, aby
    /// distribuce events byla rozprostřena rovnoměrně časem.
    fn spawn_coop_food(&mut self, rng: &mut impl RngExt) {
        if self.coop_foods.len() >= COOP_FOOD_MAX_CONCURRENT {
            return;
        }
        if rng.random::<f32>() >= COOP_FOOD_SPAWN_RATE_PER_TICK {
            return;
        }
        let pos = crate::random_coop_position(rng, WORLD_HALF);
        self.coop_foods.push(CoopFood::new(pos, self.clock.tick));
    }

    /// Sprint 209: per-tick Bernoulli spawn of a ripening node under the cap.
    fn spawn_ripening_food(&mut self, rng: &mut impl RngExt) {
        if self.ripening_foods.len() >= crate::RIPENING_FOOD_MAX_CONCURRENT {
            return;
        }
        if rng.random::<f32>() >= crate::RIPENING_FOOD_SPAWN_RATE_PER_TICK {
            return;
        }
        let pos = crate::random_coop_position(rng, WORLD_HALF);
        self.ripening_foods.push(RipeningFood {
            position: pos,
            spawn_tick: self.clock.tick,
            progress: 0,
        });
    }

    /// Sprint 209: advance / decay / harvest ripening nodes. A node whose
    /// nearest cell is within `RIPENING_RADIUS` gains a tick of progress; on
    /// reaching `RIPENING_STAGES` it pays `RIPENING_REWARD` to that cell and
    /// despawns. Unattended nodes lose progress, and `RIPENING_WINDOW_TICKS` is
    /// a hard lifetime cap on *every* node (attended or not) — a late arrival
    /// that can't finish before the window simply loses it. Harvest takes
    /// precedence over expiry on the completing tick. Net effect: completion
    /// rewards sustained processing, not fly-bys.
    pub fn update_ripening_food(&mut self) {
        if self.ripening_foods.is_empty() {
            return;
        }
        let r2 = crate::RIPENING_RADIUS * crate::RIPENING_RADIUS;
        let current_tick = self.clock.tick;
        let mut i = 0;
        while i < self.ripening_foods.len() {
            let pos = self.ripening_foods[i].position;
            let mut best: Option<(usize, f32)> = None;
            for (ci, c) in self.cells.iter().enumerate() {
                let d = crate::min_image_delta(pos, c.position, WORLD_HALF);
                let d2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                if d2 <= r2 && best.is_none_or(|(_, bd)| d2 < bd) {
                    best = Some((ci, d2));
                }
            }
            if let Some((ci, _)) = best {
                self.ripening_foods[i].progress += 1;
                if self.ripening_foods[i].progress >= crate::RIPENING_STAGES {
                    self.cells[ci].energy += crate::RIPENING_REWARD;
                    self.ripening_foods.swap_remove(i);
                    continue;
                }
            } else {
                self.ripening_foods[i].progress = self.ripening_foods[i]
                    .progress
                    .saturating_sub(crate::RIPENING_DECAY);
            }
            if current_tick.saturating_sub(self.ripening_foods[i].spawn_tick)
                >= crate::RIPENING_WINDOW_TICKS
            {
                self.ripening_foods.swap_remove(i);
                continue;
            }
            i += 1;
        }
    }

    /// Sprint 128: per-tick arrival registration → trigger pokus → cleanup.
    /// Triggered + expired nodes se odstraňují stejným průchodem; counters
    /// se nakrmí pro CSV diagnostiku (reset per gen).
    /// S213+ recompute each cell's perceived unanswered-handshake signal (brain
    /// input slot 39), run before the brain pass. For each coop node, find which
    /// complementary role is currently missing among the cells at it (using last
    /// tick's emissions), then broadcast a signed, proximity-weighted call to
    /// cells within perception range: `+w` = "a caller (A) is here, emit B";
    /// `−w` = "emit A". Each cell keeps the strongest call it perceives, so it
    /// can navigate to the node (via its nearest-food direction slot) and answer.
    fn compute_coop_call_signals(&mut self) {
        for c in &mut self.cells {
            c.coop_call_signal = 0.0;
        }
        if self.coop_foods.is_empty() {
            return;
        }
        let t = crate::HANDSHAKE_SIGNAL_THRESHOLD;
        let arr_r2 = crate::COOP_FOOD_ARRIVAL_RADIUS * crate::COOP_FOOD_ARRIVAL_RADIUS;
        let pr = crate::COOP_CALL_PERCEPTION_RADIUS;
        let pr2 = pr * pr;
        for ci in 0..self.coop_foods.len() {
            let pos = self.coop_foods[ci].position;
            let mut has_a = false;
            let mut has_b = false;
            for c in &self.cells {
                let d = crate::min_image_delta(pos, c.position, WORLD_HALF);
                if d[0] * d[0] + d[1] * d[1] + d[2] * d[2] <= arr_r2 {
                    has_a |= c.last_outputs[crate::HANDSHAKE_A_OUTPUT].max(0.0) >= t;
                    has_b |= c.last_outputs[crate::HANDSHAKE_B_OUTPUT].max(0.0) >= t;
                }
            }
            let missing = if has_a && !has_b {
                1.0
            } else if has_b && !has_a {
                -1.0
            } else {
                0.0
            };
            if missing == 0.0 {
                continue;
            }
            for c in &mut self.cells {
                let d = crate::min_image_delta(pos, c.position, WORLD_HALF);
                let d2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                if d2 <= pr2 {
                    let w = (1.0 - d2.sqrt() / pr) * missing;
                    if w.abs() > c.coop_call_signal.abs() {
                        c.coop_call_signal = w;
                    }
                }
            }
        }
    }

    fn update_coop_food(&mut self) {
        if self.coop_foods.is_empty() {
            return;
        }
        let current_tick = self.clock.tick;
        let r2 = crate::COOP_FOOD_ARRIVAL_RADIUS * crate::COOP_FOOD_ARRIVAL_RADIUS;
        let mut i = 0;
        while i < self.coop_foods.len() {
            let pos = self.coop_foods[i].position;
            // Gather cells present this tick with their two handshake signals.
            // `last_outputs[HANDSHAKE_A_OUTPUT]` / `[HANDSHAKE_B_OUTPUT]` are the
            // handshake role channels, read back from the GPU brain pass each tick.
            let mut present: Vec<(usize, f32, f32)> = Vec::new();
            for (idx, c) in self.cells.iter().enumerate() {
                let d = crate::min_image_delta(pos, c.position, WORLD_HALF);
                let d2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                if d2 <= r2 {
                    present.push((
                        idx,
                        c.last_outputs[crate::HANDSHAKE_A_OUTPUT],
                        c.last_outputs[crate::HANDSHAKE_B_OUTPUT],
                    ));
                }
            }
            for &(idx, _, _) in &present {
                let id = self.cells[idx].cell_id;
                crate::register_coop_arrival(&mut self.coop_foods[i], id);
            }
            if let Some(winners) = crate::coop_handshake_winners(&present) {
                for &idx in &winners {
                    self.cells[idx].energy += crate::COOP_FOOD_REWARD_PER_CELL;
                }
                self.coop_food_solved_gen += 1;
                self.coop_food_arrivals_sum_gen += self.coop_foods[i].arrivals.len() as u64;
                self.coop_food_events_gen += 1;
                self.coop_foods.swap_remove(i);
                continue;
            }
            if self.coop_foods[i].is_expired(current_tick) {
                self.coop_food_failed_gen += 1;
                self.coop_food_arrivals_sum_gen += self.coop_foods[i].arrivals.len() as u64;
                self.coop_food_events_gen += 1;
                self.coop_foods.swap_remove(i);
                continue;
            }
            i += 1;
        }
    }

    fn apply_morph(&mut self, dt: f32) {
        // Sprint 57: zkoušel jsem rayon par_iter_mut, ale ~2 us sekvenčně vs
        // ~26 us paralelně — rayon spawn overhead převáží práci. Sekvenční win.
        for cell in &mut self.cells {
            cell.apply_morph(dt);
        }
    }

    fn apply_brownian(&mut self, _rng: &mut impl RngExt, _dt: f32) {
        // Brownian noise is fused into `brain_act_gpu_full` (motor →
        // brownian → batch readback). This phase is a no-op on the
        // mandatory GPU path; kept as a tick-loop call site so per-phase
        // bench_timings stays comparable across versions.
    }

    /// Sprint 51: GPU brownian s xoshiro128++ per-cell RNG. Upload velocities,
    /// dispatch, download. Ne-deterministic vs CPU (different PRNG), ale
    /// deterministic across GPU runs (xoshiro state seedovaný z cell.lineage_id).
    /// Sprint 62: nyní fused do brain_act_gpu_full pipeline; tato standalone
    /// metoda je dead code preserved pro Sprint 63+ test path.
    #[allow(dead_code)]
    fn apply_brownian_gpu(&mut self, dt: f32) {
        let n = self.cells.len();
        if n == 0 {
            return;
        }
        let velocities: Vec<[f32; 3]> = self.cells.iter().map(|c| c.velocity).collect();
        let gpu = self.gpu_full.as_mut().unwrap();
        gpu.cells.upload_velocities(&velocities);
        gpu.brownian.compute_persistent(
            &gpu.cells,
            n,
            crate::THERMAL_NOISE,
            dt,
            WORLD_HALF[2] > 0.0,
        );
        let new_vels = gpu.cells.download_velocities(n);
        for (cell, v) in self.cells.iter_mut().zip(new_vels.iter()) {
            cell.velocity = *v;
        }
    }

    /// Deposit this tick's sources and diffuse all six fields (smell, three
    /// pheromone channels, vibration, thermal) in one submit. The sensor
    /// shader samples the grids on the GPU, so no CPU field shadow is kept in
    /// sync here. Under `--gpu-profile` each field is flushed and timed on
    /// its own so the buckets stay meaningful.
    fn update_fields(&mut self, dt: f32) {
        const THERMAL_REFRESH_PERIOD_TICKS: u64 = 60;
        let tick = self.clock.tick;
        let gpu = self.gpu_full.as_mut().expect("gpu_full mandatory");
        let profiling = gpu.profiler.enabled();
        let mut encoder =
            gpu.cells
                .device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("fields-encoder"),
                });
        let flush =
            |gpu: &mut GpuFullState, encoder: &mut wgpu::CommandEncoder, mark: &'static str| {
                let done = std::mem::replace(
                    encoder,
                    gpu.cells
                        .device()
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("fields-encoder"),
                        }),
                );
                gpu.cells.queue().submit(Some(done.finish()));
                gpu.profiler.mark(mark);
            };

        gpu.profiler.resume();
        let t = Instant::now();
        for food in &self.foods {
            gpu.smell.add_source(
                [food.position[0], food.position[1], food.position[2]],
                SMELL_PER_FOOD * dt,
            );
        }
        gpu.smell
            .step_into(&mut encoder, SMELL_DIFFUSION, SMELL_DECAY, dt);
        if profiling {
            flush(gpu, &mut encoder, "field_smell");
        }
        self.bench_timings.update_smell += t.elapsed().as_secs_f64() * 1e6;

        // Diffuse + decay BEFORE this tick's emissions (added in
        // emit_pheromones, called after brain_act) so cells read the
        // previous-tick gradient — prevents instant self-feedback.
        let t = Instant::now();
        gpu.pheromone.step_into(
            &mut encoder,
            PHEROMONE_DIFFUSION_PER_CH[0],
            PHEROMONE_DECAY_PER_CH[0],
            dt,
        );
        gpu.pheromone_ch1.step_into(
            &mut encoder,
            PHEROMONE_DIFFUSION_PER_CH[1],
            PHEROMONE_DECAY_PER_CH[1],
            dt,
        );
        gpu.pheromone_ch2.step_into(
            &mut encoder,
            PHEROMONE_DIFFUSION_PER_CH[2],
            PHEROMONE_DECAY_PER_CH[2],
            dt,
        );
        if profiling {
            flush(gpu, &mut encoder, "field_pheromone_x3");
        }
        self.bench_timings.update_pheromone += t.elapsed().as_secs_f64() * 1e6;

        // Deposit each cell's motion-driven emission, then diffuse + decay
        // BEFORE this tick's brain_act samples the gradient.
        let t = Instant::now();
        for cell in &self.cells {
            let emit = crate::vibration_emit_for_cell(cell);
            if emit > 0.0 {
                gpu.vibration.add_source(cell.position, emit * dt);
            }
        }
        gpu.vibration
            .step_into(&mut encoder, VIBRATION_DIFFUSION, VIBRATION_DECAY, dt);
        if profiling {
            flush(gpu, &mut encoder, "field_vibration");
        }

        // Sprint 202 — every `THERMAL_REFRESH_PERIOD_TICKS` ticks, drop a fresh
        // warm patch at a rotating angular position so the seasonal warmth has
        // a moving origin.
        if tick % THERMAL_REFRESH_PERIOD_TICKS == 0 {
            for s in 0..crate::THERMAL_PERTURBATION_SOURCES_PER_GEN {
                let phase = (tick as f32 / 60.0
                    + s as f32 * core::f32::consts::TAU
                        / crate::THERMAL_PERTURBATION_SOURCES_PER_GEN as f32)
                    .rem_euclid(core::f32::consts::TAU);
                let radius_xy = WORLD_HALF[0].min(WORLD_HALF[1]) * 0.75;
                let x = phase.cos() * radius_xy;
                let y = phase.sin() * radius_xy;
                // Alternate sign so half the patches are cool perturbations.
                let amp = if s % 2 == 0 {
                    crate::THERMAL_PERTURBATION_AMP
                } else {
                    -crate::THERMAL_PERTURBATION_AMP
                };
                add_thermal_patch(&mut gpu.thermal_perturbation, [x, y, 0.0], amp);
            }
        }
        gpu.thermal_perturbation.step_into(
            &mut encoder,
            crate::THERMAL_PERTURBATION_DIFFUSION,
            crate::THERMAL_PERTURBATION_DECAY,
            dt,
        );
        if profiling {
            flush(gpu, &mut encoder, "field_thermal");
        } else {
            gpu.cells.queue().submit(Some(encoder.finish()));
        }
        self.bench_timings.update_vibration += t.elapsed().as_secs_f64() * 1e6;
    }

    fn emit_pheromones(&mut self, dt: f32) {
        // Per-channel emission. Brain output slot map:
        //   [2]  = ch0 (slow, mating-friendly)
        //   [10] = ch1 (medium decay)
        //   [11] = ch2 (fast decay, bursty / temporal patterning)
        // Cost = sum of positive emissions × PHEROMONE_COST_PER_RATE.
        const EMIT_SLOTS: [usize; N_PHEROMONE_CHANNELS] = [2, 10, 11];
        let gpu = self.gpu_full.as_mut().expect("gpu_full mandatory");
        for cell in &mut self.cells {
            let pos = [cell.position[0], cell.position[1], cell.position[2]];
            let mut total_emit = 0.0_f32;
            let mut emits = [0.0_f32; N_PHEROMONE_CHANNELS];
            for ch in 0..N_PHEROMONE_CHANNELS {
                let mod_strength = cell.last_outputs[EMIT_SLOTS[ch]].max(0.0);
                let brain_emit = PHEROMONE_BRAIN_MOD * mod_strength;
                emits[ch] = brain_emit;
                total_emit += brain_emit;
                let rate = PHEROMONE_BASELINE_EMIT + brain_emit;
                match ch {
                    0 => gpu.pheromone.add_source(pos, rate * dt),
                    1 => gpu.pheromone_ch1.add_source(pos, rate * dt),
                    _ => gpu.pheromone_ch2.add_source(pos, rate * dt),
                }
                let prev = cell.last_emit[ch];
                let delta = brain_emit - prev;
                cell.burst_accum[ch] += delta * delta;
            }
            cell.last_emit = emits;
            cell.energy -= PHEROMONE_COST_PER_RATE * total_emit * dt;
        }
    }

    /// Sprint 44 + 51: dispatch GPU full / GPU brain / CPU.
    fn run_brain_act(&mut self, dt: f32) {
        {
            if self.gpu_full.is_some() {
                self.brain_act_gpu_full(dt);
                return;
            }
            if self.gpu.is_some() {
                self.brain_act_gpu(dt);
                return;
            }
        }
        self.brain_act(dt);
    }

    /// Sprint 51/60/61/62: --gpu-full brain_act.
    /// Sprint 62 pipeline (single Wait barrier):
    ///   1. CPU snapshot.
    ///   2. CellsGpu uploads (metadata + velocity + ang_vel + pitch_vel).
    ///   3. GPU spatial_hash dispatch cell + food (no readback).
    ///   4. GPU SensorGather dispatch_no_readback (output stays GPU).
    ///   5. GPU PopulateInputs (čte sensor + cells, píše last_inputs).
    ///   6. GPU brain.forward_persistent (čte last_inputs, píše last_hidden + last_outputs).
    ///   7. **GPU motor.dispatch_with_cells** (Sprint 62: čte last_outputs +
    ///      heading/pitch/turn_rate/eff_radius/max_speed, mutuje velocity +
    ///      angular_velocity + pitch_velocity).
    ///   8. **GPU brownian.compute_persistent** (Sprint 51 + 62 fuze: mutuje
    ///      velocity v stejném pipeline chain — apply_brownian fáze v
    ///      `--gpu-full` se stává no-op).
    ///   9. **`download_brain_motor_batch`** (Sprint 62 NEW): single Wait pro
    ///      hidden + outputs + velocity + angular_vel + pitch_vel. 1 RT/tick.
    ///   10. CPU writeback all 5 buffers + apply_brain_motor je SKIPPED (motor
    ///       byl GPU-side).
    /// Round-trip status: 1× `device.poll(Wait)` per tick (vs Sprint 61 2×).
    fn brain_act_gpu_full(&mut self, dt: f32) {
        self.brain_act_gpu_full_submit(dt);
        self.brain_act_gpu_full_readback();
    }

    /// Phases 1-9: CPU snapshot + uploads + the sensor → brain → motor →
    /// brownian → step dispatch chain. Submits, never waits.
    fn brain_act_gpu_full_submit(&mut self, dt: f32) {
        let n = self.cells.len();
        if n == 0 {
            return;
        }

        // Phase 1: CPU snapshots pre-upload; populate_inputs shader reads and
        // resets damage_accum.
        let mut izhikevich_count = 0usize;
        for cell in &mut self.cells {
            // eat_food skip optim: GPU sensor pipeline nesdílí best_food_d2 zpět
            // do CPU. Nastavíme 0.0 aby `cell_eats_food` skip nikdy netrigeroval
            // (food_grid query běží jako pre-skip baseline).
            cell.last_best_food_d2 = 0.0;
            izhikevich_count += (cell.genome.neuron_model.as_u32() != 0) as usize;
        }
        self.izhikevich_count = izhikevich_count;

        // Persistent scratch fill — single pass přes cells, zachovaná kapacita
        // mezi ticky. Pre-fix: 17× `iter().map().collect()` → 17 alloc/tick.
        let food_n = self.foods.len() + self.coop_foods.len();
        let gpu = self.gpu_full.as_mut().expect("gpu_full Some");
        let s = &mut gpu.scratch;
        s.clear_and_reserve(n, food_n);
        for cell in self.cells.iter() {
            s.positions.push(cell.position);
            s.eff_radii.push(cell.phenotype.effective_radius());
            s.masses.push(cell.phenotype.mass());
            s.vision_radii.push(cell.genome.vision_radius);
            s.energies.push(cell.energy);
            s.damage_accums.push(cell.damage_accum);
            s.max_speeds.push(cell.genome.max_speed);
            s.velocities.push(cell.velocity);
            s.angular_vels.push(cell.angular_velocity);
            s.pitch_vels.push(cell.pitch_velocity);
            s.ages.push(cell.age as u32);
            s.cooldowns.push(cell.reproduce_cooldown_ticks);
            s.body_dims.push([
                cell.phenotype.body_length,
                cell.phenotype.body_width,
                cell.phenotype.body_height,
            ]);
            // aux = [spike_length, shell_thickness, vision_radius, attack_strength].
            // Sprint 63: attack je předchozí tick last_outputs[6] (1-tick delay).
            s.aux.push([
                cell.phenotype.total_spike_cost_factor(),
                cell.phenotype.shell_thickness,
                cell.genome.vision_radius,
                cell.last_outputs[6].max(0.0),
            ]);
            s.hidden_ns.push(gpu_hidden_n(cell, self.lesion_fraction));
            s.bonded_inboxes.push(cell.bonded_inbox);
            s.coop_call_signals.push(cell.coop_call_signal);
            for slot in cell.bonds.iter() {
                let partner = slot
                    .and_then(|b| self.id_to_idx_scratch.get(&b.other_cell_id))
                    .map_or(-1, |&j| j as i32);
                s.partner_idx.push(partner);
            }
        }
        // Sprint 128: foods + coop_foods do single sensor pool.
        for food in self.foods.iter() {
            s.food_positions.push(food.position);
        }
        for coop in self.coop_foods.iter() {
            s.food_positions.push(coop.position);
        }

        // Aliases pro zbytek funkce (immutable views — zachovávají původní
        // názvy proměnných, takže downstream kód zůstane beze změny).
        let positions = s.positions.as_slice();
        let eff_radii = s.eff_radii.as_slice();
        let masses = s.masses.as_slice();
        let vision_radii = s.vision_radii.as_slice();
        let food_positions = s.food_positions.as_slice();
        let energies = s.energies.as_slice();
        let damage_accums = s.damage_accums.as_slice();
        let max_speeds = s.max_speeds.as_slice();
        let velocities = s.velocities.as_slice();
        let angular_vels = s.angular_vels.as_slice();
        let pitch_vels = s.pitch_vels.as_slice();
        let positions_for_step = positions;
        let ages = s.ages.as_slice();
        let cooldowns = s.cooldowns.as_slice();
        let body_dims = s.body_dims.as_slice();
        let aux = s.aux.as_slice();

        gpu.profiler.frame_start();
        // Phase 2: upload cell metadata + velocities + angular/pitch velocities.
        gpu.cells
            .upload_metadata(&energies, &damage_accums, &max_speeds, &eff_radii, &masses);
        gpu.cells.upload_velocities(&velocities);
        gpu.cells.upload_angular_pitch(&angular_vels, &pitch_vels);
        if bond_align_active(&self.cells) {
            // Headings are GPU-resident; only the alignment phase edits the
            // CPU mirror, so push it back just when that phase is active.
            let headings: Vec<f32> = self.cells.iter().map(|c| c.heading).collect();
            let pitches: Vec<f32> = self.cells.iter().map(|c| c.pitch).collect();
            gpu.cells.upload_heading_pitch(&headings, &pitches);
        }
        // Sprint 63: step shader uploads.
        gpu.cells.upload_positions(&positions_for_step);
        gpu.cells.upload_age_cooldown(&ages, &cooldowns);
        gpu.cells.upload_body_dims(&body_dims);
        gpu.cells.upload_aux(&aux);
        gpu.cells.upload_bonded_inboxes(s.bonded_inboxes.as_slice());
        gpu.cells
            .upload_coop_call_signals(s.coop_call_signals.as_slice());
        gpu.profiler.mark("uploads");

        // Phase 3: GPU spatial hash dispatch (no readback).
        gpu.cell_hash.dispatch(&positions);
        gpu.food_hash.dispatch(&food_positions);
        gpu.profiler.mark("spatial_hash");

        // Phase 4: GPU SensorGather dispatch_no_readback. Output v output_buf
        // storage; populate_inputs shader bind direct.
        let sensor_params = SensorParamsGpu {
            num_cells: n as u32,
            num_foods: food_positions.len() as u32,
            hash_cell_size: GRID_CELL_SIZE,
            world_half_x: WORLD_HALF[0],
            world_half_y: WORLD_HALF[1],
            world_half_z: WORLD_HALF[2],
            field_res_x: SMELL_GRID_RES as u32,
            field_res_y: SMELL_GRID_RES as u32,
            field_res_z: SMELL_GRID_RES_Z as u32,
            field_eps: SMELL_SAMPLE_EPSILON,
            field_world_half_x: WORLD_HALF[0],
            field_world_half_y: WORLD_HALF[1],
            field_world_half_z: WORLD_HALF[2],
            // Wave 5: maze fields enable LOS raycast in the shader.
            maze_active: if self.obstacles.is_some() { 1 } else { 0 },
            maze_res_x: self
                .obstacles
                .as_ref()
                .map(|f| f.resolution[0] as u32)
                .unwrap_or(0),
            maze_res_y: self
                .obstacles
                .as_ref()
                .map(|f| f.resolution[1] as u32)
                .unwrap_or(0),
            // Sprint 195: seeds the whisker spring-damper transduction noise.
            tick: self.clock.tick as u32,
            bonds_per_cell: MAX_BONDS_PER_CELL as u32,
            _pad1: 0,
            _pad2: 0,
        };
        // Bond partner table is read by the sensor gather (nearest non-partner
        // cell) and by populate_inputs (partner pooling): upload once, here.
        gpu.populate.upload_bond_partner_idx(&s.partner_idx);
        // Positions / eff radii were uploaded to `cells` above; heading /
        // pitch live on the GPU (integrated by step, read back for the CPU).
        gpu.sensor.dispatch_with_cells(
            &gpu.cells,
            n,
            &vision_radii,
            &food_positions,
            &gpu.cell_hash,
            &gpu.food_hash,
            &gpu.smell,
            &gpu.pheromone,
            &gpu.pheromone_ch1,
            &gpu.pheromone_ch2,
            &gpu.vibration,
            Some(gpu.populate.bond_partner_idx_buffer()),
            sensor_params,
        );
        gpu.profiler.mark("sensor_gather");

        // Phase 5: GPU populate_inputs. Čte sensor.output_buf + cells metadata
        // → píše cells.last_inputs_buf. damage_accum_buf reset v shaderu.
        let populate_params = PopulateInputsParams {
            num_cells: n as u32,
            brain_inputs: BRAIN_INPUTS as u32,
            brain_inputs_sensory: BRAIN_INPUTS_SENSORY as u32,
            brain_hidden: BRAIN_HIDDEN as u32,
            brain_recurrent: BRAIN_RECURRENT as u32,
            smell_norm_gain: SMELL_NORMALIZATION_GAIN,
            phero_norm_gain: PHEROMONE_NORMALIZATION_GAIN,
            damage_norm_gain: DAMAGE_NORMALIZATION_GAIN,
            density_norm: DENSITY_NORM_COUNT,
            vibration_amp_gain: crate::VIBRATION_AMP_GAIN,
            vibration_grad_gain: crate::VIBRATION_GRAD_GAIN,
            bonds_per_cell: MAX_BONDS_PER_CELL as u32,
        };
        gpu.populate
            .dispatch(&gpu.cells, &gpu.sensor, populate_params);
        gpu.profiler.mark("populate_inputs");

        // Phase 6: GPU brain forward_persistent. Čte `last_inputs_buf` direct,
        // píše last_hidden + last_outputs storage buffers.
        gpu.brain.forward_persistent(
            &gpu.cells,
            n,
            &gpu.scratch.hidden_ns,
            LATERAL_INHIBITION_ALPHA,
        );
        gpu.profiler.mark("brain_forward");
        // Sprint 147: Izhikevich forward runs AFTER perceptron — cells whose
        // `neuron_models[i] == Izhikevich` overwrite the perceptron's
        // last_hidden / last_outputs with spike-rate outputs. Perceptron
        // cells are early-exited inside the shader (zero overhead per
        // skipped cell beyond a single buffer read).
        // Sprint 168: STDP pre-spike encoder runs before Izhikevich forward
        // so the forward shader's post-spike write + the encoder's pre-spike
        // write are both visible to the trace step that follows.
        let tick_u32 = self.clock.tick as u32;
        // All three kernels are per-lane no-ops for perceptron cells; with no
        // Izhikevich cell alive the dispatches are skipped outright.
        if izhikevich_count > 0 {
            gpu.stdp_encode_pre.dispatch(&gpu.cells, n, tick_u32);
            gpu.profiler.mark("stdp_encode_pre");
            gpu.izhikevich.dispatch(
                &gpu.cells,
                n,
                tick_u32,
                LATERAL_INHIBITION_ALPHA,
                gpu.brain.hidden_n_buffer(),
            );
            gpu.profiler.mark("izhikevich");
            // Trace decay+accumulate based on both pre and post spike-times.
            gpu.stdp_step
                .dispatch(&gpu.cells, n, tick_u32, crate::DEFAULT_STDP_TAU_TICKS);
            gpu.profiler.mark("stdp_step");
        }

        // Phase 7: GPU motor.dispatch_with_cells. Čte last_outputs + heading/
        // pitch/turn_rate/eff_radius/max_speed, mutuje velocity/angular_vel/
        // pitch_vel buffery in-place. Mirror lib::Cell::apply_brain_motor.
        gpu.motor
            .dispatch_with_cells(&gpu.cells, n, dt, DRAG_COEFFICIENT);
        gpu.profiler.mark("motor");

        // Phase 8: GPU brownian dispatch (Sprint 51 path). Mutuje velocity_buf
        // s xoshiro128++ per-cell noise. Fused do brain_act → apply_brownian
        // fáze v `--gpu-full` skipne (compute už proběhl).
        let has_z = WORLD_HALF[2] > 0.0;
        gpu.brownian
            .compute_persistent(&gpu.cells, n, THERMAL_NOISE, dt, has_z);
        gpu.profiler.mark("brownian");

        // Phase 9: GPU step.dispatch_with_cells. Mirror lib Cell::step
        // (kinematics + drag + energy costs + world bounce). Mutuje position/
        // velocity/heading/pitch/ang_vel/pitch_vel/age/cooldown/energy.
        // Sprint 63: skip CPU `step` fáze v `--gpu-full`.
        let (climate_global, climate_local_count, climate_local) =
            crate::climate_shock_gpu_terms(&self.active_climate_events, self.clock.generation);
        let step_params = StepParamsGpu {
            num_cells: n as u32,
            _pad_a0: 0,
            _pad_a1: 0,
            _pad_a2: 0,
            dt,
            world_half_x: WORLD_HALF[0],
            world_half_y: WORLD_HALF[1],
            world_half_z: WORLD_HALF[2],
            gravity: PHYS_GRAVITY,
            drag: PHYSICS_CONFIG.drag,
            angular_drag: PHYSICS_CONFIG.angular_drag,
            energy_cost_per_v_sq: PHYSICS_CONFIG.energy_cost_per_v_sq,
            angular_energy_cost: PHYSICS_CONFIG.angular_energy_cost,
            vision_cost_per_radius: PHYSICS_CONFIG.vision_cost_per_radius,
            body_cost_factor: PHYSICS_CONFIG.body_cost_factor,
            age_decay_per_sec: AGE_DECAY_PER_SEC,
            fixed_timestep_hz: FIXED_TIMESTEP_HZ,
            spike_cost_per_sec: self.spike_cost_per_sec,
            shell_cost_per_sec: SHELL_COST_PER_SEC,
            attack_cost_per_sec: ATTACK_COST_PER_SEC,
            pitch_clamp: crate::PITCH_LIMIT,
            thermal_top: crate::THERMAL_TOP,
            thermal_bottom: crate::THERMAL_BOTTOM,
            thermal_q10: crate::THERMAL_Q10,
            thermal_ref_temp: crate::THERMAL_REF_TEMP,
            // Sprint 86: per-tick phase fractions, pre-computed na CPU aby
            // shader nemusel řešit u64 modulo + f32 cast.
            thermal_diurnal_amp: crate::THERMAL_DIURNAL_AMP,
            thermal_seasonal_amp: crate::THERMAL_SEASONAL_AMP,
            thermal_diurnal_sin: {
                let phase = (self.clock.tick % crate::THERMAL_DIURNAL_PERIOD_TICKS) as f32
                    / crate::THERMAL_DIURNAL_PERIOD_TICKS as f32;
                (core::f32::consts::TAU * phase).sin()
            },
            thermal_seasonal_sin: {
                let phase =
                    (self.clock.generation % CYCLE_GEN_PERIOD) as f32 / CYCLE_GEN_PERIOD as f32;
                (core::f32::consts::TAU * phase).sin()
            },
            thermal_log2_q10: crate::THERMAL_Q10.log2(),
            // Wave 4: maze fields. When obstacles present, mask was uploaded
            // at allocation time (`World::sync_maze_to_gpu`); shader uses it.
            maze_active: if self.obstacles.is_some() { 1 } else { 0 },
            maze_res_x: self
                .obstacles
                .as_ref()
                .map(|f| f.resolution[0] as u32)
                .unwrap_or(0),
            maze_res_y: self
                .obstacles
                .as_ref()
                .map(|f| f.resolution[1] as u32)
                .unwrap_or(0),
            thermal_pert_active: if FLOW_MAGNITUDE > 0.0 { 1 } else { 0 },
            thermal_res_x: crate::SMELL_GRID_RES as u32,
            thermal_res_y: crate::SMELL_GRID_RES as u32,
            thermal_res_z: crate::SMELL_GRID_RES_Z as u32,
            climate_global,
            climate_local_count,
            cell_radius_const: crate::CELL_RADIUS,
            climate_local,
        };
        let thermal_grid_buf = gpu.thermal_perturbation.current_grid_buffer();
        gpu.step
            .dispatch_with_cells(&gpu.cells, n, step_params, thermal_grid_buf);
        gpu.profiler.mark("step");
    }

    /// Phases 10-11 of the legacy path: copy + single Wait + CPU writeback.
    fn brain_act_gpu_full_readback(&mut self) {
        let n = self.cells.len();
        if n == 0 {
            return;
        }
        let download_inputs = self.download_inputs_each_tick;
        let gpu = self.gpu_full.as_mut().expect("gpu_full Some");
        gpu.cells.download_full_batch_into(
            n,
            download_inputs,
            &mut gpu.scratch.dl_inputs,
            &mut gpu.scratch.dl_hiddens,
            &mut gpu.scratch.dl_outputs,
            &mut gpu.scratch.dl_velocities,
            &mut gpu.scratch.dl_angular,
            &mut gpu.scratch.dl_pitch,
            &mut gpu.scratch.dl_headings,
            &mut gpu.scratch.dl_pitches,
            &mut gpu.scratch.dl_positions,
            &mut gpu.scratch.dl_ages,
            &mut gpu.scratch.dl_cooldowns,
            &mut gpu.scratch.dl_energies,
        );
        gpu.profiler.mark("download");
        self.brain_act_gpu_full_writeback(n, download_inputs);
    }

    /// CPU writeback of the batch readback into slots `0..n`. `n` is the
    /// population the chain was dispatched for; cells appended meanwhile
    /// (god-mode spawn between a fused `tick_begin`/`tick_end`) keep their
    /// CPU state until the next tick.
    fn brain_act_gpu_full_writeback(&mut self, n: usize, download_inputs: bool) {
        let gpu = self.gpu_full.as_ref().expect("gpu_full Some");
        // NO apply_brain_motor + NO Cell::step CPU (both ran GPU-side);
        // damage_accum reset mirrors populate_inputs.
        let dl = &gpu.scratch;
        let inputs = &dl.dl_inputs;
        let hiddens = &dl.dl_hiddens;
        let outputs = &dl.dl_outputs;
        let new_vels = &dl.dl_velocities;
        let new_ang = &dl.dl_angular;
        let new_pitch = &dl.dl_pitch;
        let new_headings = &dl.dl_headings;
        let new_pitches = &dl.dl_pitches;
        let new_pos = &dl.dl_positions;
        let new_ages = &dl.dl_ages;
        let new_cooldowns = &dl.dl_cooldowns;
        let new_energies = &dl.dl_energies;
        assert!(
            self.cells.len() >= n,
            "cells shrank while a GPU tick was in flight"
        );
        self.cells[..n]
            .par_iter_mut()
            .enumerate()
            .for_each(|(i, cell)| {
                if download_inputs {
                    cell.last_inputs = inputs[i];
                }
                cell.last_hidden = hiddens[i];
                cell.last_outputs = outputs[i];
                cell.velocity = new_vels[i];
                cell.angular_velocity = new_ang[i];
                cell.pitch_velocity = new_pitch[i];
                cell.heading = new_headings[i];
                cell.pitch = new_pitches[i];
                cell.position = new_pos[i];
                cell.age = new_ages[i] as u64;
                cell.reproduce_cooldown_ticks = new_cooldowns[i];
                cell.energy = new_energies[i];
                cell.damage_accum = 0.0;
            });
    }

    fn brain_act_gpu(&mut self, dt: f32) {
        let n = self.cells.len();
        if n == 0 {
            return;
        }
        self.cell_grid.rebuild(
            self.cells
                .iter()
                .enumerate()
                .map(|(i, c)| (i, c.position, c.phenotype.effective_radius())),
        );
        self.food_grid.rebuild(
            self.foods
                .iter()
                .enumerate()
                .map(|(i, f)| (i, f.position, f.kind)),
        );

        let cell_grid = &self.cell_grid;
        let food_grid = &self.food_grid;
        let id_to_idx_for_bonds = &self.id_to_idx_scratch;
        let smell = &self.smell;
        let pheromone_fields = &self.pheromone_fields;
        let vibration = &self.vibration;
        let coop_foods = &self.coop_foods;
        let tick = self.clock.tick;
        let gen = self.clock.generation;

        // Phase 1: par_iter_mut nad cells — sensor gather, populate inputs.
        // Vrací inputs[N] pro GPU dispatch.
        let inputs_vec: Vec<[f32; BRAIN_INPUTS]> = self
            .cells
            .par_iter_mut()
            .enumerate()
            .map(|(i, cell)| {
                let pos = cell.position;
                let vision_r = cell.genome.vision_radius;
                let vr2 = vision_r * vision_r;
                // Sprint 83: cone filter — viz `gather` v main.rs.
                let fov = cell.genome.vision_fov;
                let skip_cone = fov >= crate::MAX_VISION_FOV;
                let cos_fov = fov.cos();
                let fwd = crate::forward_vector(cell.heading, cell.pitch);
                // 2026-10: bonded partners are not a nearest-cell target
                // (mirror of the GPU sensor_gather exclusion).
                let mut my_partners = [-1_i32; MAX_BONDS_PER_CELL];
                for (slot, bond) in cell.bonds.iter().enumerate() {
                    if let Some(b) = bond {
                        if let Some(&j) = id_to_idx_for_bonds.get(&b.other_cell_id) {
                            my_partners[slot] = j as i32;
                        }
                    }
                }

                let mut best_food: Option<[f32; 3]> = None;
                let mut best_food_d2 = f32::MAX;
                food_grid.for_each_in_radius_toroidal(pos, vision_r, WORLD_HALF, |_id, fp, _| {
                    let d = crate::min_image_delta(pos, fp, WORLD_HALF);
                    let d2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                    if d2 > vr2 || d2 >= best_food_d2 {
                        return;
                    }
                    if !skip_cone && !crate::fov_cone_accept(d, d2, fwd, cos_fov) {
                        return;
                    }
                    best_food_d2 = d2;
                    best_food = Some(d);
                });
                // Sprint 128: scan coop foods proti same FOV/range — sdílené
                // input slot (`nearest_food`), aby cells reagovaly stejným
                // approach behavior. Trade-off vůči regular food je čistě
                // distance — coop food má vyšší expected value, ale solo
                // arrival nedostane reward.
                for coop in coop_foods.iter() {
                    let d = crate::min_image_delta(pos, coop.position, WORLD_HALF);
                    let d2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                    if d2 > vr2 || d2 >= best_food_d2 {
                        continue;
                    }
                    if !skip_cone && !crate::fov_cone_accept(d, d2, fwd, cos_fov) {
                        continue;
                    }
                    best_food_d2 = d2;
                    best_food = Some(d);
                }

                let mut best_cell: Option<([f32; 3], f32)> = None;
                let mut best_cell_d2 = f32::MAX;
                let mut neighbors_in_vision: u32 = 0;
                cell_grid.for_each_in_radius_toroidal(
                    pos,
                    vision_r,
                    WORLD_HALF,
                    |id, op, oradius| {
                        if id == i {
                            return;
                        }
                        let d = crate::min_image_delta(pos, op, WORLD_HALF);
                        let d2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                        if d2 > vr2 {
                            return;
                        }
                        if !skip_cone && !crate::fov_cone_accept(d, d2, fwd, cos_fov) {
                            return;
                        }
                        neighbors_in_vision += 1;
                        if my_partners.contains(&(id as i32)) {
                            return;
                        }
                        if d2 < best_cell_d2 {
                            best_cell_d2 = d2;
                            best_cell = Some((d, oradius));
                        }
                    },
                );

                let pos_xyz = [pos[0], pos[1], pos[2]];
                let smell_grad = smell.gradient_at(pos_xyz, SMELL_SAMPLE_EPSILON);
                let mut pheromone_grads = [[0.0_f32; 3]; N_PHEROMONE_CHANNELS];
                for ch in 0..N_PHEROMONE_CHANNELS {
                    pheromone_grads[ch] =
                        pheromone_fields[ch].gradient_at(pos_xyz, PHEROMONE_SAMPLE_EPSILON);
                }
                let temperature_local = crate::temperature_at_z(pos[2], WORLD_HALF, tick, gen);
                let vibration_grad = vibration.gradient_at(pos_xyz, VIBRATION_SAMPLE_EPSILON);
                let vibration_amp = vibration.sample(pos_xyz);
                let sensors = crate::BrainSensors {
                    nearest_food: best_food,
                    nearest_cell: best_cell,
                    neighbors_in_vision,
                    smell_grad,
                    pheromone_grads,
                    temperature_local,
                    vibration_grad,
                    vibration_amp,
                    whisker_distances: cell.last_whisker_distances,
                };
                // eat_food skip optim: cache nejbližší food d² (viz CPU path).
                cell.last_best_food_d2 = best_food_d2;
                let mut inputs = crate::populate_brain_inputs(cell, &sensors, vision_r);
                crate::apply_sensor_gains(&mut inputs, &cell.genome.sensor_gains);
                inputs
            })
            .collect();

        // Sprint 97: Phase 1b: pool max-magnitude přes bond network. Provede se
        // PŘED GPU uploadem aby brain forward už dostal pooled inputs.
        let id_to_idx = &self.id_to_idx_scratch;
        let pooled_inputs: Vec<[f32; BRAIN_INPUTS]> = self
            .cells
            .par_iter()
            .enumerate()
            .map(|(i, cell)| {
                let own = inputs_vec[i];
                crate::pool_bonded_sensors(cell, &own, |partner_id| {
                    let idx = id_to_idx.get(&partner_id).copied()?;
                    if idx == i {
                        return None;
                    }
                    Some(inputs_vec[idx])
                })
            })
            .collect();

        // Phase 2: GPU forward batch (using pooled inputs).
        let mut hiddens = vec![[0.0_f32; BRAIN_HIDDEN]; n];
        let mut outputs = vec![[0.0_f32; BRAIN_OUTPUTS]; n];
        {
            let gpu = self.gpu.as_mut().expect("brain_act_gpu called without gpu");
            gpu.forward_batch(
                &pooled_inputs,
                self.cells.iter().map(|c| &c.genome.brain),
                &mut hiddens,
                &mut outputs,
                LATERAL_INHIBITION_ALPHA,
            );
        }

        // Phase 3: par_iter_mut writes back + apply_brain_motor.
        self.cells.par_iter_mut().enumerate().for_each(|(i, cell)| {
            cell.last_inputs = pooled_inputs[i];
            cell.last_hidden = hiddens[i];
            cell.last_outputs = outputs[i];
            cell.apply_brain_motor(&outputs[i], dt);
        });
    }

    /// Sprint 94: pre-brain pass. Compute `pooled_hidden` per cell = mean
    /// `last_hidden` over self + bonded partners (1-hop). Cluster cells
    /// získají shared memory přes bond network. Solo cells: pooled == self.
    /// O(n × avg_bonds) — pro pop ~500 a avg_bonds < 1 je negligible cost.
    /// Axis C morphogenesis: one Jacobi diffusion step of the bond-graph
    /// morphogen, then positional differentiation of `cell_state`. Each cell
    /// sources in proportion to its bond degree and relaxes toward the mean of
    /// its bonded neighbours, so the field grades from high (deep interior) to
    /// ~0 (surface/solo) — the positional signal that lets cells differentiate
    /// by where they sit in the cluster. Map is rebuilt fresh from surviving
    /// cells (dead entries pruned). Uses the persistent (last-tick) bonds,
    /// which are still valid this early in the tick.
    fn step_morphogenesis(&mut self, dt: f32) {
        if self.cells.is_empty() {
            self.morphogen.clear();
            return;
        }
        let id_to_idx = &self.id_to_idx_scratch;
        let cur = &self.morphogen;
        let next = &mut self.morphogen_next;
        next.clear();
        next.reserve(self.cells.len());
        for cell in &self.cells {
            let m_self = cur.get(&cell.cell_id).copied().unwrap_or(0.0);
            let mut neigh_sum = 0.0_f32;
            let mut deg = 0u32;
            for bond in cell.bonds.iter().flatten() {
                if id_to_idx.contains_key(&bond.other_cell_id) {
                    neigh_sum += cur.get(&bond.other_cell_id).copied().unwrap_or(0.0);
                    deg += 1;
                }
            }
            let neigh_mean = if deg > 0 { neigh_sum / deg as f32 } else { 0.0 };
            let deg_frac = deg as f32 / crate::MAX_BONDS_PER_CELL as f32;
            let m = ((1.0 - crate::MORPHOGEN_DECAY) * m_self
                + crate::MORPHOGEN_DIFFUSION * neigh_mean
                + crate::MORPHOGEN_SOURCE * deg_frac)
                .clamp(0.0, crate::MORPHOGEN_MAX);
            next.insert(cell.cell_id, m);
        }
        std::mem::swap(&mut self.morphogen, &mut self.morphogen_next);

        // Positional differentiation (cluster cells only): surface foragers
        // (low morphogen) become altruists that share food inward; deep
        // interior cells (high morphogen) stay self-focused (they are fed).
        // Division of labour keeps the blocked interior of a dense organism
        // alive.
        if crate::MORPHOGEN_DIFFERENTIATION_K > 0.0 {
            let morphogen = &self.morphogen;
            for cell in self.cells.iter_mut() {
                if cell.n_bonds() == 0 {
                    continue;
                }
                let m = morphogen.get(&cell.cell_id).copied().unwrap_or(0.0);
                let target = (1.0 - m / crate::MORPHOGEN_MAX).clamp(0.0, 1.0);
                cell.cell_state = (cell.cell_state
                    + crate::MORPHOGEN_DIFFERENTIATION_K * (target - cell.cell_state) * dt)
                    .clamp(0.0, 1.0);
            }
        }
    }

    fn pool_bonded_hidden(&mut self) {
        if self.cells.is_empty() {
            return;
        }
        self.hidden_snapshot_scratch.clear();
        self.hidden_snapshot_scratch.reserve(self.cells.len());
        self.hidden_snapshot_scratch
            .extend(self.cells.iter().map(|c| c.last_hidden));
        let id_to_idx = &self.id_to_idx_scratch;
        let snapshot = &self.hidden_snapshot_scratch;
        for (i, cell) in self.cells.iter_mut().enumerate() {
            let pooled = crate::pool_bonded_hidden(cell, |partner_id| {
                let idx = id_to_idx.get(&partner_id).copied()?;
                if idx == i {
                    return None;
                }
                Some(snapshot[idx])
            });
            cell.pooled_hidden = pooled;
        }
    }

    /// Pre-brain pass: aggregate bonded peers' last_outputs message channels
    /// into cell.bonded_inbox. Mirrors pool_bonded_hidden flow (snapshot →
    /// per-cell mean over partners). Sensors then read inbox into brain inputs.
    fn pool_bond_messages(&mut self) {
        if self.cells.is_empty() {
            return;
        }
        let snapshot: Vec<[f32; crate::BRAIN_OUTPUTS]> =
            self.cells.iter().map(|c| c.last_outputs).collect();
        let id_to_idx = &self.id_to_idx_scratch;
        for (i, cell) in self.cells.iter_mut().enumerate() {
            let inbox = crate::pool_bond_messages(cell, |partner_id| {
                let idx = id_to_idx.get(&partner_id).copied()?;
                if idx == i {
                    return None;
                }
                Some(snapshot[idx])
            });
            cell.bonded_inbox = inbox;
        }
    }

    fn brain_act(&mut self, dt: f32) {
        // Sprint 43: grid build O(N), neighbor query O(k) per cell, par_iter
        // přes cells. Per-cell práce (sensor gather + brain forward + motor) je
        // write-only do vlastní cell — par-safe bez reduction.
        self.cell_grid.rebuild(
            self.cells
                .iter()
                .enumerate()
                .map(|(i, c)| (i, c.position, c.phenotype.effective_radius())),
        );
        self.food_grid.rebuild(
            self.foods
                .iter()
                .enumerate()
                .map(|(i, f)| (i, f.position, f.kind)),
        );

        let cell_grid = &self.cell_grid;
        let food_grid = &self.food_grid;
        let id_to_idx_for_bonds = &self.id_to_idx_scratch;
        let smell = &self.smell;
        let pheromone_fields = &self.pheromone_fields;
        let vibration = &self.vibration;
        let coop_foods = &self.coop_foods;
        let tick = self.clock.tick;
        let gen = self.clock.generation;
        let obstacles = self.obstacles.as_ref();

        // Sprint 97: dvojfáze pro cluster sensor pooling. Phase 1: gather + apply
        // own gains. Phase 2: pool max-magnitude přes bond network + brain forward.
        self.inputs_scratch.clear();
        self.inputs_scratch
            .resize(self.cells.len(), [0.0; BRAIN_INPUTS]);
        self.cells
            .par_iter_mut()
            .zip(self.inputs_scratch.par_iter_mut())
            .enumerate()
            .for_each(|(i, (cell, inputs_slot))| {
                let pos = cell.position;
                let vision_r = cell.genome.vision_radius;
                let vr2 = vision_r * vision_r;
                let fov = cell.genome.vision_fov;
                let skip_cone = fov >= crate::MAX_VISION_FOV;
                let cos_fov = fov.cos();
                let fwd = crate::forward_vector(cell.heading, cell.pitch);
                // 2026-10: bonded partners are not a nearest-cell target
                // (mirror of the GPU sensor_gather exclusion).
                let mut my_partners = [-1_i32; MAX_BONDS_PER_CELL];
                for (slot, bond) in cell.bonds.iter().enumerate() {
                    if let Some(b) = bond {
                        if let Some(&j) = id_to_idx_for_bonds.get(&b.other_cell_id) {
                            my_partners[slot] = j as i32;
                        }
                    }
                }

                let mut best_food: Option<[f32; 3]> = None;
                let mut best_food_d2 = f32::MAX;
                food_grid.for_each_in_radius_toroidal(pos, vision_r, WORLD_HALF, |_id, fp, _| {
                    let d = crate::min_image_delta(pos, fp, WORLD_HALF);
                    let d2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                    if d2 > vr2 || d2 >= best_food_d2 {
                        return;
                    }
                    if !skip_cone && !crate::fov_cone_accept(d, d2, fwd, cos_fov) {
                        return;
                    }
                    if !crate::los_clear(obstacles, pos, fp) {
                        return;
                    }
                    best_food_d2 = d2;
                    best_food = Some(d);
                });
                // Sprint 128: coop food candidates injected do same nearest_food
                // selection. Linear scan — typický coop_foods.len() ≤ 8.
                for coop in coop_foods.iter() {
                    let d = crate::min_image_delta(pos, coop.position, WORLD_HALF);
                    let d2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                    if d2 > vr2 || d2 >= best_food_d2 {
                        continue;
                    }
                    if !skip_cone && !crate::fov_cone_accept(d, d2, fwd, cos_fov) {
                        continue;
                    }
                    if !crate::los_clear(obstacles, pos, coop.position) {
                        continue;
                    }
                    best_food_d2 = d2;
                    best_food = Some(d);
                }

                let mut best_cell: Option<([f32; 3], f32)> = None;
                let mut best_cell_d2 = f32::MAX;
                let mut neighbors_in_vision: u32 = 0;
                cell_grid.for_each_in_radius_toroidal(
                    pos,
                    vision_r,
                    WORLD_HALF,
                    |id, op, oradius| {
                        if id == i {
                            return;
                        }
                        let d = crate::min_image_delta(pos, op, WORLD_HALF);
                        let d2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                        if d2 > vr2 {
                            return;
                        }
                        if !skip_cone && !crate::fov_cone_accept(d, d2, fwd, cos_fov) {
                            return;
                        }
                        if !crate::los_clear(obstacles, pos, op) {
                            return;
                        }
                        neighbors_in_vision += 1;
                        if my_partners.contains(&(id as i32)) {
                            return;
                        }
                        if d2 < best_cell_d2 {
                            best_cell_d2 = d2;
                            best_cell = Some((d, oradius));
                        }
                    },
                );

                let pos_xyz = [pos[0], pos[1], pos[2]];
                let smell_grad = smell.gradient_at(pos_xyz, SMELL_SAMPLE_EPSILON);
                let mut pheromone_grads = [[0.0_f32; 3]; N_PHEROMONE_CHANNELS];
                for ch in 0..N_PHEROMONE_CHANNELS {
                    pheromone_grads[ch] =
                        pheromone_fields[ch].gradient_at(pos_xyz, PHEROMONE_SAMPLE_EPSILON);
                }
                let temperature_local = crate::temperature_at_z(pos[2], WORLD_HALF, tick, gen);
                let vibration_grad = vibration.gradient_at(pos_xyz, VIBRATION_SAMPLE_EPSILON);
                let vibration_amp = vibration.sample(pos_xyz);
                let sensors = crate::BrainSensors {
                    nearest_food: best_food,
                    nearest_cell: best_cell,
                    neighbors_in_vision,
                    smell_grad,
                    pheromone_grads,
                    temperature_local,
                    vibration_grad,
                    vibration_amp,
                    whisker_distances: cell.last_whisker_distances,
                };

                // eat_food skip optim: cache squared distance k nejbližšímu food
                // (vision-radius scope) pro pozdější `eat_food` early skip.
                cell.last_best_food_d2 = best_food_d2;
                let mut inputs = crate::populate_brain_inputs(cell, &sensors, vision_r);
                crate::apply_sensor_gains(&mut inputs, &cell.genome.sensor_gains);
                *inputs_slot = inputs;
            });

        let id_to_idx = &self.id_to_idx_scratch;
        let inputs_scratch = &self.inputs_scratch;

        self.cells.par_iter_mut().enumerate().for_each(|(i, cell)| {
            let own = inputs_scratch[i];
            let pooled = crate::pool_bonded_sensors(cell, &own, |partner_id| {
                let idx = id_to_idx.get(&partner_id).copied()?;
                if idx == i {
                    return None;
                }
                Some(inputs_scratch[idx])
            });
            let (hidden, outputs) = cell
                .genome
                .brain
                .forward_with_state(&pooled, LATERAL_INHIBITION_ALPHA);
            cell.last_inputs = pooled;
            cell.last_hidden = hidden;
            cell.last_outputs = outputs;
            cell.apply_brain_motor(&outputs, dt);
        });
    }

    fn step(&mut self, dt: f32) {
        // Sprint 63: GPU step je fused do `brain_act_gpu_full` (Phase 9).
        // Tato fáze je v `--gpu-full` no-op; kinematics + drag + energy +
        // bounce už proběhly přes StepGpu shader, position/velocity/age/
        // cooldown/energy jsou writebackd v batch readback Phase 10-11.
        {
            if self.gpu_full.is_some() {
                let _ = dt;
                return;
            }
        }
        // Sprint 57: stejně jako apply_morph, ~16 us sekvenčně vs ~30 us
        // paralelně — work per cell je příliš malý pro rayon. Sekvenční win.
        // Sprint 112: per-cell climate_offset z aktivních ClimateShift shocků
        // se počítá tady (jednou před apply_energy_costs). Default = 0.0 když
        // events prázdné → step_with_climate je byte-identical s step().
        let tick = self.clock.tick;
        let gen = self.clock.generation;
        let events = self.active_climate_events.as_slice();
        let ctx = crate::ThermalCtx::for_tick(tick, gen);
        let obstacles = self.obstacles.as_ref();
        for cell in &mut self.cells {
            let climate_offset = crate::climate_shock_offset(
                events,
                gen,
                [cell.position[0], cell.position[1]],
                WORLD_HALF,
            );
            cell.step_with_thermal_maze(
                dt,
                WORLD_HALF,
                &ctx,
                &PHYSICS_CONFIG,
                climate_offset,
                obstacles,
            );
        }
    }

    /// Wave 3 curriculum: returns the maze difficulty active at `gen` per
    /// `maze_curriculum`, or `None` if curriculum is empty / `gen` is past
    /// the last stage. The current `obstacles.difficulty` is what's already
    /// running; comparing against this value tells us whether to rebuild.
    pub fn difficulty_for_generation(&self, gen: u64) -> Option<MazeDifficulty> {
        for &(diff, end_gen) in &self.maze_curriculum {
            if gen < end_gen {
                return Some(diff);
            }
        }
        None
    }

    /// Wave 3: rebuild `obstacles` + masks at a new difficulty (called from
    /// the per-gen ramp check or whenever the curriculum advances). Cells
    /// keep their positions; the next collision tick pushes any caught in a
    /// freshly-spawned wall back out. Goal-tracking state (`goal_first_reach_tick`,
    /// `goal_unique_reachers_gen`) is preserved across rebuilds — comparing
    /// time-to-goal across difficulty stages is part of the curriculum signal.
    pub fn rebuild_maze(&mut self, difficulty: MazeDifficulty, base_seed: u64) {
        self.maze_seed_step = self.maze_seed_step.wrapping_add(1);
        let seed = base_seed.wrapping_add(self.maze_seed_step);
        let field = ObstacleField::new_maze(WORLD_HALF, seed, difficulty);
        self.smell_mask =
            Some(field.mask_for_grid([SMELL_GRID_RES, SMELL_GRID_RES, SMELL_GRID_RES_Z]));
        self.pheromone_masks = std::array::from_fn(|_| {
            Some(field.mask_for_grid([
                PHEROMONE_GRID_RES,
                PHEROMONE_GRID_RES,
                PHEROMONE_GRID_RES_Z,
            ]))
        });
        self.vibration_mask = Some(field.mask_for_grid([
            VIBRATION_GRID_RES,
            VIBRATION_GRID_RES,
            VIBRATION_GRID_RES_Z,
        ]));
        // Wave 4: re-upload mask + per-grid masks to gpu_full so the
        // in-shader collision and masked diffusion see the new layout from
        // this tick onward.
        if let Some(gpu) = self.gpu_full.as_mut() {
            let packed = field.packed_for_gpu();
            let smell_mask =
                field.mask_for_grid([SMELL_GRID_RES, SMELL_GRID_RES, SMELL_GRID_RES_Z]);
            let phero_mask =
                field.mask_for_grid([PHEROMONE_GRID_RES, PHEROMONE_GRID_RES, PHEROMONE_GRID_RES_Z]);
            let vib_mask =
                field.mask_for_grid([VIBRATION_GRID_RES, VIBRATION_GRID_RES, VIBRATION_GRID_RES_Z]);
            gpu.step.upload_maze(&packed);
            gpu.sensor.upload_maze(&packed);
            gpu.food_spawn.upload_obstacle(&packed);
            gpu.smell.upload_obstacle_mask(&smell_mask);
            gpu.pheromone.upload_obstacle_mask(&phero_mask);
            gpu.pheromone_ch1.upload_obstacle_mask(&phero_mask);
            gpu.pheromone_ch2.upload_obstacle_mask(&phero_mask);
            gpu.vibration.upload_obstacle_mask(&vib_mask);
        }
        self.obstacles = Some(field);
    }

    /// Drop the maze: CPU obstacle field + masks and the GPU field masks, so
    /// diffusion returns to the homogeneous path (the shaders' own
    /// `maze_active` params flip off on the next dispatch).
    pub fn clear_maze(&mut self) {
        self.obstacles = None;
        self.smell_mask = None;
        self.pheromone_masks = std::array::from_fn(|_| None);
        self.vibration_mask = None;
        if let Some(gpu) = self.gpu_full.as_mut() {
            gpu.smell.clear_obstacle_mask();
            gpu.pheromone.clear_obstacle_mask();
            gpu.pheromone_ch1.clear_obstacle_mask();
            gpu.pheromone_ch2.clear_obstacle_mask();
            gpu.vibration.clear_obstacle_mask();
        }
    }

    /// Append a fully formed cell (god-mode / tooling) and mirror its
    /// GPU-resident slot state. Returns `false` and spawns nothing when the
    /// GPU slot capacity is exhausted.
    pub fn spawn_cell(&mut self, cell: Cell) -> bool {
        let slot = self.cells.len();
        if let Some(gpu) = self.gpu_full.as_ref() {
            if slot >= gpu.cells.capacity() {
                return false;
            }
            gpu.cells.upload_brain_at(slot, &cell.genome.brain);
        }
        self.cells.push(cell);
        if let Some(gpu) = self.gpu_full.as_ref() {
            gpu.cells.upload_child_slots(
                slot,
                &self.cells[slot..slot + 1],
                &[(
                    gpu.excitability.activity_buffer(),
                    (BRAIN_HIDDEN * std::mem::size_of::<f32>()) as u64,
                )],
            );
        }
        true
    }

    /// Wave 2 episodic novelty pass. For each cell, bin its current position
    /// into a coarse novelty grid; if not in the cell's recent visit history,
    /// fire a small Hebbian reward against the accumulated eligibility trace
    /// (Wave 3 — was instantaneous pre·post in Wave 2). Encourages
    /// exploration; trace-based reward credits the action that placed the
    /// cell here even if it was several ticks back.
    ///
    /// Wave 7: in `--gpu-full` mode the CPU brain mutation is a no-op
    /// (CPU brain is stale shadow), so we instead pack novelty rewards
    /// into a per-cell vector and route them through the GPU trace-based
    /// reward dispatch. CPU and GPU paths now both credit novelty against
    /// the same eligibility trace.
    pub fn apply_episodic_novelty(&mut self) {
        let half = WORLD_HALF;
        if self.gpu_full.is_some() {
            // Decide novelty per cell first (read-only on cell state); then
            // apply rewards via the GPU dispatch in one pass.
            let mut acc = RewardAccumulator::with_capacity(self.cells.len() / 8);
            for (i, cell) in self.cells.iter_mut().enumerate() {
                let v = Cell::novelty_voxel_index(cell.position, half);
                if cell.check_novelty(v) {
                    // Sprint 187: per-cell reward weight replaces the global
                    // NOVELTY_REWARD_MAGNITUDE — exploration drive becomes
                    // an evolvable trait.
                    let w = cell.genome.reward_weights[RewardKind::Novelty as usize];
                    acc.push(i, RewardKind::Novelty, w);
                }
            }
            if !acc.is_empty() {
                let n = self.cells.len();
                let tick_u32 = self.clock.tick as u32;
                let izhikevich_count = self.izhikevich_count;
                let gpu = self.gpu_full.as_mut().unwrap();
                Self::apply_rewards_gpu(
                    gpu,
                    &mut acc,
                    n,
                    tick_u32,
                    izhikevich_count,
                    "rewarded_cells_novelty",
                    "reward_novelty",
                );
            }
            return;
        }
        self.cells.par_iter_mut().for_each(|cell| {
            let v = Cell::novelty_voxel_index(cell.position, half);
            if !cell.check_novelty(v) {
                return;
            }
            let last_hidden = cell.last_hidden;
            let last_outputs = cell.last_outputs;
            // Sprint 136: per-cell learning rate replaces the global const.
            let lr = cell.genome.learning_rate;
            // Sprint 187: per-cell novelty weight.
            let reward = cell.genome.reward_weights[RewardKind::Novelty as usize];
            cell.genome
                .brain
                .hebbian_apply_reward(&last_hidden, &last_outputs, reward, lr);
        });
    }

    /// Per-tick whisker pass (Sprint 195): raycast the maze, then integrate
    /// the per-whisker spring-damper so `cell.last_whisker_distances` holds
    /// the *sensed* value the brain + renderer consume — not the raw raycast.
    /// No-op (leaves defaults at 1.0 = "clear") when `obstacles` is `None`,
    /// matching the maze-inactive GPU gate in `sensor_gather.wgsl`.
    ///
    /// The per-cell loop index `i` seeds the transduction noise and must
    /// equal the GPU dispatch index for the same cell — both iterate
    /// `self.cells` in order and this runs immediately before the GPU upload.
    pub fn update_whiskers(&mut self) {
        let Some(field) = self.obstacles.as_ref() else {
            return;
        };
        let tick = self.clock.tick as u32;
        self.cells.par_iter_mut().enumerate().for_each(|(i, cell)| {
            let raw = field.whisker_distances(cell.position, cell.heading, cell.pitch);
            for k in 0..crate::WHISKER_COUNT {
                let noise =
                    crate::whisker_noise(i as u32, tick, k as u32) * crate::WHISKER_NOISE_AMPLITUDE;
                cell.last_whisker_distances[k] = crate::whisker_step(
                    &mut cell.whisker_deflection[k],
                    &mut cell.whisker_deflection_vel[k],
                    raw[k],
                    noise,
                );
            }
        });
    }

    /// Per-tick navigation metric tracker. No-op when `obstacles` is None.
    /// Counts cells currently in the goal zone (per-tick), records first-
    /// reach tick per `cell_id` (lifelong), and tracks unique reachers in
    /// the current generation (cleared at gen end by `csv::write_stats`).
    pub fn track_goal_metrics(&mut self) {
        let Some(field) = self.obstacles.as_ref() else {
            return;
        };
        let mut now_count: u64 = 0;
        let tick = self.clock.tick;
        for cell in &self.cells {
            if !field.at_goal(cell.position) {
                continue;
            }
            now_count += 1;
            self.goal_unique_reachers_gen.insert(cell.cell_id);
            self.goal_first_reach_tick
                .entry(cell.cell_id)
                .or_insert(tick);
        }
        self.goal_zone_ticks_gen += now_count;
    }

    /// Sprint 112: per-cell climate offset helper, sdílený mezi tick hot path
    /// a `write_stats` (CSV column `shock_climate_offset`). Reads the full
    /// calendar (not the per-tick `active_climate_events` scratch) so
    /// direct test access doesn't require manually refreshing the scratch.
    /// CSV is per-gen-end so the O(events) scan is paid once per cell per
    /// gen, not per tick.
    pub fn climate_offset_at(&self, pos_xy: [f32; 2]) -> f32 {
        crate::climate_shock_offset(
            &self.events.events,
            self.clock.generation,
            pos_xy,
            WORLD_HALF,
        )
    }

    fn apply_food_gravity(&mut self, dt: f32) {
        for food in &mut self.foods {
            food.apply_gravity(dt, WORLD_HALF[2], self.food_sink_rate);
        }
        // Sprint 42: aging + despawn expired food (value_factor ≤ 0).
        self.foods.retain_mut(|f| f.age_step());
    }

    fn apply_hazards(&mut self, dt: f32) {
        // Sprint 57: ~14 us sekvenčně vs ~27 us paralelně — work per cell je
        // jen map.sample + 2× scalar update, rayon overhead převáží.
        // Sprint 110: HazardPulse shocks násobí drain (default 1.0 = no-op).
        let gen = self.clock.generation;
        let tick = self.clock.tick;
        let events = self.active_hazard_events.as_slice();
        let mut acc = RewardAccumulator::with_capacity(self.cells.len() / 16);
        for (i, cell) in self.cells.iter_mut().enumerate() {
            let noise = self
                .map
                .sample([cell.position[0], cell.position[1], cell.position[2]]);
            let shock_mult =
                crate::hazard_shock_multiplier(cell.position, events, gen, tick, WORLD_HALF);
            let drain = hazard_drain(noise) * dt * shock_mult;
            cell.energy -= drain;
            cell.damage_accum += drain;
            let in_hazard = drain > 0.0;
            if in_hazard {
                // Sprint 187: per-cell damage sensitivity replaces global.
                let w = cell.genome.reward_weights[RewardKind::Damage as usize];
                acc.push(i, RewardKind::Damage, -(drain * w));
            } else if cell.was_in_hazard_last_tick {
                // Transition-out: cell was taking drain last tick, isn't this
                // tick. Credit the brain's sensing+motor decision. Edge case:
                // a HazardPulse shock ending naturally fires this for every
                // cell still inside that tick — small noise vs the dominant
                // signal of cells actively moving out of static map hazards.
                let w = cell.genome.reward_weights[RewardKind::HazardAvoided as usize];
                acc.push(i, RewardKind::HazardAvoided, w);
            }
            cell.was_in_hazard_last_tick = in_hazard;
        }
        if !acc.is_empty() && self.gpu_full.is_some() {
            let n = self.cells.len();
            let tick_u32 = self.clock.tick as u32;
            let izhikevich_count = self.izhikevich_count;
            let gpu = self.gpu_full.as_mut().unwrap();
            Self::apply_rewards_gpu(
                gpu,
                &mut acc,
                n,
                tick_u32,
                izhikevich_count,
                "rewarded_cells_hazard",
                "reward_hazard",
            );
        }
    }

    /// Wave H: GPU replacement for the CPU Phase 1 broad-phase pair loop.
    /// Fills `deltas_scratch`, `velocity_deltas_scratch` and
    /// `contact_lists_scratch` from a single GPU dispatch. Phase 2 / 3 / 4
    /// of `resolve_collisions` consume these scratch buffers identically
    /// regardless of which path produced them.
    /// Synchronous dispatch + await — single function that owns the
    /// shared encoder, submits hash + collision in one pass, polls for
    /// completion, and populates `deltas_scratch` / `velocity_deltas_scratch`
    /// / `contact_lists_scratch` for the caller's Phase 2/3/4.
    /// Per-tick collision inputs from the CPU cell state: post-morph dims
    /// on the legacy path, tick-start dims on the fused path (see
    /// `world/fused.rs`), bond table as of this call.
    fn fill_collision_scratch(&mut self) {
        let n = self.cells.len();
        let slots = MAX_BONDS_PER_CELL;
        let total = n * slots;
        let id_to_idx = &self.id_to_idx_scratch;
        let cells = &self.cells;

        let gpu = self.gpu_full.as_mut().expect("gpu_full Some");
        let s = &mut gpu.scratch;
        s.lt_positions.clear();
        s.lt_eff_radii.clear();
        s.lt_masses.clear();
        s.lt_max_axes.clear();
        s.lt_body_dims.clear();
        s.lt_adhesion_types.clear();
        pack_spike_rods(cells, &mut s.lt_spike_rods);
        for c in cells.iter() {
            s.lt_positions.push(c.position);
            s.lt_eff_radii.push(c.phenotype.effective_radius());
            s.lt_masses.push(c.phenotype.mass());
            s.lt_max_axes.push(c.phenotype.max_axis());
            // Sprint 203: oriented-ellipsoid collision reads per-cell body dims.
            s.lt_body_dims.push([
                c.phenotype.body_length,
                c.phenotype.body_width,
                c.phenotype.body_height,
            ]);
            s.lt_adhesion_types.push(c.genome.adhesion_type as u32);
        }
        s.lt_partner_idx.clear();
        s.lt_partner_idx.resize(total, -1);
        s.lt_bond_stiff.clear();
        s.lt_bond_stiff.resize(total, 0.0);
        s.lt_bond_damp.clear();
        s.lt_bond_damp.resize(total, 0.0);
        // Sprint 202: BPC² rest cosines per cell (shader reads only `b > a`).
        let pair_stride = slots * slots;
        let pairs_total = n * pair_stride;
        s.lt_bond_rest_cos.clear();
        s.lt_bond_rest_cos.resize(pairs_total, 0.0);
        for (i, c) in cells.iter().enumerate() {
            for (k, slot) in c.bonds.iter().enumerate() {
                if let Some(b) = slot {
                    if let Some(&j) = id_to_idx.get(&b.other_cell_id) {
                        let idx = i * slots + k;
                        s.lt_partner_idx[idx] = j as i32;
                        s.lt_bond_stiff[idx] = b.stiffness;
                        s.lt_bond_damp[idx] = b.damping;
                    }
                }
            }
            // Sprint 202: flatten the per-cell rest-cos matrix into the
            // per-tick scratch. Only entries where both endpoint slots also
            // map to live partners contribute to the shader bend pass; the
            // shader gates by `bond_active[a]` AND `bond_active[b]`.
            for a in 0..slots {
                for b in 0..slots {
                    let dst = i * pair_stride + a * slots + b;
                    s.lt_bond_rest_cos[dst] = c.bond_rest_cos[a][b];
                }
            }
        }
        gpu.collision.upload_spike_rods(&s.lt_spike_rods);
    }

    fn resolve_collisions_gpu_dispatch_and_drain(&mut self) {
        let n = self.cells.len();
        if n == 0 {
            return;
        }
        self.fill_collision_scratch();
        let gpu = self.gpu_full.as_mut().expect("gpu_full Some");
        let s = &mut gpu.scratch;
        gpu.profiler.resume();
        let mut encoder =
            gpu.cells
                .device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("resolve-collisions-encoder"),
                });
        gpu.cell_hash.dispatch_into(&mut encoder, &s.lt_positions);
        if gpu.profiler.enabled() {
            // Flush the hash on its own command buffer so it lands in a
            // distinct bucket. Queue submissions execute in order, so the
            // collision pass still reads a fresh hash.
            gpu.cells.queue().submit(Some(encoder.finish()));
            gpu.profiler.mark("collision_hash");
            encoder = gpu
                .cells
                .device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("resolve-collisions-encoder"),
                });
        }
        gpu.collision.dispatch_into_cells(
            &mut encoder,
            &gpu.cells,
            n,
            &s.lt_eff_radii,
            &s.lt_max_axes,
            bytemuck::cast_slice(&s.lt_body_dims),
            &s.lt_adhesion_types,
            &s.lt_partner_idx,
            &s.lt_bond_stiff,
            &s.lt_bond_damp,
            &s.lt_bond_rest_cos,
            &gpu.cell_hash,
        );
        gpu.cells.queue().submit(Some(encoder.finish()));
        gpu.profiler.mark("collision_shader");
        let result = gpu.collision.await_result(n);
        gpu.profiler.mark("collision_readback");
        self.collision_result_to_scratch(&result, n, true);
    }

    /// Unpack a collision readback: deltas (legacy path only — the fused path
    /// applies them on the device) and the per-cell contact lists that drive
    /// bond formation.
    fn collision_result_to_scratch(
        &mut self,
        result: &crate::gpu::CollisionResult,
        n: usize,
        with_deltas: bool,
    ) {
        let max_contacts = crate::MAX_COLLISION_CONTACTS_PER_CELL as usize;
        if with_deltas {
            for i in 0..n {
                self.deltas_scratch[i] = result.position_deltas[i];
                self.velocity_deltas_scratch[i] = result.velocity_deltas[i];
            }
        }
        for i in 0..n {
            let count = (result.contact_count[i] as usize).min(max_contacts);
            let base = i * max_contacts;
            let cell_id_i = self.cells[i].cell_id;
            for s in 0..count {
                let j = result.contact_partners[base + s] as usize;
                if j >= n {
                    continue;
                }
                let cell_id_j = self.cells[j].cell_id;
                if cell_id_i < cell_id_j {
                    self.contact_lists_scratch[i].push(cell_id_j);
                } else if cell_id_j < cell_id_i {
                    self.contact_lists_scratch[j].push(cell_id_i);
                }
            }
        }
    }

    fn resolve_collisions(&mut self) {
        // Sprint 43: grid + rayon. Δ pro každé i je write-only do vlastního
        // slotu. Max search radius = CELL_RADIUS × (radius_i + max_neighbor_r);
        // vyhledáme přes effective_radius_i + GRID_CELL_SIZE konzervativně.
        // Sprint 65: rozšířeno o velocity damping (inelastic, restitution=0).
        // Sprint 66: rozšířeno o (1) differential adhesion (soft attractive
        // force same-type, mírná repulze cross-type, mimo kontakt) a
        // (2) persistent spring bonds (per-cell list, hookean spring + damping).
        // Plus per-pair contact tick tracker pro hybrid bond formation.
        let n = self.cells.len();
        // CPU `cell_grid` is consumed only by the legacy CPU `brain_act` /
        // `brain_act_gpu` paths — both unreachable when `gpu_full` is Some
        // (run_brain_act dispatches to `brain_act_gpu_full` instead). In the
        // gpu-full hot path this rebuild was pure overhead: 1000-cell
        // SpatialGrid rebuild every tick that nothing read. Guard it.
        if self.gpu_full.is_none() {
            self.cell_grid.rebuild(
                self.cells
                    .iter()
                    .enumerate()
                    .map(|(i, c)| (i, c.position, c.phenotype.effective_radius())),
            );
        }
        self.reset_collision_scratch(n);

        // GPU collision shader covers the broad-phase pair loop
        // (depenetration + velocity damping + adhesion + spring bond forces
        // + contact event detection); CPU Phase 2/3/4 below consume the
        // resulting deltas / contact lists.
        // Synchronous dispatch+drain: 1-tick-lag pipelining was tried and
        // reverted — applying tick-N deltas after another tick-N+1 step
        // integration leaves persistent overlap that predation feeds on.
        self.resolve_collisions_gpu_dispatch_and_drain();
        self.apply_collision_deltas_cpu();
        self.collision_bond_phases();
    }

    fn reset_collision_scratch(&mut self, n: usize) {
        self.deltas_scratch.clear();
        self.deltas_scratch.resize(n, [0.0, 0.0, 0.0]);
        self.velocity_deltas_scratch.clear();
        self.velocity_deltas_scratch.resize(n, [0.0, 0.0, 0.0]);
        // P1-#6: persistent contact_lists. Resize a clear inner Vecs (zachová
        // capacity), pak par_iter_mut zip — žádné fresh `Vec<Vec<u64>>` per tick.
        if self.contact_lists_scratch.len() < n {
            self.contact_lists_scratch.resize_with(n, Vec::new);
        }
        for inner in self.contact_lists_scratch.iter_mut().take(n) {
            inner.clear();
        }
    }

    /// Phase 2 (legacy path): apply the readback position/velocity deltas and
    /// the velocity cap on the CPU. The fused path runs the same arithmetic in
    /// `collision_apply.wgsl`.
    fn apply_collision_deltas_cpu(&mut self) {
        for ((cell, delta), vel_delta) in self
            .cells
            .iter_mut()
            .zip(self.deltas_scratch.iter())
            .zip(self.velocity_deltas_scratch.iter())
        {
            cell.position[0] += delta[0];
            cell.position[1] += delta[1];
            cell.position[2] += delta[2];
            cell.velocity[0] += vel_delta[0];
            cell.velocity[1] += vel_delta[1];
            cell.velocity[2] += vel_delta[2];
            // Sprint 188: cap velocity to `max_speed × VELOCITY_CAP_FACTOR`.
            // Bond impulses (`vel_delta` above) are applied without a `dt`
            // scale, so an overstretched bond can drive `|v|` well past
            // what drag can balance — observed 3.6× max_speed in a real
            // run. Hard cap preserves direction, scales magnitude back to
            // the envelope. See `VELOCITY_CAP_FACTOR` for rationale.
            let v_mag_sq = cell.velocity[0] * cell.velocity[0]
                + cell.velocity[1] * cell.velocity[1]
                + cell.velocity[2] * cell.velocity[2];
            let v_cap = cell.genome.max_speed * VELOCITY_CAP_FACTOR;
            let v_cap_sq = v_cap * v_cap;
            if v_mag_sq > v_cap_sq && v_mag_sq > 1e-8 {
                let scale = v_cap / v_mag_sq.sqrt();
                cell.velocity[0] *= scale;
                cell.velocity[1] *= scale;
                cell.velocity[2] *= scale;
            }
        }
    }

    /// Phases 3-4: bond pruning/aging/maintenance from the current positions,
    /// then contact-progress update and bond formation from this tick's
    /// contact lists. Reads `cell.position` (post-collision on both paths).
    fn collision_bond_phases(&mut self) {
        let n = self.cells.len();
        let dt = 1.0 / FIXED_TIMESTEP_HZ;

        // Sprint 66: bond pruning + age + maintenance + explicit-break.
        // Snapshot positions po Phase-2 apply; pak per-cell projdi bonds:
        //  1. cíl bondu zemřel (id chybí v map) → drop.
        //  2. mutual-consent break: OBA endpointy musí emitnout
        //     output[9] < BREAK_THRESHOLD ve stejném ticku → drop. Jedna buňka
        //     se sama neodpojí; jediný unilaterální únik je fyzický overstretch.
        //  3. distance > contact × BREAK_FACTOR → drop (overstretch), or held
        //     beyond contact × DETACH_GAP for > DETACH_TICKS → drop (detached).
        //  4. jinak inkrement age + accumulate per-cell bond count pro maintenance.
        // Phase 3 / 4 bond lookups need this map (Phase 1 binds its own
        // shorter-lived copy inside the CPU branch above).
        let id_to_idx = &self.id_to_idx_scratch;
        let mut bonds_broken_this_tick: u64 = 0;
        // P1-#7: persistent positions snapshot scratch.
        self.positions_snapshot_scratch.clear();
        self.positions_snapshot_scratch
            .extend(self.cells.iter().map(|c| c.position));
        let positions_snapshot = self.positions_snapshot_scratch.as_slice();
        for i in 0..self.cells.len() {
            let outputs_9_i = self.cells[i].last_outputs[9];
            let mut bond_count = 0_usize;
            for slot in 0..MAX_BONDS_PER_CELL {
                let Some(bond) = self.cells[i].bonds[slot] else {
                    continue;
                };
                let Some(&j_idx) = id_to_idx.get(&bond.other_cell_id) else {
                    self.cells[i].bonds[slot] = None;
                    Self::clear_bond_rest_cos_slot(&mut self.cells[i], slot);
                    bonds_broken_this_tick += 1;
                    continue;
                };
                // Mutual-consent break: both endpoints must signal break this
                // tick. A single cell can't unilaterally detach — its only solo
                // escape is the physical overstretch check below.
                // Both endpoints evaluate the symmetric break conditions below in
                // the same tick; only the lower id counts so each bond is one event.
                let counts_break = self.cells[i].cell_id < bond.other_cell_id;
                let outputs_9_j = self.cells[j_idx].last_outputs[9];
                if outputs_9_i < BOND_BREAK_THRESHOLD && outputs_9_j < BOND_BREAK_THRESHOLD {
                    self.cells[i].bonds[slot] = None;
                    Self::clear_bond_rest_cos_slot(&mut self.cells[i], slot);
                    bonds_broken_this_tick += counts_break as u64;
                    continue;
                }
                // Evaluated in the pair's id order so both endpoints get the
                // bit-identical distance and contact and drop the bond together.
                let (lo, hi) = if counts_break { (i, j_idx) } else { (j_idx, i) };
                let d_vec =
                    crate::min_image_delta(positions_snapshot[lo], positions_snapshot[hi], WORLD_HALF);
                let d = (d_vec[0] * d_vec[0] + d_vec[1] * d_vec[1] + d_vec[2] * d_vec[2]).sqrt();
                let contact = if d > f32::EPSILON {
                    crate::contact_distance(
                        [d_vec[0] / d, d_vec[1] / d, d_vec[2] / d],
                        &self.cells[lo],
                        &self.cells[hi],
                    )
                } else {
                    0.0
                };
                let Some(apart_ticks) = crate::bond_apart_ticks(d, contact, bond.apart_ticks)
                else {
                    self.cells[i].bonds[slot] = None;
                    Self::clear_bond_rest_cos_slot(&mut self.cells[i], slot);
                    bonds_broken_this_tick += counts_break as u64;
                    continue;
                };
                if let Some(b) = self.cells[i].bonds[slot].as_mut() {
                    b.age_ticks = b.age_ticks.saturating_add(1);
                    b.apart_ticks = apart_ticks;
                }
                bond_count += 1;
            }
            if bond_count > 0 {
                let cost = bond_count as f32 * BOND_MAINTENANCE_PER_SEC * dt;
                self.cells[i].energy -= cost;
            }
        }
        // Sprint 66: contact_progress update from this-tick's collected
        // contact pairs. Increment for new contacts; decrement-or-prune for
        // pairs not seen this tick. Then attempt bond formation pro kandidáty
        // ≥ BOND_FORM_TICKS, kteří mají match adhesion_type + oba bond_active.
        // P1-#7: reuse persistent seen_pairs / bond_candidates scratch.
        self.seen_pairs_scratch.clear();
        // Accumulate per-pair "i side bond_active" flag — both sides must be true.
        // Cell i shipped (other_id, bond_active_i); for cell j we look it up
        // separately by checking cells[id_to_idx[j]].last_outputs[9].
        for (i, contacts) in self.contact_lists_scratch.iter().take(n).enumerate() {
            let cell_id_i = self.cells[i].cell_id;
            for &other_id in contacts.iter() {
                let key = (cell_id_i, other_id);
                self.seen_pairs_scratch.insert(key);
                let entry = self.contact_progress.entry(key).or_insert(0);
                *entry = (*entry + 1).min(CONTACT_DECAY_TICKS.max(BOND_FORM_TICKS));
            }
        }
        // Unseen pairs lose one tick of progress per tick, so a lost pair
        // reaches 0 (pruned) within CONTACT_DECAY_TICKS.
        let seen_pairs = &self.seen_pairs_scratch;
        self.contact_progress.retain(|key, ticks| {
            if !seen_pairs.contains(key) {
                *ticks -= 1;
            }
            *ticks > 0
        });
        // Sprint 66: attempt bond formation pro pairs co dosáhly thresholdu.
        // Kontrola: same adhesion_type, oba bond_active, oba mají volný slot.
        // Při úspěchu: zápis bondu na obou stranách + cost na obě cells.
        // Sprint 135: collect BondFormed rewards along the way; dispatch
        // once after the formation loop.
        let mut bond_acc = RewardAccumulator::new();
        let mut bonds_formed_this_tick: u64 = 0;
        self.bond_candidates_scratch.clear();
        for (&(a, b), &ticks) in self.contact_progress.iter() {
            if ticks >= BOND_FORM_TICKS {
                self.bond_candidates_scratch.push((a, b));
            }
        }
        // Take to drop borrow on self before mutating cells inside the loop.
        let candidates = std::mem::take(&mut self.bond_candidates_scratch);
        let mut bonded_pairs = std::mem::take(&mut self.bonded_pairs_scratch);
        bonded_pairs.clear();
        for cell in self.cells.iter() {
            for bond_opt in cell.bonds.iter() {
                if let Some(b) = bond_opt {
                    let pair = if cell.cell_id < b.other_cell_id {
                        (cell.cell_id, b.other_cell_id)
                    } else {
                        (b.other_cell_id, cell.cell_id)
                    };
                    bonded_pairs.insert(pair);
                }
            }
        }
        for (id_a, id_b) in candidates.iter().copied() {
            let Some(&i_a) = id_to_idx.get(&id_a) else {
                continue;
            };
            let Some(&i_b) = id_to_idx.get(&id_b) else {
                continue;
            };
            if i_a == i_b {
                continue;
            }
            // Cells must agree on adhesion_type + signal.
            if self.cells[i_a].genome.adhesion_type != self.cells[i_b].genome.adhesion_type {
                continue;
            }
            if self.cells[i_a].last_outputs[9] <= BOND_FORM_THRESHOLD
                || self.cells[i_b].last_outputs[9] <= BOND_FORM_THRESHOLD
            {
                continue;
            }
            // Volné sloty?
            let slot_a = self.cells[i_a].bonds.iter().position(|b| b.is_none());
            let slot_b = self.cells[i_b].bonds.iter().position(|b| b.is_none());
            let (Some(sa), Some(sb)) = (slot_a, slot_b) else {
                continue;
            };
            // Skip if už bonded (např. po prior tick — defensive, contact_progress
            // by se měl reseta při formaci, ale i bez toho ne-duplikujeme).
            let pair = if id_a < id_b {
                (id_a, id_b)
            } else {
                (id_b, id_a)
            };
            if bonded_pairs.contains(&pair) {
                continue;
            }
            let pos_a = positions_snapshot[i_a];
            let pos_b = positions_snapshot[i_b];
            let d_vec = crate::min_image_delta(pos_b, pos_a, WORLD_HALF);
            let dist = (d_vec[0] * d_vec[0] + d_vec[1] * d_vec[1] + d_vec[2] * d_vec[2]).sqrt();
            if dist <= f32::EPSILON {
                continue;
            }
            let contact = crate::contact_distance(
                [d_vec[0] / dist, d_vec[1] / dist, d_vec[2] / dist],
                &self.cells[i_a],
                &self.cells[i_b],
            );
            // contact_progress outlives the contact by a few ticks; a pair that
            // has already drifted past the tear distance would be pruned next tick.
            if dist > contact * crate::BOND_BREAK_FACTOR {
                continue;
            }
            // Sprint 68: per-bond stiffness/damping = mean obou cells' genes.
            let stiffness = (self.cells[i_a].genome.bond_stiffness
                + self.cells[i_b].genome.bond_stiffness)
                * 0.5;
            let damping =
                (self.cells[i_a].genome.bond_damping + self.cells[i_b].genome.bond_damping) * 0.5;
            self.cells[i_a].bonds[sa] = Some(Bond {
                other_cell_id: id_b,
                stiffness,
                damping,
                age_ticks: 0,
                apart_ticks: 0,
            });
            self.cells[i_b].bonds[sb] = Some(Bond {
                other_cell_id: id_a,
                stiffness,
                damping,
                age_ticks: 0,
                apart_ticks: 0,
            });
            // Sprint 202: record rest cosines between the new bond and any
            // existing bonds on each endpoint, for the angle-spring bend
            // term in `collision.wgsl`. Stored symmetric (`[a][b] = [b][a]`).
            if dist > 1e-6 {
                let n_ab = [d_vec[0] / dist, d_vec[1] / dist, d_vec[2] / dist];
                let n_ba = [-n_ab[0], -n_ab[1], -n_ab[2]];
                for &(self_idx, new_slot, n_new) in [(i_a, sa, n_ab), (i_b, sb, n_ba)].iter() {
                    let pos_self = positions_snapshot[self_idx];
                    let cell = &mut self.cells[self_idx];
                    for t in 0..MAX_BONDS_PER_CELL {
                        if t == new_slot {
                            continue;
                        }
                        let other_id = match cell.bonds[t] {
                            Some(b) => b.other_cell_id,
                            None => continue,
                        };
                        let Some(&t_idx) = id_to_idx.get(&other_id) else {
                            continue;
                        };
                        let pos_t = positions_snapshot[t_idx];
                        let dv = crate::min_image_delta(pos_t, pos_self, WORLD_HALF);
                        let dt2 = dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2];
                        if dt2 < 1e-12 {
                            continue;
                        }
                        let inv = dt2.sqrt().recip();
                        let n_t = [dv[0] * inv, dv[1] * inv, dv[2] * inv];
                        let cos = n_new[0] * n_t[0] + n_new[1] * n_t[1] + n_new[2] * n_t[2];
                        cell.bond_rest_cos[new_slot][t] = cos;
                        cell.bond_rest_cos[t][new_slot] = cos;
                    }
                }
            }
            // One-shot cost rozdělen na obě cells.
            self.cells[i_a].energy -= BOND_FORMATION_COST;
            self.cells[i_b].energy -= BOND_FORMATION_COST;
            bonds_formed_this_tick += 1;
            bonded_pairs.insert(pair);
            // Sprint 135: credit both new partners with a one-shot positive
            // reward — bond formation is the prerequisite for any
            // multicellular niche the cluster might evolve into.
            // Sprint 187: each cell's own bond-formed weight scales its credit.
            let w_a = self.cells[i_a].genome.reward_weights[RewardKind::BondFormed as usize];
            let w_b = self.cells[i_b].genome.reward_weights[RewardKind::BondFormed as usize];
            bond_acc.push(i_a, RewardKind::BondFormed, w_a);
            bond_acc.push(i_b, RewardKind::BondFormed, w_b);
            // Reset progress entry — nepokouší se znova ihned formovat.
            self.contact_progress.remove(&(id_a, id_b));
        }
        // Vrať buffer zpět (put-back) aby kapacita persistovala přes ticky.
        let mut candidates = candidates;
        candidates.clear();
        self.bond_candidates_scratch = candidates;
        self.bonded_pairs_scratch = bonded_pairs;
        self.bonds_formed_gen += bonds_formed_this_tick;
        self.bonds_broken_gen += bonds_broken_this_tick;

        if !bond_acc.is_empty() && self.gpu_full.is_some() {
            let n = self.cells.len();
            let tick_u32 = self.clock.tick as u32;
            let izhikevich_count = self.izhikevich_count;
            let gpu = self.gpu_full.as_mut().unwrap();
            Self::apply_rewards_gpu(
                gpu,
                &mut bond_acc,
                n,
                tick_u32,
                izhikevich_count,
                "rewarded_cells_bond",
                "reward_bond",
            );
        }
    }

    /// Predation dispatch — computes herd_counts + per-pair energy/damage
    /// deltas in a single GPU pass and applies them to cells. Sprint 186
    /// extends the shader with per-attacker and per-victim diagnostics
    /// (`attacker_event_count`, `attacker_gain_sum`, `victim_attacker_count`,
    /// first-K `victim_attackers`) so `bonded_attacks_gen`,
    /// `solo_attacks_gen`, `swarm_attacks_gen`, `pack_attacks_gen` and
    /// `attack_victims_gen` track real activity instead of staying at zero.
    /// Flush accumulated reward events into the GPU trace-based Hebbian apply
    /// (one workgroup per rewarded cell) and, when Izhikevich cells exist, the
    /// STDP apply. Both shaders are per-lane no-ops for zero-reward cells, so
    /// skipping the dispatch when nothing fired is exact.
    fn apply_rewards_gpu(
        gpu: &mut GpuFullState,
        acc: &mut RewardAccumulator,
        n: usize,
        tick: u32,
        izhikevich_count: usize,
        counter_name: &'static str,
        mark_name: &'static str,
    ) {
        let mut rewards = std::mem::take(&mut gpu.scratch.lt_rewards);
        rewards.clear();
        rewards.resize(n, 0.0);
        acc.flush_to(&mut rewards, FlushMode::SumAndClamp);
        let k = gpu
            .hebbian
            .dispatch_apply_reward_persistent(&gpu.cells, &rewards);
        if k > 0 && izhikevich_count > 0 {
            gpu.stdp_apply.dispatch(
                &gpu.cells,
                n,
                tick,
                DEFAULT_STDP_A_PLUS,
                DEFAULT_STDP_A_MINUS,
            );
        }
        gpu.scratch.lt_rewards = rewards;
        if gpu.profiler.enabled() {
            gpu.profiler.count(counter_name, k);
            gpu.profiler.mark(mark_name);
        }
    }

    fn predate(&mut self) {
        let n = self.cells.len();
        if n == 0 {
            return;
        }
        let params = self.predate_params();
        self.fill_predate_scratch();
        let gpu = self.gpu_full.as_mut().expect("gpu_full Some");
        let s = &mut gpu.scratch;
        // Refresh GPU spatial hash with current (post-resolve_collisions)
        // positions before the predate dispatch.
        gpu.profiler.resume();
        gpu.cell_hash.dispatch(&s.lt_positions);
        let result = gpu.predate.compute(
            &s.lt_positions,
            &s.lt_bodies,
            &s.lt_headings,
            &s.lt_pitches,
            &s.lt_spikes_packed,
            &s.lt_spike_counts,
            &s.lt_attack_signals,
            &s.lt_attack_gates,
            &s.lt_predation_size_ratios,
            &s.lt_defense_pool,
            &s.lt_lineage_ids,
            &gpu.cell_hash,
            gpu.collision.bond_partner_idx_buffer(),
            params,
        );
        gpu.profiler.mark("predate");
        self.predate_apply(&result);
    }

    fn predate_params(&self) -> PredateParamsGpu {
        // Sprint 187: `size_ratio_threshold` and `attack_threshold` migrated
        // to per-cell genome (uploaded as `predation_size_ratios` /
        // `attack_gates` buffers). `defense_floor` matches the pre-S187
        // `bond_defense_factor` floor (0.4) so the max protection remains capped.
        PredateParamsGpu {
            num_cells: 0, // filled by compute()
            cell_size: crate::GRID_CELL_SIZE,
            cell_radius_const: crate::CELL_RADIUS,
            defense_floor: self.defense_floor,
            herd_radius_sq: crate::HERD_RADIUS * crate::HERD_RADIUS,
            spike_defense: self.spike_defense_gain,
            predation_gain: crate::PREDATION_GAIN_PER_TICK * self.predation_gain_mult,
            predation_drain: crate::PREDATION_DRAIN_PER_TICK * self.predation_drain_mult,
            spike_dot_threshold: crate::SPIKE_DOT_THRESHOLD,
            spike_bonus: crate::SPIKE_PREDATION_BONUS,
            dilution_k: crate::DILUTION_K,
            bonds_per_cell: MAX_BONDS_PER_CELL as u32,
            world_half_x: WORLD_HALF[0],
            world_half_y: WORLD_HALF[1],
            flank_bonus: self.pack_flank_bonus,
            flank_min_cos: crate::PACK_FLANK_MIN_COS,
            size_gate_mode: self.size_gate_mode,
            // Scaled with the live bite so the shell keeps its share of it.
            shell_absorb: crate::SHELL_ABSORB_PER_TICK * self.predation_drain_mult,
            ..PredateParamsGpu::default()
        }
    }

    /// Per-tick predation inputs from the CPU cell state. `attack_signals`
    /// is only consumed by the legacy path (the fused path reads the attack
    /// output straight from the GPU `last_outputs`); `defense_pool` and
    /// `eff_radii` reflect the bonds/phenotype as of this call.
    fn fill_predate_scratch(&mut self) {
        let id_to_idx = &self.id_to_idx_scratch;
        let bond_cap = crate::BOND_DEFENSE_CAP as usize;
        let cells = &self.cells;
        let gpu = self.gpu_full.as_mut().expect("gpu_full Some");
        let s = &mut gpu.scratch;
        s.lt_positions.clear();
        s.lt_eff_radii.clear();
        s.lt_bodies.clear();
        s.lt_headings.clear();
        s.lt_pitches.clear();
        s.lt_attack_signals.clear();
        s.lt_spike_counts.clear();
        s.lt_spikes_packed.clear();
        s.lt_attack_gates.clear();
        s.lt_predation_size_ratios.clear();
        s.lt_defense_pool.clear();
        s.lt_lineage_ids.clear();
        for cell in cells.iter() {
            s.lt_positions.push(cell.position);
            s.lt_eff_radii.push(cell.phenotype.effective_radius());
            let ph = &cell.phenotype;
            s.lt_bodies.push([
                ph.body_length,
                ph.body_width,
                ph.body_height,
                ph.shell_thickness,
            ]);
            s.lt_headings.push(cell.heading);
            s.lt_pitches.push(cell.pitch);
            s.lt_attack_signals.push(cell.last_outputs[6].max(0.0));
            s.lt_attack_gates.push(cell.genome.attack_gate);
            s.lt_predation_size_ratios
                .push(cell.genome.predation_size_ratio);
            s.lt_lineage_ids.push(cell.kin_key as u32);
            let mut defense_sum = 0.0_f32;
            let mut bonded = 0usize;
            for bond_opt in cell.bonds.iter() {
                if bonded >= bond_cap {
                    break;
                }
                if let Some(bond) = bond_opt {
                    if let Some(&partner_idx) = id_to_idx.get(&bond.other_cell_id) {
                        if let Some(partner) = cells.get(partner_idx) {
                            defense_sum += partner.genome.defense_contribution;
                            bonded += 1;
                        }
                    }
                }
            }
            s.lt_defense_pool.push(defense_sum);
            for k in 0..crate::SPIKE_SLOTS {
                let spike = cell.phenotype.spikes[k];
                s.lt_spikes_packed.push([
                    spike.length,
                    spike.azimuth_offset,
                    spike.elevation_offset,
                    spike.complexity,
                ]);
            }
            // The shader treats this as the active prefix length; slots past
            // `spike_count` are dormant genes and pay no maintenance, so they
            // must not score attack bonus either.
            s.lt_spike_counts
                .push(cell.phenotype.spike_count.min(crate::SPIKE_SLOTS as u8) as u32);
        }
        if gpu.profiler.enabled() {
            let k = s
                .lt_attack_signals
                .iter()
                .zip(s.lt_attack_gates.iter())
                .filter(|(sig, gate)| *sig > *gate)
                .count();
            gpu.profiler.count("predate_attackers", k);
        }
    }

    /// Consume a predation readback: diagnostics, energy/damage transfer and
    /// the predation/damage/escape reward events.
    fn predate_apply(&mut self, result: &crate::gpu::PredateResult) {
        // Sprint 186: pack-hunting diagnostics. `attacker_event_count[i]`
        // and `attacker_gain_sum[i]` come from the GPU; bonded vs solo
        // partition uses `cell.n_bonds() >= 1`. Per-victim swarm + pack
        // detection scans the first `MAX_ATTACKERS_PER_VICTIM` recorded
        // attackers and looks for a mutually-bonded pair.
        let max_atk = crate::gpu::MAX_ATTACKERS_PER_VICTIM;
        // The result covers the population the kernel was dispatched for;
        // cells appended since (god-mode spawn during a fused tick) have no row.
        let n_cells = self.cells.len().min(result.energy_delta.len());
        for (i, cell) in self.cells.iter().enumerate().take(n_cells) {
            let hits = result.attacker_event_count[i];
            if hits == 0 {
                continue;
            }
            let gain_sum = result.attacker_gain_sum[i] as f64;
            if cell.n_bonds() >= 1 {
                self.bonded_attacks_gen += hits as u64;
                self.bonded_attack_gain_sum_gen += gain_sum;
            } else {
                self.solo_attacks_gen += hits as u64;
                self.solo_attack_gain_sum_gen += gain_sum;
            }
        }
        for j in 0..n_cells {
            let cnt = result.victim_attacker_count[j];
            if cnt == 0 {
                continue;
            }
            self.attack_victims_gen += 1;
            if cnt < 2 {
                continue;
            }
            self.swarm_attacks_gen += 1;
            let base = j * max_atk;
            let mut attackers: [usize; crate::gpu::MAX_ATTACKERS_PER_VICTIM] =
                [usize::MAX; crate::gpu::MAX_ATTACKERS_PER_VICTIM];
            let mut n_attackers = 0usize;
            for k in 0..max_atk {
                let raw = result.victim_attackers[base + k];
                let Some(idx) = crate::gpu::attacker_index(raw).map(|i| i as usize) else {
                    continue;
                };
                if idx < n_cells {
                    attackers[n_attackers] = idx;
                    n_attackers += 1;
                }
            }
            let mut is_pack = false;
            'pair_search: for a in 0..n_attackers {
                for b in (a + 1)..n_attackers {
                    let ai = attackers[a];
                    let bi = attackers[b];
                    let bid = self.cells[bi].cell_id;
                    if self.cells[ai]
                        .bonds
                        .iter()
                        .any(|slot| slot.map(|bond| bond.other_cell_id == bid).unwrap_or(false))
                    {
                        is_pack = true;
                        break 'pair_search;
                    }
                }
            }
            if is_pack {
                self.pack_attacks_gen += 1;
            }
        }
        // 2026-10: victims hit from ≥2 sides this tick (flank bonus fired).
        self.flank_attacks_gen += result
            .flank_victims
            .iter()
            .filter(|&&flag| flag != 0)
            .count() as u64;

        // Sprint 134: attacker `Predation(+gain × scale)` + victim
        // `EscapedAttack(+magnitude)` once `under_attack_streak` clears
        // a damage-free tick. Push events through the per-tick accumulator
        // and dispatch a separate Hebbian apply pass on the GPU.
        let mut acc = RewardAccumulator::with_capacity(self.cells.len() / 8);
        let (mut gain_energy, mut drain_energy) = (0.0_f64, 0.0_f64);
        for (i, cell) in self.cells.iter_mut().enumerate().take(n_cells) {
            let gained = result.energy_delta[i];
            let damage_this_tick = result.damage_delta[i];
            // `energy_delta` is attacker credit minus victim debit per cell.
            gain_energy += (gained + damage_this_tick) as f64;
            drain_energy += damage_this_tick as f64;

            cell.energy += gained;
            cell.damage_accum += damage_this_tick;

            if cell.escape_cooldown_ticks > 0 {
                cell.escape_cooldown_ticks -= 1;
            }

            // Sprint 187: per-cell reward sensitivities. PREDATION_REWARD_MAX
            // stays as the single-tick spike clamp (engineering safety, not
            // evolvable) — only the scale moves to the genome.
            let w_pred = cell.genome.reward_weights[RewardKind::Predation as usize];
            let w_dmg = cell.genome.reward_weights[RewardKind::Damage as usize];
            let w_esc = cell.genome.reward_weights[RewardKind::EscapedAttack as usize];

            if gained > 0.0 {
                let mag = (gained * w_pred).min(PREDATION_REWARD_MAX);
                acc.push(i, RewardKind::Predation, mag);
            }

            if damage_this_tick > 0.0 {
                cell.under_attack_streak = cell.under_attack_streak.saturating_add(1);
                // Sprint 135: damage = negative reinforcer. Magnitude is
                // negative; SumAndClamp at flush time keeps net per-cell
                // reward inside `[REWARD_CLAMP_MIN, REWARD_CLAMP_MAX]`.
                acc.push(i, RewardKind::Damage, -(damage_this_tick * w_dmg));
            } else {
                if cell.under_attack_streak >= ESCAPE_STREAK_THRESHOLD
                    && cell.escape_cooldown_ticks == 0
                {
                    acc.push(i, RewardKind::EscapedAttack, w_esc);
                    cell.escape_cooldown_ticks = ESCAPE_COOLDOWN_TICKS;
                } else if cell.under_attack_streak >= 1 && cell.escape_cooldown_ticks == 0 {
                    // ThreatEscaped: brief-encounter survival — took at least
                    // one tick of damage, then escaped before the persistent
                    // EscapedAttack threshold. Shares the escape cooldown so
                    // only one of {EscapedAttack, ThreatEscaped} fires per
                    // window.
                    let w_threat = cell.genome.reward_weights[RewardKind::ThreatEscaped as usize];
                    acc.push(i, RewardKind::ThreatEscaped, w_threat);
                    cell.escape_cooldown_ticks = ESCAPE_COOLDOWN_TICKS;
                }
                cell.under_attack_streak = 0;
            }
        }
        self.pred_gain_energy_gen += gain_energy;
        self.pred_drain_energy_gen += drain_energy;
        self.predation_events_gen += result.total_events as u64;

        if !acc.is_empty() {
            let n = self.cells.len();
            let tick_u32 = self.clock.tick as u32;
            let izhikevich_count = self.izhikevich_count;
            let gpu = self.gpu_full.as_mut().unwrap();
            Self::apply_rewards_gpu(
                gpu,
                &mut acc,
                n,
                tick_u32,
                izhikevich_count,
                "rewarded_cells_predate",
                "reward_predate",
            );
        }
    }

    /// Eat-food Pass 1 on the GPU: per-cell candidate food selection,
    /// submitted without waiting (see `tick`). Returns whether a dispatch was
    /// encoded (no cells or no foods → nothing to select).
    fn eat_food_dispatch(&mut self) -> bool {
        let n = self.cells.len();
        let n_foods = self.foods.len();
        if n == 0 || n_foods == 0 {
            return false;
        }
        let params = self.eat_food_params();
        self.fill_eat_food_scratch();
        {
            let gpu = self.gpu_full.as_mut().expect("gpu_full Some");
            let s = &mut gpu.scratch;
            // food_hash needs to reflect the current food set — refresh
            // before the eat_food dispatch (predate's hash is keyed on
            // cells, not foods).
            gpu.profiler.resume();
            gpu.food_hash.dispatch(&s.lt_food_positions);
            gpu.eat_food.encode(
                &s.lt_positions,
                &s.lt_headings,
                &s.lt_pitches,
                &s.lt_body_dims,
                &s.lt_carnivore,
                &s.lt_max_axes,
                &s.lt_food_positions,
                &s.lt_food_kinds,
                &s.lt_food_age_ticks,
                &gpu.food_hash,
                params,
            );
            gpu.profiler.mark("eat_food");
        }
        true
    }

    fn eat_food_params(&self) -> EatFoodParamsGpu {
        EatFoodParamsGpu {
            num_cells: 0,
            num_foods: 0,
            cell_size: GRID_CELL_SIZE,
            eat_radius: EAT_RADIUS,
            world_half_x: WORLD_HALF[0],
            world_half_y: WORLD_HALF[1],
            world_half_z: WORLD_HALF[2],
            world_map_nx: crate::WORLD_MAP_RES as u32,
            world_map_ny: crate::WORLD_MAP_RES as u32,
            world_map_nz: crate::WORLD_MAP_RES_Z as u32,
            fixed_timestep_hz: FIXED_TIMESTEP_HZ,
            plant_food_value: PLANT_FOOD_VALUE,
            carrion_food_value: CARRION_FOOD_VALUE,
            food_decay_per_sec: FOOD_DECAY_PER_SEC,
            world_map_food_floor: crate::WORLD_MAP_FOOD_FLOOR,
            world_map_food_amp: crate::WORLD_MAP_FOOD_AMP,
        }
    }

    /// Per-tick eat inputs: cell pose/body from the CPU state (the fused path
    /// ignores the pose arrays and reads the GPU buffers) and the current
    /// `foods` set.
    fn fill_eat_food_scratch(&mut self) {
        let cells = &self.cells;
        let foods = &self.foods;
        let gpu = self.gpu_full.as_mut().expect("gpu_full Some");
        let s = &mut gpu.scratch;
        // Persistent scratch — replaces 9 fresh Vec allocations.
        s.lt_positions.clear();
        s.lt_headings.clear();
        s.lt_pitches.clear();
        s.lt_body_dims.clear();
        s.lt_carnivore.clear();
        s.lt_max_axes.clear();
        for c in cells.iter() {
            s.lt_positions.push(c.position);
            s.lt_headings.push(c.heading);
            s.lt_pitches.push(c.pitch);
            s.lt_body_dims.push([
                c.phenotype.body_length,
                c.phenotype.body_width,
                c.phenotype.body_height,
            ]);
            s.lt_carnivore.push(c.genome.carnivore_score);
            s.lt_max_axes.push(c.phenotype.max_axis());
        }
        pack_spike_rods(cells, &mut s.lt_spike_rods);
        gpu.eat_food.upload_spike_rods(&s.lt_spike_rods);
        s.lt_food_positions.clear();
        s.lt_food_kinds.clear();
        s.lt_food_age_ticks.clear();
        for f in foods.iter() {
            s.lt_food_positions.push(f.position);
            s.lt_food_kinds.push(f.kind as u32);
            s.lt_food_age_ticks.push(f.age_ticks);
        }
    }

    /// `n_dispatched` is the population the candidate pass ran for; cells
    /// appended since (god-mode spawn during a fused tick) skip eating.
    fn eat_food(&mut self, dispatched: bool, n_dispatched: usize) {
        // Sprint 43: food_grid lookup místo full sweep.
        // Sprint 57: 3-pass paralelizace. Pass 1 paralelně vybere candidate
        // food per cell (read-only test), Pass 2 sekvenčně resolvne race
        // (first-cell-wins per food + Hebbian na CPU), Pass 3 swap_remove.
        // GPU Hebbian zůstává na konci jako pre-Sprint-57.
        //
        // Wave N+: Pass 1 moved to GPU (`EatFoodGpu`). The CPU
        // `SpatialGrid::for_each_in_radius` was the single largest hot
        // spot (~27 % of CPU per `perf report`). The new path uploads
        // food positions/kinds/ages + cell pose snapshots and reads back
        // per-cell `(food_idx, value)` candidates. CPU still does Pass 2
        // (race resolution) and Pass 3 (swap_remove) sequentially.
        self.eaten_scratch.clear();
        self.eaten_scratch.resize(self.foods.len(), false);

        // Sprint 78: cell_id → idx map pro food share lookup. Reuse persistent
        // scratch (built v `tick` start, cells layout v eat_food beze změny).
        let id_to_idx = &self.id_to_idx_scratch;

        // GPU Hebbian is the only path post wave N. Sprint 133 routes eat
        // events through `RewardAccumulator`; the rewards vec is materialised
        // just before dispatch.
        let mut acc = RewardAccumulator::with_capacity(self.cells.len() / 8);
        let use_gpu_hebbian = true;

        // Pass 1 (GPU): per-cell candidate selection. Sentinel `num_foods`
        // is "no match this tick". Empty population → no dispatch, empty
        // candidates.
        let n = n_dispatched.min(self.cells.len());
        let n_foods = self.foods.len();
        let candidates: Vec<Option<(usize, f32)>> = if !dispatched {
            vec![None; n]
        } else {
            let gpu = self.gpu_full.as_mut().expect("gpu_full Some");
            let result = gpu.eat_food.await_result();
            let sentinel = n_foods as u32;
            (0..n)
                .map(|i| {
                    let f = result.food_idx[i];
                    if f >= sentinel {
                        None
                    } else {
                        Some((f as usize, result.value[i]))
                    }
                })
                .collect()
        };

        // Pass 2 (sequential): resolve. Per cell_idx v insertion order — first
        // cell to claim a food wins. Matches pre-Sprint-57 ordering (sekvenční
        // outer loop with eaten_scratch shortcut).
        // Bonded food share is a transfer out of the eater's harvest, collected
        // in share_deltas and applied post-loop (simultaneous mutable borrow).
        let mut ate_cell_indices: Vec<usize> = Vec::new();
        let mut share_deltas: Vec<(usize, f32)> = Vec::new();
        for (cell_idx, opt) in candidates.iter().enumerate() {
            if let Some((food_idx, value)) = opt {
                if self.eaten_scratch[*food_idx] {
                    continue;
                }
                self.eaten_scratch[*food_idx] = true;
                let eaten = &self.foods[*food_idx];
                if self.regrowth_enabled && eaten.kind == crate::FoodKind::Plant {
                    self.resource
                        .deplete(eaten.position, self.regrowth_depletion_per_food);
                }
                let n_bonds;
                let donor_state;
                let donor_altruism;
                let harvested;
                {
                    let cell = &mut self.cells[cell_idx];
                    // Sprint 203 — surface-area-to-volume membrane uptake limit:
                    // realized intake scales with the eater's SA:V (capped at the
                    // raw food value). The GPU eat shader's `value` is the
                    // pre-uptake food energy; the membrane limit is applied here
                    // at the single consumption site. The cluster share pool is
                    // taken from the actual harvest, not the raw value.
                    harvested = *value * cell.phenotype.sa_v_uptake_factor();
                    cell.energy += harvested;
                    n_bonds = cell.n_bonds();
                    donor_state = cell.cell_state;
                    donor_altruism = cell.genome.altruism_share_frac;
                }
                let share_value =
                    bonded_food_share(harvested, donor_altruism, donor_state, n_bonds);
                if share_value > 0.0 {
                    push_bond_share(
                        &self.cells,
                        id_to_idx,
                        self.kin_filter,
                        cell_idx,
                        share_value,
                        &mut share_deltas,
                    );
                }
                if use_gpu_hebbian {
                    // Sprint 187: per-cell food-drive weight (pre-S187: 1.0).
                    let w =
                        self.cells[cell_idx].genome.reward_weights[RewardKind::EatFood as usize];
                    acc.push(cell_idx, RewardKind::EatFood, w);
                } else {
                    ate_cell_indices.push(cell_idx);
                }
            }
        }
        // Sprint 78: aplikuj food share delty (po Pass 2 main loop).
        for (idx, delta) in share_deltas {
            self.cells[idx].energy += delta;
        }

        // Pass 2b: CPU Hebbian update sekvenčně. Hebbian je ~700 ops × max
        // ~10-30 cells/tick (kteří snědli), takže paralelizace by stejně byla
        // overhead-bound — sekvenční je rychlejší než thread spawn cost.
        if !use_gpu_hebbian {
            for &cell_idx in &ate_cell_indices {
                let cell = &mut self.cells[cell_idx];
                let last_hidden = cell.last_hidden;
                let last_outputs = cell.last_outputs;
                // Sprint 136: per-cell learning rate.
                let lr = cell.genome.learning_rate;
                // Wave 3: trace-based reward — credits motor outputs from up
                // to ~120 ticks back, not just this tick's pre·post.
                cell.genome
                    .brain
                    .hebbian_apply_reward(&last_hidden, &last_outputs, 1.0, lr);
            }
        }

        // Pass 3: swap_remove eaten foods.
        for j in (0..self.eaten_scratch.len()).rev() {
            if self.eaten_scratch[j] {
                self.foods.swap_remove(j);
            }
        }

        // Wave 7: trace-based reward apply replaces the legacy instantaneous
        // `compute_persistent`. Mutates GPU brain_weights using the trace
        // shadow that `dispatch_step_persistent` has been decaying+
        // accumulating since the last reward event. CPU `cell.genome.brain`
        // is NOT updated; sync happens at `reproduce` via `download_brain_at`.
        //
        // Sprint 133: unconditional dispatch preserved (matches pre-S133 even
        // when no cell ate this tick — shader early-exits on `reward == 0`).
        // Sprint 135: flush mode migrated to `SumAndClamp` for consistency
        // with the predate / hazard / bond / mate dispatch sites.
        if use_gpu_hebbian {
            let n = self.cells.len();
            let tick_u32 = self.clock.tick as u32;
            let izhikevich_count = self.izhikevich_count;
            let gpu = self.gpu_full.as_mut().unwrap();
            Self::apply_rewards_gpu(
                gpu,
                &mut acc,
                n,
                tick_u32,
                izhikevich_count,
                "rewarded_cells_eat",
                "reward_eat",
            );
        }
    }

    /// GPU rejection sampling — generates K = budget × MAX_SPAWN_ATTEMPTS
    /// candidates in parallel, CPU pushes the first `budget` valid ones into
    /// `self.foods`. Variable allocation stays CPU-side; GPU only does the
    /// rejection work (world_map richness + obstacle mask + cell exclusion).
    fn spawn_food_dispatch(&mut self, rng: &mut impl RngExt, budget: usize) {
        if budget == 0 || self.cells.is_empty() {
            // wgpu refuses zero-sized storage bindings; the food-spawn shader
            // also has nothing to reject against if the population is dead.
            return;
        }
        let k = budget * crate::MAX_SPAWN_ATTEMPTS;
        let seeds = Self::food_spawn_seeds(rng, k);
        let params = self.food_spawn_params();
        let result = {
            let cells = &self.cells;
            let gpu = self.gpu_full.as_mut().expect("gpu_full Some");
            let s = &mut gpu.scratch;
            s.lt_positions.clear();
            s.lt_max_axes.clear();
            for c in cells.iter() {
                s.lt_positions.push(c.position);
                s.lt_max_axes.push(c.phenotype.max_axis());
            }
            gpu.profiler.resume();
            // `cell_hash` still holds predate's rebuild from these same
            // positions: nothing moves cells between predate and here.
            gpu.food_spawn.seed_attempts(&seeds);
            if self.regrowth_enabled {
                gpu.food_spawn.upload_regrowth(self.resource.as_slice());
            }
            let r =
                gpu.food_spawn
                    .compute(k, &s.lt_positions, &s.lt_max_axes, &gpu.cell_hash, params);
            gpu.profiler.mark("food_spawn");
            r
        };
        self.spawn_food_push(&result, k, budget);
    }

    fn food_spawn_seeds(rng: &mut impl RngExt, k: usize) -> Vec<[u32; 4]> {
        (0..k)
            .map(|_| {
                [
                    rng.random::<u32>(),
                    rng.random::<u32>(),
                    rng.random::<u32>(),
                    rng.random::<u32>(),
                ]
            })
            .collect()
    }

    fn food_spawn_params(&self) -> FoodSpawnParamsGpu {
        let obstacle_active = self.obstacles.is_some();
        let (obs_nx, obs_ny, obs_nz) = self
            .obstacles
            .as_ref()
            .map(|o| {
                (
                    o.resolution[0] as u32,
                    o.resolution[1] as u32,
                    o.resolution[2] as u32,
                )
            })
            .unwrap_or((1, 1, 1));
        FoodSpawnParamsGpu {
            num_attempts: 0, // populated by compute()
            rejection_strength: crate::FOOD_REJECTION_STRENGTH,
            eat_radius: crate::EAT_RADIUS,
            cell_size: crate::GRID_CELL_SIZE,
            world_half_x: WORLD_HALF[0],
            world_half_y: WORLD_HALF[1],
            world_half_z: WORLD_HALF[2],
            num_cells: 0, // populated by compute()
            world_map_nx: self.map.resolution[0] as u32,
            world_map_ny: self.map.resolution[1] as u32,
            world_map_nz: self.map.resolution[2] as u32,
            obstacle_active: if obstacle_active { 1 } else { 0 },
            obstacle_nx: obs_nx,
            obstacle_ny: obs_ny,
            obstacle_nz: obs_nz,
            food_patch_scale_y: crate::periodic_wavenumber(crate::FOOD_PATCH_SCALE, WORLD_HALF[1]),
            generation: self.clock.generation as u32,
            food_patch_contrast: self.food_patch_contrast,
            food_patch_scale_x: crate::periodic_wavenumber(crate::FOOD_PATCH_SCALE, WORLD_HALF[0]),
            food_patch_drift: self.food_patch_drift,
            regrowth_enabled: self.regrowth_enabled as u32,
            regrowth_nx: self.resource.nx as u32,
            regrowth_ny: self.resource.ny as u32,
            regrowth_cell_size: self.resource.cell_size,
        }
    }

    /// Push the first `budget` valid candidates of a food-spawn readback.
    fn spawn_food_push(&mut self, result: &crate::gpu::FoodSpawnResult, k: usize, budget: usize) {
        let mut pushed = 0usize;
        for i in 0..k {
            if pushed >= budget {
                break;
            }
            if result.valid_mask[i] != 0 {
                self.foods.push(Food {
                    position: result.candidate_positions[i],
                    age_ticks: 0,
                    kind: crate::FoodKind::Plant,
                });
                pushed += 1;
            }
        }
    }

    /// Drops the newest foods that would overflow the fixed-size GPU food
    /// buffers; the sensor pool holds foods and coop foods together.
    pub fn clamp_foods_to_gpu_capacity(&mut self) {
        if let Some(gpu) = self.gpu_full.as_ref() {
            let cap = gpu.eat_food.food_capacity().saturating_sub(self.coop_foods.len());
            self.foods.truncate(cap);
        }
    }

    fn spawn_food(&mut self, rng: &mut impl RngExt) {
        let to_spawn = self.spawn_food_budget();
        if to_spawn > 0 {
            self.spawn_food_dispatch(rng, to_spawn);
        }
    }

    /// Foods to spawn this tick, 0 off-period or at target.
    fn spawn_food_budget(&self) -> usize {
        // 2026-10 perf: one burst every FOOD_SPAWN_PERIOD_TICKS ticks with the
        // accumulated per-tick quota — same mean influx, a quarter of the GPU
        // dispatches + blocking readbacks.
        if self.clock.tick % crate::FOOD_SPAWN_PERIOD_TICKS != 0 {
            return 0;
        }
        let target = food_target(self.density_factor * self.food_factor_mult);
        if self.foods.len() >= target {
            return 0;
        }
        // The multiplier scales the influx too: cells keep the stock below the
        // target, so a lower target alone never reaches them.
        (target - self.foods.len()).min(food_spawn_quota(self.food_factor_mult))
    }

    /// Sync `Genome.brain` for every cell from the persistent GPU buffer
    /// back to CPU. In `--gpu-full + GPU CPPN` mode child brains are produced
    /// directly on the device and the CPU `Genome.brain` field stays at the
    /// `Brain::zeros()` placeholder until something explicitly downloads.
    /// Call this once per generation before serialisation / diagnostics
    /// (`w1_frobenius_std` etc.) — single `Wait` barrier, ~few ms total.
    pub fn sync_brains_from_gpu(&mut self) {
        if let Some(gpu) = self.gpu_full.as_ref() {
            let n = self.cells.len();
            if n == 0 {
                return;
            }
            // Copy w1/b1/w2/b2 straight from the mapped readback into each
            // genome; the GPU block is row-major like the CPU arrays. Traces,
            // Izhikevich and STDP state are not part of the weight buffer and
            // `hidden_n` lives only in the CPU genome.
            let cells = &mut self.cells;
            gpu.cells.with_downloaded_weights(n, |i, w| {
                let b = &mut cells[i].genome.brain;
                for (h, row) in b.w1.iter_mut().enumerate() {
                    row.copy_from_slice(&w[h * BRAIN_INPUTS..(h + 1) * BRAIN_INPUTS]);
                }
                b.b1.copy_from_slice(
                    &w[crate::gpu::B1_OFFSET..crate::gpu::B1_OFFSET + BRAIN_HIDDEN],
                );
                for (o, row) in b.w2.iter_mut().enumerate() {
                    let base = crate::gpu::W2_OFFSET + o * BRAIN_HIDDEN;
                    row.copy_from_slice(&w[base..base + BRAIN_HIDDEN]);
                }
                b.b2.copy_from_slice(
                    &w[crate::gpu::B2_OFFSET..crate::gpu::B2_OFFSET + BRAIN_OUTPUTS],
                );
            });
        }
    }

    /// Linear scan for a cell by its stable `cell_id`. Returns the current
    /// slot index, or `None` if the cell has died / been swap-removed.
    pub fn find_cell_idx_by_id(&self, cell_id: u64) -> Option<usize> {
        self.cells.iter().position(|c| c.cell_id == cell_id)
    }

    /// Download a single cell's brain weights from GPU into the CPU mirror.
    /// Only `w1/b1/w2/b2` are part of `brain_weights_buf`; trace, membrane,
    /// and STDP slots are not synced. Returns `true` if the index existed.
    pub fn sync_cell_brain_from_gpu(&mut self, cell_idx: usize) -> bool {
        let Some(gpu) = self.gpu_full.as_ref() else {
            return false;
        };
        if cell_idx >= self.cells.len() {
            return false;
        }
        let brain = gpu.cells.download_brain_at(cell_idx);
        // `download_brain_at` returns a fresh `Brain` whose w1/b1/w2/b2 are
        // from GPU; the trace / membrane / STDP slots stay at defaults
        // (those buffers aren't part of `brain_weights_buf`). Preserve
        // CPU-side `hidden_n` since `download_brain_at` hardcodes
        // `BRAIN_HIDDEN_DEFAULT` — `hidden_n` lives in the CPU genome and
        // can grow past the default via structural mutation.
        let hidden_n = self.cells[cell_idx].genome.brain.hidden_n;
        self.cells[cell_idx].genome.brain.w1 = brain.w1;
        self.cells[cell_idx].genome.brain.b1 = brain.b1;
        self.cells[cell_idx].genome.brain.w2 = brain.w2;
        self.cells[cell_idx].genome.brain.b2 = brain.b2;
        self.cells[cell_idx].genome.brain.hidden_n = hidden_n;
        true
    }

    /// Pull `last_inputs` for every cell from the GPU into the CPU mirror.
    /// Headless skips the per-tick readback of this array (see
    /// `download_inputs_each_tick`) and calls this before each CSV / dump /
    /// checkpoint pass instead.
    pub fn sync_last_inputs_from_gpu(&mut self) {
        if self.download_inputs_each_tick {
            return;
        }
        let n = self.cells.len();
        let Some(gpu) = self.gpu_full.as_mut() else {
            return;
        };
        if n == 0 {
            return;
        }
        gpu.cells
            .download_last_inputs_into(n, &mut gpu.scratch.dl_inputs);
        for (cell, inputs) in self.cells.iter_mut().zip(gpu.scratch.dl_inputs.iter()) {
            cell.last_inputs = *inputs;
        }
    }

    /// Refresh the CPU vibration shadow from the GPU without ever blocking on a
    /// `poll(Wait)`. Called from `main` right before `write_stats` (and the
    /// renderer HUD): consumes the grid kicked on the previous call (drained
    /// meanwhile by the per-tick brain poll), then kicks the next one. The
    /// shadow lags by one refresh — fine for its ~10 Hz diagnostic consumers,
    /// and it removes the periodic full-grid readback stall. The sim itself
    /// never needs this: sensor gather reads the GPU buffer direct mid-tick.
    pub fn sync_vibration_from_gpu(&mut self) {
        if let Some(gpu) = self.gpu_full.as_mut() {
            if let Some(grid) = gpu.vibration.try_take_grid() {
                self.vibration.replace_grid_from(&grid);
            }
            gpu.vibration.download_kick();
        }
    }

    /// Synchronous variant for per-generation CSV rows: the kick-and-take
    /// shadow lags one refresh behind, which at one call per generation
    /// means a whole generation.
    pub fn sync_vibration_from_gpu_blocking(&mut self) {
        if let Some(gpu) = self.gpu_full.as_mut() {
            let grid = gpu.vibration.download_blocking();
            self.vibration.replace_grid_from(&grid);
        }
    }

    /// Pull every diffusion field into its CPU shadow (checkpoint save).
    pub fn sync_fields_from_gpu(&mut self) {
        if let Some(gpu) = self.gpu_full.as_mut() {
            self.smell.replace_grid_from(&gpu.smell.download_blocking());
            self.pheromone_fields[0].replace_grid_from(&gpu.pheromone.download_blocking());
            self.pheromone_fields[1].replace_grid_from(&gpu.pheromone_ch1.download_blocking());
            self.pheromone_fields[2].replace_grid_from(&gpu.pheromone_ch2.download_blocking());
            self.vibration
                .replace_grid_from(&gpu.vibration.download_blocking());
        }
    }

    /// Orders candidates for a binding birth budget: richest first, so a slot
    /// goes to whoever gathered the most energy instead of the lowest index,
    /// and only parents with room, so a walled-in cell cannot hold a slot it
    /// would waste every tick.
    fn ration_fertile(&self, fertile: &mut Vec<(usize, [f32; 3])>) {
        fertile.sort_by(|a, b| self.cells[b.0].energy.total_cmp(&self.cells[a.0].energy));
        if !self.birth_needs_space {
            return;
        }
        let fraction = self.birth_space_fraction;
        let mut grid = crate::OccupancyGrid::new(WORLD_HALF, crate::BIRTH_SPACE_BUCKET);
        for c in &self.cells {
            grid.insert(c.position, crate::Footprint::of(c));
        }
        fertile.retain(|&(idx, _)| {
            let parent = &self.cells[idx];
            let body = crate::Footprint::of(parent);
            // The parent's own spot is taken, so this only sweeps the ring,
            // which clears the parent in every direction.
            crate::find_free_spot(
                &grid,
                parent.position,
                None,
                parent.position,
                fraction * crate::CELL_RADIUS * 2.0 * body.max_axis() * 1.001,
                parent.heading,
                crate::BIRTH_SPACE_ATTEMPTS,
                body,
                fraction,
            )
            .is_some()
        });
    }

    fn reproduce(&mut self, rng: &mut impl RngExt) {
        let current_pop = self.cells.len();
        if current_pop >= self.max_population {
            return;
        }
        let budget = self.max_population - current_pop;
        let mut fertile = self.collect_fertile();
        self.fertile_ticks_gen += fertile.len() as u64;
        if fertile.len() > budget {
            self.ration_fertile(&mut fertile);
        }
        // S213: facultative split — each fertile cell rolls sexual (seek a mate)
        // vs asexual (divide alone) by its `sexual_pref` gene. Evolution tunes
        // the gene, revealing which strategy wins in this environment.
        let mut sexual: Vec<(usize, [f32; 3])> = Vec::with_capacity(fertile.len());
        let mut asexual: Vec<usize> = Vec::new();
        for &(idx, pos) in &fertile {
            if rng.random::<f32>() < self.cells[idx].genome.sexual_pref {
                sexual.push((idx, pos));
            } else {
                asexual.push(idx);
            }
        }
        let mating_r2 = self.mating_radius * self.mating_radius;
        let mut matings = crate::pair_fertile(&sexual, mating_r2, budget, WORLD_HALF);
        let child_start = self.cells.len();
        let (mut to_spawn, mut reinjected, mut xover_stats) =
            self.spawn_children_from_matings(&matings, rng);
        // S213: asexual divisions fill the remaining birth budget.
        let division_budget = budget.saturating_sub(to_spawn.len());
        let (division_children, mut division_parents) =
            self.spawn_children_from_divisions(&asexual, division_budget, rng);
        to_spawn.extend(division_children);
        reinjected.resize(to_spawn.len(), false);
        if self.birth_needs_space {
            self.place_births_in_free_space(
                &mut to_spawn,
                &mut reinjected,
                &mut xover_stats,
                &mut matings,
                &mut asexual,
                &mut division_parents,
            );
        }
        let n_matings = matings.len();
        let n_births = to_spawn.len();
        // Parent-side bookkeeping only for births that are final.
        for &(a, _) in matings.iter() {
            self.cells[a].adopt_offspring_kin_key();
        }
        for &p in asexual.iter().take(division_parents.len()) {
            self.cells[p].adopt_offspring_kin_key();
        }
        for (stats, &elite) in xover_stats.iter().zip(reinjected.iter()) {
            match (elite, stats) {
                (true, _) => self.reinject_count_gen += 1,
                (false, Some((matched, links))) => {
                    self.xover_matched_gen += matched;
                    self.xover_links_gen += links;
                    self.xover_count_gen += 1;
                }
                (false, None) => {}
            }
        }
        self.births_gen += n_births as u64;
        if self.lesion_fraction > 0.0 {
            let parents = matings
                .iter()
                .flat_map(|&(a, b)| [a, b])
                .chain(asexual.iter().take(division_parents.len()).copied());
            for p in parents {
                let k = is_lesioned(self.cells[p].cell_id, self.lesion_fraction) as usize;
                self.lesion.births[k] += 1;
            }
        }
        if let Some(x) = self.sexual_pref_lock {
            for child in &mut to_spawn {
                child.genome.sexual_pref = x;
            }
        }
        let birth_parents = matings
            .iter()
            .copied()
            .chain(asexual.iter().map(|&p| (p, p)));
        for ((child, (a, b)), &elite) in to_spawn.iter().zip(birth_parents).zip(&reinjected) {
            let (za, zb) = (price_traits(&self.cells[a]), price_traits(&self.cells[b]));
            let mid = std::array::from_fn(|k| 0.5 * (za[k] + zb[k]));
            self.price_window
                .record_birth(child.cell_id, mid, price_traits(child), elite);
        }

        // Sprint 135: credit both parents with `MateSignalAccepted` before
        // appending children — parent indices and GPU trace slots are still
        // pre-extend at this point.
        if !matings.is_empty() && self.gpu_full.is_some() {
            let n = self.cells.len();
            let mut mate_acc = RewardAccumulator::with_capacity(matings.len() * 2);
            for &(a, b) in matings.iter() {
                // Sprint 187: each parent's own mating-reward weight.
                let w_a =
                    self.cells[a].genome.reward_weights[RewardKind::MateSignalAccepted as usize];
                let w_b =
                    self.cells[b].genome.reward_weights[RewardKind::MateSignalAccepted as usize];
                mate_acc.push(a, RewardKind::MateSignalAccepted, w_a);
                mate_acc.push(b, RewardKind::MateSignalAccepted, w_b);
            }
            let tick_u32 = self.clock.tick as u32;
            let izhikevich_count = self.izhikevich_count;
            let gpu = self.gpu_full.as_mut().unwrap();
            Self::apply_rewards_gpu(
                gpu,
                &mut mate_acc,
                n,
                tick_u32,
                izhikevich_count,
                "rewarded_cells_mate",
                "reward_mate",
            );
        }

        self.cells.extend(to_spawn);
        // GPU child upload. In `--gpu-full`, brain weights are produced
        // directly on the device via `CppnGpu::dispatch`, so we skip the
        // per-child `upload_brain_at` round-trip that the CPU path needed
        // (saves ~16 KB × n_children write_buffer per reproduce phase).
        // xoshiro seed + turn_rate uploads stay — they're independent of
        // the brain materialisation path.
        if n_births > 0 && self.gpu_full.is_some() {
            // Borrow split: build `pairs` from `self.cells` (immutable),
            // then take `&mut self.gpu_full` for dispatch. Rust's disjoint
            // field borrows handle this because `cells` and `gpu_full` are
            // distinct fields of `self`.
            let pairs: Vec<(usize, &crate::Cppn)> = (0..n_births)
                .map(|off| {
                    let slot = child_start + off;
                    (slot, &self.cells[slot].genome.cppn)
                })
                .collect();
            let gpu = self.gpu_full.as_mut().unwrap();
            gpu.profiler.resume();
            gpu.cppn.dispatch(&pairs, &gpu.cells);
            gpu.profiler.mark("cppn");
            drop(pairs);
            // xoshiro seeds from `cell_id` keep CPU + GPU streams in lockstep;
            // the slot range may be recycled (post-swap), so persistent brain
            // state is zeroed so children don't inherit previous traces.
            gpu.cells.upload_child_slots(
                child_start,
                &self.cells[child_start..child_start + n_births],
                &[(
                    gpu.excitability.activity_buffer(),
                    (BRAIN_HIDDEN * std::mem::size_of::<f32>()) as u64,
                )],
            );
            gpu.profiler.count("births", n_births);
            gpu.profiler.mark("birth_uploads");
        }
        // Heritable multicellularity: wire each fresh division daughter to its
        // parent. Post-extend the parent index is still valid (extend only
        // appends) and the daughter sits at `child_start + n_matings + k`.
        // Bonds upload to the GPU at the start of next tick's collision pass,
        // so no device write here.
        if crate::DIVISION_INHERITS_BOND {
            for (k, &parent_opt) in division_parents.iter().enumerate() {
                if let Some(parent_idx) = parent_opt {
                    let child_idx = child_start + n_matings + k;
                    // The space lever already placed the daughter pre-extend.
                    if !self.birth_needs_space {
                        self.orient_division_daughter(parent_idx, child_idx);
                    }
                    self.attach_birth_bond(parent_idx, child_idx);
                }
            }
        }
        let _ = n_births;
    }

    /// Axis C: place an inheriting division daughter at the parent's touching
    /// distance along its heritable polarity (`heading + division_angle`),
    /// replacing the random cluster jitter. A lineage thereby evolves a
    /// reproducible body-build direction (bud forward → chains, sideways →
    /// sheets). World-bounds wrap is left to next tick's `step` (same accepted
    /// race as the jitter path).
    fn orient_division_daughter(&mut self, parent_idx: usize, child_idx: usize) {
        self.cells[child_idx].position =
            division_daughter_position(&self.cells[parent_idx], &self.cells[child_idx]);
    }

    /// Space as a birth resource: keep only newborns that fit into free space
    /// (their canonical spot, or a ring around the parent at contact distance);
    /// a refused birth refunds the parents' investment, their cooldown stays as
    /// the price of the attempt. The parallel bookkeeping vectors are compacted
    /// so the rest of `reproduce` only sees real births.
    fn place_births_in_free_space(
        &mut self,
        to_spawn: &mut Vec<Cell>,
        reinjected: &mut Vec<bool>,
        xover_stats: &mut Vec<Option<(u64, u64)>>,
        matings: &mut Vec<(usize, usize)>,
        asexual: &mut Vec<usize>,
        division_parents: &mut Vec<Option<usize>>,
    ) {
        if to_spawn.is_empty() {
            return;
        }
        let n_matings = matings.len();
        let n_div = division_parents.len();
        debug_assert_eq!(to_spawn.len(), n_matings + n_div);
        let fraction = self.birth_space_fraction;
        let mut grid = crate::OccupancyGrid::new(WORLD_HALF, crate::BIRTH_SPACE_BUCKET);
        for c in &self.cells {
            grid.insert(c.position, crate::Footprint::of(c));
        }
        let mut keep = Vec::with_capacity(to_spawn.len());
        let mut refunds: Vec<(usize, bool)> = Vec::new();
        for (i, child) in to_spawn.iter_mut().enumerate() {
            let (anchor_idx, inheriting) = if i < n_matings {
                let (a, b) = matings[i];
                // The parent the canonical spot was derived from (cluster
                // parent + jitter, or either side of the midpoint).
                let da = crate::min_image_delta(child.position, self.cells[a].position, WORLD_HALF);
                let db = crate::min_image_delta(child.position, self.cells[b].position, WORLD_HALF);
                let (la, lb) = (da[0] * da[0] + da[1] * da[1], db[0] * db[0] + db[1] * db[1]);
                (if lb < la { b } else { a }, false)
            } else {
                let k = i - n_matings;
                (asexual[k], division_parents[k].is_some())
            };
            let parent = &self.cells[anchor_idx];
            // A polarity daughter sits at the parent's contact distance by
            // construction: the parent must not block that spot, and the ring
            // sweep starts from the polarity so a blocked spot stays nearby.
            let (canonical, canonical_except, base_angle) = if inheriting {
                (
                    division_daughter_position(parent, child),
                    Some(parent.position),
                    parent.heading + parent.genome.division_angle,
                )
            } else {
                (child.position, None, child.heading)
            };
            let body = crate::Footprint::of(child);
            let ring = fraction
                * crate::CELL_RADIUS
                * (crate::Footprint::of(parent).max_axis() + body.max_axis())
                * 1.001;
            let spot = crate::find_free_spot(
                &grid,
                canonical,
                canonical_except,
                parent.position,
                ring,
                base_angle,
                crate::BIRTH_SPACE_ATTEMPTS,
                body,
                fraction,
            );
            match spot {
                Some(p) => {
                    child.position = p;
                    grid.insert(p, body);
                    keep.push(true);
                }
                None => {
                    if i < n_matings {
                        refunds.extend([(matings[i].0, true), (matings[i].1, true)]);
                    } else {
                        refunds.push((anchor_idx, false));
                    }
                    keep.push(false);
                }
            }
        }
        for (idx, mated) in refunds {
            let c = &self.cells[idx];
            let cost = if mated { self.mating_cost(c) } else { self.division_cost(c) };
            self.cells[idx].energy += cost;
        }
        let refused = keep.iter().filter(|&&k| !k).count();
        self.births_no_space_gen += refused as u64;
        if refused == 0 {
            return;
        }
        let mut it = keep.iter();
        to_spawn.retain(|_| *it.next().unwrap());
        let mut it = keep.iter();
        reinjected.retain(|_| *it.next().unwrap());
        let mut it = keep[..n_matings].iter();
        matings.retain(|_| *it.next().unwrap());
        let mut it = keep[..n_matings].iter();
        xover_stats.retain(|_| *it.next().unwrap());
        asexual.truncate(n_div);
        let mut it = keep[n_matings..].iter();
        asexual.retain(|_| *it.next().unwrap());
        let mut it = keep[n_matings..].iter();
        division_parents.retain(|_| *it.next().unwrap());
    }

    /// Symmetric parent↔daughter bond at birth (heritable multicellularity).
    /// Mirrors the contact-driven formation in `resolve_collisions` — same
    /// pair-mean stiffness/damping and bend rest-cos capture — but skips the
    /// handshake and one-shot cost. No-op if the parent's bond slots are full.
    fn attach_birth_bond(&mut self, parent_idx: usize, child_idx: usize) {
        let Some(ps) = self.cells[parent_idx]
            .bonds
            .iter()
            .position(Option::is_none)
        else {
            return;
        };
        let Some(cs) = self.cells[child_idx].bonds.iter().position(Option::is_none) else {
            return;
        };
        let parent_id = self.cells[parent_idx].cell_id;
        let child_id = self.cells[child_idx].cell_id;
        let pos_p = self.cells[parent_idx].position;
        let pos_c = self.cells[child_idx].position;
        let d_vec = crate::min_image_delta(pos_c, pos_p, WORLD_HALF);
        let dist = (d_vec[0] * d_vec[0] + d_vec[1] * d_vec[1] + d_vec[2] * d_vec[2]).sqrt();
        let stiffness = (self.cells[parent_idx].genome.bond_stiffness
            + self.cells[child_idx].genome.bond_stiffness)
            * 0.5;
        let damping = (self.cells[parent_idx].genome.bond_damping
            + self.cells[child_idx].genome.bond_damping)
            * 0.5;
        self.cells[parent_idx].bonds[ps] = Some(Bond {
            other_cell_id: child_id,
            stiffness,
            damping,
            age_ticks: 0,
            apart_ticks: 0,
        });
        self.cells[child_idx].bonds[cs] = Some(Bond {
            other_cell_id: parent_id,
            stiffness,
            damping,
            age_ticks: 0,
            apart_ticks: 0,
        });
        // Bend rest-cos for the parent's new bond vs its existing bonds (the
        // daughter has only this one bond → no pairs on its side). Without this
        // the bending spring would pull the parent's arms toward a spurious 90°.
        if dist <= 1e-6 {
            return;
        }
        let id_to_idx = &self.id_to_idx_scratch;
        let n_new = [d_vec[0] / dist, d_vec[1] / dist, d_vec[2] / dist];
        for t in 0..MAX_BONDS_PER_CELL {
            if t == ps {
                continue;
            }
            let other_id = match self.cells[parent_idx].bonds[t] {
                Some(b) => b.other_cell_id,
                None => continue,
            };
            let Some(&t_idx) = id_to_idx.get(&other_id) else {
                continue;
            };
            let pos_t = self.cells[t_idx].position;
            let dv = crate::min_image_delta(pos_t, pos_p, WORLD_HALF);
            let dt2 = dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2];
            if dt2 < 1e-12 {
                continue;
            }
            let inv = dt2.sqrt().recip();
            let n_t = [dv[0] * inv, dv[1] * inv, dv[2] * inv];
            let cos = n_new[0] * n_t[0] + n_new[1] * n_t[1] + n_new[2] * n_t[2];
            self.cells[parent_idx].bond_rest_cos[ps][t] = cos;
            self.cells[parent_idx].bond_rest_cos[t][ps] = cos;
        }
    }

    /// S213: clonal division path. Each fertile asexual-leaning cell pays one
    /// `birth_energy` and produces a mutated copy of itself (no partner, no
    /// crossover). Children join the same `to_spawn` vec as matings, so the
    /// shared `CppnGpu::dispatch` in `reproduce` materialises their brains
    /// identically — division is just a single-parent birth.
    /// Returns children parallel to a per-child `Some(parent_idx)` when the
    /// daughter inherits a bond to its parent (gated by the parent's
    /// `bond_inherit_pref` gene), else `None`. The caller wires the bonds
    /// post-extend.
    /// What a dividing parent pays: the child's energy plus its whole body.
    fn division_cost(&self, parent: &Cell) -> f32 {
        parent.genome.birth_energy + self.birth_body_cost
    }

    /// What each mating parent pays: its donation plus half of the one body.
    fn mating_cost(&self, parent: &Cell) -> f32 {
        parent.genome.birth_energy + 0.5 * self.birth_body_cost
    }

    fn spawn_children_from_divisions(
        &mut self,
        divisions: &[usize],
        budget: usize,
        rng: &mut impl RngExt,
    ) -> (Vec<Cell>, Vec<Option<usize>>) {
        let mcfg = self.mutation_config;
        let mut children = Vec::new();
        let mut parents = Vec::new();
        for &idx in divisions {
            if children.len() >= budget {
                break;
            }
            let cell_id = self.next_cell_id;
            self.next_cell_id += 1;
            let inherit_pref = self.cells[idx].genome.bond_inherit_pref;
            let cost = self.division_cost(&self.cells[idx]);
            let kin_key = {
                let parent = &mut self.cells[idx];
                parent.energy -= cost;
                parent.reproduce_cooldown_ticks = MATING_COOLDOWN_TICKS;
                parent.offspring_kin_key()
            };
            let mut child =
                crate::make_division_child_no_brain(&self.cells[idx], rng, cell_id, &mcfg);
            child.kin_key = kin_key;
            children.push(child);
            // Heritable-multicellularity gene: roll whether this daughter keeps
            // a bond to its parent. Always draw so the RNG stream stays
            // well-defined regardless of the pref value.
            let inherit = rng.random::<f32>() < inherit_pref;
            parents.push(if inherit { Some(idx) } else { None });
        }
        (children, parents)
    }

    /// Sprint 40: snapshot fertile cells. Sprint 25 mating gating: cells musí
    /// AKTIVNĚ emitovat pheromone (output[2] > threshold) aby reprodukovaly —
    /// selektuje proti free-riders na pheromone field.
    fn collect_fertile(&self) -> Vec<(usize, [f32; 3])> {
        let n = self.cells.len();
        if n == 0 {
            return Vec::new();
        }
        // Frequency-dependent reproduce threshold: common lineages musí mít
        // víc energie aby reprodukovaly. Zachovává diverzitu proti monoculture
        // bez hard cap na lineage size.
        let inv_n = 1.0 / n as f32;
        // One pass builds all three reproduction-frequency tables and caches
        // each cell's behavioural key so the filter need not recompute it.
        // Lineage frequency (`freq`) penalises genealogical bloat; species
        // frequency (S205, `sfreq`) penalises structural convergence; rare
        // behavioural bins (S211, `bfreq`) reproduce cheaper — together a
        // crowded monoculture pays more while small/innovative/novel cells stay
        // near baseline.
        let mut freq: rustc_hash::FxHashMap<u64, f32> = rustc_hash::FxHashMap::default();
        let mut sfreq: rustc_hash::FxHashMap<u32, f32> = rustc_hash::FxHashMap::default();
        let mut bfreq: rustc_hash::FxHashMap<u32, f32> = rustc_hash::FxHashMap::default();
        let mut bkeys: Vec<u32> = Vec::with_capacity(self.cells.len());
        for c in &self.cells {
            let bkey = elite_grid_key(c, WORLD_HALF);
            bkeys.push(bkey);
            *freq.entry(c.lineage_id).or_insert(0.0) += inv_n;
            *sfreq.entry(c.species_id).or_insert(0.0) += inv_n;
            *bfreq.entry(bkey).or_insert(0.0) += inv_n;
        }
        // Population-mean lineage penalty: dividing by it keeps the term a
        // *relative* crowding tax, so a single surviving lineage pays 1× (not
        // 1 + α) and the gate stays neutral once genealogy has coalesced.
        let lineage_norm =
            1.0 + crate::LINEAGE_DIVERSITY_ALPHA * freq.values().map(|f| f * f * f).sum::<f32>();
        self.cells
            .iter()
            .enumerate()
            .filter(|(i, c)| {
                let f = freq.get(&c.lineage_id).copied().unwrap_or(0.0);
                let sf = sfreq.get(&c.species_id).copied().unwrap_or(0.0);
                let bf = bfreq.get(&bkeys[*i]).copied().unwrap_or(1.0);
                let scaled = reproduce_threshold(
                    c.genome.reproduce_at_energy,
                    f,
                    lineage_norm,
                    sf,
                    bf,
                    self.division_cost(c),
                    c.phenotype.max_energy_capacity(),
                );
                c.energy >= scaled
                    && c.last_outputs[2] > MATING_PHEROMONE_THRESHOLD
                    && c.reproduce_cooldown_ticks == 0
            })
            .map(|(i, c)| (i, c.position))
            .collect()
    }

    /// Sprint 40: split-borrow rodiče po indexu, halve energy, vyrobí dítě.
    /// Sprint 51: pokud --gpu-full, downloaduje parent brains z GPU před
    /// crossover (GPU Hebbian je canonical), child brain se uploaduje po
    /// extend.
    fn spawn_children_from_matings(
        &mut self,
        matings: &[(usize, usize)],
        rng: &mut impl RngExt,
    ) -> (Vec<Cell>, Vec<bool>, Vec<Option<(u64, u64)>>) {
        let generation = self.clock.generation;
        let mcfg = self.mutation_config;
        // Per child: (matched, links) of the crossover, None for an elite copy.
        let mut xover_stats = Vec::with_capacity(matings.len());
        // Wave K: skip the per-pair `download_brain_at` round-trip — mating
        // only touches `Genome.cppn` (`make_mating_child_no_brain`), so the
        // parent brain isn't actually read here. CPU `Cell.genome.brain`
        // stays at the post-tick GPU value until the per-generation
        // `sync_brains_from_gpu` batched download refreshes it for
        // diagnostics / checkpoint serialization. Saves O(matings) ×
        // `wgpu::PollType::Wait` round-trips each tick.
        // Sprint 66: pre-allocate cell_ids for each child before splitting
        // self.cells (split_at_mut would conflict with self.next_cell_id access).
        let child_ids: Vec<u64> = (0..matings.len())
            .map(|_| {
                let id = self.next_cell_id;
                self.next_cell_id += 1;
                id
            })
            .collect();
        // In `--gpu-full` skip CPU `Brain::from_cppn` — child brain weights
        // land on the device through the per-reproduce-phase
        // `CppnGpu::dispatch` after `cells.extend(children)`.
        // GPU CPPN produces child brain weights direct on device; skip
        // per-child CPU `Brain::from_cppn` cost.
        let use_gpu_cppn = true;
        // Sprint 206: snapshot archived elite genomes (sorted by grid key for
        // deterministic reinjection picks) before the per-mating mutable-borrow
        // loop. Empty until the first gen-boundary `update_elite_archive`, so
        // early generations stay byte-identical to pre-S206.
        let elite_pool: Vec<crate::Genome> = if self.elite_archive.is_empty() {
            Vec::new()
        } else {
            let mut keys: Vec<u32> = self.elite_archive.keys().copied().collect();
            keys.sort_unstable();
            keys.iter().map(|k| self.elite_archive[k].0).collect()
        };
        let mut children = Vec::with_capacity(matings.len());
        let mut reinjected = Vec::with_capacity(matings.len());
        for (i, &(a, b)) in matings.iter().enumerate() {
            let (cost_a, cost_b) = (
                self.mating_cost(&self.cells[a]),
                self.mating_cost(&self.cells[b]),
            );
            let (lo, hi) = if a < b { (a, b) } else { (b, a) };
            let (left, right) = self.cells.split_at_mut(hi);
            let cell_lo = &mut left[lo];
            let cell_hi = &mut right[0];
            let (cell_a, cell_b) = if a < b {
                (cell_lo, cell_hi)
            } else {
                (cell_hi, cell_lo)
            };
            // Each parent donates its own gene-encoded `birth_energy` (the
            // child's energy is the sum, set in `make_mating_child`) and half
            // of the body. The floor in `reproduce_threshold` keeps the
            // post-payment energy above `REPRODUCE_BIRTH_SAFETY_MARGIN`.
            cell_a.energy -= cost_a;
            cell_b.energy -= cost_b;
            cell_a.reproduce_cooldown_ticks = MATING_COOLDOWN_TICKS;
            cell_b.reproduce_cooldown_ticks = MATING_COOLDOWN_TICKS;
            let kin_key = cell_a.offspring_kin_key();
            let (mut child, homology) = if use_gpu_cppn {
                crate::make_mating_child_no_brain_with_homology(
                    cell_a,
                    cell_b,
                    rng,
                    child_ids[i],
                    &mcfg,
                )
            } else {
                (
                    crate::make_mating_child(cell_a, cell_b, rng, child_ids[i], &mcfg),
                    crate::CrossoverHomology::default(),
                )
            };
            child.kin_key = kin_key;
            // Sprint 206: stepping-stone reinjection — a fraction of births
            // adopt a mutated archived elite genome instead of the crossover
            // result. The replaced genome rides the normal birth path, so the
            // GPU CPPN dispatch materialises its brain weights identically; the
            // placeholder brain carries the elite's hidden_n.
            let elite =
                !elite_pool.is_empty() && rng.random::<f32>() < self.elite_reinject_fraction;
            if elite {
                let pick = rng.random_range(0..elite_pool.len());
                child.genome = elite_pool[pick].mutate_no_brain(rng, &mcfg);
                child.phenotype = crate::Phenotype::from_genome(&child.genome);
                // An archived genome re-entering the population is a new
                // founder: it starts its own lineage and family, so the
                // genealogy counter keeps reflecting innovation events
                // instead of decaying to the last surviving founder.
                found_new_lineage(&mut child, generation);
            }
            xover_stats.push(if elite {
                None
            } else {
                Some((homology.matched as u64, homology.links() as u64))
            });
            children.push(child);
            reinjected.push(elite);
        }
        (children, reinjected, xover_stats)
    }

    fn die_and_drop_carrion(&mut self, rng: &mut impl RngExt) {
        let half = WORLD_HALF;
        if self.lifespan_median_gens > 0.0 {
            let median = self.lifespan_median_gens;
            for cell in &mut self.cells {
                if cell.energy > 0.0
                    && rng.random::<f32>() < age_death_probability(cell.age, median)
                {
                    cell.energy = 0.0;
                    self.age_deaths_gen += 1;
                }
            }
        }
        if self.lesion_fraction > 0.0 {
            for cell in &self.cells {
                let k = is_lesioned(cell.cell_id, self.lesion_fraction) as usize;
                self.lesion.cell_ticks[k] += 1;
                self.lesion.deaths[k] += (cell.energy <= 0.0) as u64;
            }
        }
        let mut new_foods: Vec<Food> = Vec::new();

        // Phase 1: emit carrion food for dead cells (read-only iteration).
        for cell in &self.cells {
            if cell.energy <= 0.0 {
                for _ in 0..CARRION_FOOD_COUNT {
                    let pos = crate::spatial::wrap_position_xy(
                        [
                            cell.position[0] + rng.random_range(-CELL_RADIUS..CELL_RADIUS),
                            cell.position[1] + rng.random_range(-CELL_RADIUS..CELL_RADIUS),
                            cell.position[2].clamp(-half[2], half[2]),
                        ],
                        half,
                    );
                    new_foods.push(Food {
                        position: pos,
                        age_ticks: 0,
                        kind: crate::FoodKind::Carrion,
                    });
                }
            }
        }

        // Phase 2: remove dead cells. --gpu-full uses swap_remove pattern so
        // GPU brain_weights + xoshiro_state lze udržet in sync přes O(deaths)
        // GPU memcpy operations (žádný full re-upload).
        let deaths = {
            let before = self.cells.len();
            let gpu = self.gpu_full.as_mut().unwrap();
            gpu.profiler.resume();
            self.swap_pairs_scratch.clear();
            let mut i = 0;
            while i < self.cells.len() {
                if self.cells[i].energy <= 0.0 {
                    let last = self.cells.len() - 1;
                    if i != last {
                        self.swap_pairs_scratch.push((i, last));
                    }
                    self.cells.swap_remove(i);
                    // i nezvyšuju — moved cell ze slotu last je teď ve slotu i.
                } else {
                    i += 1;
                }
            }
            gpu.cells.swap_slots_batch(
                &self.swap_pairs_scratch,
                &[(
                    gpu.excitability.activity_buffer(),
                    (BRAIN_HIDDEN * std::mem::size_of::<f32>()) as u64,
                )],
            );
            let deaths = (before - self.cells.len()) as u64;
            if deaths > 0 {
                gpu.profiler.count("deaths", deaths as usize);
                gpu.profiler.mark("death_swaps");
            }
            self.deaths_gen += deaths;
            deaths
        };

        // Phase 3: prune bonds whose partner was just swap-removed. Without
        // this the dangling bond survives until the next tick's
        // `resolve_collisions` pruning, so any end-of-tick snapshot
        // (inspector, headless dump, checkpoint) would show a bond to a
        // cell that no longer exists.
        if deaths > 0 {
            self.survivor_ids_scratch.clear();
            self.survivor_ids_scratch
                .extend(self.cells.iter().map(|c| c.cell_id));
            let survivors = &self.survivor_ids_scratch;
            let mut pruned: u64 = 0;
            for cell in self.cells.iter_mut() {
                for slot in cell.bonds.iter_mut() {
                    if let Some(bond) = *slot {
                        if !survivors.contains(&bond.other_cell_id) {
                            *slot = None;
                            pruned += 1;
                        }
                    }
                }
            }
            self.bonds_broken_gen += pruned;
        }
        self.foods.extend(new_foods);
    }
}

// World-map richness → food-value multiplier. Used only by tests now (eat_food
// moved to GPU shader which inlines the formula directly).
#[allow(dead_code)]
/// Voxel offsets (world units) and Gaussian weights of one thermal patch:
/// every voxel within 2σ of the centre. A patch is a blob of temperature, not
/// a point: a lone voxel at the amplitude diffuses below 0.01 K within a
/// second.
pub fn thermal_patch_stencil() -> Vec<([f32; 3], f32)> {
    let res = [SMELL_GRID_RES, SMELL_GRID_RES, SMELL_GRID_RES_Z];
    let cs: [f32; 3] = [0, 1, 2].map(|a| 2.0 * WORLD_HALF[a] / res[a] as f32);
    let sigma = crate::THERMAL_PATCH_SIGMA;
    let reach = cs.map(|c| (2.0 * sigma / c).floor() as i32);
    let mut out = Vec::new();
    for k in -reach[2]..=reach[2] {
        for j in -reach[1]..=reach[1] {
            for i in -reach[0]..=reach[0] {
                let off = [i as f32 * cs[0], j as f32 * cs[1], k as f32 * cs[2]];
                let r2: f32 = off.iter().map(|o| o * o).sum();
                if r2 <= 4.0 * sigma * sigma {
                    out.push((off, (-r2 / (2.0 * sigma * sigma)).exp()));
                }
            }
        }
    }
    out
}

/// `SPIKE_SLOTS` × (length, azimuth, elevation, complexity) per cell; slots
/// past the active count are dormant genes, so their rods get length 0.
fn pack_spike_rods(cells: &[Cell], out: &mut Vec<[f32; 4]>) {
    out.clear();
    for c in cells {
        let active = c.phenotype.spike_count as usize;
        out.extend(c.phenotype.spikes.iter().enumerate().map(|(k, sp)| {
            let length = if k < active { sp.length } else { 0.0 };
            [length, sp.azimuth_offset, sp.elevation_offset, sp.complexity]
        }));
    }
}

fn add_thermal_patch(field: &mut FieldGpu, center: [f32; 3], amp: f32) {
    for (off, w) in thermal_patch_stencil() {
        field.add_source([0, 1, 2].map(|a| center[a] + off[a]), amp * w);
    }
}

pub fn food_multiplier(noise: f32) -> f32 {
    WORLD_MAP_FOOD_FLOOR + WORLD_MAP_FOOD_AMP * noise
}

pub fn hazard_drain(noise: f32) -> f32 {
    HAZARD_DRAIN_PER_SEC * (HAZARD_FLOOR + HAZARD_AMP * noise)
}

/// Plants one spawn burst may add at the given `food_factor_mult`.
fn food_spawn_quota(mult: f32) -> usize {
    let per_burst = FOOD_SPAWN_RATE as f32 * crate::FOOD_SPAWN_PERIOD_TICKS as f32;
    (per_burst * mult.min(crate::FOOD_FACTOR_MULT_MAX)).round() as usize
}

pub fn food_target(factor: f32) -> usize {
    // Sprint 53: scale s 3D objemem aby food density per volume zůstala
    // konstantní napříč z-expansionem. Pre-Sprint-53 baseline: z=2 → z_extent=4.
    // Volumetric factor = z_extent / 4. Při z=20: 10× food count vs pre-Sprint-53.
    let area = (2.0 * WORLD_HALF[0]) * (2.0 * WORLD_HALF[1]);
    let z_extent = 2.0 * WORLD_HALF[2];
    let z_factor = (z_extent / 4.0).max(1.0);
    ((area / WORLD_UNITS_PER_FOOD) * factor.max(0.0) * z_factor) as usize
}

/// Sprint 193: linearly ramp plant food density from 1.0 at generation 0
/// down to `SCARCITY_FLOOR` at `SCARCITY_RAMP_END_GEN`, then hold the
/// floor. The result is folded into `World::density_factor` once per
/// generation alongside the seasonal cycle and FoodCrash shock — the
/// `spawn_food` call site stays unchanged.
pub fn scarcity_factor(generation: u64) -> f32 {
    if SCARCITY_RAMP_END_GEN == 0 {
        return SCARCITY_FLOOR;
    }
    let t = (generation as f32 / SCARCITY_RAMP_END_GEN as f32).min(1.0);
    1.0 + (SCARCITY_FLOOR - 1.0) * t
}

/// Per-partner bonded food share: the eater gives away the fraction
/// `altruism × state` (≤ 1) of its harvest `value`, split evenly across its
/// `n_bonds` partners, so the cluster's take never depends on its size.
pub fn bonded_food_share(value: f32, altruism: f32, state: f32, n_bonds: u32) -> f32 {
    if n_bonds == 0 {
        return 0.0;
    }
    value * (altruism * state).clamp(0.0, 1.0) / n_bonds as f32
}

/// Moves `share` from the donor to each bonded partner (kin only under
/// `kin_filter`) as `(cell index, energy delta)` pairs that sum to zero.
fn push_bond_share(
    cells: &[Cell],
    id_to_idx: &rustc_hash::FxHashMap<u64, usize>,
    kin_filter: bool,
    donor: usize,
    share: f32,
    out: &mut Vec<(usize, f32)>,
) {
    let kin = cells[donor].kin_key;
    for bond in cells[donor].bonds.iter().flatten() {
        let Some(&partner) = id_to_idx.get(&bond.other_cell_id) else {
            continue;
        };
        if partner == donor || (kin_filter && cells[partner].kin_key != kin) {
            continue;
        }
        out.push((partner, share));
        out.push((donor, -share));
    }
}

/// Sprint 205: fitness-sharing multiplier on the reproduction energy threshold.
/// `species_freq` is the fraction of the population sharing the cell's species
/// (CPPN-compatibility cluster from `classify_species`). The quadratic term
/// makes a crowded species pay disproportionately more to reproduce while a
/// rare species stays near baseline — protecting structural innovation.
/// `pressure = 0` ⇒ 1.0 (pre-S205 byte-identical).
pub fn species_fitness_share_scale(pressure: f32, species_freq: f32) -> f32 {
    1.0 + pressure * species_freq * species_freq
}

/// Sprint 211: behavioural-novelty multiplier on the reproduction energy
/// threshold. `behavior_freq` is the population fraction sharing the cell's
/// behavioural grid bin (`elite_grid_key`); a rare bin (low freq) reproduces
/// cheaper, rewarding exploration of under-occupied strategy space. `weight =
/// 0` ⇒ 1.0 (pre-S211 byte-identical).
pub fn novelty_reproduce_scale(weight: f32, behavior_freq: f32) -> f32 {
    1.0 - weight * (1.0 - behavior_freq.clamp(0.0, 1.0))
}

/// Frequency-scaled reproduction energy threshold for one cell, clamped to a
/// reachable band. Lineage and species frequency raise the cost for common
/// genotypes (negative frequency-dependent selection); behavioural novelty
/// lowers it for rare ones. The result is clamped to `capacity − margin` so the
/// S203 storage cap can still throttle a dominant lineage (it must fill nearer
/// its ceiling) without ever making reproduction physically impossible, and
/// floored at `birth_cost + margin` so a fertile parent keeps the safety
/// margin after paying for the most expensive birth it can give.
pub fn reproduce_threshold(
    reproduce_at_energy: f32,
    lineage_freq: f32,
    lineage_norm: f32,
    species_freq: f32,
    behavior_freq: f32,
    birth_cost: f32,
    capacity: f32,
) -> f32 {
    (reproduce_at_energy
        * ((1.0 + crate::LINEAGE_DIVERSITY_ALPHA * lineage_freq * lineage_freq)
            / lineage_norm.max(1.0))
        * species_fitness_share_scale(crate::FITNESS_SHARE_PRESSURE, species_freq)
        * novelty_reproduce_scale(crate::NOVELTY_BONUS_WEIGHT, behavior_freq))
    .min(capacity - crate::REPRODUCE_BIRTH_SAFETY_MARGIN)
    .max(birth_cost + crate::REPRODUCE_BIRTH_SAFETY_MARGIN)
}

/// NEAT dynamic compatibility threshold: nudge it up when the population
/// splits into too many species, down when too few, leave it alone inside
/// the target band. Multiplicative steps keep the adjustment scale-free as
/// genome distances grow with CPPN size.
pub fn adapt_speciation_threshold(current: f32, species: usize, target: usize) -> f32 {
    let target = target.max(1) as f32;
    let hi = target * (1.0 + crate::SPECIES_TARGET_BAND);
    let lo = target * (1.0 - crate::SPECIES_TARGET_BAND);
    let species = species as f32;
    let next = if species > hi {
        current * (1.0 + crate::SPECIATION_THRESHOLD_STEP)
    } else if species < lo {
        current * (1.0 - crate::SPECIATION_THRESHOLD_STEP)
    } else {
        current
    };
    next.clamp(
        crate::SPECIATION_THRESHOLD_MIN,
        crate::SPECIATION_THRESHOLD_MAX,
    )
}

/// Make `child` the founder of a fresh lineage and family (elite reinjection,
/// god-mode spawns): genealogy ids become its own `cell_id`.
pub fn found_new_lineage(child: &mut Cell, generation: u64) {
    child.lineage_id = child.cell_id;
    child.lineage_birth_gen = generation;
    child.kin_key = child.cell_id;
}

/// Sprint 208: utilization-weighted brain metabolism cost for one cell. Sums
/// each active hidden neuron's activity (`NeuronModel::activity`) above
/// `epsilon` (silent neurons cost nothing) and scales by `cost_per_util × dt`.
/// Pure — testable without a `World`.
pub fn brain_metabolism_cost(
    model: crate::NeuronModel,
    last_hidden: &[f32],
    hidden_n: usize,
    epsilon: f32,
    cost_per_util: f32,
    dt: f32,
) -> f32 {
    let mut util = 0.0_f32;
    for &a in last_hidden.iter().take(hidden_n.min(last_hidden.len())) {
        let m = model.activity(a);
        if m > epsilon {
            util += m - epsilon;
        }
    }
    cost_per_util * util * dt
}

/// Bin a value into `[0, bins)` over the clamped `[0, 1]` range. The
/// `0.999_999` ceiling stops `v == 1.0` from truncating to the out-of-range
/// `bins`-th bucket before `.min` clamps it; `bins == 0` → 0.
pub fn bin_unit(v: f32, bins: usize) -> usize {
    if bins == 0 {
        return 0;
    }
    ((v.clamp(0.0, 0.999_999) * bins as f32) as usize).min(bins - 1)
}

/// Normalised vertical niche position in `[0, 1]` (0 = world floor, 1 =
/// ceiling), or `0.5` when the world is flat (`world_half.z == 0`). Shared by
/// the MAP-Elites descriptor and the strategy-entropy diagnostic.
pub fn vertical_niche_z(position: [f32; 3], world_half: [f32; 3]) -> f32 {
    let half_z = world_half[2];
    if half_z > 0.0 {
        ((position[2] + half_z) / (2.0 * half_z)).clamp(0.0, 1.0)
    } else {
        0.5
    }
}

/// Sprint 206: MAP-Elites behavioural descriptor → packed grid key. Four axes,
/// each bucketed into `ELITE_BINS_*` bins: vertical niche `z_norm`, diet
/// `carnivore_score`, `body_volume` (saturated at `ELITE_VOL_CAP`), and active
/// hidden-neuron count over `[BRAIN_HIDDEN_MIN, BRAIN_HIDDEN]`. Pure over the
/// cell — testable without a `World`.
pub fn elite_grid_key(cell: &Cell, world_half: [f32; 3]) -> u32 {
    let z_norm = vertical_niche_z(cell.position, world_half);
    let carn = cell.genome.carnivore_score;
    let vol = cell.phenotype.volume() / crate::ELITE_VOL_CAP;
    let hidden_frac = {
        let lo = crate::BRAIN_HIDDEN_MIN as f32;
        let hi = crate::BRAIN_HIDDEN as f32;
        (cell.genome.brain.hidden_n as f32 - lo) / (hi - lo)
    };
    let zb = bin_unit(z_norm, crate::ELITE_BINS_Z) as u32;
    let cb = bin_unit(carn, crate::ELITE_BINS_CARN) as u32;
    let vb = bin_unit(vol, crate::ELITE_BINS_VOL) as u32;
    let hb = bin_unit(hidden_frac, crate::ELITE_BINS_HIDDEN) as u32;
    ((zb * crate::ELITE_BINS_CARN as u32 + cb) * crate::ELITE_BINS_VOL as u32 + vb)
        * crate::ELITE_BINS_HIDDEN as u32
        + hb
}

/// Rough static FLOP estimate per simulation tick at the given population.
/// Used by the stats overlay to surface effective compute throughput; the
/// real workload varies ±2× with emergent behavior (predate attack pairs,
/// reward density driving Hebbian/STDP apply, etc.), so treat this as an
/// order-of-magnitude indicator, not a benchmark.
///
/// Major terms (per tick):
/// - brain forward `w1 × x + b1`, tanh, `w2 × h + b2`, tanh — runs for
///   every cell every tick.
/// - hebbian trace decay (every tick) — proportional to weight count.
/// - STDP step (per hidden neuron, every tick).
/// - 5 diffusion fields (smell + 3 pheromones + vibration).
/// - sparse predate / collisions / eat_food / sensor_gather lumped as
///   per-cell constants because the spatial-hash neighbor counts are
///   hard to estimate without an actual measurement.
pub fn estimate_flops_per_tick(n_cells: u64) -> u64 {
    if n_cells == 0 {
        return 0;
    }
    let bi = crate::BRAIN_INPUTS as u64;
    let bh = crate::BRAIN_HIDDEN as u64;
    let bo = crate::BRAIN_OUTPUTS as u64;
    let w1_ops = 2 * bi * bh;
    let w2_ops = 2 * bh * bo;
    let brain_per_cell = w1_ops + w2_ops + bh + bo;
    let weight_count = bi * bh + bh * bo;

    let brain = n_cells * brain_per_cell;
    let hebbian = n_cells * weight_count * 2;
    let stdp = n_cells * bh * 4;
    let excitability = n_cells * bh * 5;
    let synaptic_scale = (n_cells * weight_count * 3) / crate::SCALING_PERIOD_TICKS;
    let field_voxels =
        (crate::SMELL_GRID_RES * crate::SMELL_GRID_RES * crate::SMELL_GRID_RES_Z) as u64;
    let fields = 5 * field_voxels * 10;
    let predate = n_cells * 800;
    let collisions = n_cells * 500;
    let sensor_gather = n_cells * 650;
    let other = n_cells * 400;

    brain
        + hebbian
        + stdp
        + excitability
        + synaptic_scale
        + fields
        + predate
        + collisions
        + sensor_gather
        + other
}

// Spatial occupancy thresholds for clustering diagnostics. A cell is
// "near edge" if its position falls in the outer 10 % of either axis;
// "in corner" if both axes simultaneously meet that criterion.
pub const EDGE_FRAC_THRESHOLD: f32 = 0.9;

// Sprint 173: integration test fixtures moved to `src/bin/headless/world_tests.rs`
// (declared via `#[cfg(test)] mod world_tests;` in `headless/main.rs`). Keeps
// them under the binary's test runner where they were before the World
// extraction, so `cargo test --lib` doesn't see GPU-adapter-heavy tests that
// fan-out-fail under shared init.

#[cfg(test)]
mod birth_bond_tests {
    use super::*;
    use crate::test_helpers::base_cell;
    use rand::SeedableRng;

    fn empty_world() -> World {
        let mut rng = rand::rngs::StdRng::seed_from_u64(1);
        // attach_birth_bond touches only `cells` (+ the id_to_idx scratch for
        // multi-bond rest-cos), never the GPU, so `init_gpu_full` is skipped.
        World::new(
            &mut rng,
            crate::WORLD_MAP_SEED,
            crate::MATING_RADIUS,
            0,
            100,
            crate::EventCalendar::default(),
        )
    }

    #[test]
    fn division_inherits_symmetric_bond() {
        let mut world = empty_world();
        let mut parent = base_cell();
        parent.cell_id = 1;
        let mut child = base_cell();
        child.cell_id = 2;
        child.position = [12.0, 0.0, 0.0];
        world.cells = vec![parent, child];

        world.attach_birth_bond(0, 1);

        let p = &world.cells[0];
        let c = &world.cells[1];
        assert_eq!(p.n_bonds(), 1);
        assert_eq!(c.n_bonds(), 1);
        let pb = p.bonds.iter().flatten().next().unwrap();
        let cb = c.bonds.iter().flatten().next().unwrap();
        assert_eq!(pb.other_cell_id, 2);
        assert_eq!(cb.other_cell_id, 1);
        assert_eq!(pb.stiffness, cb.stiffness);
        assert_eq!(pb.damping, cb.damping);
        assert_eq!(pb.stiffness, world.cells[0].genome.bond_stiffness);
    }

    #[test]
    fn division_daughter_spawns_touching_along_polarity() {
        let mut world = empty_world();
        let mut parent = base_cell();
        parent.cell_id = 1;
        parent.position = [0.0, 0.0, 0.0];
        parent.heading = 0.0;
        parent.phenotype.body_length = 2.0;
        parent.phenotype.body_width = 0.8;
        let mut child = base_cell();
        child.cell_id = 2;
        child.heading = 0.0;
        child.phenotype.body_length = 2.0;
        child.phenotype.body_width = 0.8;

        // Forward bud: the long axes touch tip to tip.
        parent.genome.division_angle = 0.0;
        world.cells = vec![parent, child];
        world.orient_division_daughter(0, 1);
        let pos = world.cells[1].position;
        assert!((pos[0] - CELL_RADIUS * 4.0).abs() < 1e-4, "{pos:?}");
        assert!(pos[1].abs() < 1e-4, "{pos:?}");

        // Sideways bud: the narrow flanks touch.
        parent.genome.division_angle = core::f32::consts::FRAC_PI_2;
        world.cells = vec![parent, child];
        world.orient_division_daughter(0, 1);
        let pos = world.cells[1].position;
        assert!(pos[0].abs() < 1e-4, "{pos:?}");
        assert!((pos[1] - CELL_RADIUS * 1.6).abs() < 1e-4, "{pos:?}");
    }

    #[test]
    fn division_bond_noop_when_parent_slots_full() {
        let mut world = empty_world();
        let mut parent = base_cell();
        parent.cell_id = 1;
        for slot in 0..MAX_BONDS_PER_CELL {
            parent.bonds[slot] = Some(Bond {
                other_cell_id: 100 + slot as u64,
                stiffness: crate::BOND_STIFFNESS,
                damping: crate::BOND_DAMPING,
                age_ticks: 0,
                apart_ticks: 0,
            });
        }
        let mut child = base_cell();
        child.cell_id = 2;
        child.position = [3.0, 0.0, 0.0];
        world.cells = vec![parent, child];

        world.attach_birth_bond(0, 1);

        // Parent full → no inherited bond on either side.
        assert_eq!(world.cells[0].n_bonds() as usize, MAX_BONDS_PER_CELL);
        assert_eq!(world.cells[1].n_bonds(), 0);
    }
}

/// Axis C: an inheriting division daughter sits at the parent's touching
/// distance along its heritable polarity (`heading + division_angle`).
fn division_daughter_position(parent: &Cell, child: &Cell) -> [f32; 3] {
    let angle = parent.heading + parent.genome.division_angle;
    let dir = [angle.cos(), angle.sin(), 0.0];
    let pos_p = parent.position;
    let d = crate::contact_distance(dir, parent, child);
    [pos_p[0] + dir[0] * d, pos_p[1] + dir[1] * d, pos_p[2]]
}

/// The alignment phase (and its heading write-back) runs only while some
/// cell carries a nonzero gain — exact, so a frozen zero gene costs nothing.
fn bond_align_active(cells: &[Cell]) -> bool {
    cells.iter().any(|c| c.genome.align_gain > 0.0)
}

/// Σ sin(θ_j − θ_i) over the bonded partners of each cell; `partner_idx` is the
/// flat `n × bonds_per_cell` slot table with −1 for empty slots.
pub fn bond_alignment_deltas(headings: &[f32], partner_idx: &[i32], bonds_per_cell: usize) -> Vec<f32> {
    let n = headings.len();
    assert_eq!(partner_idx.len(), n * bonds_per_cell, "one slot row per cell");
    (0..n)
        .map(|i| {
            partner_idx[i * bonds_per_cell..(i + 1) * bonds_per_cell]
                .iter()
                .filter(|&&j| j >= 0)
                .map(|&j| (headings[j as usize] - headings[i]).sin())
                .sum()
        })
        .collect()
}

#[cfg(test)]
mod bond_align_tests {
    use super::bond_alignment_deltas;
    use std::f32::consts::{PI, TAU};

    #[test]
    fn bonded_pair_turns_toward_each_other() {
        let d = bond_alignment_deltas(&[0.0, PI / 2.0], &[1, -1, 0, -1], 2);
        assert!((d[0] - 1.0).abs() < 1e-6 && (d[1] + 1.0).abs() < 1e-6, "{d:?}");
    }

    #[test]
    fn unbonded_cells_and_empty_input_get_zero() {
        assert_eq!(bond_alignment_deltas(&[0.3, 2.0], &[-1, -1, -1, -1], 2), vec![0.0, 0.0]);
        assert!(bond_alignment_deltas(&[], &[], 2).is_empty());
    }

    #[test]
    fn coupling_takes_the_short_way_around_the_circle() {
        // 0.1 and 2π − 0.1 are 0.2 rad apart, not 6.08.
        let d = bond_alignment_deltas(&[0.1, TAU - 0.1], &[1, 0], 1);
        assert!((d[0] + (0.2_f32).sin()).abs() < 1e-5, "{d:?}");
        assert!((d[1] - (0.2_f32).sin()).abs() < 1e-5, "{d:?}");
    }

    #[test]
    fn chain_sums_over_all_partners() {
        // Cell 1 bonded to 0 (at −π/2) and 2 (at +π/2): the pulls cancel.
        let d = bond_alignment_deltas(&[-PI / 2.0, 0.0, PI / 2.0], &[1, -1, 0, 2, 1, -1], 2);
        assert!(d[1].abs() < 1e-6 && d[0] > 0.99 && d[2] < -0.99, "{d:?}");
    }
}

#[cfg(test)]
mod align_gene_tests {
    use super::World;
    use core::f32::consts::PI;
    use rand::SeedableRng;

    fn two_bonded_cells() -> World {
        let mut rng = rand::rngs::StdRng::seed_from_u64(1);
        let mut world = World::new(
            &mut rng,
            crate::WORLD_MAP_SEED,
            crate::MATING_RADIUS,
            0,
            100,
            crate::EventCalendar::default(),
        );
        let mut a = crate::test_helpers::base_cell();
        a.cell_id = 1;
        a.heading = 0.0;
        let mut b = crate::test_helpers::base_cell();
        b.cell_id = 2;
        b.heading = PI / 2.0;
        b.position = [12.0, 0.0, 0.0];
        world.cells = vec![a, b];
        world.attach_birth_bond(0, 1);
        world.rebuild_id_to_idx();
        world
    }

    #[test]
    fn set_bond_align_gain_overwrites_every_founder_gene() {
        let mut world = two_bonded_cells();
        assert!(world.cells.iter().all(|c| c.genome.align_gain == 0.0));
        world.set_bond_align_gain(2.0);
        assert_eq!(world.bond_align_gain, 2.0);
        assert!(world.cells.iter().all(|c| c.genome.align_gain == 2.0));
        world.set_bond_align_gain(1e9);
        assert_eq!(world.bond_align_gain, crate::MAX_BOND_ALIGN_GAIN);
    }

    #[test]
    fn set_bond_align_gain_is_not_price_selection() {
        let mut world = two_bonded_cells();
        world.price_window = world.open_price_window();
        world.set_bond_align_gain(3.0);
        let terms = world
            .price_window
            .close(world.cells.iter().map(|c| (c.cell_id, super::price_traits(c))));
        assert!(terms[2].total().abs() < 1e-12, "{:?}", terms[2]);
    }

    #[test]
    fn alignment_turns_each_cell_by_its_own_gene() {
        let mut world = two_bonded_cells();
        world.set_bond_align_gain(2.0);
        world.cells[1].genome.align_gain = 0.0;
        world.apply_bond_alignment(0.1);
        // 2.0 · 0.1 · sin(π/2 − 0)
        assert!((world.cells[0].heading - 0.2).abs() < 1e-6, "{}", world.cells[0].heading);
        assert_eq!(world.cells[1].heading, PI / 2.0);
    }

    #[test]
    fn all_zero_gene_leaves_headings_untouched() {
        let mut world = two_bonded_cells();
        world.apply_bond_alignment(0.1);
        assert_eq!(world.cells[0].heading, 0.0);
        assert_eq!(world.cells[1].heading, PI / 2.0);
    }
}

/// Lesion assay membership: a pure function of the cell id, so it is random
/// with respect to genotype, not heritable, and costs no RNG draw.
pub fn is_lesioned(cell_id: u64, fraction: f32) -> bool {
    if fraction <= 0.0 {
        return false;
    }
    let mut z = cell_id.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    ((z >> 40) as f32) < fraction * (1u64 << 24) as f32
}

/// Hidden neurons the GPU brain runs with. A lesioned cell gets none: its
/// outputs keep their biases but no longer depend on what it senses.
fn gpu_hidden_n(cell: &Cell, lesion_fraction: f32) -> u32 {
    if is_lesioned(cell.cell_id, lesion_fraction) {
        0
    } else {
        cell.genome.brain.hidden_n
    }
}

/// Per-tick death probability of a Weibull lifespan with the given median.
fn age_death_probability(age_ticks: u64, median_gens: f32) -> f32 {
    if median_gens <= 0.0 {
        return 0.0;
    }
    let k = crate::LIFESPAN_HAZARD_SHAPE;
    let scale = median_gens * crate::TICKS_PER_GENERATION as f32
        / core::f32::consts::LN_2.powf(1.0 / k);
    (k / scale * (age_ticks as f32 / scale).powf(k - 1.0)).min(1.0)
}

#[cfg(test)]
mod age_mortality_tests {
    use super::age_death_probability;

    #[test]
    fn half_the_cohort_survives_to_the_median_lifespan() {
        let median_gens = 6.0;
        let median_ticks = (median_gens * crate::TICKS_PER_GENERATION as f32) as u64;
        let survival = |until: u64| {
            (0..until).fold(1.0_f64, |s, t| s * (1.0 - age_death_probability(t, median_gens) as f64))
        };
        assert!((survival(median_ticks) - 0.5).abs() < 0.01, "{}", survival(median_ticks));
        assert!(survival(median_ticks / 3) > 0.98, "the young are spared");
        assert!(survival(median_ticks * 2) < 0.01, "nobody outlives twice the median");
    }

    #[test]
    fn zero_median_switches_the_hazard_off() {
        assert_eq!(age_death_probability(1_000_000, 0.0), 0.0);
    }

    #[test]
    fn lesion_membership_matches_the_requested_fraction() {
        let share = |f: f32| (0..100_000u64).filter(|&id| super::is_lesioned(id, f)).count();
        assert_eq!(share(0.0), 0);
        assert_eq!(share(1.0), 100_000);
        assert!((share(0.05) as i64 - 5_000).abs() < 300, "{}", share(0.05));
    }
}

#[cfg(test)]
mod birth_space_tests {
    use super::World;
    use core::f32::consts::TAU;
    use rand::SeedableRng;

    fn world_with_parent_and_ring(ring: &[f32]) -> World {
        let mut rng = rand::rngs::StdRng::seed_from_u64(1);
        let mut world = World::new(
            &mut rng,
            crate::WORLD_MAP_SEED,
            crate::MATING_RADIUS,
            0,
            100,
            crate::EventCalendar::default(),
        );
        world.birth_needs_space = true;
        let mut parent = crate::test_helpers::base_cell();
        parent.cell_id = 1;
        parent.position = [0.0, 0.0, 0.0];
        world.cells.push(parent);
        let r = world.cells[0].phenotype.effective_radius();
        // Blockers sit just outside the parent's contact distance.
        let d = crate::CELL_RADIUS * 2.0 * r * 1.05;
        for (k, &a) in ring.iter().enumerate() {
            let mut c = crate::test_helpers::base_cell();
            c.cell_id = 10 + k as u64;
            c.position = [a.cos() * d, a.sin() * d, 0.0];
            world.cells.push(c);
        }
        world
    }

    fn division_child(world: &World) -> crate::Cell {
        let mut rng = rand::rngs::StdRng::seed_from_u64(7);
        crate::make_division_child_no_brain(&world.cells[0], &mut rng, 99, &crate::MUTATION_CONFIG)
    }

    #[test]
    fn rationing_puts_the_richest_parents_with_room_first() {
        let ring: Vec<f32> = (0..12).map(|k| k as f32 * TAU / 12.0).collect();
        let mut world = world_with_parent_and_ring(&ring);
        world.cells[0].energy = 500.0; // walled in by the ring
        world.cells[1].energy = 100.0;
        world.cells[2].energy = 300.0;
        let mut fertile: Vec<(usize, [f32; 3])> =
            (0..3).map(|i| (i, world.cells[i].position)).collect();
        world.ration_fertile(&mut fertile);
        assert_eq!(fertile.iter().map(|f| f.0).collect::<Vec<_>>(), vec![2, 1]);
    }

    #[test]
    fn food_multiplier_scales_the_influx_not_only_the_target() {
        let mut world = world_with_parent_and_ring(&[]);
        world.foods.clear();
        let full = world.spawn_food_budget();
        world.food_factor_mult = 0.5;
        assert_eq!(full, crate::FOOD_SPAWN_RATE * crate::FOOD_SPAWN_PERIOD_TICKS as usize);
        assert_eq!(world.spawn_food_budget(), full / 2);
    }

    #[test]
    fn a_birth_charges_the_parents_for_the_body_once() {
        let mut world = world_with_parent_and_ring(&[0.0]);
        let mut rng = rand::rngs::StdRng::seed_from_u64(5);
        let carrion_yield =
            crate::CARRION_FOOD_COUNT as f32 * crate::CARRION_FOOD_VALUE * 0.5;

        let before = world.cells[0].energy;
        let (children, _) = world.spawn_children_from_divisions(&[0], 1, &mut rng);
        let paid = before - world.cells[0].energy;
        assert!((paid - children[0].energy - carrion_yield).abs() < 1e-4, "{paid}");

        let (ea, eb) = (world.cells[0].energy, world.cells[1].energy);
        let (children, _, _) = world.spawn_children_from_matings(&[(0, 1)], &mut rng);
        let (pa, pb) = (ea - world.cells[0].energy, eb - world.cells[1].energy);
        assert!((pa + pb - children[0].energy - carrion_yield).abs() < 1e-4, "{pa} {pb}");
        assert!((pa - pb).abs() < 1e-4, "equal genes split the body evenly");
    }

    #[test]
    fn fertility_floor_covers_the_body_cost() {
        let mut world = world_with_parent_and_ring(&[]);
        let cell = &mut world.cells[0];
        cell.genome.reproduce_at_energy = 1.0;
        cell.last_outputs[2] = 1.0;
        cell.reproduce_cooldown_ticks = 0;
        cell.energy =
            cell.genome.birth_energy + crate::REPRODUCE_BIRTH_SAFETY_MARGIN + 1.0;
        assert!(world.collect_fertile().is_empty());
        world.birth_body_cost = 0.0;
        assert_eq!(world.collect_fertile().len(), 1);
    }

    #[test]
    fn surrounded_parent_gets_no_child_and_its_energy_back() {
        let ring: Vec<f32> = (0..12).map(|k| k as f32 * TAU / 12.0).collect();
        let mut world = world_with_parent_and_ring(&ring);
        let energy_before = world.cells[0].energy;
        let mut to_spawn = vec![division_child(&world)];
        let (mut reinjected, mut stats, mut matings, mut asexual, mut parents) =
            (vec![false], Vec::new(), Vec::new(), vec![0usize], vec![Some(0usize)]);
        world.cells[0].age = crate::KIN_KEY_GRACE_TICKS;
        world.cells[0].kin_key = 777;
        world.place_births_in_free_space(
            &mut to_spawn,
            &mut reinjected,
            &mut stats,
            &mut matings,
            &mut asexual,
            &mut parents,
        );
        assert!(to_spawn.is_empty() && reinjected.is_empty() && asexual.is_empty() && parents.is_empty());
        assert_eq!(world.cells[0].kin_key, 777, "a refused birth leaves the kin key alone");
        assert_eq!(world.births_no_space_gen, 1);
        let refund = world.cells[0].genome.birth_energy + crate::BIRTH_BODY_COST;
        assert!((world.cells[0].energy - energy_before - refund).abs() < 1e-5);
    }

    #[test]
    fn half_ring_leaves_room_and_the_child_touches_nobody() {
        let ring: Vec<f32> = (0..6).map(|k| k as f32 * TAU / 12.0).collect();
        let mut world = world_with_parent_and_ring(&ring);
        let mut to_spawn = vec![division_child(&world)];
        let (mut reinjected, mut stats, mut matings, mut asexual, mut parents) =
            (vec![false], Vec::new(), Vec::new(), vec![0usize], vec![None]);
        world.place_births_in_free_space(
            &mut to_spawn,
            &mut reinjected,
            &mut stats,
            &mut matings,
            &mut asexual,
            &mut parents,
        );
        assert_eq!(to_spawn.len(), 1);
        assert_eq!(world.births_no_space_gen, 0);
        let child = &to_spawn[0];
        let rc = child.phenotype.effective_radius();
        for c in &world.cells {
            let d = crate::min_image_delta(child.position, c.position, crate::WORLD_HALF);
            let dist = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            let contact = crate::CELL_RADIUS * (rc + c.phenotype.effective_radius());
            assert!(dist >= contact - 1e-4, "child {} from cell {}: {dist} < {contact}", child.cell_id, c.cell_id);
        }
    }

    #[test]
    fn polarity_daughter_keeps_her_spot_when_it_is_free() {
        let mut world = world_with_parent_and_ring(&[]);
        world.cells[0].heading = 0.3;
        world.cells[0].genome.division_angle = 1.1;
        let child = division_child(&world);
        let expected = super::division_daughter_position(&world.cells[0], &child);
        let mut to_spawn = vec![child];
        let (mut reinjected, mut stats, mut matings, mut asexual, mut parents) =
            (vec![false], Vec::new(), Vec::new(), vec![0usize], vec![Some(0usize)]);
        world.place_births_in_free_space(
            &mut to_spawn,
            &mut reinjected,
            &mut stats,
            &mut matings,
            &mut asexual,
            &mut parents,
        );
        assert_eq!(to_spawn.len(), 1);
        assert_eq!(to_spawn[0].position, expected, "the parent never blocks the polarity spot");
    }

    #[test]
    fn refused_mating_refunds_both_parents_and_compaction_keeps_vectors_aligned() {
        let ring: Vec<f32> = (0..12).map(|k| k as f32 * TAU / 12.0).collect();
        let mut world = world_with_parent_and_ring(&ring);
        // Second parent far away in open space, mated with the surrounded one:
        // the child's canonical spot is the surrounded parent's neighbourhood.
        let mut b = crate::test_helpers::base_cell();
        b.cell_id = 2;
        b.position = [300.0, 300.0, 0.0];
        world.cells.push(b);
        let b_idx = world.cells.len() - 1;
        let (ea, eb) = (world.cells[0].energy, world.cells[b_idx].energy);
        let mut rng = rand::rngs::StdRng::seed_from_u64(3);
        let mut mating_child = crate::make_mating_child_no_brain(
            &world.cells[0],
            &world.cells[b_idx],
            &mut rng,
            98,
            &crate::MUTATION_CONFIG,
        );
        mating_child.position = [2.0, 0.0, 0.0]; // inside the surrounded parent
        let free_child = {
            let mut c = crate::make_division_child_no_brain(&world.cells[b_idx], &mut rng, 99, &crate::MUTATION_CONFIG);
            c.position = world.cells[b_idx].position;
            c
        };
        let mut to_spawn = vec![mating_child, free_child];
        let (mut reinjected, mut stats, mut matings, mut asexual, mut parents) = (
            vec![false, false],
            vec![Some((3u64, 4u64))],
            vec![(0usize, b_idx)],
            vec![b_idx],
            vec![None],
        );
        world.place_births_in_free_space(
            &mut to_spawn,
            &mut reinjected,
            &mut stats,
            &mut matings,
            &mut asexual,
            &mut parents,
        );
        assert_eq!(world.births_no_space_gen, 1);
        assert!(matings.is_empty() && stats.is_empty(), "the refused mating is gone");
        assert_eq!((to_spawn.len(), reinjected.len(), asexual.len(), parents.len()), (1, 1, 1, 1));
        assert_eq!(to_spawn[0].cell_id, 99, "the division child survived compaction");
        let half_body = 0.5 * crate::BIRTH_BODY_COST;
        let (ra, rb) = (
            world.cells[0].genome.birth_energy + half_body,
            world.cells[b_idx].genome.birth_energy + half_body,
        );
        assert!((world.cells[0].energy - ea - ra).abs() < 1e-5);
        assert!((world.cells[b_idx].energy - eb - rb).abs() < 1e-5);
    }
}

#[cfg(test)]
mod thermal_patch_tests {
    use super::thermal_patch_stencil;

    #[test]
    fn thermal_patch_is_a_blob_peaking_at_the_amplitude() {
        let stencil = thermal_patch_stencil();
        let peak = stencil.iter().map(|&(_, w)| w).fold(0.0f32, f32::max);
        let heat: f32 = stencil.iter().map(|&(_, w)| w).sum();
        assert!((peak - 1.0).abs() < 1e-6, "centre weight {peak}");
        let voxel: f32 = [crate::SMELL_GRID_RES, crate::SMELL_GRID_RES, crate::SMELL_GRID_RES_Z]
            .iter()
            .zip(crate::WORLD_HALF)
            .map(|(&res, half)| 2.0 * half / res as f32)
            .product();
        let gaussian = std::f32::consts::TAU.powf(1.5) * crate::THERMAL_PATCH_SIGMA.powi(3);
        let carried = heat * voxel / gaussian;
        assert!(carried > 0.65, "patch carries only {carried} of its Gaussian");
    }
}

#[cfg(test)]
mod bond_share_tests {
    use super::push_bond_share;
    use crate::test_helpers::base_cell;
    use crate::Bond;

    #[test]
    fn bond_share_is_paid_by_the_donor() {
        let mut cells: Vec<crate::Cell> = (0..3u64)
            .map(|k| {
                let mut c = base_cell();
                c.cell_id = k + 1;
                c.kin_key = 7;
                c
            })
            .collect();
        cells[2].kin_key = 9;
        for (slot, id) in [2u64, 3].into_iter().enumerate() {
            cells[0].bonds[slot] = Some(Bond {
                other_cell_id: id,
                stiffness: 1.0,
                damping: 1.0,
                age_ticks: 0,
                apart_ticks: 0,
            });
        }
        let id_to_idx: rustc_hash::FxHashMap<u64, usize> =
            cells.iter().enumerate().map(|(i, c)| (c.cell_id, i)).collect();
        for (kin_filter, receivers) in [(false, vec![1, 2]), (true, vec![1])] {
            let mut out = Vec::new();
            push_bond_share(&cells, &id_to_idx, kin_filter, 0, 4.0, &mut out);
            let net: f32 = out.iter().map(|d| d.1).sum();
            assert_eq!(net, 0.0, "a share moves energy, never mints it");
            let paid: f32 = out.iter().filter(|d| d.0 == 0).map(|d| d.1).sum();
            assert_eq!(paid, -4.0 * receivers.len() as f32);
            let mut got: Vec<usize> = out.iter().filter(|d| d.1 > 0.0).map(|d| d.0).collect();
            got.sort();
            assert_eq!(got, receivers);
        }
    }
}
