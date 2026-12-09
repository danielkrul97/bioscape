//! Headless harness — pure simulation loop, no Bevy renderer.
//!
//! Usage: `cargo run --release --bin headless -- [seed] [max_gens] [out_path]`
//! Defaults: seed=0, max_gens=500, out_path=run_seed{seed}.csv
//!
//! Logs per-generation stats (cell_count, mean/dev for max_speed/vision/body_size,
//! food count, density factor) to CSV. Reproducible: same seed → identical run.

use bioscape::{
    EventCalendar, MazeDifficulty, ShockScheduleConfig, CYCLE_AMPLITUDE, INITIAL_CELLS,
    MATING_RADIUS, MAX_POPULATION, TICKS_PER_GENERATION, WORLD_HALF,
    WORLD_MAP_SEED,
};
use clap::Parser;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::time::Instant;

mod csv;
mod dump;
use bioscape::sim as world;

#[cfg(test)]
mod world_tests;

use csv::*;
use dump::{DumpConfig, RunMeta};
use world::*;

#[derive(Parser, Debug)]
#[command(
    name = "headless",
    about = "Bioscape headless simulator — deterministic, GPU compute mandatory."
)]
struct Cli {
    /// RNG seed (deterministic; same seed → identical run).
    #[arg(default_value_t = 0)]
    seed: u64,

    /// Number of generations to simulate.
    #[arg(default_value_t = 500)]
    max_gens: u64,

    /// Output CSV path. Default: `run_seed{seed}.csv`.
    out_path: Option<String>,

    /// Map noise seed.
    map_seed: Option<u64>,

    /// Mating radius in world units.
    mating_radius: Option<f32>,

    /// Initial cell count.
    initial_cells: Option<usize>,

    /// Population cap.
    max_population: Option<usize>,

    /// Rayon thread count (default: std::thread::available_parallelism()).
    threads: Option<usize>,

    /// Save checkpoint to PATH at end of run.
    #[arg(long, value_name = "PATH")]
    save: Option<String>,

    /// Load checkpoint from PATH instead of starting fresh.
    #[arg(long, value_name = "PATH")]
    load: Option<String>,

    /// BOND_FOOD_SHARE_FRAC runtime override (Hamilton sweep).
    #[arg(long, value_name = "FRAC")]
    share_frac: Option<f32>,

    /// Kin filter: bond food sharing restricted to the donor's family (`kin_key`).
    #[arg(long)]
    kin: bool,

    /// Predation gain multiplier.
    #[arg(long, value_name = "X")]
    pred_gain: Option<f32>,

    /// Predation drain multiplier.
    #[arg(long, value_name = "X")]
    pred_drain: Option<f32>,

    /// Food spawn multiplier; the influx stops growing at 100.
    #[arg(long, value_name = "X")]
    food: Option<f32>,

    /// Mean generations between environmental shocks. 0 = empty calendar (default).
    #[arg(long, default_value_t = 0, value_name = "N")]
    shocks_mean_gens: u32,

    /// Maze difficulty (easy|medium|hard). Bare `--maze` defaults to medium.
    #[arg(
        long,
        value_name = "DIFFICULTY",
        num_args = 0..=1,
        default_missing_value = "medium",
    )]
    maze: Option<String>,

    /// Curriculum: `difficulty:gens,difficulty:gens,…` (final segment may omit
    /// length = rest of run). Implies `--maze` from the first stage.
    #[arg(long, value_name = "SPEC")]
    maze_stages: Option<String>,

    /// Sprint 159: fraction of initial population assigned `NeuronModel::
    /// Izhikevich` at gen 0 (default 0 = all Perceptron). Used to bypass
    /// the slow mutation-driven bootstrap so cross-seed validation can
    /// observe Izhikevich niche dynamics from tick 1.
    #[arg(long, value_name = "FRAC", default_value_t = 0.0)]
    initial_izhikevich_frac: f32,

    /// Enable per-generation + end-of-run JSON dumps to DIR. Off by default
    /// (no I/O). Layout: `<DIR>/gen_<NNNNNN>/manifest.json + top-K cell
    /// JSONs` and `<DIR>/final/...`. See `bin/headless/dump.rs`.
    #[arg(long, value_name = "DIR")]
    dump_dir: Option<String>,

    /// Period in generations between periodic dumps (requires --dump-dir).
    /// 0 disables periodic dumps (final-only mode).
    #[arg(long, value_name = "N", default_value_t = 50)]
    dump_every: u64,

    /// Top-K cells per periodic dump (by age desc, energy desc tiebreak).
    #[arg(long, value_name = "K", default_value_t = 5)]
    dump_top: usize,

    /// Top-K cells for the final end-of-run dump (typically larger than
    /// --dump-top for richer post-mortem analysis).
    #[arg(long, value_name = "K", default_value_t = 50)]
    dump_final_top: usize,

    /// Arm the per-shader GPU profiler: each dispatch in the `--gpu-full`
    /// tick path is followed by a blocking `poll(Wait)`, attributing wall
    /// time to a named bucket. Serializes the pipeline (no pipelining
    /// exists anyway); prints a sorted µs/tick table at end of run.
    #[arg(long)]
    gpu_profile: bool,

    /// Pin `sexual_pref` to X (clamped to 0..=1) on the founders and every
    /// newborn: 1 = obligate sex, 0 = obligate division. Mutation still draws
    /// the gene, so the RNG stream matches an unlocked run until births differ.
    #[arg(long, value_name = "X")]
    sexual_pref_lock: Option<f32>,

    /// Override `BRAIN_COST_PER_UTIL` (energy per unit of hidden-neuron
    /// utilization per second); 0 disables the brain metabolism cost.
    #[arg(long, value_name = "X")]
    brain_cost_per_util: Option<f32>,

    /// Override `BASAL_DRAIN_PER_SEC` (brain-independent energy drain per cell
    /// per second); 0 disables it.
    #[arg(long, value_name = "X")]
    basal_drain: Option<f32>,

    /// Override `LIFESPAN_MEDIAN_GENS`: median lifespan in generations under
    /// the energy-independent age hazard; 0 disables it.
    #[arg(long, value_name = "GENS")]
    lifespan_median_gens: Option<f32>,

    /// Override `LESION_FRACTION`: share of cells that run with the hidden
    /// layer off; the CSV `lesion_*` / `intact_*` columns compare their births
    /// and deaths with the rest. 0 disables the assay.
    #[arg(long, value_name = "FRAC")]
    lesion_fraction: Option<f32>,

    /// Override `BIRTH_BODY_COST`: energy a birth locks into the newborn's
    /// body on top of `birth_energy`. 0 restores free bodies.
    #[arg(long, value_name = "ENERGY")]
    birth_body_cost: Option<f32>,

    /// Override `ELITE_REINJECT_FRACTION` (share of mating births replaced by
    /// a mutated archive elite); 0 disables reinjection.
    #[arg(long, value_name = "X")]
    elite_reinject_fraction: Option<f32>,

    /// Enable the depletable plant-food resource field: eating depletes the
    /// local grid cell, which regrows logistically and gates food spawning.
    #[arg(long)]
    regrowth: bool,

    /// Override `REGROWTH_RATE_PER_SEC` (logistic regrowth rate, 1/s).
    #[arg(long, value_name = "X")]
    regrowth_rate: Option<f32>,

    /// Override `REGROWTH_DEPLETION_PER_FOOD` (resource removed per plant eaten).
    #[arg(long, value_name = "X")]
    regrowth_depletion: Option<f32>,

    /// Override `FOOD_PATCH_DRIFT` (patch-pattern drift, radians per generation).
    #[arg(long, value_name = "X")]
    food_patch_drift: Option<f32>,

    /// Override `FOOD_PATCH_CONTRAST` (0 = uniform food, 1 = barren regions spawn nothing).
    #[arg(long, value_name = "X")]
    food_patch_contrast: Option<f32>,

    /// Override `FOOD_SINK_RATE` (units per second); 0 = food floats where it spawned.
    #[arg(long, value_name = "X")]
    food_sink_rate: Option<f32>,

    /// Override `BOND_ALIGN_GAIN` (founders' heading coupling along bonds, rad/s); 0 disables.
    #[arg(long, value_name = "X")]
    bond_align: Option<f32>,

    /// Override `SIGMA_ALIGN_GAIN` (per-birth drift of the `align_gain` gene); 0 freezes it.
    #[arg(long, value_name = "X")]
    bond_align_sigma: Option<f32>,

    /// Override `PACK_FLANK_BONUS` (energy bonus for attacks from two sides); 0 disables it.
    #[arg(long, value_name = "X")]
    pack_flank_bonus: Option<f32>,

    /// Predation size-gate operands: tissue (attacker tissue vs victim cell), cell, or symmetric (tissue vs tissue).
    #[arg(long, value_name = "MODE")]
    size_gate: Option<String>,

    /// Override `DEFENSE_FLOOR` (floor of the bonded-defense multiplier); 1 switches partner defense off.
    #[arg(long, value_name = "X")]
    defense_floor: Option<f32>,

    /// Override `SPIKE_COST_PER_SEC` (spine maintenance per unit length per second).
    #[arg(long, value_name = "X")]
    spike_cost: Option<f32>,

    /// Override `SPIKE_DEFENSE_GAIN` (a victim spine aimed at the attacker blunts the bite); 0 disables.
    #[arg(long, value_name = "X")]
    spike_defense: Option<f32>,

    /// Multiplier on the energy a victim loses per predation tick (1 = baseline).
    #[arg(long, value_name = "X")]
    predation_drain_mult: Option<f32>,

    /// Override `BIRTH_NEEDS_SPACE` (newborns only into free space, refused births refund the parents);
    /// bare flag = true, `false` restores the pre-S228 placement.
    #[arg(long, value_name = "BOOL", num_args = 0..=1, default_missing_value = "true")]
    birth_needs_space: Option<bool>,

    /// Override `BIRTH_SPACE_FRACTION` (free = occupants at least this fraction of contact distance away).
    #[arg(long, value_name = "X")]
    birth_space_fraction: Option<f32>,
}

fn parse_maze_lenient(s: &str) -> MazeDifficulty {
    match MazeDifficulty::parse(s) {
        Some(d) => d,
        None => {
            eprintln!("warning: unknown --maze value '{s}', using medium. Valid: easy|medium|hard");
            MazeDifficulty::Medium
        }
    }
}

fn parse_maze_stages(spec: &str) -> Vec<(MazeDifficulty, u64)> {
    let mut out: Vec<(MazeDifficulty, u64)> = Vec::new();
    let mut cum: u64 = 0;
    let parts: Vec<&str> = spec.split(',').collect();
    let last_idx = parts.len().saturating_sub(1);
    for (i, p) in parts.iter().enumerate() {
        let mut it = p.splitn(2, ':');
        let diff_str = it.next().unwrap_or("");
        let gens_str = it.next();
        let diff = match MazeDifficulty::parse(diff_str) {
            Some(d) => d,
            None => {
                eprintln!("warning: unknown stage difficulty '{diff_str}', skipping");
                continue;
            }
        };
        let end_gen = if i == last_idx && gens_str.is_none() {
            u64::MAX
        } else {
            let n = gens_str.and_then(|s| s.parse::<u64>().ok()).unwrap_or(50);
            cum = cum.saturating_add(n);
            cum
        };
        out.push((diff, end_gen));
    }
    out
}

fn main() {
    let cli = Cli::parse();

    let seed = cli.seed;
    let max_gens = cli.max_gens;
    let out_path = cli
        .out_path
        .unwrap_or_else(|| format!("run_seed{}.csv", seed));
    let map_seed = cli.map_seed.unwrap_or(WORLD_MAP_SEED);
    let mating_radius = cli.mating_radius.unwrap_or(MATING_RADIUS);
    let initial_cells = cli.initial_cells.unwrap_or(INITIAL_CELLS);
    let max_population = cli.max_population.unwrap_or(MAX_POPULATION);
    let threads = cli.threads.unwrap_or_else(|| {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    });

    let shocks_mean_gens = cli.shocks_mean_gens;
    let save_path = cli.save;
    let load_path = cli.load;
    let dump_cfg = cli.dump_dir.as_ref().map(|d| DumpConfig {
        dir: std::path::PathBuf::from(d),
        every: cli.dump_every,
        periodic_top_k: cli.dump_top,
        final_top_k: cli.dump_final_top,
    });
    let share_frac_override = cli.share_frac;
    let kin_filter = cli.kin;
    let pred_gain_override = cli.pred_gain;
    let pred_drain_override = cli.pred_drain;
    let food_mult_override = cli.food;
    let maze_difficulty: Option<MazeDifficulty> = cli.maze.as_deref().map(parse_maze_lenient);
    let maze_stages: Vec<(MazeDifficulty, u64)> = cli
        .maze_stages
        .as_deref()
        .map(parse_maze_stages)
        .unwrap_or_default();

    if maze_difficulty.is_some() {
        eprintln!(
            "info: --maze (Wave 7): full GPU parity — step wall collision, FieldGpu masked diffusion, sensor_gather LOS + whisker raycast, and hebbian eligibility traces (per-tick decay+accumulate + on-event trace-based reward apply) all run on-device."
        );
    }
    if !maze_stages.is_empty() {
        eprintln!("info: --maze-stages — same caveat as --maze (see startup info).");
    }
    let initial_maze_difficulty = if !maze_stages.is_empty() {
        Some(maze_stages[0].0)
    } else {
        maze_difficulty
    };

    if threads > 0 {
        let _ = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build_global();
    }

    let mut rng = StdRng::seed_from_u64(seed);
    // Sprint 109: kalendář environmentálních shocků. Když mean_gens_between == 0,
    // generate vrátí prázdný kalendář (no-op) — byte-identical s pre-S109 baseline.
    let shock_cfg = if shocks_mean_gens > 0 {
        ShockScheduleConfig {
            mean_gens_between: shocks_mean_gens,
            ..Default::default()
        }
    } else {
        ShockScheduleConfig::default()
    };
    let events = EventCalendar::generate(seed, &shock_cfg, max_gens);
    // Sprint 111: pokud kalendář není prázdný, dump sidecar `events_seed{seed}.csv`
    // vedle hlavního CSV. Žádný file pokud `events` empty (žádný error).
    if !events.events.is_empty() {
        if let Err(e) = write_events_sidecar(Path::new(&out_path), seed, &events) {
            eprintln!("events sidecar: write failed ({e})");
        }
    }
    let mut loaded_from_checkpoint = false;
    let mut world = if let Some(path) = load_path.as_ref() {
        match World::load_checkpoint(Path::new(path)) {
            Ok(mut w) => {
                eprintln!(
                    "checkpoint: loaded {} (cells={}, foods={}, gen={}, tick={})",
                    path,
                    w.cells.len(),
                    w.foods.len(),
                    w.clock.generation,
                    w.clock.tick,
                );
                w.events = events.clone();
                if let Some(v) = cli.max_population {
                    w.max_population = v;
                }
                if let Some(v) = cli.mating_radius {
                    w.mating_radius = v;
                }
                // The checkpoint restores its own maze; the CLI only overrides
                // it when it asks for a different layout.
                if let Some(diff) = initial_maze_difficulty {
                    let current = w.obstacles.as_ref().map(|o| o.difficulty);
                    if current != Some(diff) {
                        let base_seed = w.maze_base_seed;
                        w.rebuild_maze(diff, base_seed);
                        eprintln!("checkpoint: maze rebuilt as {}", diff.label());
                    }
                }
                loaded_from_checkpoint = true;
                w
            }
            Err(e) => {
                eprintln!("checkpoint: load failed ({e}); starting fresh");
                World::new_with_maze(
                    &mut rng,
                    map_seed,
                    mating_radius,
                    initial_cells,
                    max_population,
                    events.clone(),
                    initial_maze_difficulty,
                )
            }
        }
    } else {
        World::new_with_maze(
            &mut rng,
            map_seed,
            mating_radius,
            initial_cells,
            max_population,
            events,
            initial_maze_difficulty,
        )
    };
    if !maze_stages.is_empty() {
        world.maze_curriculum = maze_stages.clone();
        let stages_str: Vec<String> = maze_stages
            .iter()
            .map(|(d, end)| {
                if *end == u64::MAX {
                    format!("{}:rest", d.label())
                } else {
                    format!("{}→gen{}", d.label(), end)
                }
            })
            .collect();
        eprintln!("maze curriculum: {}", stages_str.join(", "));
    }
    if let Some(d) = initial_maze_difficulty {
        if let Some(field) = world.obstacles.as_ref() {
            eprintln!(
                "maze: {} ({}×{} voxels, goal at [{:.0}, {:.0}])",
                d.label(),
                field.resolution[0],
                field.resolution[1],
                field.goal_position[0],
                field.goal_position[1],
            );
        }
    }
    // Sprint 87 Hamilton sweep: aplikuj CLI overrides AFTER World::new (i po
    // checkpoint load) — nikdy se neserializují, vždy z aktuálního CLI.
    // Sprint 187: --share-frac now pins gen-0 altruism_share_frac uniformly
    // (instead of overriding the obsolete `world.share_frac` global, which is
    // now legacy unused). Mutation can drift afterwards; the pin only seeds
    // the starting population so the Hamilton-sweep semantic ("start everyone
    // at share rate X") survives the per-genome migration. world.share_frac
    // is still set for back-compat with anything reading the field, even
    // though the eat_food code no longer consults it.
    if let Some(sf) = share_frac_override {
        let clamped = sf.clamp(
            bioscape::MIN_ALTRUISM_SHARE_FRAC,
            bioscape::MAX_ALTRUISM_SHARE_FRAC,
        );
        for cell in &mut world.cells {
            cell.genome.altruism_share_frac = clamped;
        }
        world.share_frac = sf;
    }
    world.kin_filter = kin_filter;
    if let Some(v) = pred_gain_override {
        world.predation_gain_mult = v;
    }
    if let Some(v) = pred_drain_override {
        world.predation_drain_mult = v;
    }
    if let Some(v) = food_mult_override {
        world.food_factor_mult = v;
    }
    if let Some(x) = cli.brain_cost_per_util {
        world.brain_cost_per_util = x.max(0.0);
        eprintln!(
            "info: brain_cost_per_util = {:.4}",
            world.brain_cost_per_util
        );
    }
    if let Some(x) = cli.basal_drain {
        world.basal_drain_per_sec = x.max(0.0);
        eprintln!("info: basal_drain_per_sec = {:.4}", world.basal_drain_per_sec);
    }
    if let Some(x) = cli.lifespan_median_gens {
        world.lifespan_median_gens = x.max(0.0);
        eprintln!("info: lifespan_median_gens = {:.2}", world.lifespan_median_gens);
    }
    if let Some(x) = cli.lesion_fraction {
        world.lesion_fraction = x.clamp(0.0, 1.0);
        eprintln!("info: lesion_fraction = {:.3}", world.lesion_fraction);
    }
    if let Some(x) = cli.birth_body_cost {
        world.birth_body_cost = x.max(0.0);
        eprintln!("info: birth_body_cost = {:.2}", world.birth_body_cost);
    }
    if let Some(x) = cli.elite_reinject_fraction {
        world.elite_reinject_fraction = x.clamp(0.0, 1.0);
        eprintln!(
            "info: elite_reinject_fraction = {:.4}",
            world.elite_reinject_fraction
        );
    }
    if cli.regrowth {
        world.regrowth_enabled = true;
    }
    if let Some(x) = cli.regrowth_rate {
        world.regrowth_rate_per_sec = x.max(0.0);
    }
    if let Some(x) = cli.regrowth_depletion {
        world.regrowth_depletion_per_food = x.max(0.0);
    }
    if world.regrowth_enabled || cli.regrowth_rate.is_some() || cli.regrowth_depletion.is_some() {
        eprintln!(
            "info: regrowth enabled={} rate_per_sec={:.4} depletion_per_food={:.4} grid={}x{}",
            world.regrowth_enabled,
            world.regrowth_rate_per_sec,
            world.regrowth_depletion_per_food,
            world.resource.nx,
            world.resource.ny
        );
    }
    if let Some(x) = cli.food_patch_drift {
        world.food_patch_drift = x;
        eprintln!("info: food_patch_drift = {:.4} rad/gen", world.food_patch_drift);
    }
    if let Some(x) = cli.food_patch_contrast {
        world.food_patch_contrast = x.clamp(0.0, 1.0);
        eprintln!("info: food_patch_contrast = {:.4}", world.food_patch_contrast);
    }
    if let Some(x) = cli.food_sink_rate {
        world.food_sink_rate = x.max(0.0);
        eprintln!("info: food_sink_rate = {:.4} units/s", world.food_sink_rate);
    }
    if let Some(x) = cli.bond_align {
        world.set_bond_align_gain(x);
        eprintln!("info: bond_align_gain = {:.4} rad/s", world.bond_align_gain);
    }
    if let Some(x) = cli.pack_flank_bonus {
        world.pack_flank_bonus = x.max(0.0);
        eprintln!("info: pack_flank_bonus = {:.3}", world.pack_flank_bonus);
    }
    if let Some(m) = cli.size_gate.as_deref() {
        world.size_gate_mode = match m {
            "tissue" => 0,
            "cell" => 1,
            "symmetric" => 2,
            other => {
                eprintln!("error: unknown --size-gate '{other}' (tissue|cell|symmetric)");
                std::process::exit(2);
            }
        };
        eprintln!("info: size_gate_mode = {} ({m})", world.size_gate_mode);
    }
    if let Some(x) = cli.defense_floor {
        world.defense_floor = x.clamp(0.0, 1.0);
        eprintln!("info: defense_floor = {:.3}", world.defense_floor);
    }
    if let Some(x) = cli.spike_cost {
        world.spike_cost_per_sec = x.max(0.0);
        eprintln!("info: spike_cost_per_sec = {:.3}", world.spike_cost_per_sec);
    }
    if let Some(x) = cli.spike_defense {
        world.spike_defense_gain = x.max(0.0);
        eprintln!("info: spike_defense_gain = {:.3}", world.spike_defense_gain);
    }
    if let Some(x) = cli.predation_drain_mult {
        world.predation_drain_mult = x.max(0.0);
        eprintln!("info: predation_drain_mult = {:.3}", world.predation_drain_mult);
    }
    if let Some(on) = cli.birth_needs_space {
        world.birth_needs_space = on;
    }
    if let Some(x) = cli.birth_space_fraction {
        world.birth_space_fraction = x.max(0.0);
    }
    if world.birth_needs_space || cli.birth_space_fraction.is_some() {
        eprintln!(
            "info: birth_needs_space = {} fraction = {:.3}",
            world.birth_needs_space, world.birth_space_fraction
        );
    }
    if let Some(x) = cli.bond_align_sigma {
        world.mutation_config.sigma_align_gain = x.max(0.0);
        eprintln!(
            "info: sigma_align_gain = {:.4} rad/s per birth",
            world.mutation_config.sigma_align_gain
        );
    }
    if let Some(x) = cli.sexual_pref_lock {
        world.set_sexual_pref_lock(Some(x));
        eprintln!(
            "info: sexual_pref locked at {:.2}",
            world.sexual_pref_lock.unwrap_or(x)
        );
    }

    // Sprint 159: pre-seed a fraction of the initial population as
    // Izhikevich. Run BEFORE `init_gpu_full` so the GPU upload picks up
    // the per-cell neuron_model assignments.
    if cli.initial_izhikevich_frac > 0.0 && !loaded_from_checkpoint {
        let frac = cli.initial_izhikevich_frac.clamp(0.0, 1.0);
        let target = (frac * world.cells.len() as f32).round() as usize;
        for cell in world.cells.iter_mut().take(target) {
            cell.genome.neuron_model = bioscape::NeuronModel::Izhikevich;
        }
        eprintln!(
            "info: pre-seeded {} of {} cells as Izhikevich (frac={:.2})",
            target,
            world.cells.len(),
            frac
        );
    }

    {
        let cap = world.cells.len().max(world.max_population).max(64);
        let field_sources_cap = (food_target(1.0 + CYCLE_AMPLITUDE) + world.max_population) * 2;
        match world.init_gpu_full_profiled(cli.gpu_profile) {
            Ok(()) => {
                // Only the per-generation CSV / dump / checkpoint passes read
                // `last_inputs`; pull it then instead of 510 KB every tick.
                world.download_inputs_each_tick = false;
                eprintln!(
                    "gpu-full: brain + Hebbian + Brownian + Field + SensorGather + PopulateInputs + Motor + Step (cap {} cells, {} field sources)",
                    cap, field_sources_cap
                );
                if cli.gpu_profile {
                    eprintln!("gpu-profile: armed (per-shader serialize-and-time)");
                }
            }
            Err(e) => {
                // Wave N: no CPU fallback. GPU is the only compute path —
                // if init fails the run can't proceed.
                eprintln!("gpu-full: init failed: {e}");
                std::process::exit(1);
            }
        }
    }

    let file = std::fs::File::create(&out_path).expect("can't create output file");
    let mut log = BufWriter::new(file);
    writeln!(log, "{CSV_HEADER}").unwrap();
    write_stats(&mut log, &world, 0.0).unwrap();

    let baseline_samples = 10_000;
    let mut bsum = 0.0_f64;
    let mut brng = StdRng::seed_from_u64(99);
    for _ in 0..baseline_samples {
        let p = [
            brng.random_range(-WORLD_HALF[0]..WORLD_HALF[0]),
            brng.random_range(-WORLD_HALF[1]..WORLD_HALF[1]),
            brng.random_range(-WORLD_HALF[2]..WORLD_HALF[2]),
        ];
        bsum += world.map.sample(p) as f64;
    }
    let noise_baseline = bsum / baseline_samples as f64;
    eprintln!(
        "noise_baseline (uniform-position mean over map): {:.4}",
        noise_baseline
    );

    eprintln!(
        "headless: seed={} map_seed={} mating_radius={} max_gens={} out={} initial_cells={} initial_food={} max_pop={} threads={}",
        seed,
        map_seed,
        world.mating_radius,
        max_gens,
        out_path,
        world.cells.len(),
        world.foods.len(),
        world.max_population,
        rayon::current_num_threads()
    );
    eprintln!(
        "shocks: mean_gens_between={} scheduled={} (sim loop integration arrives in S110+)",
        shocks_mean_gens,
        world.events.events.len()
    );

    let run_meta = RunMeta {
        seed,
        map_seed,
        maze_label: initial_maze_difficulty.map(|d| d.label().to_string()),
    };
    if let Some(cfg) = dump_cfg.as_ref() {
        if let Err(e) = std::fs::create_dir_all(&cfg.dir) {
            eprintln!("dump: cannot create {:?}: {e}", cfg.dir);
            std::process::exit(1);
        }
        eprintln!(
            "dump: enabled dir={:?} every={} top={} final_top={}",
            cfg.dir, cfg.every, cfg.periodic_top_k, cfg.final_top_k
        );
    }

    let start = Instant::now();
    let mut gen_start = Instant::now();
    let mut gen_ticks = 0_u64;
    while world.clock.generation < max_gens {
        let gen_ended = world.tick(&mut rng);
        gen_ticks += 1;
        if gen_ended.is_some() {
            let gen_elapsed = gen_start.elapsed().as_secs_f64();
            let tps = if gen_elapsed > 0.0 {
                gen_ticks as f64 / gen_elapsed
            } else {
                0.0
            };
            // GPU CPPN keeps child brains GPU-resident; sync to CPU before the
            // stats pass reads `Genome.brain` for diagnostic metrics.
            world.sync_brains_from_gpu();
            world.sync_last_inputs_from_gpu();
            // V7: the vibration field lives on the GPU in --gpu-full mode
            // (sensor gather reads it inline). Pull it back to the CPU shadow
            // so the per-gen CSV write samples real values, not zeros.
            world.sync_vibration_from_gpu_blocking();
            write_stats(&mut log, &world, tps).unwrap();
            // Sweep watchdogs tail the CSV to spot stalled / slow runs.
            log.flush().unwrap();
            if let Some(cfg) = dump_cfg.as_ref() {
                match dump::maybe_dump_generation(&world, &run_meta, cfg, world.clock.generation) {
                    Ok(Some(path)) => eprintln!(
                        "dump: gen {} → {:?} (top-{})",
                        world.clock.generation, path, cfg.periodic_top_k
                    ),
                    Ok(None) => {}
                    Err(e) => eprintln!("dump: gen {} failed: {e}", world.clock.generation),
                }
            }
            gen_start = Instant::now();
            gen_ticks = 0;
            // Sprint 43: po první dokončené generaci vypiš per-fáze timing
            // (mikrosekundy total + průměr per tick). Reset accumulator.
            if world.clock.generation == 1 {
                let t = world.bench_timings;
                let ticks = TICKS_PER_GENERATION as f64;
                let dump = |name: &str, total_us: f64| {
                    eprintln!(
                        "phase={} n={} ticks={} us_total={:.1} us_avg={:.3}",
                        name,
                        world.cells.len(),
                        TICKS_PER_GENERATION,
                        total_us,
                        total_us / ticks
                    );
                };
                dump("update_smell", t.update_smell);
                dump("update_pheromone", t.update_pheromone);
                dump("brain_act", t.brain_act);
                dump("emit_pheromones", t.emit_pheromones);
                dump("apply_morph", t.apply_morph);
                dump("apply_brownian", t.apply_brownian);
                dump("step", t.step);
                dump("apply_food_gravity", t.apply_food_gravity);
                dump("apply_hazards", t.apply_hazards);
                dump("resolve_collisions", t.resolve_collisions);
                dump("predate", t.predate);
                dump("eat_food", t.eat_food);
                dump("spawn_food", t.spawn_food);
                dump("reproduce", t.reproduce);
                dump("die_and_drop_carrion", t.die_and_drop_carrion);
                world.bench_timings = PhaseTimings::default();
            }
            world.reset_generation_counters();
        }
        if world.cells.is_empty() {
            eprintln!("extinction at gen {}", world.clock.generation);
            break;
        }
    }
    log.flush().unwrap();
    world.sync_last_inputs_from_gpu();

    if let Some(path) = save_path.as_ref() {
        match world.save_checkpoint(Path::new(path)) {
            Ok(()) => eprintln!(
                "checkpoint: saved to {} (cells={}, gen={}, tick={})",
                path,
                world.cells.len(),
                world.clock.generation,
                world.clock.tick,
            ),
            Err(e) => eprintln!("checkpoint: save failed ({e})"),
        }
    }

    if let Some(cfg) = dump_cfg.as_ref() {
        if world.cells.is_empty() {
            eprintln!("dump: final skipped (population extinct)");
        } else {
            match dump::dump_final(&world, &run_meta, cfg) {
                Ok(path) => eprintln!(
                    "dump: final → {:?} (top-{} of {} alive)",
                    path,
                    cfg.final_top_k.min(world.cells.len()),
                    world.cells.len()
                ),
                Err(e) => eprintln!("dump: final failed: {e}"),
            }
        }
    }

    let elapsed = start.elapsed();
    let ticks_per_sec = world.clock.tick as f32 / elapsed.as_secs_f32().max(1e-3);
    eprintln!(
        "done. {} gen, {} ticks in {:.1}s ({:.0} ticks/s). final pop: {}",
        world.clock.generation,
        world.clock.tick,
        elapsed.as_secs_f32(),
        ticks_per_sec,
        world.cells.len()
    );

    if cli.gpu_profile {
        if let Some(gpu) = world.gpu_full.as_ref() {
            eprint!("{}", gpu.profiler.report());
        }
    }
}
