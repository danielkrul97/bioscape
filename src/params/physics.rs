// Shared sim parameters consumed by both the Bevy renderer (`src/main.rs`)
// and the headless harness (`src/bin/headless.rs`). Single source of truth —
// tune here. Renderer-only and headless-only knobs stay in their binaries.

pub const FIXED_TIMESTEP_HZ: f32 = 60.0;
pub const TICKS_PER_GENERATION: u64 = 600;
pub const GENERATIONS_PER_EPOCH: u64 = 100;

pub const INITIAL_CELLS: usize = 200;
/// Sprint 64: 1000 → 2500 (proportional s z=20 → z=50 expansion). Cells
/// density per volume zachovaná: pre-Sprint-64 1.2e-5 cells/unit³, post:
/// stejně. CPU paralelní cesta drží > 60 FPS (Sprint 63 5k = 870 ticks/s).
///
/// Sprint 100: 2500 → 5000 (proportional s z=50 → z=100 expansion). Density
/// 1.2e-5 cells/unit³ zachovaná. 5k testováno v S63 benchmarku jako
/// 870 ticks/s na CPU paralelní cestě.
pub const MAX_POPULATION: usize = 1500;

pub const CELL_RADIUS: f32 = 5.0;
pub const EAT_RADIUS: f32 = 8.0;
/// A spike grabs food within this distance of its rod (× the complexity grab
/// factor): the margin the eat zone gives a unit-thick body beyond its surface.
pub const SPIKE_GRAB_RADIUS: f32 = EAT_RADIUS - CELL_RADIUS;
pub const MATING_RADIUS: f32 = 200.0;

pub const DRAG_COEFFICIENT: f32 = 0.005;
/// Sprint 188: hard cap on per-cell velocity magnitude expressed as a
/// multiple of `genome.max_speed`. Introduced when bond impulses still lacked
/// `dt` (fixed in S192): an overstretched bond briefly drove `|v|` to
/// 3.6× `max_speed` in a real run. 1.5× preserves headroom for short
/// transients (bond release, predation impulse) while keeping run-away
/// out of the system. Applied AFTER all velocity-mutating phases so
/// brain, motor, brownian, collision, bond, and step contributions are
/// all bounded by the same envelope.
pub const VELOCITY_CAP_FACTOR: f32 = 1.5;
pub const ANGULAR_DRAG: f32 = 1.0;
/// Pitch stays within ±15° — tight enough that random brain noise only
/// drifts z slightly, while still allowing deliberate dives.
pub const PITCH_LIMIT: f32 = core::f32::consts::FRAC_PI_6 * 0.5;
pub const ENERGY_COST_PER_V_SQ: f32 = 0.0008;
pub const ANGULAR_ENERGY_COST: f32 = 0.05;
pub const VISION_COST_PER_RADIUS: f32 = 0.02;
/// Sprint 203 — body maintenance recalibrated for allometric (Kleiber)
/// scaling. Pre-S203: cost = volume × 0.8 (isometric ∝ M). Now cost =
/// volume^BODY_COST_EXPONENT × BODY_COST_FACTOR, so upkeep grows sub-linearly
/// with mass — large bodies get an economy-of-scale instead of a cubic
/// penalty. Factor bumped 0.8 → 1.2 so a mid-size body (volume ≈ 8) keeps
/// roughly its old per-tick cost; the exponent is the biological change, the
/// factor is the recalibration knob (tune via the 5×100-gen cross-seed sweep).
pub const BODY_COST_FACTOR: f32 = 1.2;
/// Kleiber's-law exponent (metabolic rate ∝ mass^0.75). Mirrored verbatim in
/// `shaders/step.wgsl` (`const BODY_COST_EXPONENT`) — keep in sync for CPU/GPU
/// parity (`step_gpu_matches_cpu`).
pub const BODY_COST_EXPONENT: f32 = 0.75;

pub const FOOD_SPAWN_RATE: usize = 5;
/// 2026-10 perf: plant food spawns in bursts every `FOOD_SPAWN_PERIOD_TICKS`
/// ticks with a budget of `FOOD_SPAWN_RATE × FOOD_SPAWN_PERIOD_TICKS`. The mean
/// influx is unchanged; the GPU rejection-sampling dispatch + readback (~2 ms,
/// ≈ 9 % of a 1500-cell tick) runs once per period instead of every tick.
pub const FOOD_SPAWN_PERIOD_TICKS: u64 = 4;
/// Highest `World::food_factor_mult` the influx follows; sizes the GPU
/// food-spawn buffers, because the multiplier can change mid-run.
pub const FOOD_FACTOR_MULT_MAX: f32 = 100.0;
/// Plant food density. Pre-Hunter: 2600 (rich). Post-Hunter rebalance: 6500
/// (40 % of pre baseline) — scarcer plants činí intra-cell predaci výnosnou
/// strategií, jinak by herbivore + outrun zůstal dominantní attractor.
pub const WORLD_UNITS_PER_FOOD: f32 = 6500.0;

/// Depletable plant-food resource field (`crate::ResourceField`). Off by
/// default: until a validation sweep passes, the baseline must stay
/// byte-identical — the disabled path draws no extra spawn RNG.
pub const REGROWTH_ENABLED_DEFAULT: bool = false;
/// XY grid spacing of the resource field. About the extent a bonded cluster
/// sweeps while spinning in place, so a stationary harvester drains its own cell.
pub const REGROWTH_CELL_SIZE: f32 = 20.0;
/// Resource removed from the eaten food's grid cell per plant food eaten.
pub const REGROWTH_DEPLETION_PER_FOOD: f32 = 0.05;
/// Logistic regrowth rate: time constant 1/rate = 20 s = 2 generations
/// (600 ticks × 1/60 s = 10 s per generation). Slow enough that a harvester
/// sitting on one spot outpaces regrowth and must move on, fast enough that
/// grazed ground recovers within a generation or two instead of scarring.
pub const REGROWTH_RATE_PER_SEC: f32 = 0.05;

/// Sprint 193: food scarcity ramp. Multiplier applied to `food_target`
/// alongside the seasonal cycle and FoodCrash shock. Starts at 1.0 in
/// generation 0 and linearly drops to `SCARCITY_FLOOR` by
/// `SCARCITY_RAMP_END_GEN`, then stays flat at the floor. Folded into
/// `World::density_factor` at end-of-generation so checkpoint + CSV
/// already track it.
///
/// Rationale: pre-S193 the 183-192 brain-stability stack guarantees the
/// brain *can* do graded computation, but the population still survives
/// on bonded-cluster food-share without using it. Halving plant density
/// over the first 100 generations creates a monotonic energetic gradient
/// that should reward smarter foraging policies without starving the
/// population to extinction (floor = 50 % baseline = still positive
/// energy budget for an efficient cell).
pub const SCARCITY_RAMP_END_GEN: u64 = 100;
pub const SCARCITY_FLOOR: f32 = 0.5;

/// Sprint 38: gravitační zrychlení (sim units / sec²) působící na cells.
/// Sprint 65: 5.0 → 0.0 (neutral buoyancy approximation). Pre-Sprint-65
/// vytvářelo selekční tlak směrem k „seď na dně" — cells postupně
/// sedimentovaly, akumulovaly se na floor reflective wall, vertikální
/// motion neměla evoluční benefit (úsilí plavat up = stejně sedneš dolů).
/// Po Sprintu 65 cell density == water density → vertikální motion je
/// 100 % brain-driven. Food sink (`FOOD_SINK_RATE`) zachován — food má
/// vyšší density než cells (benthic deposit semantika), cells musí
/// proaktivně dive za food.
pub const GRAVITY: f32 = 0.0;
/// Sprint 65: collision velocity damping. Restitution 0 = perfectly
/// inelastic — closing velocity podél separation normal je vynulovaná
/// (cells "stick" momentárně, pak se separují přes position depenetration).
/// 1.0 = elastic (perfect bounce). Soft biological cells = 0.0 default.
/// Pre-Sprint-65 cells měly delta_pos depenetration ale velocity neaffected
/// → po push-apart pokračovaly v closing motion → re-overlapped next tick
/// (oscilace + zbytečný compute).
pub const COLLISION_RESTITUTION: f32 = 0.0;
/// Sprint 38: terminal sink rate pro food (food nemá velocity field, pohybuje
/// se konstantní rychlostí dolů). Pomalejší než cells (které mohou plavat),
/// takže food drift k dnu = postupný „benthic deposit". 8 units/sec ~ 4 sec
/// průchod celé z-vrstvy (z=2). Default of `World::food_sink_rate`; 0 keeps
/// food floating where it spawned.
pub const FOOD_SINK_RATE: f32 = 8.0;

/// Sprint 202 — inertial mass. `mass = body_l × body_w × body_h × DENSITY`.
/// Replaces the pre-S202 mass proxy `effective_radius = (l+w+h)/3` used by
/// `motor.wgsl` and treated as 1.0 elsewhere.
///
/// Motor thrust ∝ 1/mass, drag (`step.wgsl`) ∝ geometric `body_w`, so terminal
/// speed is `max_speed / √(mass · body_w)`. The original 0.1 left mass ~10× too
/// small for the real spawn body (~1.0): terminal speed ~3.2× `max_speed`, so
/// every cell saturated the `VELOCITY_CAP_FACTOR` cap (1.5×) and turning was
/// ~10× too twitchy. A sweep (seed 1, 18 gen) showed the full physical value
/// 1.0 (terminal ≈ max_speed, off the cap) starves the population: fast movement
/// is load-bearing for foraging at the current food density, so slow cells can't
/// reach enough food (pop collapsed 200→14, bodies bloating as S203 size-rewards
/// won the now-uncontested race). 0.5 is the chosen compromise — terminal ≈ 1.4×
/// max_speed (just under the cap, no longer hard-saturated, turning ~5× calmer
/// than at 0.1) while the population stays viable. Genuinely slower cells would
/// require also loosening the food economy (↑ density / vision / eat radius).
/// Keep the quadratic-drag regime: linear Stokes drag → v_term ∝ 1/b⁴, crushing
/// large bodies (see `project_drag_regime`).
pub const MASS_DENSITY: f32 = 0.5;

/// Sprint 203 — surface-area-to-volume uptake limit. Food intake is scaled by
/// a sphericity-like factor: a cell absorbs nutrients across its membrane, so a
/// big compact (low surface-per-volume) body is uptake-limited relative to its
/// volume-driven maintenance, while flat/elongated (high SA:V) bodies forage
/// efficiently. factor = clamp(sqrt(sa_v / SA_V_UPTAKE_REF), MIN, MAX), where
/// sa_v = surface/volume (box proxies, see `Phenotype::surface_area`).
/// SA_V_UPTAKE_REF = 6.0 is the SA:V of the unit isotropic body (gen-0 spawn
/// size), so a reference cell is neutral. MAX = 1.0 caps the factor so it never
/// injects free energy — it only penalizes sub-reference compact bodies. Tune
/// via the 5×100-gen cross-seed sweep.
pub const SA_V_UPTAKE_REF: f32 = 6.0;
pub const SA_V_UPTAKE_MIN: f32 = 0.5;
pub const SA_V_UPTAKE_MAX: f32 = 1.0;

/// Sprint 203 — volume-scaled energy storage ceiling. Pre-S203 `energy` was an
/// unbounded scalar; real cells hold a finite reserve that scales with volume.
/// max_energy = max(volume × ENERGY_STORAGE_DENSITY, ENERGY_STORAGE_FLOOR). The
/// density term gives large bodies a genuinely larger famine reserve — the
/// missing upside of being big; the floor keeps the smallest bodies viable. The
/// frequency-scaled reproduction threshold is clamped to this capacity in
/// `collect_fertile` (`reproduce_threshold`), so the cap throttles a dominant
/// lineage (it must fill nearer its ceiling) without ever making it unable to
/// reproduce. Applied as a CPU clamp at end-of-tick.
pub const ENERGY_STORAGE_DENSITY: f32 = 30.0;
pub const ENERGY_STORAGE_FLOOR: f32 = 600.0;

/// Ceiling on `k·dt²·w` per bond (`w = n_i/m_i + n_j/m_j`, n = bond count).
/// At 1.0 a cell's bonds can together close at most the whole stretch in one
/// tick, so the explicit spring never overshoots; stiffer genomes are capped.
pub const BOND_SPRING_STABILITY_LIMIT: f32 = 1.0;

/// Sprint 202 — bulk-flow advection of diffusion fields (smell, pheromone,
/// vibration, thermal perturbation). Curl-noise vector field generated at
/// world init, advects field values upwind each diffuse step. RMS speed in
/// world units / sec — kept much smaller than typical cell `max_speed` (~100)
/// so flow biases scent trails without dragging cells.
pub const FLOW_MAGNITUDE: f32 = 8.0;
/// Spatial wavelength factor of the curl-noise flow pattern. Larger = bigger
/// gyres, smaller = turbulent finer eddies. `FLOW_SCALE = 0.003` → wavelength
/// ≈ 1/0.003 ≈ 330 world units, comparable to half the smaller world extent
/// so cells see large-scale gyres rather than per-tick noise.
pub const FLOW_SCALE: f32 = 0.003;

/// Sprint 202 — bond bending stiffness. Angle-spring between two bonds
/// sharing the same cell. Per (slot_a, slot_b) pair, rest angle is captured
/// at the moment the second bond forms; bend force pulls the bond pair back
/// toward that rest cosine. Conservative — stronger than this caused
/// oscillation in cluster geometry during testing.
pub const BOND_BENDING_STIFFNESS: f32 = 0.4;
/// Angular damping along the same pair. Critically damped at √(4·k) for a
/// unit-mass system; below that = underdamped (visible cluster wobble).
pub const BOND_BENDING_DAMPING: f32 = 0.6;

/// Heading coupling along bonds (rad/s per unit of sin(Δθ)), see
/// `World::apply_bond_alignment`. Off by default: bonded clusters with
/// uncoupled headings end up spinning in place ("mills"); this is the
/// Sprint 224 lever that lets them agree on a direction instead.
pub const BOND_ALIGN_GAIN: f32 = 0.0;
/// Upper clamp of the heritable `Genome::align_gain`.
pub const MAX_BOND_ALIGN_GAIN: f32 = 10.0;
/// Gaussian drift sigma of `Genome::align_gain` per birth. Zero freezes the
/// gene at the founders' value and skips the RNG draw, so the default run
/// stays byte-identical with the pre-gene baseline.
pub const SIGMA_ALIGN_GAIN: f32 = 0.0;

/// Sprint 202 — thermal advection perturbation. Peak temperature (sim-units,
/// same as `THERMAL_*`) of warm-patch sources injected into a 3D perturbation field
/// that diffuses + advects with the same `FLOW` vector field as the smell /
/// pheromone channels. `step.wgsl` samples the perturbation at cell position
/// and adds it to the analytic `temperature_at_z` base so warm currents can
/// reach down into cold strata and vice versa.
pub const THERMAL_PERTURBATION_AMP: f32 = 3.0;
/// Gaussian radius (world units) of one thermal patch; its centre voxel
/// carries `THERMAL_PERTURBATION_AMP`.
pub const THERMAL_PATCH_SIGMA: f32 = 45.0;
/// Number of warm patch sources injected per generation cycle. Sparse — the
/// field's advection is what carries them across the world, density doesn't
/// need to be high.
pub const THERMAL_PERTURBATION_SOURCES_PER_GEN: usize = 16;
/// Decay rate of the thermal perturbation field (1/s). Slower than smell
/// (0.3) — temperature carries further than scent.
pub const THERMAL_PERTURBATION_DECAY: f32 = 0.1;
/// Diffusion coefficient for the thermal perturbation field. Must stay
/// < 1/6 for stability of the 7-point Jacobi stencil.
pub const THERMAL_PERTURBATION_DIFFUSION: f32 = 0.12;
