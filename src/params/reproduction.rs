pub const REPRODUCE_THRESHOLD: f32 = 150.0;
/// Sprint 187: per-genome range for `reproduce_at_energy`. Wide span across
/// the legacy global so an initial population draws from both r-strategy
/// (low threshold, many small offspring) and K-strategy (high threshold,
/// fewer well-provisioned offspring) niches from gen 0.
pub const MIN_REPRODUCE_AT_ENERGY: f32 = 80.0;
pub const MAX_REPRODUCE_AT_ENERGY: f32 = 250.0;
/// Sprint 187: per-genome maternal donation per offspring. Replaces the
/// implicit halve-and-give semantic (pre-S187: each parent lost 0.5 × energy,
/// child got the sum). Now each parent loses `birth_energy` (absolute, gene-
/// encoded) and the child gets `parent_a.birth_energy + parent_b.birth_energy`.
/// Decouples "when to reproduce" (`reproduce_at_energy`) from "how much to
/// invest per offspring" (`birth_energy`) → full r/K spectrum becomes a
/// 2D evolvable trade-off rather than a 1D timing decision.
pub const MIN_BIRTH_ENERGY: f32 = 30.0;
pub const MAX_BIRTH_ENERGY: f32 = 150.0;
/// Energy that must remain in the parent after birth, so it does not
/// collapse mid-mating. Enforces the invariant
/// `reproduce_at_energy ≥ 2 × birth_energy + SAFETY_MARGIN` (each parent
/// pays `birth_energy`, must keep at least `SAFETY_MARGIN`).
pub const REPRODUCE_BIRTH_SAFETY_MARGIN: f32 = 20.0;
/// Energy a birth locks into the newborn's body, on top of `birth_energy`.
/// Matches what a death hands back as carrion (eaten at half value), so a
/// life cycle moves energy around instead of creating it.
pub const BIRTH_BODY_COST: f32 =
    crate::CARRION_FOOD_COUNT as f32 * crate::CARRION_FOOD_VALUE * 0.5;
pub const SIZE_RATIO_THRESHOLD: f32 = 1.3;
/// Sprint 187: per-genome `predation_size_ratio` range. Attackers with low
/// ratio prey on close-sized victims (risky); high-ratio attackers only
/// target much smaller prey (cautious). Selection finds the optimum given
/// the population's size distribution.
pub const MIN_PREDATION_SIZE_RATIO: f32 = 1.0;
pub const MAX_PREDATION_SIZE_RATIO: f32 = 2.5;
/// Post-Hunter rebalance: cell-on-cell predace je teď jediný predační režim.
/// Drain ×2 + gain ×1.5 oproti pre-Hunter baseline → defense matters → bonded
/// clusters jsou viable strategy → arms race mezi predátorskými lineages a
/// defenzivními clustery emerguje napříč seedy (siege sweep, 6/7 seedů).
///
/// Complexity-ratchet rebalance: gain ×1.5 (2.25→3.375), drain ×0.7 (6.0→4.2).
/// Raising gain makes predation profitable enough to sustain a predator-prey
/// arms race (weapons/evasion/defense → behavioural complexity), while lowering
/// drain keeps it non-lethal enough that victims live long enough to preserve
/// the age-based MAP-Elites quality signal — so the CPPN structural ratchet is
/// not starved by survival-only selection. Net efficiency gain/drain rises 0.375
/// → 0.80 (less energy wasted per kill, more biologically realistic). Validated
/// 5×60-gen cross-seed (0/5 extinction): faster CPPN ratchet (+slope), higher
/// elite coverage / species / sustained spike arms race vs the prior values,
/// Pareto-better with no downside. Decoupling drain from gain is the load-
/// bearing change — raising gain alone (×2, full drain) collapsed the population
/// on some seeds and froze the ratchet.
pub const PREDATION_DRAIN_PER_TICK: f32 = 4.2;
pub const PREDATION_GAIN_PER_TICK: f32 = 3.375;
/// Sprint 27: attacker.last_outputs[6].max(0) musí být > THRESHOLD aby se
/// predate-on-contact spustila. Bez aktivního brain signálu jsou `cell × cell`
/// kolize jen kolize — energy se nepřevádí. Mirroruje semantiku
/// `MATING_PHEROMONE_THRESHOLD` (input → behaviorální gate).
pub const ATTACK_THRESHOLD: f32 = 0.15;
/// Sprint 187: per-genome `attack_gate` range. Attackers with low gate
/// strike on any positive brain signal (always-on aggression); high-gate
/// attackers need strong brain commitment before predating. Maps to a
/// hawk/dove polymorphism — selection finds the optimum given prey
/// density + bond defense + per-tick attack cost.
pub const MIN_ATTACK_GATE: f32 = 0.0;
pub const MAX_ATTACK_GATE: f32 = 1.0;
/// Cena udržování attack módu: COST × max(0, output[6]) za sekundu, paid each
/// tick i když k predaci nedojde. Energie protiváhy "claws out". Bez ceny by
/// selekce favorizovala vždy-zapnutý attack output.
pub const ATTACK_COST_PER_SEC: f32 = 0.5;

/// Sprint 29 quorum sensing: kolik viditelných sousedů saturuje `local_density`
/// brain input (přes `tanh`). Kalibrováno na realistické počty: při typickém
/// vision_radius=50 a pop=200 v 1920×1080 vidí cell náhodně ~0.8 sousedů.
/// `DENSITY_NORM_COUNT=3` dává `tanh(0.8/3)≈0.26` (znatelný signál) a saturuje
/// kolem ~3 visible cells (skutečný cluster). 10 by drželo input pod noise floor.
pub const DENSITY_NORM_COUNT: f32 = 3.0;
/// Sprint 29 selfish-herd: poloměr, ve kterém se počítají sousedé prey pro
/// dilution. Záměrně **těsná** definice „v hejnu" — selfish-herd je o close
/// contact, ne o všech v MATING_RADIUS. Při HERD_RADIUS=50 a pop=200 dává
/// uniform distribuce ~0.76 sousedů, takže dilution při random pop = 1/(1+0.38)
/// ≈ 0.93 (skoro žádný efekt). Skutečný cluster s ~5 close neighbors srazí gain
/// na 1/(1+2.5)=0.29 — silný benefit pro shlukování bez plošného trestu.
pub const HERD_RADIUS: f32 = 50.0;
/// Sprint 29 predator-dilution faktor. `gain *= 1 / (1 + K × n_neighbors_prey)`.
/// K=0.5 → 5 sousedů → gain padá na ~30 %, 10 sousedů → ~17 %. Direct mapping
/// na Hamilton 1971 selfish-herd: bytí v hejnu snižuje atraktivitu cílů pro
/// predátora. Drain z prey zůstává plný — utrpení obětí se nemění, mění se jen
/// payoff útočníka.
pub const DILUTION_K: f32 = 0.5;
/// Floor of the bonded-defense multiplier on predation gain and drain; 1.0
/// switches partner defense off.
pub const DEFENSE_FLOOR: f32 = 0.4;
/// Radii the predation size gate compares: 0 = attacker tissue (`cbrt(Σ r³)`
/// over self + bonded partners) vs victim cell (2026-10 pack hunting),
/// 1 = cell vs cell, 2 = tissue vs tissue.
pub const SIZE_GATE_MODE: u32 = 0;
/// Space as a birth resource: when on, a newborn is only placed into free
/// space (its canonical spot or a ring around the parent); refused births
/// refund the parents. Off restores the pre-S228 placement byte-identically.
pub const BIRTH_NEEDS_SPACE: bool = true;
/// A spot is free when every occupant is at least this fraction of the
/// contact distance `CELL_RADIUS × (r + r_other)` away.
pub const BIRTH_SPACE_FRACTION: f32 = 1.0;
/// Ring directions tried around the parent after the canonical spot.
pub const BIRTH_SPACE_ATTEMPTS: usize = 8;
/// Occupancy-grid bucket (world units); covers the largest contact distance.
pub const BIRTH_SPACE_BUCKET: f32 = 40.0;
/// 2026-10 pack hunting: flank bonus. When ≥2 attackers hit the same victim in
/// one tick from directions whose pairwise cosine is ≤ `PACK_FLANK_MIN_COS`
/// (0 ⇒ at least 90° apart), every recorded attacker gains an extra
/// `PREDATION_GAIN × PACK_FLANK_BONUS × f` and the victim drains
/// `PREDATION_DRAIN × PACK_FLANK_BONUS × f`, with f = (1 − min cos)/2 ∈ [0.5, 1]
/// (0.5 at 90°, 1.0 for opposite sides). Prey cannot defend two sides at once:
/// this is the superlinear payoff that makes coordinated attacks worth evolving
/// (solo hunting dominated before: herd dilution counted the pack itself).
pub const PACK_FLANK_BONUS: f32 = 1.0;
pub const PACK_FLANK_MIN_COS: f32 = 0.0;

pub const CYCLE_GEN_PERIOD: u64 = 50;
pub const CYCLE_AMPLITUDE: f32 = 0.15;

pub const SMELL_GRID_RES: usize = 64;
/// Sprint 53: smell field z-axis resolution. Same reasoning jako PHEROMONE_GRID_RES_Z.
pub const SMELL_GRID_RES_Z: usize = 16;
pub const SMELL_DIFFUSION: f32 = 0.15;
pub const SMELL_DECAY: f32 = 0.3;
pub const SMELL_PER_FOOD: f32 = 1.0;
pub const SMELL_SAMPLE_EPSILON: f32 = 10.0;
pub const SMELL_NORMALIZATION_GAIN: f32 = 0.5;

pub const LEARNING_RATE: f32 = 0.005;

/// Sprint 134: predator reward = `gain_this_tick × PREDATION_REWARD_SCALE`,
/// then clamped at `PREDATION_REWARD_MAX` before the global accumulator clamp.
/// Tuned so a typical multi-tick attack (per-tick gain ~2.25 across 3–5 ticks)
/// stays under saturation but is well above the eat-event magnitude (1.0) —
/// predation is a stronger learning signal because it's costlier to execute.
pub const PREDATION_REWARD_SCALE: f32 = 0.4;
pub const PREDATION_REWARD_MAX: f32 = 1.0;

/// Sprint 134: escape reward fires when a cell that was being damaged makes
/// it through a tick clean. `MAGNITUDE` smaller than predation/eat — escape
/// is a secondary signal, the primary motivator is avoiding death.
/// `STREAK_THRESHOLD = 30 ticks` (~0.5 s @ 60 Hz) — random one-tick contacts
/// don't qualify; the cell must have been under attack long enough that
/// surviving represents a learned behaviour.
/// `COOLDOWN_TICKS = 60` (~1 s) prevents reward farming via damage flicker
/// (in / out / in / out of an attack cone).
pub const ESCAPE_REWARD_MAGNITUDE: f32 = 0.3;
pub const ESCAPE_STREAK_THRESHOLD: u16 = 30;
pub const ESCAPE_COOLDOWN_TICKS: u16 = 60;

/// Sprint 135: damage = negative reinforcer. Reward magnitude = `-drain ×
/// DAMAGE_REWARD_GAIN`. With per-tick predation drain ~6 and gain `0.1`,
/// one attacker delivers ~`-0.6`/tick — under the global accumulator clamp
/// of `-2.0`, two simultaneous attackers saturate. Hazard drains (scale
/// ~0.01/tick) stay near noise floor. Asymmetric vs attacker reward
/// (`PREDATION_REWARD_MAX = 1.0`) so an attack is net-negative for the
/// victim even after the clamp.
pub const DAMAGE_REWARD_GAIN: f32 = 0.1;

/// Sprint 135: positive reward when a bond forms. Both partners credited.
/// Magnitude smaller than predation/eat — bond formation is a single
/// transient event, not a per-tick stream, so the credit needs to be
/// substantial enough that the eligibility trace catches it but not so
/// large it dominates foraging.
pub const BOND_FORMED_REWARD_MAGNITUDE: f32 = 0.6;

/// Sprint 135: positive reward for both parents when a mating produces a
/// child. Larger than bond formation — successful reproduction is the
/// principal evolutionary signal, and pre-S135 it had no per-lifetime
/// Hebbian credit at all.
pub const MATING_REWARD_MAGNITUDE: f32 = 0.5;

/// Sprint 136: per-cell evolvable learning rate range. Below the min a
/// lineage's Hebbian apply is a no-op; above the max the trace-amplified
/// `Δw` saturates the weight magnitudes within a few reward events. Default
/// `LEARNING_RATE = 0.005` sits in the middle so neutral drift goes either way.
pub const MIN_LEARNING_RATE: f32 = 0.0;
pub const MAX_LEARNING_RATE: f32 = 0.02;

/// Sprint 136: per-cell evolvable eligibility-trace decay range, in
/// `1 / second`. Lower decay = longer credit-assignment window (slower
/// forget), higher decay = sharper attribution. Default
/// `HEBBIAN_TRACE_DECAY_PER_SEC = 0.5` corresponds to a 2 s window.
pub const MIN_TRACE_DECAY_PER_SEC: f32 = 0.1;
pub const MAX_TRACE_DECAY_PER_SEC: f32 = 5.0;

/// Sprint 138: homeostatic synaptic scaling cap. Each `SCALING_PERIOD_TICKS`
/// we walk every cell's `w1` and `w2` row by row; rows whose L2 norm
/// exceeds `W_NORM_CAP` are scaled back to the cap. Pre-S138 Hebbian-only
/// runs let `||w1[i]||_2` drift past 20 on aggressive reward streaks,
/// saturating tanh and locking the brain in a single action. Cap chosen
/// well above gen-0 random init norm (≈ 2–3 with `sigma_brain = 0.2`) so
/// healthy weight growth isn't clipped — only runaway accumulation is.
pub const W_NORM_CAP: f32 = 8.0;

/// Lower companion to `W_NORM_CAP` — minimum L2 norm an active `w1` / `w2`
/// row may hold. `synaptic_scale` clamps every active row into
/// `[W_NORM_FLOOR, W_NORM_CAP]` after the per-tick decay.
///
/// Why: `WEIGHT_DECAY_PER_TICK` assumes every cell gets a steady Hebbian
/// reward stream to balance it (`w_eq ≈ Δ_hebbian / decay`). A long-lived
/// cell that settles into a reward-sparse niche has `Δ_hebbian → 0`, so its
/// rows decay multiplicatively toward zero — a 100-gen run showed founder
/// cells at age ~48 k ticks with `w1` fully annihilated (row norms ~1e-19),
/// brain output frozen to a single constant. Multiplicative decay preserves
/// *direction* (uniform scaling), so a floor rescues the magnitude without
/// inventing a direction: a floored row keeps its evolved / Hebbian-learnt
/// orientation, just at a minimally-responsive scale. `0.5` keeps `w·input`
/// meaningful against the `~0.6` bias range without distorting healthy rows
/// (evolved cells sit at 3–8).
pub const W_NORM_FLOOR: f32 = 0.5;

/// Sprint 188: per-tick scaling. Previously 600 (≈ 10 s @ 60 Hz) —
/// Hebbian growth between dispatches outpaced the cap (live cell
/// snapshot at age=1353 showed `||w1[7]||_2 ≈ 70`, 8.7× over cap, after
/// 753 ticks since last scaling). Running every tick keeps the L2
/// envelope continuously enforced; the shader is `O(cells ×
/// WEIGHTS_PER_CELL) ≈ 6 M ops` total per dispatch, far below per-tick
/// budget. Combined with `WEIGHT_DECAY_PER_TICK` the pair self-
/// stabilizes without scaling/Hebbian oscillating against the cap.
pub const SCALING_PERIOD_TICKS: u64 = 1;

/// Sprint 188: multiplicative weight decay applied every tick to all
/// `w1` and `w2` entries (biases included for symmetry). Pre-S188 the
/// Hebbian path had no decay — any non-zero reward grew weights toward
/// `W_NORM_CAP`, and once at the cap `synaptic_scale` clipped excess
/// only, producing the observed "1 dominant neuron drives all outputs"
/// representational collapse. With decay, the Hebbian update reaches a
/// stable equilibrium `w_eq ≈ Δ_per_tick / decay`. At `0.001` a single
/// weight at `|w| = 2.0` decays by `~0.2 %` per tick; combined with
/// Hebbian `Δ ≈ 0.001–0.005` per reward tick this yields `w_eq` well
/// inside the L2 envelope.
pub const WEIGHT_DECAY_PER_TICK: f32 = 0.001;

/// Gram-Schmidt decorrelation rate (per-tick-equivalent). In the
/// synaptic-scaling pass each active `w1` / `w2` row is partially
/// orthogonalised against the lower-indexed rows (modified Gram-Schmidt),
/// then renormalised to its pre-GS L2 norm. The GS pass actually fires once
/// per `GS_PERIOD_TICKS` with the per-application strength scaled up by that
/// factor, so this constant reads as a rate-per-tick independent of how the
/// pass is throttled.
///
/// Why: S192's lateral inhibition fails to hold off the rank-1 weight
/// collapse — measured on a real cell dump, 96 % of its effect is common-
/// mode and deleted by the very next LayerNorm, and the surviving 4 % is a
/// pointwise activation rescale, not a weight-space decorrelator. Per-neuron
/// Oja is *not* a decorrelator either (it drives every neuron to the *same*
/// principal component). This adds the explicit deflation term that was
/// missing — the only operation that acts directly on the collapsed
/// dimension (weight directions). `0.0` = disabled (byte-identical to the
/// pre-GS pipeline).
///
/// Tuning: a 50-gen run at `0.05` broke the collapse decisively (w1 pairwise
/// |cos| 1.000 → 0.001, distinct motor outputs 2/14 → 14/14) but drove the
/// layer to *full* orthogonality every tick — that overrides Hebbian
/// directional learning of `w1` entirely, and reproduction fell off as the
/// (now decoupled) mating-pheromone output stopped riding the collapsed
/// always-on value. `0.01` is the gentler retry: enough deflation to keep
/// effective rank well above 1, little enough that Hebbian + selection still
/// shape the weight directions.
pub const GRAM_SCHMIDT_STRENGTH: f32 = 0.01;

/// How often the Gram-Schmidt pass actually runs, in ticks. The
/// cap/decay/floor part of `synaptic_scale` still runs every tick
/// (`SCALING_PERIOD_TICKS`); only the `O(hidden_n²)` GS pass is throttled —
/// it was the dominant cost (a 100-gen run dropped to 41 ticks/s with GS
/// every tick, vs ~95 without). Decorrelation is cumulative, so firing it
/// once per `GS_PERIOD_TICKS` with the per-application strength scaled up by
/// the same factor keeps the time-averaged rate at `GRAM_SCHMIDT_STRENGTH`.
/// On off-ticks the caller passes `gs_strength = 0`, which the shader
/// branches past entirely.
pub const GS_PERIOD_TICKS: u64 = 10;

/// Sprint 192: lateral-inhibition strength α applied to the L1 hidden
/// pre-activations in every forward pass. Per neuron we subtract
/// `α × mean_{h' ≠ h}(softplus(pre[h']))` from `pre[h]`, then continue
/// into LayerNorm + tanh. Cumulative effect:
/// - stronger-activating neurons emit more inhibition onto others →
///   weaker neurons get suppressed further;
/// - within-cluster tie-breaking is amplified rather than averaged
///   away, so the Hebbian update on tick `t+1` sees diverse hidden
///   values (`Δw[h] = lr × hidden[h] × input` is now neuron-dependent),
///   keeping `w1` rows from re-converging to a single pattern.
///
/// Init jitter (S191) seeded diversity at birth but the bipolar collapse
/// re-emerged after thousands of ticks because LayerNorm preserves
/// bimodality and Oja's correction term is insufficient on uniform
/// post-activations. Lateral inhibition provides *permanent* decorrelation
/// pressure in every forward pass.
///
/// `α = 0.3` is moderate — softplus of saturated preact ≈ preact itself,
/// so a fully-active neighbour cluster of size 24 would shave ~0.3 ×
/// mean(preact) off each member's preact. Tunable; values past `~0.7`
/// risk driving the layer into uniform-zero (all neurons suppress each
/// other to silence).
pub const LATERAL_INHIBITION_ALPHA: f32 = 0.3;

/// Sprint 139: signed-EMA blend factor for per-neuron activity tracking.
/// `0.01` gives an effective window of ~100 ticks (~1.7 s @ 60 Hz) — long
/// enough to filter motor-output bursts but short enough that selection
/// can still drive activity-bias divergence within a generation.
pub const ACTIVITY_EMA_ALPHA: f32 = 0.01;

/// Sprint 139: linear excitability regulator gain. Per tick we shift each
/// hidden neuron's bias by `−DRIFT · activity_avg`, pushing the EMA toward
/// zero. With `activity_avg ∈ [−1, +1]` and `DRIFT = 0.001`, the
/// per-tick adjustment is bounded by `±0.001` and the time constant is
/// ~1000 ticks (~16 s). Slow enough that Hebbian learning consolidates
/// before homeostasis nulls it out.
pub const EXCITABILITY_DRIFT_PER_TICK: f32 = 0.001;

/// Sprint 148: STDP magnitude defaults. Standard asymmetric STDP has
/// LTP (`a_plus`, pre-before-post) slightly weaker than LTD (`a_minus`,
/// post-before-pre) so net effect is stabilising. Both bounded by genome
/// range `[0, MAX_STDP_A]` so STDP gain stays in a sane regime even after
/// long evolutionary drift.
pub const DEFAULT_STDP_A_PLUS: f32 = 0.001;
pub const DEFAULT_STDP_A_MINUS: f32 = 0.0012;
pub const MAX_STDP_A: f32 = 0.02;

/// Sprint 148: STDP temporal window, expressed in simulation ticks. Default
/// 5 ticks ≈ 83 ms @ 60 Hz, on the longer end of biological windows
/// (~20–100 ms reported in cortex). Range `[1, MAX_STDP_TAU]` keeps the
/// trace decay numerically stable.
pub const DEFAULT_STDP_TAU_TICKS: f32 = 5.0;
pub const MIN_STDP_TAU_TICKS: f32 = 1.0;
pub const MAX_STDP_TAU_TICKS: f32 = 30.0;

/// Sprint 153: threshold for continuous brain input → binary spike event.
/// An input channel emits a spike on a given tick when its normalised
/// value exceeds this threshold. Choice of 0.5 splits the [-1, +1] tanh
/// output mid-range — strong sensory signals fire, weak ones stay silent.
/// Future S163+ may swap this for a rate-coded Bernoulli encoder.
pub const SPIKE_ENCODE_THRESHOLD: f32 = 0.5;
