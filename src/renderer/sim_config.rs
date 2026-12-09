//! Sprint 183 (post-S182): JSON config file for renderer runtime
//! overrides. Headless has a clap CLI surface (`--seed`, `--maze`,
//! `--initial-izhikevich-frac`, …); renderer instead reads a single
//! `bioscape.json` from CWD at startup. Missing or unparseable file
//! falls back to library defaults — exactly what the renderer did
//! pre-S183.
//!
//! All fields are `Option<...>` (or have explicit numeric defaults) so
//! a partial config only overrides what it names. Example:
//!
//! ```json
//! {
//!   "seed": 100,
//!   "initial_izhikevich_frac": 0.5,
//!   "maze": "medium",
//!   "elite_reinject_fraction": 0.0,
//!   "brain_cost_per_util": 0.0,
//!   "basal_drain": 0.8,
//!   "regrowth": true,
//!   "regrowth_rate": 0.05,
//!   "regrowth_depletion": 0.05,
//!   "food_patch_drift": 0.02,
//!   "food_patch_contrast": 0.7,
//!   "food_sink_rate": 8.0,
//!   "bond_align": 0.0,
//!   "bond_align_sigma": 0.0,
//!   "pack_flank_bonus": 1.0,
//!   "size_gate": "tissue",
//!   "defense_floor": 0.4,
//!   "birth_needs_space": true,
//!   "birth_space_fraction": 1.0
//! }
//! ```
//!
//! Anything not listed inherits from `bioscape::*` const defaults.

use bevy::log;
use bevy::prelude::Resource;
use bioscape::{MazeDifficulty, INITIAL_CELLS, MATING_RADIUS, MAX_POPULATION, WORLD_MAP_SEED};
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Default filename loaded from the renderer's working directory.
pub(super) const CONFIG_FILENAME: &str = "bioscape.json";

#[derive(Debug, Clone, Resource, Serialize, Deserialize)]
pub(super) struct SimConfig {
    /// Seed for the renderer's `SimRng` (drives reproduce mutations etc).
    #[serde(default = "default_seed")]
    pub seed: u64,
    /// `WORLD_MAP_SEED` override. `None` → lib default.
    #[serde(default)]
    pub map_seed: Option<u64>,
    #[serde(default)]
    pub mating_radius: Option<f32>,
    #[serde(default)]
    pub initial_cells: Option<usize>,
    #[serde(default)]
    pub max_population: Option<usize>,
    /// Fraction of initial population pre-seeded as
    /// `NeuronModel::Izhikevich` (Sprint 159). 0.0 = pure Perceptron
    /// start; 0.5 = balanced; 1.0 = pure Izhikevich.
    #[serde(default)]
    pub initial_izhikevich_frac: f32,
    /// `"easy"`, `"medium"`, `"hard"`, or `None`/omitted for no maze.
    #[serde(default)]
    pub maze: Option<String>,
    /// `"dark"` (darkfield, default) or `"light"` (brightfield). The
    /// right-click menu switches at runtime; `BIOSCAPE_THEME` overrides.
    #[serde(default)]
    pub theme: Option<String>,
    /// Evolution tunables mirrored from the headless CLI
    /// (`--elite-reinject-fraction`, `--brain-cost-per-util`, `--basal-drain`).
    /// `None` → lib defaults.
    #[serde(default)]
    pub elite_reinject_fraction: Option<f32>,
    #[serde(default)]
    pub brain_cost_per_util: Option<f32>,
    #[serde(default)]
    pub basal_drain: Option<f32>,
    /// Median lifespan in generations under the age hazard; 0 disables it.
    #[serde(default)]
    pub lifespan_median_gens: Option<f32>,
    /// Share of cells run with the hidden layer off (lesion assay); 0 disables it.
    #[serde(default)]
    pub lesion_fraction: Option<f32>,
    /// Energy a birth locks into the newborn's body; 0 makes bodies free.
    #[serde(default)]
    pub birth_body_cost: Option<f32>,
    /// Multiplier on the food influx and its standing target (1 = baseline).
    #[serde(default)]
    pub food_factor_mult: Option<f32>,
    /// Depletable plant-food resource field, mirrored from headless
    /// `--regrowth` / `--regrowth-rate` / `--regrowth-depletion`.
    #[serde(default)]
    pub regrowth: Option<bool>,
    #[serde(default)]
    pub regrowth_rate: Option<f32>,
    #[serde(default)]
    pub regrowth_depletion: Option<f32>,
    /// `FOOD_PATCH_DRIFT` override (radians per generation).
    #[serde(default)]
    pub food_patch_drift: Option<f32>,
    #[serde(default)]
    pub food_patch_contrast: Option<f32>,
    /// `FOOD_SINK_RATE` override (units per second; 0 = food floats).
    #[serde(default)]
    pub food_sink_rate: Option<f32>,
    /// `BOND_ALIGN_GAIN` override (founders' heading coupling along bonds, rad/s).
    #[serde(default)]
    pub bond_align: Option<f32>,
    /// `SIGMA_ALIGN_GAIN` override (per-birth drift of the `align_gain` gene).
    #[serde(default)]
    pub bond_align_sigma: Option<f32>,
    /// `PACK_FLANK_BONUS` override; 0 disables the flank energy bonus.
    #[serde(default)]
    pub pack_flank_bonus: Option<f32>,
    /// `SIZE_GATE_MODE` override: `"tissue"`, `"cell"` or `"symmetric"`.
    #[serde(default)]
    pub size_gate: Option<String>,
    /// `DEFENSE_FLOOR` override; 1.0 switches partner defense off.
    #[serde(default)]
    pub defense_floor: Option<f32>,
    /// `SPIKE_COST_PER_SEC` override.
    #[serde(default)]
    pub spike_cost_per_sec: Option<f32>,
    /// `SPIKE_DEFENSE_GAIN` override; 0 switches spine defense off.
    #[serde(default)]
    pub spike_defense_gain: Option<f32>,
    /// `BIRTH_NEEDS_SPACE` override: newborns need free space.
    #[serde(default)]
    pub birth_needs_space: Option<bool>,
    /// `BIRTH_SPACE_FRACTION` override.
    #[serde(default)]
    pub birth_space_fraction: Option<f32>,
}

fn default_seed() -> u64 {
    WORLD_MAP_SEED
}

impl Default for SimConfig {
    fn default() -> Self {
        Self {
            seed: WORLD_MAP_SEED,
            map_seed: None,
            mating_radius: None,
            initial_cells: None,
            max_population: None,
            initial_izhikevich_frac: 0.0,
            maze: None,
            theme: None,
            elite_reinject_fraction: None,
            brain_cost_per_util: None,
            basal_drain: None,
            lifespan_median_gens: None,
            lesion_fraction: None,
            birth_body_cost: None,
            food_factor_mult: None,
            regrowth: None,
            regrowth_rate: None,
            regrowth_depletion: None,
            food_patch_drift: None,
            food_patch_contrast: None,
            food_sink_rate: None,
            bond_align: None,
            bond_align_sigma: None,
            pack_flank_bonus: None,
            size_gate: None,
            defense_floor: None,
            spike_cost_per_sec: None,
            spike_defense_gain: None,
            birth_needs_space: None,
            birth_space_fraction: None,
        }
    }
}

impl SimConfig {
    /// Try to read `path` as JSON; on any error log a warning and fall
    /// back to defaults. Missing file is silent (treated as "user opted
    /// for defaults").
    pub(super) fn load_or_default(path: &Path) -> Self {
        match std::fs::read_to_string(path) {
            Ok(s) => match serde_json::from_str::<SimConfig>(&s) {
                Ok(cfg) => {
                    log::info!(
                        "sim config loaded from {} (seed={}, izh_frac={:.2}, maze={:?})",
                        path.display(),
                        cfg.seed,
                        cfg.initial_izhikevich_frac,
                        cfg.maze
                    );
                    cfg
                }
                Err(e) => {
                    log::warn!(
                        "sim config parse failed at {} ({}); using defaults",
                        path.display(),
                        e
                    );
                    Self::default()
                }
            },
            Err(_) => {
                log::info!(
                    "no sim config at {} — using library defaults",
                    path.display()
                );
                Self::default()
            }
        }
    }

    pub(super) fn resolved_map_seed(&self) -> u64 {
        self.map_seed.unwrap_or(WORLD_MAP_SEED)
    }

    pub(super) fn resolved_mating_radius(&self) -> f32 {
        self.mating_radius.unwrap_or(MATING_RADIUS)
    }

    pub(super) fn resolved_initial_cells(&self) -> usize {
        self.initial_cells.unwrap_or(INITIAL_CELLS)
    }

    pub(super) fn resolved_max_population(&self) -> usize {
        self.max_population.unwrap_or(MAX_POPULATION)
    }

    pub(super) fn resolved_maze(&self) -> Option<MazeDifficulty> {
        self.maze.as_deref().and_then(MazeDifficulty::parse)
    }
}
