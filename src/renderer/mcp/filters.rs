//! Cell selection shared by the listing and editing tools.

use bioscape::sim::summary::parse_neuron_model;
use bioscape::sim::World;
use bioscape::{min_image_delta, NeuronModel, WORLD_HALF};
use rand::seq::SliceRandom;
use rustc_hash::FxHashMap;
use serde_json::Value;

use super::args::{bool_or, f32_opt, str_opt, u64_opt, usize_or, ArgResult};

#[derive(Debug, Default, Clone, PartialEq)]
pub(super) struct CellFilter {
    pub cell_ids: Option<Vec<u64>>,
    pub lineage_id: Option<u64>,
    pub species_id: Option<u32>,
    pub kin_key: Option<u64>,
    pub region: Option<(f32, f32, f32)>,
    pub min_energy: Option<f32>,
    pub max_energy: Option<f32>,
    pub min_age: Option<u64>,
    pub max_age: Option<u64>,
    pub min_bonds: Option<u32>,
    pub max_bonds: Option<u32>,
    pub min_carnivore: Option<f32>,
    pub max_carnivore: Option<f32>,
    pub neuron_model: Option<NeuronModel>,
    pub sample: Option<usize>,
    pub all: bool,
}

impl CellFilter {
    pub(super) fn parse(value: Option<&Value>) -> ArgResult<Self> {
        let Some(v) = value.filter(|v| !v.is_null()) else {
            return Ok(Self::default());
        };
        if !v.is_object() {
            return Err("`filter` must be an object".into());
        }
        let cell_ids = match v.get("cell_ids").filter(|x| !x.is_null()) {
            None => None,
            Some(Value::Array(items)) => {
                let mut ids = Vec::with_capacity(items.len());
                for item in items {
                    let id = item
                        .as_u64()
                        .or_else(|| {
                            item.as_f64()
                                .filter(|x| x.fract() == 0.0 && *x >= 0.0)
                                .map(|x| x as u64)
                        })
                        .ok_or_else(|| {
                            "`filter.cell_ids` must hold non-negative integers".to_string()
                        })?;
                    ids.push(id);
                }
                Some(ids)
            }
            Some(_) => return Err("`filter.cell_ids` must be an array".into()),
        };
        let region = match (f32_opt(v, "x")?, f32_opt(v, "y")?, f32_opt(v, "radius")?) {
            (Some(x), Some(y), Some(r)) => Some((x, y, r.max(0.0))),
            (None, None, None) => None,
            _ => {
                return Err(
                    "`filter.x`, `filter.y` and `filter.radius` must be given together".into(),
                )
            }
        };
        let neuron_model = match str_opt(v, "neuron_model")? {
            None => None,
            Some(s) => Some(parse_neuron_model(s).ok_or_else(|| {
                format!("`filter.neuron_model` {s:?} is not perceptron|izhikevich")
            })?),
        };
        Ok(Self {
            cell_ids,
            lineage_id: u64_opt(v, "lineage_id")?,
            species_id: u64_opt(v, "species_id")?.map(|s| s as u32),
            kin_key: u64_opt(v, "kin_key")?,
            region,
            min_energy: f32_opt(v, "min_energy")?,
            max_energy: f32_opt(v, "max_energy")?,
            min_age: u64_opt(v, "min_age")?,
            max_age: u64_opt(v, "max_age")?,
            min_bonds: u64_opt(v, "min_bonds")?.map(|b| b as u32),
            max_bonds: u64_opt(v, "max_bonds")?.map(|b| b as u32),
            min_carnivore: f32_opt(v, "min_carnivore")?,
            max_carnivore: f32_opt(v, "max_carnivore")?,
            neuron_model,
            sample: Some(usize_or(v, "sample", 0)?).filter(|&n| n > 0),
            all: bool_or(v, "all", false)?,
        })
    }

    /// True when nothing narrows the population and `all` was not stated —
    /// edits refuse such a filter so a forgotten argument cannot touch
    /// every cell.
    pub(super) fn is_unbounded(&self) -> bool {
        !self.all
            && self.cell_ids.is_none()
            && self.lineage_id.is_none()
            && self.species_id.is_none()
            && self.kin_key.is_none()
            && self.region.is_none()
            && self.min_energy.is_none()
            && self.max_energy.is_none()
            && self.min_age.is_none()
            && self.max_age.is_none()
            && self.min_bonds.is_none()
            && self.max_bonds.is_none()
            && self.min_carnivore.is_none()
            && self.max_carnivore.is_none()
            && self.neuron_model.is_none()
            && self.sample.is_none()
    }

    /// Matching slot indices in ascending order (after an optional random
    /// subsample).
    pub(super) fn select(&self, world: &World) -> Vec<usize> {
        let cells = &world.cells;
        let mut candidates: Vec<usize> = match &self.cell_ids {
            Some(ids) => {
                let index: FxHashMap<u64, usize> = cells
                    .iter()
                    .enumerate()
                    .map(|(i, c)| (c.cell_id, i))
                    .collect();
                let mut found: Vec<usize> =
                    ids.iter().filter_map(|id| index.get(id).copied()).collect();
                found.sort_unstable();
                found.dedup();
                found
            }
            None => (0..cells.len()).collect(),
        };
        candidates.retain(|&i| {
            let c = &cells[i];
            if self.lineage_id.is_some_and(|l| c.lineage_id != l) {
                return false;
            }
            if self.species_id.is_some_and(|s| c.species_id != s) {
                return false;
            }
            if self.kin_key.is_some_and(|k| c.kin_key != k) {
                return false;
            }
            if let Some((x, y, r)) = self.region {
                let d = min_image_delta(c.position, [x, y, c.position[2]], WORLD_HALF);
                if d[0] * d[0] + d[1] * d[1] > r * r {
                    return false;
                }
            }
            if self.min_energy.is_some_and(|e| c.energy < e)
                || self.max_energy.is_some_and(|e| c.energy > e)
            {
                return false;
            }
            if self.min_age.is_some_and(|a| c.age < a) || self.max_age.is_some_and(|a| c.age > a) {
                return false;
            }
            let bonds = c.n_bonds();
            if self.min_bonds.is_some_and(|b| bonds < b)
                || self.max_bonds.is_some_and(|b| bonds > b)
            {
                return false;
            }
            let carn = c.genome.carnivore_score;
            if self.min_carnivore.is_some_and(|v| carn < v)
                || self.max_carnivore.is_some_and(|v| carn > v)
            {
                return false;
            }
            if self
                .neuron_model
                .is_some_and(|m| c.genome.neuron_model != m)
            {
                return false;
            }
            true
        });
        if let Some(n) = self.sample {
            if n < candidates.len() {
                candidates.shuffle(&mut rand::rng());
                candidates.truncate(n);
                candidates.sort_unstable();
            }
        }
        candidates
    }
}
