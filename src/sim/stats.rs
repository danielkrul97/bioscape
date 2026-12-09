//! Population statistics shared by the headless CSV writer and the MCP
//! summaries, so both report the same numbers for the same world.

use crate::sim::{bin_unit, vertical_niche_z};
use crate::{Cell, BRAIN_INPUTS_SENSORY, WORLD_HALF};

/// Lesion assay tallies of one generation, indexed `[intact, lesioned]`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LesionTally {
    pub cell_ticks: [u64; 2],
    /// Parent credits: a mating counts once for each parent.
    pub births: [u64; 2],
    pub deaths: [u64; 2],
}

impl LesionTally {
    fn ratio(events: [u64; 2], exposure: [u64; 2]) -> Option<f64> {
        if events[0] == 0 || exposure[0] == 0 || exposure[1] == 0 {
            return None;
        }
        Some((events[1] as f64 / exposure[1] as f64) / (events[0] as f64 / exposure[0] as f64))
    }

    /// Births per cell-tick of lesioned cells relative to intact ones; 1 means
    /// the brain's computation earns no extra offspring.
    pub fn relative_fecundity(&self) -> Option<f64> {
        Self::ratio(self.births, self.cell_ticks)
    }

    pub fn relative_mortality(&self) -> Option<f64> {
        Self::ratio(self.deaths, self.cell_ticks)
    }
}

/// `cell_state` above this counts as committed to the altruist attractor.
pub const ALTRUIST_STATE_THRESHOLD: f32 = 0.6;

/// Bond-graph connected component of each cell, as the index of its root
/// cell. Union-find with path compression; O(N·MAX_BONDS·α).
pub fn bond_cluster_roots(cells: &[Cell]) -> Vec<usize> {
    let n = cells.len();
    let idx: std::collections::HashMap<u64, usize> = cells
        .iter()
        .enumerate()
        .map(|(i, c)| (c.cell_id, i))
        .collect();
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }
    for (i, c) in cells.iter().enumerate() {
        for bond in c.bonds.iter().flatten() {
            if let Some(&j) = idx.get(&bond.other_cell_id) {
                let (ri, rj) = (find(&mut parent, i), find(&mut parent, j));
                if ri != rj {
                    parent[ri] = rj;
                }
            }
        }
    }
    (0..n).map(|i| find(&mut parent, i)).collect()
}

/// Member count of every cluster, indexed by root (zero for non-roots).
pub fn cluster_sizes(roots: &[usize]) -> Vec<u32> {
    let mut sizes = vec![0u32; roots.len()];
    for &r in roots {
        sizes[r] += 1;
    }
    sizes
}

/// Largest connected component over the bond graph (= biggest multicellular
/// organism), from `bond_cluster_roots`.
pub fn largest_bond_cluster(roots: &[usize]) -> u32 {
    cluster_sizes(roots).into_iter().max().unwrap_or(0)
}

pub fn mean_std<I: IntoIterator<Item = f64>>(it: I) -> (f64, f64) {
    let mut sum = 0.0_f64;
    let mut sumsq = 0.0_f64;
    let mut n = 0_u64;
    for v in it {
        sum += v;
        sumsq += v * v;
        n += 1;
    }
    if n == 0 {
        return (0.0, 0.0);
    }
    let nf = n as f64;
    let mean = sum / nf;
    let var = (sumsq / nf - mean * mean).max(0.0);
    (mean, var.sqrt())
}

/// Sprint 142 SNN bridge: fraction of (cell, hidden_neuron) pairs whose
/// final-tick `last_hidden` magnitude crossed the `0.8` saturation
/// threshold. A passive proxy for "spike events" — high values indicate
/// the population is running brains near tanh saturation, which is what a
/// future Izhikevich + STDP path would explicitly model.
pub fn saturation_frac(cells: &[Cell]) -> f64 {
    if cells.is_empty() {
        return 0.0;
    }
    const THRESHOLD: f32 = 0.8;
    let mut saturated = 0_u64;
    let mut total = 0_u64;
    for cell in cells {
        let h_n = cell.genome.brain.hidden_n as usize;
        for h in 0..h_n {
            if cell.genome.neuron_model.activity(cell.last_hidden[h]) > THRESHOLD {
                saturated += 1;
            }
            total += 1;
        }
    }
    if total == 0 {
        0.0
    } else {
        saturated as f64 / total as f64
    }
}

/// Sprint 140: mean L2 norm of `w1` rows across the population. Each
/// cell contributes `BRAIN_HIDDEN` row norms; we average over `n_cells ×
/// BRAIN_HIDDEN` samples. With the S138 synaptic scaling cap at
/// `W_NORM_CAP = 8.0`, healthy populations sit at `1–4`; saturation toward
/// the cap signals chronic Hebbian overgrowth.
pub fn w1_row_norm_avg(cells: &[Cell]) -> f64 {
    if cells.is_empty() {
        return 0.0;
    }
    let mut sum = 0.0_f64;
    let mut count = 0_u64;
    for cell in cells {
        let h_n = cell.genome.brain.hidden_n as usize;
        for row in cell.genome.brain.w1.iter().take(h_n) {
            let sq: f64 = row.iter().map(|v| (*v as f64) * (*v as f64)).sum();
            sum += sq.sqrt();
            count += 1;
        }
    }
    if count == 0 {
        0.0
    } else {
        sum / count as f64
    }
}

/// Mean participation ratio (effective rank) of `w1` across the population.
/// Per cell `PR = (Σ‖rowᵢ‖²)² / Σᵢⱼ(rowᵢ·rowⱼ)²` over the active rows
/// `[0, hidden_n)` and active columns `[0, BRAIN_INPUTS_SENSORY + hidden_n)`
/// — dead-zone recurrent slots hold CPPN garbage on fresh cells and would
/// poison the dot products. The identity `PR = trace(G)² / ‖G‖_F²` for the
/// Gram matrix `G = W Wᵀ` yields the effective rank from pairwise dot
/// products alone, no SVD. `PR = 1` ⇒ rank-1 collapse (every hidden neuron
/// shares one receptive field); `PR → hidden_n` ⇒ fully decorrelated.
pub fn w1_effective_rank_avg(cells: &[Cell]) -> f64 {
    if cells.is_empty() {
        return 0.0;
    }
    let mut sum = 0.0_f64;
    for cell in cells {
        let h_n = cell.genome.brain.hidden_n as usize;
        if h_n == 0 {
            continue;
        }
        let active = BRAIN_INPUTS_SENSORY + h_n;
        let w1 = &cell.genome.brain.w1;
        let mut trace = 0.0_f64;
        let mut frob_sq = 0.0_f64;
        for i in 0..h_n {
            let row_i = &w1[i];
            // Diagonal: G_ii = ‖rowᵢ‖².
            let g_ii: f64 = row_i[..active]
                .iter()
                .map(|v| (*v as f64) * (*v as f64))
                .sum();
            trace += g_ii;
            frob_sq += g_ii * g_ii;
            // Off-diagonal pairs counted twice (G symmetric).
            for row_j in w1.iter().take(h_n).skip(i + 1) {
                let g_ij: f64 = (0..active).map(|k| row_i[k] as f64 * row_j[k] as f64).sum();
                frob_sq += 2.0 * g_ij * g_ij;
            }
        }
        if frob_sq > 1e-12 {
            sum += (trace * trace) / frob_sq;
        }
    }
    sum / cells.len() as f64
}

/// Sprint 203: normalized base-2 Shannon entropy of a histogram. Divided by
/// `log2(bins)` so a uniform spread returns 1.0 and a single occupied bin 0.0.
pub fn normalized_shannon(hist: &[u64]) -> f64 {
    let total: u64 = hist.iter().sum();
    let bins = hist.len();
    if total == 0 || bins <= 1 {
        return 0.0;
    }
    let t = total as f64;
    let mut h = 0.0_f64;
    for &count in hist {
        if count == 0 {
            continue;
        }
        let p = count as f64 / t;
        h -= p * p.log2();
    }
    h / (bins as f64).log2()
}

/// Sprint 203: strategy-space diversity — normalized Shannon entropy over a
/// 4×4×4 grid of (carnivore_score, vertical niche z_norm, vision_fov). 1.0 =
/// strategies spread across the whole space, 0.0 = monoculture. Complements
/// the behaviour-signal `attack_entropy` with a genotype-strategy view of how
/// the population is partitioned across ecological niches.
pub fn behavioral_entropy(cells: &[Cell]) -> f64 {
    if cells.is_empty() {
        return 0.0;
    }
    const B: usize = 4;
    let mut hist = [0_u64; B * B * B];
    for c in cells {
        let carn = bin_unit(c.genome.carnivore_score, B);
        let zb = bin_unit(vertical_niche_z(c.position, WORLD_HALF), B);
        let fb = bin_unit(c.genome.vision_fov / std::f32::consts::PI, B);
        hist[carn * B * B + zb * B + fb] += 1;
    }
    normalized_shannon(&hist)
}

/// Sprint 111: Shannon entropy histogramu `cell.last_outputs[6]` (attack signal).
/// 8 bins na intervalu [-1, 1], hodnoty mimo se clampují. Empty population → 0.0.
pub fn attack_entropy(cells: &[Cell]) -> f64 {
    if cells.is_empty() {
        return 0.0;
    }
    const BINS: usize = 8;
    let mut hist = [0_u64; BINS];
    for c in cells {
        let v = c.last_outputs[6].clamp(-1.0, 1.0);
        let mut idx = ((v + 1.0) * 0.5 * BINS as f32) as usize;
        if idx >= BINS {
            idx = BINS - 1;
        }
        hist[idx] += 1;
    }
    let total = cells.len() as f64;
    let mut h = 0.0_f64;
    for &count in hist.iter() {
        if count == 0 {
            continue;
        }
        let p = count as f64 / total;
        h -= p * p.log2();
    }
    h
}

#[cfg(test)]
mod lesion_tally_tests {
    use super::LesionTally;

    #[test]
    fn ratios_compare_per_cell_tick_rates() {
        let t = LesionTally { cell_ticks: [9_000, 1_000], births: [90, 5], deaths: [45, 10] };
        assert!((t.relative_fecundity().unwrap() - 0.5).abs() < 1e-12);
        assert!((t.relative_mortality().unwrap() - 2.0).abs() < 1e-12);
        assert_eq!(LesionTally::default().relative_fecundity(), None);
    }
}
