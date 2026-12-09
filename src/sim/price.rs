//! Price-equation decomposition of the per-generation change of a trait mean
//! under overlapping generations: births and deaths happen every tick, so a
//! generation window is "cells alive at its start" → "survivors ∪ children
//! born during the window and still alive at its end".

use rustc_hash::FxHashSet;

/// Traits decomposed each generation: `hidden_n`, CPPN node count, `align_gain`.
pub const PRICE_TRAITS: usize = 3;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PriceTerms {
    /// Viability selection: start cells that survived, and newborns that
    /// survived to the window end.
    pub sel_surv: f64,
    /// Fecundity selection: offspring-weighted (mid-)parent mean vs start mean.
    pub sel_repro: f64,
    /// Transmission bias: child at birth vs its (mid-)parent (mutation,
    /// crossover, elite reinjection).
    pub trans: f64,
    /// The elite-reinjection share of `trans` (already counted in it).
    pub trans_reinject: f64,
}

impl PriceTerms {
    pub fn total(&self) -> f64 {
        self.sel_surv + self.sel_repro + self.trans
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PriceBirth {
    /// Mid-parent value for a mating, the parent's value for a division.
    pub parent: f64,
    pub child: f64,
    /// The child adopted an archived elite genome instead of the crossover.
    pub reinjected: bool,
}

fn mean(xs: impl Iterator<Item = f64>) -> Option<f64> {
    let (sum, n) = xs.fold((0.0, 0usize), |(s, n), x| (s + x, n + 1));
    (n > 0).then(|| sum / n as f64)
}

/// Splits `mean(survivors ∪ children_alive) − mean(start)` exactly into the
/// three terms. Each term is weighted by its share of the end population, so
/// the terms add up to the measured change instead of being three unrelated
/// differences of means.
pub fn price_decompose(
    start: &[f64],
    survivors: &[f64],
    births: &[PriceBirth],
    children_alive: &[f64],
) -> PriceTerms {
    let Some(z_start) = mean(start.iter().copied()) else {
        return PriceTerms::default();
    };
    let n_end = survivors.len() + children_alive.len();
    if n_end == 0 {
        return PriceTerms::default();
    }
    let f_surv = survivors.len() as f64 / n_end as f64;
    let f_child = children_alive.len() as f64 / n_end as f64;
    let adult = mean(survivors.iter().copied()).map_or(0.0, |z| f_surv * (z - z_start));
    let (Some(z_parent), Some(z_born), Some(z_alive)) = (
        mean(births.iter().map(|b| b.parent)),
        mean(births.iter().map(|b| b.child)),
        mean(children_alive.iter().copied()),
    ) else {
        return PriceTerms {
            sel_surv: adult,
            ..PriceTerms::default()
        };
    };
    let reinject_shift: f64 = births
        .iter()
        .filter(|b| b.reinjected)
        .map(|b| b.child - b.parent)
        .sum();
    PriceTerms {
        sel_surv: adult + f_child * (z_alive - z_born),
        sel_repro: f_child * (z_parent - z_start),
        trans: f_child * (z_born - z_parent),
        trans_reinject: f_child * reinject_shift / births.len() as f64,
    }
}

/// Bookkeeping for one generation window, keyed by `cell_id` because the death
/// pass `swap_remove`s cells and indices do not survive a tick.
#[derive(Clone, Debug, Default)]
pub struct PriceWindow {
    start_ids: FxHashSet<u64>,
    start_values: Vec<[f64; PRICE_TRAITS]>,
    births: Vec<(u64, [PriceBirth; PRICE_TRAITS])>,
}

impl PriceWindow {
    pub fn open(cells: impl Iterator<Item = (u64, [f64; PRICE_TRAITS])>) -> Self {
        let mut w = Self::default();
        for (id, v) in cells {
            w.start_ids.insert(id);
            w.start_values.push(v);
        }
        w
    }

    pub fn record_birth(
        &mut self,
        child_id: u64,
        parent: [f64; PRICE_TRAITS],
        child: [f64; PRICE_TRAITS],
        reinjected: bool,
    ) {
        let births = std::array::from_fn(|k| PriceBirth {
            parent: parent[k],
            child: child[k],
            reinjected,
        });
        self.births.push((child_id, births));
    }

    /// Cells that are neither a start cell nor a child born in this window
    /// (god-mode spawns) are left out of the end population.
    pub fn close(
        &self,
        cells: impl Iterator<Item = (u64, [f64; PRICE_TRAITS])>,
    ) -> [PriceTerms; PRICE_TRAITS] {
        let born: FxHashSet<u64> = self.births.iter().map(|(id, _)| *id).collect();
        let mut survivors: [Vec<f64>; PRICE_TRAITS] = Default::default();
        let mut children_alive: [Vec<f64>; PRICE_TRAITS] = Default::default();
        for (id, v) in cells {
            let bucket = if self.start_ids.contains(&id) {
                &mut survivors
            } else if born.contains(&id) {
                &mut children_alive
            } else {
                continue;
            };
            for k in 0..PRICE_TRAITS {
                bucket[k].push(v[k]);
            }
        }
        std::array::from_fn(|k| {
            let start: Vec<f64> = self.start_values.iter().map(|v| v[k]).collect();
            let births: Vec<PriceBirth> = self.births.iter().map(|(_, b)| b[k]).collect();
            price_decompose(&start, &survivors[k], &births, &children_alive[k])
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mean_of(xs: &[f64]) -> f64 {
        xs.iter().sum::<f64>() / xs.len() as f64
    }

    #[test]
    fn price_terms_sum_to_delta_mean() {
        let start = [20.0, 22.0, 24.0, 26.0, 30.0];
        let survivors = [24.0, 26.0, 30.0];
        let births = [
            PriceBirth {
                parent: 27.0,
                child: 28.0,
                reinjected: false,
            },
            PriceBirth {
                parent: 30.0,
                child: 29.0,
                reinjected: false,
            },
            PriceBirth {
                parent: 25.0,
                child: 25.0,
                reinjected: false,
            },
            PriceBirth {
                parent: 21.0,
                child: 20.0,
                reinjected: false,
            },
        ];
        // The last two newborns died within the window.
        let children_alive = [28.0, 29.0];
        let t = price_decompose(&start, &survivors, &births, &children_alive);
        let end: Vec<f64> = survivors.iter().chain(&children_alive).copied().collect();
        let delta = mean_of(&end) - mean_of(&start);
        assert!((t.total() - delta).abs() < 1e-12, "{t:?} vs Δ {delta}");
        assert!(t.sel_surv > 0.0 && t.sel_repro > 0.0);
        assert!(t.trans < 0.0, "children fell below parents: {t:?}");
    }

    #[test]
    fn price_terms_are_zero_without_variance() {
        let births = [PriceBirth {
            parent: 24.0,
            child: 24.0,
            reinjected: false,
        }; 3];
        let t = price_decompose(&[24.0; 6], &[24.0; 4], &births, &[24.0; 2]);
        assert_eq!(t, PriceTerms::default());
    }

    #[test]
    fn price_terms_without_births_are_pure_survival() {
        let t = price_decompose(&[10.0, 20.0], &[20.0], &[], &[]);
        assert_eq!(
            t,
            PriceTerms {
                sel_surv: 5.0,
                ..PriceTerms::default()
            }
        );
    }

    #[test]
    fn price_window_tracks_cells_by_id() {
        let mut w = PriceWindow::open([(1, [10.0, 5.0, 1.0]), (2, [20.0, 7.0, 1.0])].into_iter());
        w.record_birth(3, [20.0, 7.0, 1.0], [21.0, 9.0, 1.0], false);
        w.record_birth(4, [20.0, 7.0, 1.0], [19.0, 6.0, 1.0], true);
        // Cell 1 died, child 4 died, cell 99 is an unrelated spawn.
        let end = [
            (2, [20.0, 7.0, 1.0]),
            (3, [21.0, 9.0, 1.0]),
            (99, [1000.0, 1000.0, 1000.0]),
        ];
        let terms = w.close(end.into_iter());
        for (k, t) in terms.iter().enumerate() {
            let start = [[10.0, 5.0, 1.0][k], [20.0, 7.0, 1.0][k]];
            let kept = [[20.0, 7.0, 1.0][k], [21.0, 9.0, 1.0][k]];
            let delta = mean_of(&kept) - mean_of(&start);
            assert!(
                (t.total() - delta).abs() < 1e-12,
                "trait {k}: {t:?} vs Δ {delta}"
            );
        }
        assert!((terms[0].trans - 0.0).abs() < 1e-12);
        assert!((terms[1].trans - 0.25).abs() < 1e-12);
        // Child 4 (reinjected) sits 1 below its parent on both traits; half
        // the births, half the end population.
        assert!((terms[0].trans_reinject + 0.25).abs() < 1e-12);
        assert!((terms[1].trans_reinject + 0.25).abs() < 1e-12);
        assert_eq!(terms[2], PriceTerms::default());
    }
}
