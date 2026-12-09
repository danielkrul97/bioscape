use serde::{Deserialize, Serialize};

use crate::REGROWTH_CELL_SIZE;

/// Depletable XY resource field `r ∈ [0, 1]` gating plant-food spawning.
/// Eating depletes the eaten food's grid cell; every cell regrows
/// logistically toward 1. Row-major (`y * nx + x`), toroidal in XY.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResourceField {
    pub nx: usize,
    pub ny: usize,
    pub cell_size: f32,
    pub half_x: f32,
    pub half_y: f32,
    values: Vec<f32>,
}

impl ResourceField {
    pub fn new(half_x: f32, half_y: f32) -> Self {
        Self::with_cell_size(half_x, half_y, REGROWTH_CELL_SIZE)
    }

    pub fn with_cell_size(half_x: f32, half_y: f32, cell_size: f32) -> Self {
        assert!(half_x > 0.0 && half_y > 0.0 && cell_size > 0.0);
        let nx = ((2.0 * half_x / cell_size).ceil() as usize).max(1);
        let ny = ((2.0 * half_y / cell_size).ceil() as usize).max(1);
        Self {
            nx,
            ny,
            cell_size,
            half_x,
            half_y,
            values: vec![1.0; nx * ny],
        }
    }

    /// Mirrors `wrapped_axis_index` in `food_spawn.wgsl` so the CPU depletes
    /// exactly the bucket the spawn shader samples.
    pub fn index_for(&self, x: f32, y: f32) -> usize {
        let inv = 1.0 / self.cell_size;
        let xi = wrapped_axis_index(x, self.half_x, inv, self.nx);
        let yi = wrapped_axis_index(y, self.half_y, inv, self.ny);
        yi * self.nx + xi
    }

    pub fn get(&self, x: f32, y: f32) -> f32 {
        self.values[self.index_for(x, y)]
    }

    pub fn deplete(&mut self, pos: [f32; 3], amount: f32) {
        let i = self.index_for(pos[0], pos[1]);
        self.values[i] = (self.values[i] - amount).max(0.0);
    }

    /// Logistic regrowth `r += rate·dt·(1 − r)`; `rate·dt ≤ 1` keeps it ≤ 1.
    pub fn step(&mut self, dt: f32, rate: f32) {
        let k = (rate * dt).clamp(0.0, 1.0);
        for r in &mut self.values {
            *r = (*r + k * (1.0 - *r)).min(1.0);
        }
    }

    pub fn mean(&self) -> f32 {
        let sum: f64 = self.values.iter().map(|&r| r as f64).sum();
        (sum / self.values.len() as f64) as f32
    }

    pub fn min(&self) -> f32 {
        self.values.iter().copied().fold(f32::INFINITY, f32::min)
    }

    pub fn frac_below(&self, threshold: f32) -> f32 {
        let n = self.values.iter().filter(|&&r| r < threshold).count();
        n as f32 / self.values.len() as f32
    }

    pub fn as_slice(&self) -> &[f32] {
        &self.values
    }
}

fn wrapped_axis_index(pos: f32, half: f32, inv_cell: f32, n: usize) -> usize {
    let w = 2.0 * half;
    let shifted = pos + half;
    let wrapped = shifted - (shifted / w).floor() * w;
    ((wrapped * inv_cell).floor().max(0.0) as usize).min(n - 1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::WORLD_HALF;

    #[test]
    fn default_world_grid_is_derived_from_world_half() {
        let f = ResourceField::new(WORLD_HALF[0], WORLD_HALF[1]);
        assert_eq!(
            f.nx,
            (2.0 * WORLD_HALF[0] / REGROWTH_CELL_SIZE).ceil() as usize
        );
        assert_eq!(
            f.ny,
            (2.0 * WORLD_HALF[1] / REGROWTH_CELL_SIZE).ceil() as usize
        );
        assert_eq!(f.as_slice().len(), f.nx * f.ny);
        assert!(f.as_slice().iter().all(|&r| r == 1.0));
    }

    #[test]
    fn non_divisible_extent_rounds_cell_count_up() {
        let f = ResourceField::with_cell_size(25.0, 10.0, 20.0);
        assert_eq!((f.nx, f.ny), (3, 1));
        assert_eq!(f.index_for(24.9, 0.0), 2);
    }

    #[test]
    fn index_wraps_toroidally_at_the_edges() {
        let f = ResourceField::with_cell_size(100.0, 50.0, 20.0);
        assert_eq!((f.nx, f.ny), (10, 5));
        assert_eq!(f.index_for(-100.0, -50.0), 0);
        assert_eq!(f.index_for(-80.1, -50.0), 0);
        assert_eq!(f.index_for(-80.0, -50.0), 1);
        assert_eq!(f.index_for(99.9, 49.9), 4 * 10 + 9);
        // +half is the seam: it is the same point as -half.
        assert_eq!(f.index_for(100.0, 50.0), 0);
        assert_eq!(f.index_for(100.5, 0.0), f.index_for(-99.5, 0.0));
        assert_eq!(f.index_for(-100.5, 0.0), f.index_for(99.5, 0.0));
        assert_eq!(f.index_for(0.0, -50.5), f.index_for(0.0, 49.5));
        assert_eq!(f.index_for(0.0, 50.5), f.index_for(0.0, -49.5));
        assert_eq!(f.index_for(350.0, 0.0), f.index_for(150.0, 0.0));
    }

    #[test]
    fn deplete_hits_only_its_cell_and_clamps_at_zero() {
        let mut f = ResourceField::with_cell_size(100.0, 50.0, 20.0);
        f.deplete([5.0, 5.0, 77.0], 0.3);
        let i = f.index_for(5.0, 5.0);
        assert!((f.as_slice()[i] - 0.7).abs() < 1e-6);
        assert_eq!(
            f.as_slice().iter().filter(|&&r| r < 1.0).count(),
            1,
            "only the eaten cell is depleted"
        );
        for _ in 0..10 {
            f.deplete([5.0, 5.0, 0.0], 0.3);
        }
        assert_eq!(f.as_slice()[i], 0.0);
        assert_eq!(f.min(), 0.0);
        assert!((f.frac_below(0.2) - 1.0 / 50.0).abs() < 1e-6);
    }

    #[test]
    fn step_moves_toward_one_and_never_exceeds_it() {
        let mut f = ResourceField::with_cell_size(100.0, 50.0, 20.0);
        f.deplete([0.0, 0.0, 0.0], 1.0);
        f.deplete([40.0, 0.0, 0.0], 0.5);
        let a = f.index_for(0.0, 0.0);
        let b = f.index_for(40.0, 0.0);
        let mut prev = (f.as_slice()[a], f.as_slice()[b]);
        for _ in 0..2000 {
            f.step(1.0 / 60.0, 0.5);
            let cur = (f.as_slice()[a], f.as_slice()[b]);
            assert!(cur.0 >= prev.0 && cur.1 >= prev.1);
            assert!(f.as_slice().iter().all(|&r| r <= 1.0));
            prev = cur;
        }
        assert!(prev.0 > 0.99 && prev.1 > 0.99);
        // Logistic step from 0: r = 1 − (1 − k)^n, not a linear ramp.
        let mut g = ResourceField::with_cell_size(100.0, 50.0, 20.0);
        g.deplete([0.0, 0.0, 0.0], 1.0);
        g.step(1.0, 0.25);
        assert!((g.get(0.0, 0.0) - 0.25).abs() < 1e-6);
        g.step(1.0, 0.25);
        assert!((g.get(0.0, 0.0) - 0.4375).abs() < 1e-6);
        // Oversized rate·dt is clamped instead of overshooting.
        g.step(10.0, 1.0);
        assert_eq!(g.get(0.0, 0.0), 1.0);
    }

    #[test]
    fn identical_sequences_are_bit_identical() {
        let run = || {
            let mut f = ResourceField::new(WORLD_HALF[0], WORLD_HALF[1]);
            for t in 0..500 {
                let x = (t as f32 * 37.3) % 1900.0 - 950.0;
                let y = (t as f32 * 11.7) % 1000.0 - 500.0;
                f.deplete([x, y, 0.0], 0.05);
                f.step(1.0 / 60.0, crate::REGROWTH_RATE_PER_SEC);
            }
            f
        };
        let (a, b) = (run(), run());
        assert!(a.as_slice().iter().any(|&r| r < 1.0));
        let bits = |f: &ResourceField| f.as_slice().iter().map(|r| r.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&a), bits(&b));
    }

    #[test]
    fn serde_round_trip_preserves_field() {
        let mut f = ResourceField::new(WORLD_HALF[0], WORLD_HALF[1]);
        f.deplete([12.0, -300.0, 0.0], 0.4);
        f.deplete([-950.0, 530.0, 0.0], 0.9);
        f.step(0.3, 0.05);
        let bytes = bincode::serialize(&f).expect("serialize");
        let back: ResourceField = bincode::deserialize(&bytes).expect("deserialize");
        assert_eq!(back, f);
        assert_eq!(back.as_slice(), f.as_slice());
    }
}
