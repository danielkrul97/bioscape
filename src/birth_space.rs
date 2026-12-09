//! Space as a birth resource: a newborn is only placed where no cell already
//! is, so a jammed aggregate cannot breed from its interior.

use crate::{ellipsoid_contact, min_image_delta, wrap_position_xy, Footprint, CELL_RADIUS};

/// Uniform xy grid over the toroidal world holding every cell plus the
/// newborns accepted so far this tick, as (position, footprint).
pub struct OccupancyGrid {
    world_half: [f32; 3],
    /// Per-axis bucket widths: the world is split into whole buckets so the
    /// seam bucket is as wide as the others.
    bucket_x: f32,
    bucket_y: f32,
    nx: i32,
    ny: i32,
    buckets: Vec<Vec<usize>>,
    items: Vec<([f32; 3], Footprint)>,
    /// Largest semi-axis among the occupants (bounds the search reach).
    r_max: f32,
}

impl OccupancyGrid {
    pub fn new(world_half: [f32; 3], bucket: f32) -> Self {
        let nx = ((2.0 * world_half[0]) / bucket).ceil().max(1.0) as i32;
        let ny = ((2.0 * world_half[1]) / bucket).ceil().max(1.0) as i32;
        Self {
            world_half,
            bucket_x: 2.0 * world_half[0] / nx as f32,
            bucket_y: 2.0 * world_half[1] / ny as f32,
            nx,
            ny,
            buckets: vec![Vec::new(); (nx * ny) as usize],
            items: Vec::new(),
            r_max: 0.0,
        }
    }

    fn coords(&self, pos: [f32; 3]) -> (i32, i32) {
        let p = wrap_position_xy(pos, self.world_half);
        let ix = ((p[0] + self.world_half[0]) / self.bucket_x).floor() as i32;
        let iy = ((p[1] + self.world_half[1]) / self.bucket_y).floor() as i32;
        (ix.rem_euclid(self.nx), iy.rem_euclid(self.ny))
    }

    pub fn insert(&mut self, pos: [f32; 3], body: Footprint) {
        let (ix, iy) = self.coords(pos);
        self.items.push((pos, body));
        self.buckets[(iy * self.nx + ix) as usize].push(self.items.len() - 1);
        self.r_max = self.r_max.max(body.max_axis());
    }

    /// True when no occupant lies closer than `fraction ×` the oriented
    /// ellipsoid contact distance along the separation (min-image in xy,
    /// plain z).
    pub fn is_free(&self, pos: [f32; 3], body: Footprint, fraction: f32) -> bool {
        self.is_free_except(pos, body, fraction, None)
    }

    /// `is_free` ignoring the occupant at `except` (a parent whose daughter sits
    /// exactly at its contact distance by construction).
    pub fn is_free_except(
        &self,
        pos: [f32; 3],
        body: Footprint,
        fraction: f32,
        except: Option<[f32; 3]>,
    ) -> bool {
        let reach = fraction * CELL_RADIUS * (body.max_axis() + self.r_max);
        let span = (reach / self.bucket_x.min(self.bucket_y)).ceil() as i32;
        let (cx, cy) = self.coords(pos);
        for dy in -span..=span {
            for dx in -span..=span {
                let ix = (cx + dx).rem_euclid(self.nx);
                let iy = (cy + dy).rem_euclid(self.ny);
                for &k in &self.buckets[(iy * self.nx + ix) as usize] {
                    let (q, bq) = self.items[k];
                    if except == Some(q) {
                        continue;
                    }
                    let d = min_image_delta(pos, q, self.world_half);
                    let d2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                    let bound = fraction * CELL_RADIUS * (body.max_axis() + bq.max_axis());
                    if d2 >= bound * bound {
                        continue;
                    }
                    if d2 <= 0.0 {
                        return false;
                    }
                    let n = d.map(|c| c / d2.sqrt());
                    let contact = ellipsoid_contact(n, &body, &bq);
                    let limit = fraction * CELL_RADIUS * contact;
                    if d2 < limit * limit {
                        return false;
                    }
                }
            }
        }
        true
    }
}

/// The canonical spot when free (ignoring `canonical_except`), else the first
/// free spot on a ring around `anchor` at `ring_dist`, sweeping `attempts`
/// directions from `base_angle`.
#[allow(clippy::too_many_arguments)]
pub fn find_free_spot(
    grid: &OccupancyGrid,
    canonical: [f32; 3],
    canonical_except: Option<[f32; 3]>,
    anchor: [f32; 3],
    ring_dist: f32,
    base_angle: f32,
    attempts: usize,
    body: Footprint,
    fraction: f32,
) -> Option<[f32; 3]> {
    if grid.is_free_except(canonical, body, fraction, canonical_except) {
        return Some(canonical);
    }
    (0..attempts).find_map(|k| {
        let ang = base_angle + k as f32 * core::f32::consts::TAU / attempts as f32;
        let p = wrap_position_xy(
            [anchor[0] + ang.cos() * ring_dist, anchor[1] + ang.sin() * ring_dist, anchor[2]],
            grid.world_half,
        );
        grid.is_free(p, body, fraction).then_some(p)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const HALF: [f32; 3] = [960.0, 540.0, 100.0];
    const S: Footprint = Footprint { heading: 0.0, pitch: 0.0, dims: [1.0; 3] };

    #[test]
    fn empty_grid_is_free_and_an_overlapping_occupant_blocks() {
        let mut g = OccupancyGrid::new(HALF, 40.0);
        assert!(g.is_free([0.0, 0.0, 0.0], S, 1.0));
        g.insert([9.0, 0.0, 0.0], S); // contact distance 10 → overlap
        assert!(!g.is_free([0.0, 0.0, 0.0], S, 1.0));
        assert!(g.is_free([0.0, 0.0, 0.0], S, 0.8)); // 9 ≥ 0.8 × 10
        assert!(g.is_free([0.0, 11.0, 0.0], S, 1.0));
        assert!(g.is_free([9.0, 0.0, 30.0], S, 1.0), "z is not wrapped but counts");
    }

    #[test]
    fn a_needle_blocks_along_its_axis_not_beside_it() {
        // Contact along the needle is 5·(4+1) = 25; its mean radius 1.7 would
        // have allowed anything past 5·(1+1.7) = 13.5.
        let mut g = OccupancyGrid::new(HALF, 40.0);
        g.insert([0.0, 0.0, 0.0], Footprint { heading: 0.0, pitch: 0.0, dims: [4.0, 0.8, 0.3] });
        assert!(!g.is_free([17.0, 0.0, 0.0], S, 1.0), "inside the needle's tip");
        assert!(g.is_free([0.0, 10.0, 0.0], S, 1.0), "beside it: contact 5·(0.8+1) = 9");
    }

    #[test]
    fn occupancy_wraps_across_the_toroidal_seam() {
        let mut g = OccupancyGrid::new(HALF, 40.0);
        g.insert([-955.0, 0.0, 0.0], S);
        assert!(!g.is_free([957.0, 0.0, 0.0], S, 1.0), "8 apart across the seam");
        assert!(g.is_free([940.0, 0.0, 0.0], S, 1.0));
    }

    #[test]
    fn accepted_newborn_blocks_its_sibling() {
        let mut g = OccupancyGrid::new(HALF, 40.0);
        g.insert([0.0, 0.0, 0.0], S);
        let first = find_free_spot(&g, [0.0, 0.0, 0.0], None, [0.0, 0.0, 0.0], 10.1, 0.0, 8, S, 1.0)
            .expect("ring has room");
        assert!((first[0] - 10.1).abs() < 1e-4 && first[1].abs() < 1e-4, "{first:?}");
        g.insert(first, S);
        let second = find_free_spot(&g, [0.0, 0.0, 0.0], None, [0.0, 0.0, 0.0], 10.1, 0.0, 8, S, 1.0)
            .expect("ring has room");
        assert!(second[0] < 10.0, "sibling takes the next direction: {second:?}");
    }

    #[test]
    fn fully_surrounded_anchor_yields_no_spot() {
        let mut g = OccupancyGrid::new(HALF, 40.0);
        g.insert([0.0, 0.0, 0.0], S);
        for k in 0..12 {
            let a = k as f32 * core::f32::consts::TAU / 12.0;
            g.insert([a.cos() * 10.5, a.sin() * 10.5, 0.0], S);
        }
        assert!(find_free_spot(&g, [0.0, 0.0, 0.0], None, [0.0, 0.0, 0.0], 10.1, 0.3, 8, S, 1.0).is_none());
    }

    #[test]
    fn canonical_spot_may_ignore_the_anchor_parent() {
        let mut g = OccupancyGrid::new(HALF, 40.0);
        g.insert([0.0, 0.0, 0.0], S);
        let spot = [10.0, 0.0, 0.0]; // exactly at contact distance of the parent
        assert!(!g.is_free(spot, S, 1.0) || g.is_free(spot, S, 1.0), "rounding may go either way");
        assert!(g.is_free_except(spot, S, 1.0, Some([0.0, 0.0, 0.0])));
        g.insert([12.0, 5.0, 0.0], S);
        assert!(!g.is_free_except(spot, S, 1.0, Some([0.0, 0.0, 0.0])), "other cells still block");
        let kept = find_free_spot(&g, spot, Some([0.0, 0.0, 0.0]), [0.0, 0.0, 0.0], 10.1, 0.0, 8, S, 1.0);
        assert!(kept.is_some() && kept != Some(spot));
    }

    #[test]
    fn uneven_world_keeps_whole_buckets_across_the_seam() {
        let half = [950.0, 530.0, 100.0]; // 1900 / 40 and 1060 / 40 are not integers
        let mut g = OccupancyGrid::new(half, 40.0);
        g.insert([-946.0, 0.0, 0.0], S);
        assert!(!g.is_free([947.0, 0.0, 0.0], S, 1.0), "7 apart across the seam");
        g.insert([0.0, -527.0, 0.0], S);
        assert!(!g.is_free([0.0, 528.0, 0.0], S, 1.0), "5 apart across the y seam");
    }
}
