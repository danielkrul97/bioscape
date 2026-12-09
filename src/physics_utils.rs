use core::f32::consts::TAU;

use crate::*;

/// Sprint 33: 3D forward unit vector z yaw + pitch. Bez roll (cells axially
/// symetrické). Pro pitch=0 redukuje na (cos(yaw), sin(yaw), 0) — backward
/// kompat s pre-Sprint-33 2D heading semantikou.
pub fn forward_vector(yaw: f32, pitch: f32) -> [f32; 3] {
    let cos_p = pitch.cos();
    [yaw.cos() * cos_p, yaw.sin() * cos_p, pitch.sin()]
}

/// Golden-section steps of the Perram–Wertheim maximisation; must match
/// `PW_ITERS` in `collision.wgsl` so CPU and GPU contacts agree.
pub const PW_ITERS: u32 = 12;
const PW_GOLDEN: f32 = 0.618_034;

type Mat3 = [[f32; 3]; 3];

fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

/// Oriented body ellipsoid: heading, pitch and semi-axes in body units — the
/// pose the renderer draws and the collision pass resolves (`ellipsoid_shape`
/// in `ellipsoid.wgsl`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Footprint {
    pub heading: f32,
    pub pitch: f32,
    pub dims: [f32; 3],
}

impl Footprint {
    pub fn sphere(r: f32) -> Self {
        Self { heading: 0.0, pitch: 0.0, dims: [r; 3] }
    }

    pub fn new(heading: f32, pitch: f32, p: &Phenotype) -> Self {
        Self { heading, pitch, dims: [p.body_length, p.body_width, p.body_height] }
    }

    pub fn of(cell: &Cell) -> Self {
        Self::new(cell.heading, cell.pitch, &cell.phenotype)
    }

    pub fn max_axis(&self) -> f32 {
        self.dims[0].max(self.dims[1]).max(self.dims[2])
    }

    /// Forward (yaw + pitch), right (horizontal) and up body axes.
    fn axes(&self) -> Mat3 {
        let (fwd, right, up) = body_basis(self.heading, self.pitch);
        [fwd, right, up]
    }

    /// Symmetric shape matrix S = R·diag(dims²)·Rᵀ (columns), R = `axes`.
    fn shape(&self) -> Mat3 {
        let axes = self.axes();
        let mut s = [[0.0; 3]; 3];
        for (k, ax) in axes.iter().enumerate() {
            let d2 = self.dims[k] * self.dims[k];
            for c in 0..3 {
                for r in 0..3 {
                    s[c][r] += d2 * ax[r] * ax[c];
                }
            }
        }
        s
    }

    /// Extent √(nᵀSn) along unit direction `n` (world frame, body units).
    pub fn support(&self, n: [f32; 3]) -> f32 {
        let s = self.shape();
        dot3(n, [dot3(s[0], n), dot3(s[1], n), dot3(s[2], n)]).sqrt()
    }

    /// Distance from the centre to the surface along unit `n`, body units.
    pub fn radial(&self, n: [f32; 3]) -> f32 {
        let a = self.axes();
        let k: [f32; 3] = core::array::from_fn(|i| dot3(n, a[i]) / self.dims[i]);
        1.0 / dot3(k, k).sqrt()
    }

    /// World-unit offsets from the centre of a spike's root (on the body
    /// surface) and tip: the rod the renderer draws as a bristle. Mirrors
    /// `spike_rod` in `ellipsoid.wgsl`.
    pub fn spike_rod(&self, spike: &Spike) -> ([f32; 3], [f32; 3]) {
        let dir = spike_direction(self.heading, self.pitch, spike);
        let root = dir.map(|c| c * CELL_RADIUS * self.radial(dir));
        let tip: [f32; 3] = core::array::from_fn(|i| root[i] + dir[i] * CELL_RADIUS * spike.length);
        (root, tip)
    }

    /// Deepest point of the segment `p0 → p1` (world offsets from this
    /// body's centre) in the body's unit-sphere frame: its normalised radius
    /// `s` (< 1 inside the body) and segment parameter `t`. Mirrors
    /// `segment_ellipsoid` in `ellipsoid.wgsl`.
    pub fn segment_depth(&self, p0: [f32; 3], p1: [f32; 3]) -> (f32, f32) {
        let a = self.axes();
        let unit = |p: [f32; 3]| -> [f32; 3] {
            core::array::from_fn(|i| dot3(p, a[i]) / (CELL_RADIUS * self.dims[i]))
        };
        let (q0, q1) = (unit(p0), unit(p1));
        let e: [f32; 3] = core::array::from_fn(|i| q1[i] - q0[i]);
        let t = (-dot3(q0, e) / dot3(e, e).max(1e-12)).clamp(0.0, 1.0);
        let q: [f32; 3] = core::array::from_fn(|i| q0[i] + e[i] * t);
        (dot3(q, q).sqrt(), t)
    }
}

/// Distance from `p` to the segment `a → b`.
pub fn point_segment_distance(p: [f32; 3], a: [f32; 3], b: [f32; 3]) -> f32 {
    let e: [f32; 3] = core::array::from_fn(|i| b[i] - a[i]);
    let ap: [f32; 3] = core::array::from_fn(|i| p[i] - a[i]);
    let t = (dot3(ap, e) / dot3(e, e).max(1e-12)).clamp(0.0, 1.0);
    let d: [f32; 3] = core::array::from_fn(|i| ap[i] - e[i] * t);
    dot3(d, d).sqrt()
}

/// Perram–Wertheim overlap function F(λ) = λ(1−λ)·nᵀ[λ·S_a + (1−λ)·S_b]⁻¹·n.
fn pw_overlap(lam: f32, n: [f32; 3], sa: &Mat3, sb: &Mat3) -> f32 {
    let mu = 1.0 - lam;
    let m: Mat3 = core::array::from_fn(|c| core::array::from_fn(|r| lam * sa[c][r] + mu * sb[c][r]));
    let a0 = cross3(m[1], m[2]);
    let a1 = cross3(m[2], m[0]);
    let a2 = cross3(m[0], m[1]);
    let q = dot3(n, [dot3(a0, n), dot3(a1, n), dot3(a2, n)]) / dot3(m[0], a0);
    lam * mu * q
}

/// Exact touching distance of two oriented ellipsoids along unit `n`, in body
/// units: the centre distance at which they first touch when approaching along
/// n. Mirrors `ellipsoid_contact` in `ellipsoid.wgsl`, same golden-section search.
pub fn ellipsoid_contact(n: [f32; 3], a: &Footprint, b: &Footprint) -> f32 {
    let (sa, sb) = (a.shape(), b.shape());
    let (mut lo, mut hi) = (0.0_f32, 1.0_f32);
    let mut x1 = hi - PW_GOLDEN * (hi - lo);
    let mut x2 = lo + PW_GOLDEN * (hi - lo);
    let mut f1 = pw_overlap(x1, n, &sa, &sb);
    let mut f2 = pw_overlap(x2, n, &sa, &sb);
    for _ in 0..PW_ITERS {
        if f1 < f2 {
            lo = x1;
            x1 = x2;
            f1 = f2;
            x2 = lo + PW_GOLDEN * (hi - lo);
            f2 = pw_overlap(x2, n, &sa, &sb);
        } else {
            hi = x2;
            x2 = x1;
            f2 = f1;
            x1 = hi - PW_GOLDEN * (hi - lo);
            f1 = pw_overlap(x1, n, &sa, &sb);
        }
    }
    1.0 / f1.max(f2).sqrt()
}

/// Touching distance of two cells' bodies along unit direction `n` — the
/// `contact_r` of `collision.wgsl`, and the length a bond pulls toward.
pub fn contact_distance(n: [f32; 3], a: &Cell, b: &Cell) -> f32 {
    CELL_RADIUS * ellipsoid_contact(n, &Footprint::of(a), &Footprint::of(b))
}

/// Sprint 121: směr spike v world frame. `azimuth_offset` přidá k yaw,
/// `elevation_offset` přidá k pitch. Pre-S121 (azimuth=elevation=0) redukuje
/// na `forward_vector` — single frontal spike.
pub fn spike_direction(yaw: f32, pitch: f32, spike: &Spike) -> [f32; 3] {
    forward_vector(yaw + spike.azimuth_offset, pitch + spike.elevation_offset)
}

/// Nearest wavenumber to `k` that fits a whole number (≥ 1) of periods across
/// a toroidal axis of half-width `half`, so `sin(k·x)` has no seam.
pub fn periodic_wavenumber(k: f32, half: f32) -> f32 {
    let span = 2.0 * half;
    let periods = (k * span / TAU).round().max(1.0);
    periods * TAU / span
}

/// Sprint 123: complexity multiplikátor na attack predation bonus.
/// `1 + COMPLEXITY_ATTACK_GAIN × complexity`. S complexity=0 vrací 1.0
/// (pre-S123 sémantika), s complexity=1 vrací 1 + COMPLEXITY_ATTACK_GAIN.
#[inline]
pub fn spike_complexity_attack_factor(complexity: f32) -> f32 {
    1.0 + COMPLEXITY_ATTACK_GAIN * complexity.clamp(0.0, 1.0)
}

/// Sprint 123: complexity multiplikátor na maintenance cost. Quadratic —
/// max-complexity (`1 + COMPLEXITY_COST_GAIN`) je výrazně dražší než
/// střední (`1 + COMPLEXITY_COST_GAIN × 0.25`), aby selekce nesložila
/// k degenerate max-complexity single-spike strategii.
#[inline]
pub fn spike_complexity_cost_factor(complexity: f32) -> f32 {
    let c = complexity.clamp(0.0, 1.0);
    1.0 + COMPLEXITY_COST_GAIN * c * c
}

/// Sprint 123: complexity multiplikátor na spike grab radius.
/// `1 + COMPLEXITY_GRAB_GAIN × complexity` — větvený spike chytá širší okolí.
#[inline]
pub fn spike_complexity_grab_factor(complexity: f32) -> f32 {
    1.0 + COMPLEXITY_GRAB_GAIN * complexity.clamp(0.0, 1.0)
}

/// Sprint 82: cost faktor pro směrový FOV. `theta` = half-angle kuželu kolem
/// `forward_vector`. Solid angle kuželu = 2π(1 − cos θ); normalizováno na
/// [0,1] (full sphere → 1, narrow → 0). Použité jako multiplikátor pro
/// `vision_radius × VISION_COST_PER_RADIUS` v `apply_energy_costs` — užší
/// kužel platí menší vision drain, ale ztrácí informace v slepém úhlu.
#[inline]
pub fn vision_fov_factor(theta: f32) -> f32 {
    let t = theta.clamp(0.0, MAX_VISION_FOV);
    (1.0 - t.cos()) * 0.5
}

/// Per-tick precomputed thermal terms shared across all cells. The diurnal
/// and seasonal phases depend only on `tick` and `generation`, so they're
/// computed once per dispatch rather than per cell. `temperature_at_z` builds
/// one of these on every call; hot loops should call `ThermalCtx::for_tick`
/// once and pass it to `temperature_at_z_with_ctx` instead.
#[derive(Debug, Clone, Copy)]
pub struct ThermalCtx {
    pub seasonal_offset: f32,
    /// `sin(TAU * diurnal_phase)` — kept un-scaled by `THERMAL_DIURNAL_AMP`
    /// so the per-cell evaluation order matches the original
    /// `temperature_at_z` formula bit-for-bit.
    pub diurnal_phase_sin: f32,
}

impl ThermalCtx {
    #[inline]
    pub fn for_tick(tick: u64, generation: u64) -> Self {
        let seasonal_phase = (generation % CYCLE_GEN_PERIOD) as f32 / CYCLE_GEN_PERIOD as f32;
        let seasonal_offset = THERMAL_SEASONAL_AMP * (TAU * seasonal_phase).sin();
        let diurnal_phase =
            (tick % THERMAL_DIURNAL_PERIOD_TICKS) as f32 / THERMAL_DIURNAL_PERIOD_TICKS as f32;
        let diurnal_phase_sin = (TAU * diurnal_phase).sin();
        Self {
            seasonal_offset,
            diurnal_phase_sin,
        }
    }
}

/// Linear z-gradient temperature: warm at the top (`+world_half[2]`), cold at
/// the bottom (`-world_half[2]`). When `world_half[2] == 0` (2D baseline) the
/// function returns `THERMAL_REF_TEMP` so `metabolism_factor` collapses to 1.
/// Layered on top: a uniform seasonal shift driven by `generation`, and a
/// surface-weighted diurnal oscillation driven by `tick`. With `tick = 0` and
/// `generation = 0` both sins are 0 and the result reduces to the pure
/// stratification.
#[inline]
pub fn temperature_at_z(z: f32, world_half: [f32; 3], tick: u64, generation: u64) -> f32 {
    temperature_at_z_with_ctx(z, world_half, &ThermalCtx::for_tick(tick, generation))
}

/// Per-cell core of `temperature_at_z`. Hot loops compute the `ThermalCtx`
/// once per tick and call this for each cell, saving two sin/modulo pairs
/// per cell.
#[inline]
pub fn temperature_at_z_with_ctx(z: f32, world_half: [f32; 3], ctx: &ThermalCtx) -> f32 {
    if world_half[2] <= 0.0 {
        return THERMAL_REF_TEMP;
    }
    let normalized = ((z / world_half[2]) + 1.0) * 0.5;
    let normalized = normalized.clamp(0.0, 1.0);
    let base = THERMAL_BOTTOM + (THERMAL_TOP - THERMAL_BOTTOM) * normalized;
    // Same evaluation order as the original `THERMAL_DIURNAL_AMP * normalized
    // * (TAU * diurnal_phase).sin()` so per-cell results stay bit-identical.
    let diurnal_offset = THERMAL_DIURNAL_AMP * normalized * ctx.diurnal_phase_sin;
    base + ctx.seasonal_offset + diurnal_offset
}

/// Sprint 85: Q10 metabolism multiplikátor. `Q10^((T − T_REF) / 10)`.
/// `T = THERMAL_REF_TEMP` → 1.0 (no-op, identický s pre-Sprint-85).
/// `T = THERMAL_TOP = 30` (REF + 13) → 2^1.3 ≈ 2.46 (warm cells drain rychleji).
/// `T = THERMAL_BOTTOM = 4` (REF − 13) → 2^−1.3 ≈ 0.41 (cold cells drain pomaleji).
#[inline]
pub fn metabolism_factor(temp: f32) -> f32 {
    THERMAL_Q10.powf((temp - THERMAL_REF_TEMP) / 10.0)
}

/// Sprint 83: per-cell cone test pro sensor gather. Vrací `true` pokud
/// kandidát ve směru `delta` (od cell k targetu) leží uvnitř FOV kuželu
/// kolem `forward`. `cos_fov_threshold` = `cos(vision_fov)` precomputed
/// jednou per cell; volání je hot-path uvnitř `for_each_in_radius_toroidal`.
/// `d2` je `delta · delta` (už spočítáno pro radius test); umožňuje výpočet
/// `|delta|` pomocí jediného sqrt.
///
/// Degenerate case `|delta| ≈ 0` (target přímo na cell pozici) vrací `true`
/// — cell vidí self-overlap region nezávisle na orientaci.
///
/// Pro `cos_fov_threshold = -1.0` (full sphere FOV) by formálně všechny
/// kandidáti procházely; caller však typicky short-circuituje přes
/// `vision_fov >= MAX_VISION_FOV` flag, takže tato funkce se ani nevolá.
#[inline]
pub fn fov_cone_accept(
    delta: [f32; 3],
    d2: f32,
    forward: [f32; 3],
    cos_fov_threshold: f32,
) -> bool {
    if d2 < 1e-12 {
        return true;
    }
    let dot = delta[0] * forward[0] + delta[1] * forward[1] + delta[2] * forward[2];
    // Místo `dot / |delta| >= threshold` porovnáváme bez dělení:
    //   threshold > 0: dot > 0 AND dot² >= threshold² × d²
    //   threshold ≤ 0: dot ≥ threshold × |delta|  → potřebujem sqrt
    // Protože threshold pochází z `cos(vision_fov)` ∈ [cos(π/12), 1] = [0.97, 1] pro
    // typické úzké FOV, plus krátkodobě může jít pod 0 při hemisphere+ FOV během
    // evoluce, používáme jednotnou cestu se sqrt — jednoznačné a numericky stable.
    let mag = d2.sqrt();
    dot >= cos_fov_threshold * mag
}

/// Sprint 41: orthonormální body frame z (yaw, pitch). `fwd` je `forward_vector`,
/// `right` je horizontální (rotace forward_xy o +90°, z=0), `up = fwd × right`.
/// Bez roll. Pro pitch=0 dává up=(0,0,1) a right čistě v xy. Použité pro
/// projekci food vektoru do body frame v ellipsoidní eat-zóně.
pub fn body_basis(yaw: f32, pitch: f32) -> ([f32; 3], [f32; 3], [f32; 3]) {
    let fwd = forward_vector(yaw, pitch);
    let right = [-yaw.sin(), yaw.cos(), 0.0];
    let up = [
        fwd[1] * right[2] - fwd[2] * right[1],
        fwd[2] * right[0] - fwd[0] * right[2],
        fwd[0] * right[1] - fwd[1] * right[0],
    ];
    (fwd, right, up)
}

/// Sprint 58: pure ellipsoid-acceptance test bez `&Cell` reference. Stejná
/// matematika jako `Cell::eat_test` ale parametrizovaná — umožňuje volat z
/// rayon par_iter snapshotu kde nedrží `&Cell` (Bevy Query lifetime).
/// `body_dims = [length, width, height]`.
pub fn eat_test_pose(
    cell_pos: [f32; 3],
    heading: f32,
    pitch: f32,
    body_dims: [f32; 3],
    food_pos: [f32; 3],
    eat_factor: f32,
) -> bool {
    let dx = food_pos[0] - cell_pos[0];
    let dy = food_pos[1] - cell_pos[1];
    let dz = food_pos[2] - cell_pos[2];
    let (fwd, right, up) = body_basis(heading, pitch);
    let d_par = dx * fwd[0] + dy * fwd[1] + dz * fwd[2];
    let d_right = dx * right[0] + dy * right[1] + dz * right[2];
    let d_up = dx * up[0] + dy * up[1] + dz * up[2];
    let l = (body_dims[0] * eat_factor).max(f32::EPSILON);
    let w = (body_dims[1] * eat_factor).max(f32::EPSILON);
    let h = (body_dims[2] * eat_factor).max(f32::EPSILON);
    (d_par / l).powi(2) + (d_right / w).powi(2) + (d_up / h).powi(2) <= 1.0
}

#[cfg(test)]
mod periodic_tests {
    use super::*;

    #[test]
    fn food_patch_wavenumber_is_seamless_on_both_axes() {
        for half in [WORLD_HALF[0], WORLD_HALF[1]] {
            let k = periodic_wavenumber(crate::FOOD_PATCH_SCALE, half);
            assert!((k / crate::FOOD_PATCH_SCALE - 1.0).abs() < 0.15, "half={half} k={k}");
            for drift in [0.0_f32, 1.3] {
                let a = (k * -half + drift).sin();
                let b = (k * half + drift).sin();
                assert!((a - b).abs() < 1e-4, "half={half} seam jump {a} vs {b}");
            }
        }
        // The raw scale is not periodic across x — the bug this guards.
        let raw = crate::FOOD_PATCH_SCALE;
        assert!(((raw * -WORLD_HALF[0]).sin() - (raw * WORLD_HALF[0]).sin()).abs() > 0.1);
    }
}

#[cfg(test)]
mod contact_tests {
    use super::*;
    use core::f32::consts::{FRAC_PI_2, PI};
    use rand::{RngExt, SeedableRng};

    fn flat(heading: f32, dims: [f32; 3]) -> Footprint {
        Footprint { heading, pitch: 0.0, dims }
    }

    #[test]
    fn radial_extent_is_the_semi_axis_along_each_body_axis() {
        let body = Footprint { heading: 0.3, pitch: 0.2, dims: [2.0, 1.0, 0.5] };
        let (fwd, right, up) = body_basis(0.3, 0.2);
        for (axis, want) in [(fwd, 2.0), (right, 1.0), (up, 0.5)] {
            assert!((body.radial(axis) - want).abs() < 1e-5);
            assert!((body.radial(axis.map(|c| -c)) - want).abs() < 1e-5);
        }
    }

    #[test]
    fn spike_rod_roots_on_the_surface_and_spans_its_length() {
        let body = Footprint { heading: 0.3, pitch: 0.2, dims: [2.0, 1.0, 0.5] };
        let spike = Spike { length: 1.2, azimuth_offset: 0.7, elevation_offset: 0.3, complexity: 0.0 };
        let (root, tip) = body.spike_rod(&spike);
        let (s, _) = body.segment_depth(root, root);
        assert!((s - 1.0).abs() < 1e-5, "root at normalised radius {s}");
        let span: [f32; 3] = core::array::from_fn(|i| tip[i] - root[i]);
        assert!((dot3(span, span).sqrt() - 1.2 * CELL_RADIUS).abs() < 1e-4);
        let dir = spike_direction(0.3, 0.2, &spike);
        assert!((dot3(span, dir) - 1.2 * CELL_RADIUS).abs() < 1e-4, "rod runs along the spike");
    }

    #[test]
    fn segment_depth_finds_the_deepest_point() {
        let unit = Footprint::sphere(1.0);
        let (s, t) = unit.segment_depth([-10.0, 3.0, 0.0], [10.0, 3.0, 0.0]);
        assert!((s - 0.6).abs() < 1e-5 && (t - 0.5).abs() < 1e-5, "chord: s {s}, t {t}");
        let (s, t) = unit.segment_depth([6.0, 0.0, 0.0], [12.0, 0.0, 0.0]);
        assert!((s - 1.2).abs() < 1e-5 && t == 0.0, "outside: s {s}, t {t}");
        let needle = Footprint { heading: FRAC_PI_2, pitch: 0.0, dims: [4.0, 1.0, 1.0] };
        let (s, _) = needle.segment_depth([0.0, 19.0, 0.0], [0.0, 30.0, 0.0]);
        assert!((s - 0.95).abs() < 1e-5, "along the long axis: s {s}");
    }

    #[test]
    fn point_segment_distance_clamps_to_the_ends() {
        let (a, b) = ([0.0, 0.0, 0.0], [10.0, 0.0, 0.0]);
        assert!((point_segment_distance([5.0, 3.0, 0.0], a, b) - 3.0).abs() < 1e-6);
        assert!((point_segment_distance([14.0, 3.0, 0.0], a, b) - 5.0).abs() < 1e-6);
        assert!((point_segment_distance([-3.0, 0.0, 4.0], a, b) - 5.0).abs() < 1e-6);
    }

    fn ec(n: [f32; 3], ha: f32, da: [f32; 3], hb: f32, db: [f32; 3]) -> f32 {
        ellipsoid_contact(n, &flat(ha, da), &flat(hb, db))
    }

    /// `n` in the body frame (forward, right, up) built from yaw + pitch the
    /// way `forward_vector` does, independent of `Footprint::shape`.
    fn body_frame(n: [f32; 3], b: &Footprint) -> [f32; 3] {
        let fwd = forward_vector(b.heading, b.pitch);
        let right = [-b.heading.sin(), b.heading.cos(), 0.0];
        let up = cross3(fwd, right);
        [dot3(n, fwd), dot3(n, right), dot3(n, up)]
    }

    fn support(n: [f32; 3], heading: f32, d: [f32; 3]) -> f32 {
        support_of(n, &flat(heading, d))
    }

    fn support_of(n: [f32; 3], b: &Footprint) -> f32 {
        let k = body_frame(n, b);
        (0..3).map(|i| (k[i] * b.dims[i]).powi(2)).sum::<f32>().sqrt()
    }

    fn radial_of(n: [f32; 3], b: &Footprint) -> f32 {
        let k = body_frame(n, b);
        1.0 / (0..3).map(|i| (k[i] / b.dims[i]).powi(2)).sum::<f32>().sqrt()
    }

    fn radial(n: [f32; 3], heading: f32, d: [f32; 3]) -> f32 {
        radial_of(n, &flat(heading, d))
    }

    fn unit(v: [f32; 3]) -> [f32; 3] {
        let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        [v[0] / l, v[1] / l, v[2] / l]
    }

    #[test]
    fn spheres_touch_at_radius_sum() {
        let n = unit([0.3, -0.8, 0.5]);
        let c = ec(n, 1.1, [1.0; 3], -2.0, [2.0; 3]);
        assert!((c - 3.0).abs() < 1e-4, "{c}");
    }

    #[test]
    fn identical_bodies_touch_at_twice_the_radial_extent() {
        let dims = [0.98, 4.0, 0.3];
        let n = unit([0.636, -0.737, 0.23]);
        let c = ec(n, 1.35, dims, 1.35, dims);
        assert!((c - 2.0 * radial(n, 1.35, dims)).abs() < 1e-3, "{c}");
    }

    #[test]
    fn crossed_ellipses_touch_tip_to_side() {
        let dims = [4.0, 1.0, 1.0];
        let c = ec([1.0, 0.0, 0.0], 0.0, dims, FRAC_PI_2, dims);
        assert!((c - 5.0).abs() < 1e-3, "{c}");
    }

    #[test]
    fn contact_sits_between_radial_and_support_sums_and_is_symmetric() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(7);
        for _ in 0..500 {
            let d = |rng: &mut rand::rngs::StdRng| {
                [
                    rng.random_range(0.3_f32..4.0),
                    rng.random_range(0.8_f32..4.0),
                    rng.random_range(0.3_f32..4.0),
                ]
            };
            let body = |rng: &mut rand::rngs::StdRng| Footprint {
                heading: rng.random_range(-PI..PI),
                pitch: rng.random_range(-PITCH_LIMIT..PITCH_LIMIT),
                dims: d(rng),
            };
            let (a, b) = (body(&mut rng), body(&mut rng));
            let n = unit([
                rng.random_range(-1.0_f32..1.0),
                rng.random_range(-1.0_f32..1.0),
                rng.random_range(-1.0_f32..1.0),
            ]);
            let c = ellipsoid_contact(n, &a, &b);
            let lower = radial_of(n, &a) + radial_of(n, &b);
            let upper = support_of(n, &a) + support_of(n, &b);
            assert!(c >= lower - 1e-3 && c <= upper + 1e-3, "{lower} {c} {upper}");
            assert!((a.support(n) - support_of(n, &a)).abs() < 1e-4);
            let back = ellipsoid_contact([-n[0], -n[1], -n[2]], &b, &a);
            assert!((c - back).abs() < 1e-4);
        }
    }

    #[test]
    fn offset_plates_contact_is_well_below_the_slab_bound() {
        // The live pair that motivated the exact contact: flat discs 9 units
        // apart vertically, bonded 26 % beyond their slab "contact".
        let n = unit([0.636, -0.737, 0.23]);
        let c = ec(n, 1.346, [0.98, 4.0, 0.3], 0.781, [0.447, 3.2, 0.324]);
        let upper = support(n, 1.346, [0.98, 4.0, 0.3]) + support(n, 0.781, [0.447, 3.2, 0.324]);
        assert!(c < 0.6 * upper, "{c} vs slab {upper}");
    }

        #[test]
    fn pitched_needles_touch_tip_to_tip_along_their_tilted_axis() {
        let dims = [4.0, 0.8, 0.3];
        for pitch in [PITCH_LIMIT, -PITCH_LIMIT, 0.1] {
            let a = Footprint { heading: 0.6, pitch, dims };
            let n = forward_vector(a.heading, pitch);
            let c = ellipsoid_contact(n, &a, &a);
            assert!((c - 8.0).abs() < 1e-3, "pitch {pitch}: {c}");
            let up = a.support([0.0, 0.0, 1.0]);
            let want = (4.0 * pitch.sin()).hypot(0.3 * pitch.cos());
            assert!((up - want).abs() < 1e-4, "pitch {pitch}: vertical extent {up} vs {want}");
        }
    }

/// WGSL can't import Rust constants; these shader literals mirror them.
    #[test]
    fn shader_literals_match_their_rust_constants() {
        let collision = include_str!("../shaders/collision.wgsl");
        let slots: u32 = collision
            .split("const BOND_SLOTS: u32 = ")
            .nth(1)
            .and_then(|r| r.split('u').next())
            .and_then(|v| v.parse().ok())
            .expect("BOND_SLOTS literal");
        assert!(slots as usize >= MAX_BONDS_PER_CELL, "BOND_SLOTS {slots} < MAX_BONDS_PER_CELL");
        let predate = include_str!("../shaders/predate.wgsl");
        assert!(predate.contains(&format!("const COMPLEXITY_ATTACK_GAIN: f32 = {COMPLEXITY_ATTACK_GAIN:?};")));
        let step = include_str!("../shaders/step.wgsl");
        assert!(step.contains(&format!("const BODY_COST_EXPONENT: f32 = {BODY_COST_EXPONENT:?};")));
        let eat = include_str!("../shaders/eat_food.wgsl");
        assert!(eat.contains(&format!("const CELL_RADIUS: f32 = {CELL_RADIUS:?};")));
        assert!(eat.contains(&format!("const SPIKE_GRAB_RADIUS: f32 = {:?};", crate::SPIKE_GRAB_RADIUS)));
        assert!(eat.contains(&format!("const COMPLEXITY_GRAB_GAIN: f32 = {:?};", crate::COMPLEXITY_GRAB_GAIN)));
        let ellipsoid = include_str!("../shaders/ellipsoid.wgsl");
        assert!(ellipsoid.contains(&format!("const SPIKE_SLOTS: u32 = {}u;", crate::SPIKE_SLOTS)));
        let spawn = include_str!("../shaders/food_spawn.wgsl");
        assert!(spawn.contains(&format!("params.eat_radius * {MAX_BODY_LENGTH:?};")));
    }

    #[test]
    fn shader_uses_the_same_iteration_count() {
        let wgsl = include_str!("../shaders/ellipsoid.wgsl");
        assert!(wgsl.contains(&format!("const PW_ITERS: u32 = {PW_ITERS}u;")));
    }
}
