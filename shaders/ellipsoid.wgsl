// Oriented-ellipsoid contact geometry shared by the collision and predate
// shaders (prepended to each at pipeline creation).

// Body axes as columns: forward (yaw + pitch), right (horizontal), up — the
// pose the renderer draws; body_length / width / height lie along them.
fn body_axes(heading: f32, pitch: f32) -> mat3x3<f32> {
    let ch = cos(heading);
    let sh = sin(heading);
    let cp = cos(pitch);
    let sp = sin(pitch);
    return mat3x3<f32>(
        vec3<f32>(cp * ch, cp * sh, sp),
        vec3<f32>(-sh, ch, 0.0),
        vec3<f32>(-sp * ch, -sp * sh, cp),
    );
}

// Shape matrix S = R·diag(dims²)·Rᵀ of a body ellipsoid, R = `body_axes`.
// xᵀS⁻¹x ≤ 1 inside.
fn ellipsoid_shape(heading: f32, pitch: f32, dims: vec3<f32>) -> mat3x3<f32> {
    let r = body_axes(heading, pitch);
    let d2 = dims * dims;
    return mat3x3<f32>(r[0] * d2.x, r[1] * d2.y, r[2] * d2.z) * transpose(r);
}

// Distance from the centre to the surface along unit `n`, in units of `dims`.
fn ellipsoid_radial(n: vec3<f32>, axes: mat3x3<f32>, dims: vec3<f32>) -> f32 {
    let k = (n * axes) / dims;
    return inverseSqrt(dot(k, k));
}

// Mirrors `SPIKE_SLOTS` (checked by a physics_utils test).
const SPIKE_SLOTS: u32 = 5u;

// A spike as the rod the renderer draws: root on the body surface, tip
// `length` further out, both as world offsets from the cell centre. `spk` is
// (length, azimuth, elevation, complexity) in body units / radians.
struct SpikeRod {
    root: vec3<f32>,
    tip: vec3<f32>,
}

fn spike_rod(spk: vec4<f32>, heading: f32, pitch: f32, axes: mat3x3<f32>, dims: vec3<f32>, crc: f32) -> SpikeRod {
    let yaw = heading + spk.y;
    let pit = pitch + spk.z;
    let dir = vec3<f32>(cos(yaw) * cos(pit), sin(yaw) * cos(pit), sin(pit));
    let root = dir * (crc * ellipsoid_radial(dir, axes, dims));
    return SpikeRod(root, root + dir * (crc * spk.x));
}

// Deepest point of the segment p0 → p1 (world offsets from an ellipsoid's
// centre) in the ellipsoid's unit-sphere frame: (s, t) with s its normalised
// radius (< 1 inside) and t its segment parameter. `semi` = world semi-axes.
fn segment_ellipsoid(p0: vec3<f32>, p1: vec3<f32>, axes: mat3x3<f32>, semi: vec3<f32>) -> vec2<f32> {
    let q0 = (p0 * axes) / semi;
    let e = (p1 * axes) / semi - q0;
    let t = clamp(-dot(q0, e) / max(dot(e, e), 1e-12), 0.0, 1.0);
    return vec2<f32>(length(q0 + e * t), t);
}

// Ellipsoid support radius √(nᵀSn) along unit direction `n`. For an isotropic
// body (l=w=h=s) it is s, so the pair bound reduces to the sphere test.
fn ellipsoid_support(n: vec3<f32>, s: mat3x3<f32>) -> f32 {
    return sqrt(dot(n, s * n));
}

// Relative margin for "touching": collision rests a pair exactly at contact,
// so tests at that distance need ~1000× the f32 rounding or rounding decides.
// Far below one tick of separation at any real speed.
const CONTACT_SLACK: f32 = 1.001;

// Golden-section steps of the Perram–Wertheim maximisation below; mirrored by
// `PW_ITERS` in `physics_utils.rs` so CPU and GPU contacts agree.
const PW_ITERS: u32 = 12u;
const PW_GOLDEN: f32 = 0.6180339887;

// Perram–Wertheim overlap function F(λ) = λ(1−λ)·nᵀ[λ·S_a + (1−λ)·S_b]⁻¹·n,
// the inverse via the adjugate (rows = cross products of the columns).
fn pw_overlap(lam: f32, n: vec3<f32>, sa: mat3x3<f32>, sb: mat3x3<f32>) -> f32 {
    let mu = 1.0 - lam;
    let m = sa * lam + sb * mu;
    let a0 = cross(m[1], m[2]);
    let a1 = cross(m[2], m[0]);
    let a2 = cross(m[0], m[1]);
    let q = dot(n, vec3<f32>(dot(a0, n), dot(a1, n), dot(a2, n))) / dot(m[0], a0);
    return lam * mu * q;
}

// Exact touching distance of two oriented ellipsoids along unit `n` (body
// units): the centre distance at which they first touch when approaching along
// n. The support sum above is only a slab bound and leaves visible gaps between
// rotated or vertically offset bodies. F is homogeneous of degree 2 in the
// centre offset, so the contact is 1/√max F; the maximum is unique.
fn ellipsoid_contact(n: vec3<f32>, sa: mat3x3<f32>, sb: mat3x3<f32>) -> f32 {
    var lo: f32 = 0.0;
    var hi: f32 = 1.0;
    var x1 = hi - PW_GOLDEN * (hi - lo);
    var x2 = lo + PW_GOLDEN * (hi - lo);
    var f1 = pw_overlap(x1, n, sa, sb);
    var f2 = pw_overlap(x2, n, sa, sb);
    for (var it = 0u; it < PW_ITERS; it = it + 1u) {
        if (f1 < f2) {
            lo = x1;
            x1 = x2;
            f1 = f2;
            x2 = lo + PW_GOLDEN * (hi - lo);
            f2 = pw_overlap(x2, n, sa, sb);
        } else {
            hi = x2;
            x2 = x1;
            f2 = f1;
            x1 = hi - PW_GOLDEN * (hi - lo);
            f1 = pw_overlap(x1, n, sa, sb);
        }
    }
    return inverseSqrt(max(f1, f2));
}
