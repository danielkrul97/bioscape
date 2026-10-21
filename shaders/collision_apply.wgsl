// Applies the per-cell collision deltas in place and caps |v| at
// max_speed × velocity_cap_factor. Mirrors the CPU Phase-2 loop in
// `World::resolve_collisions` component for component so the uncapped path
// is bit-identical to the CPU apply.

struct ApplyParams {
    num_cells: u32,
    velocity_cap_factor: f32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> params: ApplyParams;
@group(0) @binding(1) var<storage, read_write> positions: array<f32>;
@group(0) @binding(2) var<storage, read_write> velocities: array<f32>;
@group(0) @binding(3) var<storage, read> deltas: array<f32>;
@group(0) @binding(4) var<storage, read> vel_deltas: array<f32>;
@group(0) @binding(5) var<storage, read> max_speeds: array<f32>;

@compute @workgroup_size(64)
fn apply_deltas(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.num_cells) {
        return;
    }
    let b = i * 3u;
    positions[b + 0u] = positions[b + 0u] + deltas[b + 0u];
    positions[b + 1u] = positions[b + 1u] + deltas[b + 1u];
    positions[b + 2u] = positions[b + 2u] + deltas[b + 2u];

    var vx = velocities[b + 0u] + vel_deltas[b + 0u];
    var vy = velocities[b + 1u] + vel_deltas[b + 1u];
    var vz = velocities[b + 2u] + vel_deltas[b + 2u];
    let v_mag_sq = vx * vx + vy * vy + vz * vz;
    let v_cap = max_speeds[i] * params.velocity_cap_factor;
    let v_cap_sq = v_cap * v_cap;
    if (v_mag_sq > v_cap_sq && v_mag_sq > 1e-8) {
        let scale = v_cap / sqrt(v_mag_sq);
        vx = vx * scale;
        vy = vy * scale;
        vz = vz * scale;
    }
    velocities[b + 0u] = vx;
    velocities[b + 1u] = vy;
    velocities[b + 2u] = vz;
}
