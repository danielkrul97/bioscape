// FieldGpu diffuse kernel: 7-point Jacobi stencil + multiplicative decay.
// Split from deposit so `grid_in` / `grid_out` are plain `array<u32>` —
// diffuse has no cross-thread contention (single writer per voxel), so the
// pre-split `atomicLoad` / `atomicStore` calls were pure overhead.
//
// xy toroidal (cylinder), z bounded (Neumann zero-flux). Wave 4 masked path
// treats `obstacle_mask[idx] != 0` voxels as zero-flux walls.
//
// Deposit lives in `field_deposit.wgsl` and shares the same bind group
// layout. Memory ordering between deposit and diffuse is enforced by the
// dispatch boundary (separate compute pass on the host).

struct Params {
    res_x: u32,
    res_y: u32,
    res_z: u32,
    num_sources: u32,
    diffusion: f32,
    decay: f32,
    cell_size_x: f32,
    cell_size_y: f32,
    cell_size_z: f32,
    world_half_x: f32,
    world_half_y: f32,
    world_half_z: f32,
    // Wave 4: when non-zero, masked voxels become Neumann zero-flux walls.
    mask_active: u32,
    // Sprint 202: when non-zero, the flow_field binding (6) carries a 3D
    // velocity field that drives an upwind advection step. `dt` is the
    // step length used to convert flow speed into a per-cell shift.
    flow_active: u32,
    dt: f32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
// Sources binding is required by the shared bind group layout but unused
// by diffuse (deposit owns it).
@group(0) @binding(1) var<storage, read> sources_unused: array<vec4<f32>>;
// grid_in is read-only by diffuse but the shared layout (with deposit's CAS)
// makes it writable storage — declare `read_write` to match.
@group(0) @binding(2) var<storage, read_write> grid_in: array<u32>;
@group(0) @binding(3) var<storage, read_write> grid_out: array<u32>;
@group(0) @binding(4) var<storage, read> obstacle_mask: array<u32>;
// Signed fixed-point deposit accumulator written by field_deposit.wgsl (i32
// bit pattern in a u32 buffer). Decoded and folded into the f32 grid here —
// keeps the deposit add associative (host zeroes it each step) while diffuse
// stays the single writer per voxel.
@group(0) @binding(5) var<storage, read_write> deposit_accum: array<u32>;
// Sprint 202: per-voxel flow vector (world-units / sec). `flow_active = 0`
// skips advection and leaves diffuse running like pre-S202.
@group(0) @binding(6) var<storage, read> flow_field: array<vec4<f32>>;

const DEPOSIT_FIXED_INV: f32 = 1.0 / 1048576.0;

// Effective field value = persistent f32 grid + this step's decoded deposit.
fn grid_val(idx: u32) -> f32 {
    return bitcast<f32>(grid_in[idx]) + f32(bitcast<i32>(deposit_accum[idx])) * DEPOSIT_FIXED_INV;
}

// Workgroup = one 64-voxel run along x, so a warp's loads of `grid_in` /
// `deposit_accum` are contiguous (the old 4×4×4 block touched 8 row fragments
// per warp load). Per-voxel arithmetic is unchanged.
@compute @workgroup_size(64, 1, 1)
fn diffuse(@builtin(global_invocation_id) gid: vec3<u32>) {
    let nx = params.res_x;
    let ny = params.res_y;
    let nz = params.res_z;
    let i = gid.x;
    let j = gid.y;
    let k = gid.z;
    if (i >= nx || j >= ny || k >= nz) {
        return;
    }
    let plane = nx * ny;
    let plane_k = k * plane;
    let row_jk = plane_k + j * nx;
    let idx = row_jk + i;
    let masked = params.mask_active != 0u;
    if (masked && obstacle_mask[idx] != 0u) {
        grid_out[idx] = bitcast<u32>(0.0);
        return;
    }
    let center = grid_val(idx);

    // Branchless toroidal wrap on xy.
    let i_left  = select(i - 1u, nx - 1u, i == 0u);
    let i_right = select(i + 1u, 0u,      i + 1u == nx);
    let j_up    = select(j - 1u, ny - 1u, j == 0u);
    let j_down  = select(j + 1u, 0u,      j + 1u == ny);
    // Branchless Neumann zero-flux on z.
    let k_back  = select(k - 1u, 0u,      k == 0u);
    let k_front = select(k + 1u, nz - 1u, k + 1u == nz);

    let idx_left  = row_jk + i_left;
    let idx_right = row_jk + i_right;
    let idx_up    = plane_k + j_up * nx + i;
    let idx_down  = plane_k + j_down * nx + i;
    let idx_back  = k_back * plane + j * nx + i;
    let idx_front = k_front * plane + j * nx + i;
    var left  = grid_val(idx_left);
    var right = grid_val(idx_right);
    var up    = grid_val(idx_up);
    var down  = grid_val(idx_down);
    var back  = grid_val(idx_back);
    var front = grid_val(idx_front);
    if (masked) {
        if (obstacle_mask[idx_left]  != 0u) { left  = center; }
        if (obstacle_mask[idx_right] != 0u) { right = center; }
        if (obstacle_mask[idx_up]    != 0u) { up    = center; }
        if (obstacle_mask[idx_down]  != 0u) { down  = center; }
        if (obstacle_mask[idx_back]  != 0u) { back  = center; }
        if (obstacle_mask[idx_front] != 0u) { front = center; }
    }

    // Per-axis weights make diffusion isotropic in world units on non-cubic
    // voxels; the total stays 6·diffusion, so the 1/6 stability bound holds.
    let inv2 = vec3<f32>(
        1.0 / (params.cell_size_x * params.cell_size_x),
        1.0 / (params.cell_size_y * params.cell_size_y),
        1.0 / (params.cell_size_z * params.cell_size_z),
    );
    let w = inv2 * (3.0 * params.diffusion / (inv2.x + inv2.y + inv2.z));
    var new_val = center
        + w.x * (left + right - 2.0 * center)
        + w.y * (up + down - 2.0 * center)
        + w.z * (back + front - 2.0 * center);

    // Sprint 202 — upwind advection: `c_new -= dt · (v · ∇c)`. Approximate
    // the gradient with the same six neighbors already read above by picking
    // the upwind one along each axis (the value the fluid is *flowing from*).
    // First-order upwind is dissipative but stable for arbitrary flow.
    if (params.flow_active != 0u) {
        let v = flow_field[idx].xyz;
        let cfl_x = v.x * params.dt / params.cell_size_x;
        let cfl_y = v.y * params.dt / params.cell_size_y;
        let cfl_z = v.z * params.dt / params.cell_size_z;
        // Choose upstream sample along each axis based on sign of v.
        let up_x = select(right, left, v.x >= 0.0);
        let up_y = select(down, up, v.y >= 0.0);
        let up_z = select(front, back, v.z >= 0.0);
        // |cfl|: the upstream neighbour already carries the sign of v; a signed
        // cfl would advect negative flow downstream (and anti-diffuse).
        new_val = new_val
            - abs(cfl_x) * (center - up_x)
            - abs(cfl_y) * (center - up_y)
            - abs(cfl_z) * (center - up_z);
    }

    grid_out[idx] = bitcast<u32>(new_val * params.decay);
}
