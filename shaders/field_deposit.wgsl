// Source deposit kernel for FieldGpu. Mirror of `lib::SmellField::deposit`.
//
// Determinism: sources accumulate into a fixed-point integer buffer via
// `atomicAdd`. Integer add is associative, so the per-voxel sum is identical
// regardless of the order threads land — unlike the previous CAS-based
// atomic *float* add, where FP non-associativity + race-ordered CAS made the
// grid (and every sensory gradient derived from it) non-deterministic.
// `field_diffuse` decodes this buffer and folds it into the f32 grid.

// Fixed-point scale: `amount * SCALE` truncated to i32 and added through its
// u32 bit pattern — two's-complement wrap makes u32 `atomicAdd` a signed add,
// so negative sources (cooling thermal patches) accumulate instead of being
// dropped. 2^20 keeps ~6 decimal digits with headroom against overflow.
const DEPOSIT_FIXED_SCALE: f32 = 1048576.0;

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
    mask_active: u32,
    flow_active: u32,
    dt: f32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> sources: array<vec4<f32>>;          // xyz + amount
// Bindings 2, 3, 4 are unused by deposit but declared so the layout matches
// the shared `field-bgl` (diffuse pipeline needs them). Naga prunes unused
// storage buffers from the SPIR-V so there's no runtime overhead.
@group(0) @binding(2) var<storage, read_write> grid_in_unused: array<u32>;
@group(0) @binding(3) var<storage, read_write> grid_out_unused: array<u32>;
@group(0) @binding(4) var<storage, read> obstacle_mask_unused: array<u32>;
// Fixed-point deposit accumulator (binding 5). Zeroed by the host each step.
@group(0) @binding(5) var<storage, read_write> deposit_accum: array<atomic<u32>>;
// Sprint 202: flow_field declared so the bind group layout matches diffuse;
// not read here. Naga prunes unused storage buffers.
@group(0) @binding(6) var<storage, read> flow_field_unused: array<vec4<f32>>;

// Wrap a world coordinate into [0, 2·half) before bucketing: signed `%` with a
// negative dividend is not portable across GPU stacks, so the index is made
// non-negative in float space and only clamped afterwards.
fn wrapped_axis_index(pos_axis: f32, half: f32, inv_cell: f32, n: i32) -> i32 {
    let w = 2.0 * half;
    let shifted = pos_axis + half;
    let wrapped = shifted - floor(shifted / w) * w;
    return clamp(i32(floor(wrapped * inv_cell)), 0, n - 1);
}

@compute @workgroup_size(64)
fn deposit(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.num_sources) {
        return;
    }
    let s = sources[i];
    let pos = s.xyz;
    let amount = s.w;

    let nx = i32(params.res_x);
    let ny = i32(params.res_y);
    let nz = i32(params.res_z);
    let zi = i32(floor((pos.z + params.world_half_z) / params.cell_size_z));
    if (zi < 0 || zi >= nz) {
        return;
    }
    let xi = wrapped_axis_index(pos.x, params.world_half_x, 1.0 / params.cell_size_x, nx);
    let yi = wrapped_axis_index(pos.y, params.world_half_y, 1.0 / params.cell_size_y, ny);
    let idx = u32(zi * nx * ny + yi * nx + xi);

    // Deterministic accumulation: integer atomicAdd is associative, so the
    // per-voxel sum does not depend on thread race order.
    atomicAdd(&deposit_accum[idx], bitcast<u32>(i32(amount * DEPOSIT_FIXED_SCALE)));
}
