// GPU counting sort over a fixed bucket grid:
//   count       — per cell, atomicAdd(counts[bucket]).
//   prefix_sum  — exclusive scan of counts → offsets, and reset counts to 0
//                 so scatter can reuse the buffer as a per-bucket write
//                 cursor. Two-phase workgroup-parallel scan; see kernel.
//   scatter     — atomicAdd(counts[bucket]) yields write_pos relative to
//                 offsets[bucket]; sorted_cells[write_pos] = cell_idx.
//
// Bucket storage is fixed at 64×32×4 = 8192 buckets. The populated xy extent
// is derived from the world (`axis_bucket_count`): ±960 / ±540 at cell_size 64
// fills 30 × 16 of the 64 × 32 xy slots, so index wrap lands on the world
// seam. z covers ±128 world units and is clamped, not wrapped.

const GRID_NX: i32 = 64;
const GRID_NY: i32 = 32;
const GRID_NZ: i32 = 4;
const HALF_NZ: i32 = 2;
const NUM_BUCKETS: u32 = 8192u; // GRID_NX * GRID_NY * GRID_NZ

// Workgroup-parallel scan tuning: SCAN_WG threads, ELEMS_PER_THREAD per thread.
// Product must equal NUM_BUCKETS so the dispatch covers the whole grid.
const SCAN_WG: u32 = 256u;
const ELEMS_PER_THREAD: u32 = 32u; // SCAN_WG * ELEMS_PER_THREAD = NUM_BUCKETS

struct Params {
    num_cells: u32,
    cell_size: f32,
    world_half_x: f32,
    world_half_y: f32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> positions: array<f32>;
@group(0) @binding(2) var<storage, read_write> counts: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> offsets: array<u32>;
@group(0) @binding(4) var<storage, read_write> sorted_cells: array<u32>;

// Toroidal bucket axis. The bucket count is derived from the world extent so
// that index wrap coincides with the world seam: n = floor(2·half / cell_size)
// equal-width buckets of 2·half / n (≥ cell_size), so a walk radius of
// ceil(R / cell_size) buckets still covers R. Only the first n ≤ GRID_N slots
// per axis are populated.
fn axis_bucket_count(half: f32, cell_size: f32) -> i32 {
    return max(i32(floor(2.0 * half / cell_size + 1e-3)), 1);
}

fn wrap_axis(pos: f32, half: f32) -> f32 {
    let w = 2.0 * half;
    return pos - floor((pos + half) / w) * w;
}

fn axis_bucket_of(pos_w: f32, half: f32, n: i32) -> i32 {
    let cs_eff = 2.0 * half / f32(n);
    return clamp(i32(floor((pos_w + half) / cs_eff)), 0, n - 1);
}

// Bucket visited at step k of a toroidal walk spanning min(2·r_cells + 1, n)
// buckets around `center` — every bucket is hit at most once for any radius.
// The dividend is biased by a multiple of n so `%` never sees a negative lhs:
// signed `%` with a negative dividend wraps as unsigned on some GPU stacks.
fn walk_bucket(center: i32, r_cells: i32, k: i32, n: i32) -> i32 {
    let bias = n * (r_cells / n + 1);
    return (center - r_cells + k + bias) % n;
}

// XY uses toroidal wrap (cylinder topology); Z is bounded by the floor/ceiling
// clamp below.
fn bucket_id_of(pos: vec3<f32>) -> u32 {
    let nx = axis_bucket_count(params.world_half_x, params.cell_size);
    let ny = axis_bucket_count(params.world_half_y, params.cell_size);
    let bx = axis_bucket_of(wrap_axis(pos.x, params.world_half_x), params.world_half_x, nx);
    let by = axis_bucket_of(wrap_axis(pos.y, params.world_half_y), params.world_half_y, ny);
    let bz = clamp(i32(floor(pos.z / params.cell_size)) + HALF_NZ, 0, GRID_NZ - 1);
    return u32(bx + by * GRID_NX + bz * GRID_NX * GRID_NY);
}

@compute @workgroup_size(64)
fn count(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.num_cells) {
        return;
    }
    let pos = vec3<f32>(
        positions[i * 3u + 0u],
        positions[i * 3u + 1u],
        positions[i * 3u + 2u],
    );
    let b = bucket_id_of(pos);
    atomicAdd(&counts[b], 1u);
}

// Three-phase workgroup-parallel exclusive scan over NUM_BUCKETS = 8192.
// Phase 1: each thread serially scans its ELEMS_PER_THREAD slice, resetting
//   counts to 0 along the way, and writes its slice total to `partial[tid]`.
// Phase 2: Hillis-Steele inclusive scan over `partial[0..SCAN_WG]` —
//   log2(256) = 8 parallel steps instead of a 256-element serial loop in
//   thread 0. Then convert inclusive → exclusive by subtracting each
//   thread's own slice total. Saves the serial bottleneck at the cost of
//   16 barriers + 8 register writes per thread.
// Phase 3: each thread reads its block_offset = partial[tid] and writes
//   block_offset + local[k] to offsets[base + k] for k in 0..ELEMS_PER_THREAD.
// Host already dispatches (1, 1, 1) — workgroup_size(SCAN_WG) makes the
// single workgroup multi-threaded; no host change required.
var<workgroup> partial: array<u32, 256>;

@compute @workgroup_size(256)
fn prefix_sum(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let base = tid * ELEMS_PER_THREAD;

    var local: array<u32, 32>;
    var sum: u32 = 0u;
    for (var k: u32 = 0u; k < ELEMS_PER_THREAD; k = k + 1u) {
        let c = atomicLoad(&counts[base + k]);
        local[k] = sum;
        sum = sum + c;
        atomicStore(&counts[base + k], 0u);
    }
    partial[tid] = sum;
    workgroupBarrier();

    // Hillis-Steele inclusive scan: log2(SCAN_WG) parallel passes.
    var stride: u32 = 1u;
    loop {
        if (stride >= SCAN_WG) { break; }
        let val = select(0u, partial[tid - stride], tid >= stride);
        workgroupBarrier();
        partial[tid] = partial[tid] + val;
        workgroupBarrier();
        stride = stride * 2u;
    }

    // Snapshot total and inclusive value, then convert to exclusive in-place.
    let total = partial[SCAN_WG - 1u];
    let inclusive = partial[tid];
    workgroupBarrier();
    partial[tid] = inclusive - sum;
    if (tid == 0u) {
        offsets[NUM_BUCKETS] = total;
    }
    workgroupBarrier();

    let block_offset = partial[tid];
    for (var k: u32 = 0u; k < ELEMS_PER_THREAD; k = k + 1u) {
        offsets[base + k] = block_offset + local[k];
    }
}

@compute @workgroup_size(64)
fn scatter(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.num_cells) {
        return;
    }
    let pos = vec3<f32>(
        positions[i * 3u + 0u],
        positions[i * 3u + 1u],
        positions[i * 3u + 2u],
    );
    let b = bucket_id_of(pos);
    // counts was reset to 0 by prefix_sum; here it acts as a per-bucket
    // running write cursor. The non-atomic offsets[b] read is safe because
    // the separate dispatch supplies a memory barrier between the two passes.
    let local = atomicAdd(&counts[b], 1u);
    let write_pos = offsets[b] + local;
    sorted_cells[write_pos] = i;
}

// Determinism: `scatter` assigns within-bucket slots via `atomicAdd`, so the
// order of cells inside a bucket is race-dependent. Sorting each bucket's
// slice ascending by cell index makes `sorted_cells` byte-identical across
// runs — every downstream neighbour walk (sensor, collision, predate) then
// iterates a fixed order, which keeps their per-thread FP reductions
// (`dx_acc += …`, `self_gain += …`) deterministic.
@compute @workgroup_size(64)
fn sort_buckets(@builtin(global_invocation_id) gid: vec3<u32>) {
    let b = gid.x;
    if (b >= NUM_BUCKETS) {
        return;
    }
    let start = offsets[b];
    let end = offsets[b + 1u];
    // Insertion sort — bucket occupancy is tiny (avg < 1, worst case a few
    // dozen), so O(k²) beats any parallel scheme here.
    for (var k = start + 1u; k < end; k = k + 1u) {
        let v = sorted_cells[k];
        var j = k;
        loop {
            if (j <= start) { break; }
            let prev = sorted_cells[j - 1u];
            if (prev <= v) { break; }
            sorted_cells[j] = prev;
            j = j - 1u;
        }
        sorted_cells[j] = v;
    }
}
