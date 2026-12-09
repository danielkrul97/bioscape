// GPU per-cell eat_food candidate selection — mirror of headless
// `World::eat_food` Pass 1 (parallel CPU bucket-walk + ellipsoid eat_test).
// Output is the per-cell `(food_idx, value)` candidate; CPU resolves the
// race (first-cell-wins per food + cluster food share + Hebbian reward)
// in a sequential post-pass.
//
// The shader iterates the food hash buckets in (-r_cells..=r_cells)³
// around the cell's position and returns the FIRST food whose center
// lies inside the cell's pose-rotated ellipsoid (eat_factor =
// EAT_RADIUS) or within SPIKE_GRAB_RADIUS of one of its spike rods
// (`Cell::eat_test_with_spikes`). Bucket walk order is deterministic across runs (same as
// `food_spawn.wgsl`'s cell-exclusion walk), so the per-cell first match
// is reproducible without any cross-cell coordination.

const GRID_NX: i32 = 64;
const GRID_NY: i32 = 32;
const GRID_NZ: i32 = 4;
const HALF_NZ: i32 = 2;
// Mirror `CELL_RADIUS`, `SPIKE_GRAB_RADIUS` and `COMPLEXITY_GRAB_GAIN`
// (checked by a physics_utils test).
const CELL_RADIUS: f32 = 5.0;
const SPIKE_GRAB_RADIUS: f32 = 3.0;
const COMPLEXITY_GRAB_GAIN: f32 = 1.0;

// Mirrors `bioscape::food::FoodKind`: Plant = 0, Carrion = 1.
const FOOD_KIND_PLANT: u32 = 0u;
const FOOD_KIND_CARRION: u32 = 1u;

struct EatFoodParams {
    num_cells: u32,
    num_foods: u32,
    cell_size: f32,
    eat_radius: f32,
    world_half_x: f32,
    world_half_y: f32,
    world_half_z: f32,
    world_map_nx: u32,
    world_map_ny: u32,
    world_map_nz: u32,
    fixed_timestep_hz: f32,
    plant_food_value: f32,
    carrion_food_value: f32,
    food_decay_per_sec: f32,
    world_map_food_floor: f32,
    world_map_food_amp: f32,
}

@group(0) @binding(0) var<uniform> params: EatFoodParams;
@group(0) @binding(1) var<storage, read> cell_positions: array<f32>;
@group(0) @binding(2) var<storage, read> cell_headings: array<f32>;
@group(0) @binding(3) var<storage, read> cell_pitches: array<f32>;
@group(0) @binding(4) var<storage, read> cell_body_dims: array<f32>;
@group(0) @binding(5) var<storage, read> cell_carnivore: array<f32>;
@group(0) @binding(6) var<storage, read> cell_max_axes: array<f32>;
@group(0) @binding(7) var<storage, read> food_positions: array<f32>;
@group(0) @binding(8) var<storage, read> food_kinds: array<u32>;
@group(0) @binding(9) var<storage, read> food_age_ticks: array<u32>;
@group(0) @binding(10) var<storage, read> hash_offsets: array<u32>;
@group(0) @binding(11) var<storage, read> hash_sorted: array<u32>;
@group(0) @binding(12) var<storage, read> world_map_field: array<f32>;
@group(0) @binding(13) var<storage, read_write> out_food_idx: array<u32>;
@group(0) @binding(14) var<storage, read_write> out_value: array<f32>;
// SPIKE_SLOTS × (length, azimuth, elevation, complexity), length 0 = inactive.
@group(0) @binding(15) var<storage, read> spike_rods: array<vec4<f32>>;

fn min_image_xy(d: f32, half: f32) -> f32 {
    let w = 2.0 * half;
    if (d > half) { return d - w; }
    if (d < -half) { return d + w; }
    return d;
}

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

fn bucket_coords_of(pos: vec3<f32>) -> vec3<i32> {
    let nx = axis_bucket_count(params.world_half_x, params.cell_size);
    let ny = axis_bucket_count(params.world_half_y, params.cell_size);
    let bx = axis_bucket_of(wrap_axis(pos.x, params.world_half_x), params.world_half_x, nx);
    let by = axis_bucket_of(wrap_axis(pos.y, params.world_half_y), params.world_half_y, ny);
    let bz = clamp(i32(floor(pos.z / params.cell_size)) + HALF_NZ, 0, GRID_NZ - 1);
    return vec3<i32>(bx, by, bz);
}

// Nearest-bucket sample of WorldMap richness — mirrors `WorldMap::sample`.
// Wrap a world coordinate into [0, 2·half) before bucketing: signed `%` with a
// negative dividend is not portable across GPU stacks, so the index is made
// non-negative in float space and only clamped afterwards.
fn wrapped_axis_index(pos_axis: f32, half: f32, inv_cell: f32, n: i32) -> i32 {
    let w = 2.0 * half;
    let shifted = pos_axis + half;
    let wrapped = shifted - floor(shifted / w) * w;
    return clamp(i32(floor(wrapped * inv_cell)), 0, n - 1);
}

fn sample_world_map(pos: vec3<f32>) -> f32 {
    let nx = i32(params.world_map_nx);
    let ny = i32(params.world_map_ny);
    let nz = i32(params.world_map_nz);
    let cs_x = 2.0 * params.world_half_x / f32(nx);
    let cs_y = 2.0 * params.world_half_y / f32(ny);
    let cs_z = 2.0 * params.world_half_z / f32(nz);
    let xi = wrapped_axis_index(pos.x, params.world_half_x, 1.0 / cs_x, nx);
    let yi = wrapped_axis_index(pos.y, params.world_half_y, 1.0 / cs_y, ny);
    let zi_raw = i32(floor((pos.z + params.world_half_z) / cs_z));
    let zi = clamp(zi_raw, 0, nz - 1);
    let idx = u32(zi) * u32(nx) * u32(ny) + u32(yi) * u32(nx) + u32(xi);
    return world_map_field[idx];
}

fn food_base_value(kind: u32) -> f32 {
    if (kind == FOOD_KIND_CARRION) {
        return params.carrion_food_value;
    }
    return params.plant_food_value;
}

fn eat_efficiency(kind: u32, carnivore_score: f32) -> f32 {
    let s = clamp(carnivore_score, 0.0, 1.0);
    if (kind == FOOD_KIND_CARRION) {
        return 0.5;
    }
    return 1.0 - s;
}

@compute @workgroup_size(64)
fn eat_food(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.num_cells) {
        return;
    }
    // Default: no match. Sentinel `num_foods` (one past last valid idx)
    // is treated by the CPU race-resolution as "this cell ate nothing".
    out_food_idx[i] = params.num_foods;
    out_value[i] = 0.0;
    if (params.num_foods == 0u) {
        return;
    }

    let pos = vec3<f32>(
        cell_positions[i * 3u + 0u],
        cell_positions[i * 3u + 1u],
        cell_positions[i * 3u + 2u],
    );
    let heading = cell_headings[i];
    let pitch = cell_pitches[i];
    let body = vec3<f32>(
        cell_body_dims[i * 3u + 0u],
        cell_body_dims[i * 3u + 1u],
        cell_body_dims[i * 3u + 2u],
    );
    let carnivore = cell_carnivore[i];
    let max_axis = cell_max_axes[i];

    // Body frame (forward + right + up). Mirror of `bioscape::body_basis`.
    let cp = cos(pitch);
    let fwd = vec3<f32>(cos(heading) * cp, sin(heading) * cp, sin(pitch));
    let right = vec3<f32>(-sin(heading), cos(heading), 0.0);
    let up = vec3<f32>(
        fwd.y * right.z - fwd.z * right.y,
        fwd.z * right.x - fwd.x * right.z,
        fwd.x * right.y - fwd.y * right.x,
    );

    // Ellipsoid semi-axes (positive, EPSILON guarded). `eat_factor`
    // multiplies each body dim — matches `Cell::eat_test(food, EAT_RADIUS)`.
    let eat_f = params.eat_radius;
    let l = max(body.x * eat_f, 1e-9);
    let w = max(body.y * eat_f, 1e-9);
    let h = max(body.z * eat_f, 1e-9);
    let inv_l = 1.0 / l;
    let inv_w = 1.0 / w;
    let inv_h = 1.0 / h;

    var rod_root: array<vec3<f32>, SPIKE_SLOTS>;
    var rod_tip: array<vec3<f32>, SPIKE_SLOTS>;
    var rod_grab: array<f32, SPIKE_SLOTS>;
    var search_r = eat_f * max_axis;
    let axes = mat3x3<f32>(fwd, right, up);
    for (var s = 0u; s < SPIKE_SLOTS; s = s + 1u) {
        let spk = spike_rods[i * SPIKE_SLOTS + s];
        let rod = spike_rod(spk, heading, pitch, axes, body, CELL_RADIUS);
        rod_root[s] = rod.root;
        rod_tip[s] = rod.tip;
        rod_grab[s] = select(-1.0, SPIKE_GRAB_RADIUS * (1.0 + COMPLEXITY_GRAB_GAIN * clamp(spk.w, 0.0, 1.0)), spk.x > 0.0);
        search_r = max(search_r, length(rod.tip) + rod_grab[s]);
    }
    let r_cells = i32(ceil(search_r / params.cell_size));
    let center = bucket_coords_of(pos);
    let nx = axis_bucket_count(params.world_half_x, params.cell_size);
    let ny = axis_bucket_count(params.world_half_y, params.cell_size);
    let span_x = min(2 * r_cells + 1, nx);
    let span_y = min(2 * r_cells + 1, ny);

    // First match wins → write result + return directly. Earlier revisions
    // used an `if (found) break` chain across four nested loops; the boolean
    // propagation kept divergent lanes alive until the outermost loop exit.
    for (var dz: i32 = -r_cells; dz <= r_cells; dz = dz + 1) {
        let bz_raw = center.z + dz;
        if (bz_raw < 0 || bz_raw >= GRID_NZ) {
            continue;
        }
        let bz = bz_raw;
        for (var ky: i32 = 0; ky < span_y; ky = ky + 1) {
            let by = walk_bucket(center.y, r_cells, ky, ny);
            for (var kx: i32 = 0; kx < span_x; kx = kx + 1) {
                let bx = walk_bucket(center.x, r_cells, kx, nx);
                let b = u32(bx + by * GRID_NX + bz * GRID_NX * GRID_NY);
                let start = hash_offsets[b];
                let end = hash_offsets[b + 1u];
                for (var k = start; k < end; k = k + 1u) {
                    let f = hash_sorted[k];
                    if (f >= params.num_foods) {
                        continue;
                    }
                    let fp = vec3<f32>(
                        food_positions[f * 3u + 0u],
                        food_positions[f * 3u + 1u],
                        food_positions[f * 3u + 2u],
                    );
                    // Toroidal min-image: ghost food position in the same
                    // wraparound neighbourhood as `pos`.
                    let mdx = min_image_xy(fp.x - pos.x, params.world_half_x);
                    let mdy = min_image_xy(fp.y - pos.y, params.world_half_y);
                    let mdz = fp.z - pos.z;
                    // Body-frame projection. CPU `eat_test_pose` builds
                    // `d_par, d_right, d_up` and runs the ellipsoid form.
                    let dp = mdx * fwd.x + mdy * fwd.y + mdz * fwd.z;
                    let dr = mdx * right.x + mdy * right.y + mdz * right.z;
                    let du = mdx * up.x + mdy * up.y + mdz * up.z;
                    let dp_n = dp * inv_l;
                    let dr_n = dr * inv_w;
                    let du_n = du * inv_h;
                    var inside =
                        dp_n * dp_n + dr_n * dr_n + du_n * du_n <= 1.0;
                    let rel = vec3<f32>(mdx, mdy, mdz);
                    for (var s = 0u; s < SPIKE_SLOTS; s = s + 1u) {
                        let e = rod_tip[s] - rod_root[s];
                        let t = clamp(dot(rel - rod_root[s], e) / max(dot(e, e), 1e-12), 0.0, 1.0);
                        inside = inside || length(rel - rod_root[s] - e * t) <= rod_grab[s];
                    }
                    if (!inside) {
                        continue;
                    }
                    // First match wins. Compute value with world-map
                    // richness multiplier + age decay + eat_efficiency.
                    let kind = food_kinds[f];
                    let age_sec = f32(food_age_ticks[f]) / params.fixed_timestep_hz;
                    let value_factor = max(
                        1.0 - params.food_decay_per_sec * age_sec,
                        0.0,
                    );
                    let richness = sample_world_map(fp);
                    let multiplier = params.world_map_food_floor
                        + params.world_map_food_amp * richness;
                    let eff = eat_efficiency(kind, carnivore);
                    let value = food_base_value(kind) * multiplier * value_factor * eff;
                    out_food_idx[i] = f;
                    out_value[i] = value;
                    return;
                }
            }
        }
    }
}
