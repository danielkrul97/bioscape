// GPU mirror of `headless::predate` — two compute kernels:
//   herd_count — per cell, count neighbors within HERD_RADIUS (write-only).
//   attack     — per attacker (with attack > threshold), find smaller cells
//                in oriented body contact, compute gain (size + multi-spike cone +
//                herd-density dilution), atomic-add drain to victim's
//                energy_delta and damage_delta. Self-gain accumulates
//                locally, single atomic-add at the end.
//
// Energy invariant: predation only moves energy. Every hit costs the victim
// `max(predation_drain × (1 + spike_bonus) − shell × shell_absorb, 0) × def`
// and yields the attacker at most
// `predation_gain / predation_drain` of that (dilution only lowers the gain);
// the flank pass charges the victim once per rewarded attacker. A closed
// group that bites itself can therefore only lose energy.
//
// `spikes_packed` per cell = 5 × vec4 (length, azim, elev, complexity);
// `spike_counts[i]` u32 marks how many slots are active.
//
// Per-victim drain accumulates into `damage_delta` via fixed-point integer
// `atomicAdd`. Integer add is associative, so the per-victim sum is identical
// regardless of attacker race order — unlike a CAS-based atomic float add,
// where FP non-associativity made the result non-deterministic. The host
// decodes the fixed-point value back to f32 on readback.
const DAMAGE_FIXED_SCALE: f32 = 1048576.0;

const GRID_NX: i32 = 64;
const GRID_NY: i32 = 32;
const GRID_NZ: i32 = 4;
const HALF_NZ: i32 = 2;

// Mirrors `COMPLEXITY_ATTACK_GAIN` (checked by a physics_utils test).
const COMPLEXITY_ATTACK_GAIN: f32 = 0.5;

// Per-victim attacker ID slots. K = 8 is enough headroom to detect a
// bonded pair when a victim is mobbed: pack metric needs ≥1 bonded
// pair among the attackers, so as long as one such pair lands inside
// the first K slots we count it as a pack. Higher K costs n * 4 B more
// storage and proportionally longer pair scan on the CPU. K must match
// `predate.rs::MAX_ATTACKERS_PER_VICTIM`.
const MAX_ATTACKERS_PER_VICTIM: u32 = 8u;

struct PredateParams {
    num_cells: u32,
    cell_size: f32,
    cell_radius_const: f32,
    // Sprint 187: per-cell `attack_gates` + `predation_size_ratios` replace
    // the pre-S187 uniform thresholds. `defense_floor` clamps the per-victim
    // defense multiplier so a saturated pool can't invert the sign.
    defense_floor: f32,
    herd_radius_sq: f32,
    // S231: victim spines aimed at the attacker blunt the bite; 0 disables.
    spike_defense: f32,
    predation_gain: f32,
    predation_drain: f32,
    spike_dot_threshold: f32,
    spike_bonus: f32,
    dilution_k: f32,
    bonds_per_cell: u32,
    world_half_x: f32,
    world_half_y: f32,
    // 2026-10 pack hunting (see `pack_bonus`): bonus multiplier and the max
    // pairwise cosine between attacker directions that still counts as a flank.
    flank_bonus: f32,
    flank_min_cos: f32,
    // Attack signal of cell `k` is `attack_signals[k * attack_stride +
    // attack_offset]`: the dense upload binds stride 1 / offset 0, the fused
    // tick binds `CellsGpu::last_outputs` directly (BRAIN_OUTPUTS / 6).
    attack_stride: u32,
    attack_offset: u32,
    // Size-gate operands: 0 = attacker tissue vs victim cell, 1 = cell vs
    // cell, 2 = tissue vs tissue.
    size_gate_mode: u32,
    // Damage each bite loses to the victim's shell, per unit thickness.
    shell_absorb: f32,
}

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

@group(0) @binding(0) var<uniform> params: PredateParams;
@group(0) @binding(1) var<storage, read> positions: array<f32>;
// xyz = body dims (length, width, height), w = shell thickness: one binding,
// since the stage is at the storage-buffer cap.
@group(0) @binding(2) var<storage, read> bodies: array<vec4<f32>>;

// `Phenotype::effective_radius`.
fn eff_radius_of(b: vec4<f32>) -> f32 {
    return (b.x + b.y + b.z) / 3.0;
}
@group(0) @binding(3) var<storage, read> headings: array<f32>;
@group(0) @binding(4) var<storage, read> spikes_packed: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> attack_signals: array<f32>;
@group(0) @binding(6) var<storage, read> hash_offsets: array<u32>;
@group(0) @binding(7) var<storage, read> hash_sorted: array<u32>;
@group(0) @binding(8) var<storage, read_write> herd_counts: array<u32>;
// Per-attacker accumulated self_gain (single writer per `i` — only thread
// `i` writes to `energy_gain[i]`, so `atomicStore` is enough). CPU derives
// `energy_delta[i] = energy_gain[i] - damage_delta[i]` after readback.
@group(0) @binding(9) var<storage, read_write> energy_gain: array<atomic<u32>>;
// Per-victim accumulated drain (multi-writer — every attacker that hits
// `j` adds `predation_drain`). Still needs CAS for the float-add.
@group(0) @binding(10) var<storage, read_write> damage_delta: array<atomic<u32>>;
@group(0) @binding(11) var<storage, read> spike_counts: array<u32>;
@group(0) @binding(12) var<storage, read> pitches: array<f32>;
// Pack-hunting diagnostics. The shader doesn't know about bonds — it
// writes per-attacker hit/gain totals and the first K attacker IDs per
// victim, then the CPU does the bond-pair lookup to classify swarm vs
// pack. Each buffer is reset to 0 per dispatch.
//
// `total_events` (CPU `attack_events.len()` / `predation_events_gen`) is
// derived host-side as `sum(attacker_event_count)` — the dedicated single-slot
// atomic counter pre-S188 serialized every (i,j) hit through one cache line.
@group(0) @binding(13) var<storage, read_write> attacker_event_count: array<atomic<u32>>;
@group(0) @binding(14) var<storage, read_write> attacker_gain_sum: array<atomic<u32>>;
@group(0) @binding(15) var<storage, read_write> victim_attacker_count: array<atomic<u32>>;
// Layout: K slots per victim holding the K smallest attacker indices as the
// complement key `~idx` (0 = empty), descending key = ascending index.
@group(0) @binding(16) var<storage, read_write> victim_attackers: array<atomic<u32>>;
// Per-bucket minimum eff_radius. Populated by `bucket_min_radius`, consumed
// by `attack` for the size-ratio whole-bucket prefilter. Empty buckets get
// a large sentinel so they always fail the guard (and so get skipped).
@group(0) @binding(17) var<storage, read_write> min_radius_per_bucket: array<f32>;
// Sprint 187: per-cell aggression genome traits.
@group(0) @binding(18) var<storage, read> attack_gates: array<f32>;
@group(0) @binding(19) var<storage, read> predation_size_ratios: array<f32>;
// Per-victim summed defense from bonded partners' `defense_contribution`,
// CPU-aggregated each tick (similar pattern to bonded_inbox).
@group(0) @binding(20) var<storage, read> defense_pool: array<f32>;
// Sprint S213: per-cell bond partner indices (`bond_base = i * bonds_per_cell`,
// -1 = empty slot), shared with the collision shader. Lets an attacker skip
// its own bonded partners — tissue cells don't cannibalise each other, the
// precondition for heritable multicellularity to be a net positive.
@group(0) @binding(21) var<storage, read> bond_partner_idx: array<i32>;
// Axis C: per-cell family key (low 32 bits of `Cell.kin_key`). Close kin in
// contact — parent, daughters, siblings within `KIN_KEY_GRACE_TICKS` — are one
// clonal organism and don't predate each other. Keyed on the family rather
// than the founder lineage so a lineage that has taken over the world does
// not switch predation off.
@group(0) @binding(22) var<storage, read> lineage_ids: array<u32>;
// 2026-10 pack hunting: the device caps storage buffers at 22 per stage, so
// the flank pass adds no bindings. `energy_gain` / `attacker_gain_sum` are
// fixed-point (DAMAGE_FIXED_SCALE) so the per-victim pass can `atomicAdd` the
// bonus into them, and "victim was flanked" is bit 31 of `victim_attacker_count`.
const FLANK_FLAG_BIT: u32 = 0x80000000u;
const ATTACKER_COUNT_MASK: u32 = 0x7fffffffu;

// ─── 2026-10 pack hunting helpers ───────────────────────────────────────────
fn attack_strength_of(k: u32) -> f32 {
    return max(attack_signals[k * params.attack_stride + params.attack_offset], 0.0);
}

fn is_attacking(k: u32) -> bool {
    return attack_strength_of(k) > attack_gates[k];
}

// `j` is bonded to a cell that attacks this tick.
fn bonded_to_attacker(j: u32) -> bool {
    let base = j * params.bonds_per_cell;
    for (var s: u32 = 0u; s < params.bonds_per_cell; s = s + 1u) {
        let p = bond_partner_idx[base + s];
        if (p >= 0 && u32(p) < params.num_cells && is_attacking(u32(p))) {
            return true;
        }
    }
    return false;
}

// Volume-equivalent radius of cell `i` together with its bonded partners:
// cbrt(Σ r³). A tissue of four equal cells counts as ~1.59× one cell for the
// size-ratio gate, so a pack of small hunters can take prey none of them could
// alone. Bite contact still uses the cell's own body.
fn cluster_radius(i: u32) -> f32 {
    let r = eff_radius_of(bodies[i]);
    var sum3 = r * r * r;
    let base = i * params.bonds_per_cell;
    for (var s: u32 = 0u; s < params.bonds_per_cell; s = s + 1u) {
        let p = bond_partner_idx[base + s];
        if (p >= 0 && u32(p) < params.num_cells && u32(p) != i) {
            let rp = eff_radius_of(bodies[u32(p)]);
            sum3 = sum3 + rp * rp * rp;
        }
    }
    return pow(sum3, 1.0 / 3.0);
}

// Per-bucket min(eff radius) reduction. One thread per bucket walks
// `hash_sorted[hash_offsets[b]..hash_offsets[b+1]]` and writes the smallest
// eff radius it sees. `attack` uses this for a fast pre-filter:
// `r_i < size_ratio_threshold * bucket_min` → no cell in the bucket can be
// preyed on, skip the whole bucket walk. Empty buckets emit `1.0e30` so the
// guard rejects them.
const NUM_BUCKETS: u32 = 8192u; // GRID_NX * GRID_NY * GRID_NZ

@compute @workgroup_size(64)
fn bucket_min_radius(@builtin(global_invocation_id) gid: vec3<u32>) {
    let b = gid.x;
    if (b >= NUM_BUCKETS) {
        return;
    }
    let start = hash_offsets[b];
    let end = hash_offsets[b + 1u];
    if (start == end) {
        min_radius_per_bucket[b] = 1.0e30;
        return;
    }
    var m: f32 = 1.0e30;
    for (var k = start; k < end; k = k + 1u) {
        let j = hash_sorted[k];
        m = min(m, eff_radius_of(bodies[j]));
    }
    min_radius_per_bucket[b] = m;
}

@compute @workgroup_size(64)
fn herd_count(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.num_cells) {
        return;
    }
    let pos_i = vec3<f32>(
        positions[i * 3u + 0u],
        positions[i * 3u + 1u],
        positions[i * 3u + 2u],
    );
    let cs = params.cell_size;
    let r_cells = i32(ceil(sqrt(params.herd_radius_sq) / cs));
    var count: u32 = 0u;
    // Resolve the center bucket once; the xy walk wraps at the world seam.
    // Iterate distinct bz planes (GRID_NZ is tiny): the `dz..=r_cells` + `clamp`
    // pattern rescans z-edge planes, inflating `count` for boundary cells.
    let center = bucket_coords_of(pos_i);
    let nx = axis_bucket_count(params.world_half_x, cs);
    let ny = axis_bucket_count(params.world_half_y, cs);
    let span_x = min(2 * r_cells + 1, nx);
    let span_y = min(2 * r_cells + 1, ny);
    let bz_lo = max(center.z - r_cells, 0);
    let bz_hi = min(center.z + r_cells, GRID_NZ - 1);
    for (var bz = bz_lo; bz <= bz_hi; bz = bz + 1) {
        for (var ky = 0; ky < span_y; ky = ky + 1) {
            let by = walk_bucket(center.y, r_cells, ky, ny);
            for (var kx = 0; kx < span_x; kx = kx + 1) {
                let bx = walk_bucket(center.x, r_cells, kx, nx);
                let b = u32(bx + by * GRID_NX + bz * GRID_NX * GRID_NY);
                let start = hash_offsets[b];
                let end = hash_offsets[b + 1u];
                for (var k = start; k < end; k = k + 1u) {
                    let j = hash_sorted[k];
                    if (j == i) {
                        continue;
                    }
                    let pj = vec3<f32>(
                        positions[j * 3u + 0u],
                        positions[j * 3u + 1u],
                        positions[j * 3u + 2u],
                    );
                    let d = vec3<f32>(
                        min_image_xy(pos_i.x - pj.x, params.world_half_x),
                        min_image_xy(pos_i.y - pj.y, params.world_half_y),
                        pos_i.z - pj.z,
                    );
                    if (dot(d, d) < params.herd_radius_sq) {
                        // 2026-10: attackers and their bonded partners are not a
                        // protective herd for the victim — a pack no longer
                        // dilutes its own payoff by standing next to the prey.
                        if (is_attacking(j) || bonded_to_attacker(j)) {
                            continue;
                        }
                        count = count + 1u;
                    }
                }
            }
        }
    }
    herd_counts[i] = count;
}

@compute @workgroup_size(64)
fn attack(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.num_cells) {
        return;
    }
    let attack_strength = attack_strength_of(i);
    if (attack_strength <= attack_gates[i]) {
        return;
    }
    let size_ratio_i = predation_size_ratios[i];
    let pos_i = vec3<f32>(
        positions[i * 3u + 0u],
        positions[i * 3u + 1u],
        positions[i * 3u + 2u],
    );
    let r_i = eff_radius_of(bodies[i]);
    let dims_i = bodies[i].xyz;
    // 2026-10: the size gate uses the attacker's tissue (self + bonded
    // partners) unless `size_gate_mode` asks for the cell radius; mode 2 also
    // measures the victim by its tissue.
    let r_gate_i = select(cluster_radius(i), r_i, params.size_gate_mode == 1u);
    let victim_tissue = params.size_gate_mode == 2u;
    let crc = params.cell_radius_const;
    let crc_r_i = crc * r_i;
    let yaw_i = headings[i];
    let pitch_i = pitches[i];
    let shape_i = ellipsoid_shape(yaw_i, pitch_i, dims_i);
    let n_spikes = min(spike_counts[i], SPIKE_SLOTS);
    let spikes_base = i * SPIKE_SLOTS;

    // Precompute spike world-space directions and per-spike attack factors.
    // These depend only on the attacker's pose and spike geometry, not on
    // the victim — without the hoist, every (i, j) pair recomputes 4 trig
    // calls per spike inside the bucket walk.
    //
    // Branchless compaction: inactive spike slots (spk.x ≤ 0) get
    // factor = 0 so they contribute nothing to the bonus accumulator
    // downstream. Avoids the divergent `continue` that broke warp
    // coherence between attackers with different spike counts.
    var spike_dir: array<vec3<f32>, SPIKE_SLOTS>;
    var spike_factor: array<f32, SPIKE_SLOTS>;
    // Rods (root on the surface, tip) as offsets from the attacker: a tip
    // touching a body is in bite range, like the body itself.
    var spike_root: array<vec3<f32>, SPIKE_SLOTS>;
    var spike_tip: array<vec3<f32>, SPIKE_SLOTS>;
    var spike_reach: f32 = 0.0;
    let axes_i = body_axes(yaw_i, pitch_i);
    for (var s: u32 = 0u; s < n_spikes; s = s + 1u) {
        let spk = spikes_packed[spikes_base + s];
        let rod = spike_rod(spk, yaw_i, pitch_i, axes_i, dims_i, crc);
        spike_root[s] = rod.root;
        spike_tip[s] = rod.tip;
        if (spk.x > 0.0) {
            spike_reach = max(spike_reach, length(rod.tip));
        }
        let active_mask = step(1e-4, spk.x);
        let yaw_s = yaw_i + spk.y;
        let pit_s = pitch_i + spk.z;
        let cos_p = cos(pit_s);
        spike_dir[s] =
            vec3<f32>(cos(yaw_s) * cos_p, sin(yaw_s) * cos_p, sin(pit_s));
        let cmplx = clamp(spk.w, 0.0, 1.0);
        spike_factor[s] =
            active_mask * spk.x * (1.0 + COMPLEXITY_ATTACK_GAIN * cmplx) * params.spike_bonus;
    }

    // One bucket ring (cell_size 64 u) already covers the largest oriented
    // contact plus a spike: CELL_RADIUS · (2 · max body axis + MAX_SPIKE_LENGTH) = 50 u.
    let cs = params.cell_size;
    let r_cells = max(i32(ceil(2.0 * crc_r_i / cs)), 1);

    var self_gain: f32 = 0.0;

    // Resolve the center bucket once; the xy walk wraps at the world seam.
    // Iterate distinct bz planes (GRID_NZ is tiny): the `dz..=r_cells` + `clamp`
    // pattern rescans z-edge planes, applying attack damage to the same victim
    // multiple times via the per-visit atomicAdd below.
    let center = bucket_coords_of(pos_i);
    let nx = axis_bucket_count(params.world_half_x, cs);
    let ny = axis_bucket_count(params.world_half_y, cs);
    let span_x = min(2 * r_cells + 1, nx);
    let span_y = min(2 * r_cells + 1, ny);
    let bz_lo = max(center.z - r_cells, 0);
    let bz_hi = min(center.z + r_cells, GRID_NZ - 1);
    for (var bz = bz_lo; bz <= bz_hi; bz = bz + 1) {
        for (var ky = 0; ky < span_y; ky = ky + 1) {
            let by = walk_bucket(center.y, r_cells, ky, ny);
            for (var kx = 0; kx < span_x; kx = kx + 1) {
                let bx = walk_bucket(center.x, r_cells, kx, nx);
                let b = u32(bx + by * GRID_NX + bz * GRID_NX * GRID_NY);
                // Whole-bucket size-ratio prefilter: if this attacker can't
                // even prey on the smallest cell in the bucket, the entire
                // bucket walk is wasted. Saves both the hash_offsets fetch
                // chain and every per-pair load for large attackers.
                if (r_gate_i < size_ratio_i * min_radius_per_bucket[b]) {
                    continue;
                }
                let start = hash_offsets[b];
                let end = hash_offsets[b + 1u];
                for (var k = start; k < end; k = k + 1u) {
                    let j = hash_sorted[k];
                    if (j == i) {
                        continue;
                    }
                    let body_j = bodies[j];
                    let r_gate_j = select(eff_radius_of(body_j), cluster_radius(j), victim_tissue);
                    if (r_gate_i < size_ratio_i * r_gate_j) {
                        continue;
                    }
                    let pj = vec3<f32>(
                        positions[j * 3u + 0u],
                        positions[j * 3u + 1u],
                        positions[j * 3u + 2u],
                    );
                    let d = vec3<f32>(
                        min_image_xy(pos_i.x - pj.x, params.world_half_x),
                        min_image_xy(pos_i.y - pj.y, params.world_half_y),
                        pos_i.z - pj.z,
                    );
                    let d2 = dot(d, d);
                    // Bite range = the same oriented-ellipsoid contact the
                    // collision pass enforces, so body orientation can't
                    // dodge a bite or land one across a gap. Collision has
                    // just pushed touching pairs to exactly that distance, so
                    // the test needs a margin or rounding decides the bite.
                    var in_range = d2 <= 0.0;
                    if (!in_range) {
                        let n_dir = d * inverseSqrt(d2);
                        let shape_j = ellipsoid_shape(headings[j], pitches[j], body_j.xyz);
                        let slab = crc * CONTACT_SLACK * (
                            ellipsoid_support(n_dir, shape_i) + ellipsoid_support(n_dir, shape_j)
                        );
                        if (d2 < slab * slab) {
                            let contact = crc * CONTACT_SLACK * ellipsoid_contact(n_dir, shape_i, shape_j);
                            in_range = d2 < contact * contact;
                        }
                    }
                    let rod_reach = spike_reach + crc * max(body_j.x, max(body_j.y, body_j.z));
                    if (!in_range && d2 < rod_reach * rod_reach) {
                        // d = attacker centre relative to the victim's.
                        let axes_j = body_axes(headings[j], pitches[j]);
                        for (var s: u32 = 0u; s < n_spikes; s = s + 1u) {
                            if (spikes_packed[spikes_base + s].x > 0.0) {
                                let st = segment_ellipsoid(spike_root[s] + d, spike_tip[s] + d, axes_j, crc * body_j.xyz);
                                in_range = in_range || st.x < CONTACT_SLACK;
                            }
                        }
                    }
                    if (in_range) {
                        // Tissue exclusion (no event, no drain): same clonal
                        // organism (lineage) or directly bonded → don't predate.
                        if (lineage_ids[i] == lineage_ids[j]) {
                            continue;
                        }
                        var is_bonded = false;
                        let bp_base = i * params.bonds_per_cell;
                        for (var s = 0u; s < params.bonds_per_cell; s = s + 1u) {
                            if (bond_partner_idx[bp_base + s] == i32(j)) {
                                is_bonded = true;
                                break;
                            }
                        }
                        if (is_bonded) {
                            continue;
                        }
                        atomicAdd(&attacker_event_count[i], 1u);
                        atomicAdd(&victim_attacker_count[j], 1u);
                        // Record the K smallest attacker indices, sorted, via an
                        // atomicMax cascade on the complement key (`~i` is never
                        // 0; smaller i → larger key). A displaced key carries on
                        // to the next slot, so the final slots hold the top-K keys
                        // regardless of thread order — deterministic across runs,
                        // unlike first-come slot assignment.
                        var key = ~i;
                        let slot_base = j * MAX_ATTACKERS_PER_VICTIM;
                        for (var s = 0u; s < MAX_ATTACKERS_PER_VICTIM; s = s + 1u) {
                            let old = atomicMax(&victim_attackers[slot_base + s], key);
                            if (old == 0u) {
                                break;
                            }
                            if (old < key) {
                                key = old;
                            }
                        }
                        var spike_bonus: f32 = 0.0;
                        if (n_spikes > 0u && d2 > 0.0) {
                            let inv_d = inverseSqrt(d2);
                            // d = pos_i - pj, so the unit vector toward the
                            // victim is -d * inv_d.
                            let to_target =
                                vec3<f32>(-d.x * inv_d, -d.y * inv_d, -d.z * inv_d);
                            for (var s: u32 = 0u; s < n_spikes; s = s + 1u) {
                                let cos_a = dot(spike_dir[s], to_target);
                                // Branchless dot-threshold mask — inactive
                                // slots already have factor = 0.
                                let aim_mask = step(params.spike_dot_threshold, cos_a);
                                spike_bonus = spike_bonus + aim_mask * spike_factor[s];
                            }
                        }
                        // S231: the victim's spines aimed at the attacker blunt
                        // the bite — gain and drain alike, so energy is still
                        // only moved. Same cone test as the attack bonus.
                        var spike_guard: f32 = 0.0;
                        let n_spikes_j = min(spike_counts[j], SPIKE_SLOTS);
                        if (params.spike_defense > 0.0 && n_spikes_j > 0u && d2 > 0.0) {
                            let to_attacker = d * inverseSqrt(d2);
                            let yaw_j = headings[j];
                            let pitch_j = pitches[j];
                            let base_j = j * SPIKE_SLOTS;
                            for (var s: u32 = 0u; s < n_spikes_j; s = s + 1u) {
                                let spk = spikes_packed[base_j + s];
                                let yaw_s = yaw_j + spk.y;
                                let pit_s = pitch_j + spk.z;
                                let cos_p = cos(pit_s);
                                let dir = vec3<f32>(cos(yaw_s) * cos_p, sin(yaw_s) * cos_p, sin(pit_s));
                                let aimed = step(1e-4, spk.x)
                                    * step(params.spike_dot_threshold, dot(dir, to_attacker));
                                spike_guard = spike_guard
                                    + aimed * spk.x * (1.0 + COMPLEXITY_ATTACK_GAIN * clamp(spk.w, 0.0, 1.0));
                            }
                        }
                        let guard = 1.0 / (1.0 + params.spike_defense * spike_guard);
                        var gain = params.predation_gain + params.predation_gain * spike_bonus;
                        let n_neigh = f32(herd_counts[j]);
                        let dilution = 1.0 / (1.0 + params.dilution_k * n_neigh);
                        // Sprint 187: bonded victims get a defense multiplier
                        // reducing both attacker gain and victim drain. The
                        // floor (`defense_floor`) bounds maximum protection
                        // so kin-defense can't make any cluster immune.
                        let def_factor = max(1.0 - defense_pool[j], params.defense_floor) * guard;
                        // Aimed spikes wound as much as they yield.
                        let bite = params.predation_drain * (1.0 + spike_bonus);
                        // The shell soaks up a fixed part of the bite before
                        // the other defenses scale it, so stacking them never
                        // reaches immunity; the gain shrinks by the same
                        // factor, so energy is still only moved.
                        var armor: f32 = 1.0;
                        if (bite > 0.0) {
                            armor = max(1.0 - body_j.w * params.shell_absorb / bite, 0.0);
                        }
                        gain = gain * dilution * def_factor * armor;
                        let applied_drain = bite * def_factor * armor;
                        self_gain = self_gain + gain;

                        // Deterministic fixed-point accumulation: only
                        // `damage_delta[j]` is touched per pair-hit.
                        // `energy_delta` on the CPU is derived as
                        // `energy_gain[i] - damage_delta[i]` after decoding
                        // the fixed-point value.
                        atomicAdd(
                            &damage_delta[j],
                            u32(max(applied_drain, 0.0) * DAMAGE_FIXED_SCALE),
                        );
                    }
                }
            }
        }
    }

    // Self-gain: thread `i` is the only writer to `energy_gain[i]` in this
    // pass, so a plain atomicStore is enough — no CAS needed. Fixed-point so
    // the later `pack_bonus` pass can `atomicAdd` on top deterministically.
    // (Drain from other attackers lands in `damage_delta[i]`.)
    if (self_gain != 0.0) {
        let fixed = u32(max(self_gain, 0.0) * DAMAGE_FIXED_SCALE);
        atomicStore(&energy_gain[i], fixed);
        atomicStore(&attacker_gain_sum[i], fixed);
    }
}

// ─── 2026-10 pack hunting: flank bonus ──────────────────────────────────────
// Runs after `attack`, one thread per victim. If at least two of the recorded
// attackers hit from directions whose pairwise cosine is ≤ `flank_min_cos`
// (0 ⇒ ≥ 90° apart), every recorded attacker gains
// `predation_gain × flank_bonus × f` and the victim drains
// `predation_drain × flank_bonus × f` per rewarded attacker,
// f = (1 − min pairwise cos) / 2 ∈ [0.5, 1].
// Prey cannot guard two sides at once; this is the superlinear payoff that
// makes a coordinated attack worth more than two solo ones. Fixed-point
// atomics keep the sums deterministic across thread order.
@compute @workgroup_size(64)
fn pack_bonus(@builtin(global_invocation_id) gid: vec3<u32>) {
    let j = gid.x;
    if (j >= params.num_cells) {
        return;
    }
    if ((atomicLoad(&victim_attacker_count[j]) & ATTACKER_COUNT_MASK) < 2u) {
        return;
    }
    let pj = vec3<f32>(
        positions[j * 3u + 0u],
        positions[j * 3u + 1u],
        positions[j * 3u + 2u],
    );
    var dirs: array<vec3<f32>, MAX_ATTACKERS_PER_VICTIM>;
    var ids: array<u32, MAX_ATTACKERS_PER_VICTIM>;
    var n: u32 = 0u;
    let slot_base = j * MAX_ATTACKERS_PER_VICTIM;
    for (var s: u32 = 0u; s < MAX_ATTACKERS_PER_VICTIM; s = s + 1u) {
        let raw = atomicLoad(&victim_attackers[slot_base + s]);
        if (raw == 0u) {
            continue;
        }
        let a = ~raw;
        if (a >= params.num_cells) {
            continue;
        }
        let pa = vec3<f32>(
            positions[a * 3u + 0u],
            positions[a * 3u + 1u],
            positions[a * 3u + 2u],
        );
        let d = vec3<f32>(
            min_image_xy(pa.x - pj.x, params.world_half_x),
            min_image_xy(pa.y - pj.y, params.world_half_y),
            pa.z - pj.z,
        );
        let len = length(d);
        if (len <= 0.0) {
            continue;
        }
        dirs[n] = d / len;
        ids[n] = a;
        n = n + 1u;
    }
    if (n < 2u) {
        return;
    }
    var min_cos: f32 = 1.0;
    for (var a: u32 = 0u; a < n; a = a + 1u) {
        for (var b: u32 = a + 1u; b < n; b = b + 1u) {
            min_cos = min(min_cos, dot(dirs[a], dirs[b]));
        }
    }
    if (min_cos > params.flank_min_cos) {
        return;
    }
    let f = clamp((1.0 - min_cos) * 0.5, 0.0, 1.0);
    let def_factor = max(1.0 - defense_pool[j], params.defense_floor);
    let gain = params.predation_gain * params.flank_bonus * f * def_factor;
    let drain = params.predation_drain * params.flank_bonus * f * def_factor;
    let gain_fixed = u32(max(gain, 0.0) * DAMAGE_FIXED_SCALE);
    for (var a: u32 = 0u; a < n; a = a + 1u) {
        atomicAdd(&energy_gain[ids[a]], gain_fixed);
        atomicAdd(&attacker_gain_sum[ids[a]], gain_fixed);
    }
    // One flank drain per rewarded attacker keeps the bonuses paid for by the
    // victim instead of created.
    atomicAdd(&damage_delta[j], u32(max(drain, 0.0) * DAMAGE_FIXED_SCALE) * n);
    atomicOr(&victim_attacker_count[j], FLANK_FLAG_BIT);
}
