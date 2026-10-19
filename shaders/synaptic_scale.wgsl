// Sprint 138: homeostatic synaptic scaling. Per cell we walk every w1 row
// (size BRAIN_INPUTS) and every w2 row (size BRAIN_HIDDEN). Rows whose L2
// norm exceeds `cap` get scaled down to `cap`.
//
// Sprint 188: combined with per-tick multiplicative weight decay (`decay`).
// The fused scale `(1 - decay) × min(1, cap × rsqrt(sum_sq))` runs every
// tick — decay regularises the Hebbian growth even when rows are well
// inside the cap (the previous "scaling only" design clipped only after
// overshoot, which let one neuron monopolise output weights). Biases
// receive the same multiplicative decay so symmetry is preserved; the
// observed bias range stays well inside `[-2, 2]` so no additive clamp
// is needed yet.
//
// Layout mirrors `hebbian_apply_reward.wgsl`'s weight buffer; we share the
// same `brain_weights_buf` binding from `CellsGpu`.

const BRAIN_INPUTS: u32 = 85u;
const BRAIN_INPUTS_SENSORY: u32 = 40u;
const BRAIN_HIDDEN: u32 = 45u;
const BRAIN_OUTPUTS: u32 = 15u;
const W1_OFFSET: u32 = 0u;
const B1_OFFSET: u32 = 3825u;        // BRAIN_HIDDEN * BRAIN_INPUTS
const W2_OFFSET: u32 = 3870u;        // B1_OFFSET + BRAIN_HIDDEN
const B2_OFFSET: u32 = 4545u;        // W2_OFFSET + BRAIN_OUTPUTS * BRAIN_HIDDEN
const WEIGHTS_PER_CELL: u32 = 4560u; // B2_OFFSET + BRAIN_OUTPUTS

struct Params {
    num_cells: u32,
    cap: f32,
    decay: f32,
    gs_strength: f32,
    floor: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> brain_weights: array<f32>;
@group(0) @binding(2) var<storage, read> hidden_n: array<u32>;

const W1_LEN: u32 = 3825u;           // BRAIN_HIDDEN * BRAIN_INPUTS
const W2_LEN: u32 = 675u;            // BRAIN_OUTPUTS * BRAIN_HIDDEN
const WG_SIZE: u32 = 64u;

// One workgroup per cell. The weight block is staged through workgroup
// memory with coalesced loads/stores (consecutive lanes, consecutive
// addresses); every per-row reduction then runs in the original serial
// order over shared memory, so results are byte-identical to the former
// thread-per-cell kernel, which streamed each lane's 18 KB block with a
// 18 KB stride between adjacent lanes.
var<workgroup> stage: array<f32, W1_LEN>;
var<workgroup> rowh: array<f32, BRAIN_INPUTS>;

// Modified Gram-Schmidt over `rows` staged rows of `stride` elements,
// using the first `n_active` columns. Serial on one lane: the row-k reads of
// row h must see the already-orthogonalised rows k < h.
fn gram_schmidt(rows: u32, stride: u32, n_active: u32, gs: f32) {
    for (var h: u32 = 1u; h < rows; h = h + 1u) {
        let row_base = h * stride;
        var orig_sq: f32 = 0.0;
        for (var j: u32 = 0u; j < n_active; j = j + 1u) {
            let v = stage[row_base + j];
            rowh[j] = v;
            orig_sq = orig_sq + v * v;
        }
        for (var k: u32 = 0u; k < h; k = k + 1u) {
            let k_base = k * stride;
            var dot: f32 = 0.0;
            var ksq: f32 = 0.0;
            for (var j: u32 = 0u; j < n_active; j = j + 1u) {
                let kv = stage[k_base + j];
                dot = dot + rowh[j] * kv;
                ksq = ksq + kv * kv;
            }
            if (ksq > 1e-12) {
                let coef = gs * dot / ksq;
                for (var j: u32 = 0u; j < n_active; j = j + 1u) {
                    rowh[j] = rowh[j] - coef * stage[k_base + j];
                }
            }
        }
        var new_sq: f32 = 0.0;
        for (var j: u32 = 0u; j < n_active; j = j + 1u) {
            new_sq = new_sq + rowh[j] * rowh[j];
        }
        if (new_sq > 1e-8) {
            let renorm = min(sqrt(orig_sq / new_sq), 3.0);
            for (var j: u32 = 0u; j < n_active; j = j + 1u) {
                stage[row_base + j] = rowh[j] * renorm;
            }
        }
    }
}

// Clamp the staged row's L2 norm into [floor, cap], then apply the per-tick
// decay. The floor rescues reward-starved rows from decaying to ~0; decay is
// uniform scaling so it preserves direction.
fn scale_row(row_base: u32, len: u32, cap: f32, decay_keep: f32, floor: f32) {
    var sum_sq: f32 = 0.0;
    for (var j: u32 = 0u; j < len; j = j + 1u) {
        let v = stage[row_base + j];
        sum_sq = sum_sq + v * v;
    }
    let norm = sqrt(max(sum_sq, 1e-30));
    let scale = max(min(norm, cap) * decay_keep, floor) / norm;
    for (var j: u32 = 0u; j < len; j = j + 1u) {
        stage[row_base + j] = stage[row_base + j] * scale;
    }
}

@compute @workgroup_size(64)
fn synaptic_scale(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let i = wg.x;
    if (i >= params.num_cells) {
        return;
    }
    let tid = lid.x;
    let cap = params.cap;
    let decay_keep = 1.0 - params.decay;
    let floor = params.floor;
    let w_off = i * WEIGHTS_PER_CELL;
    let w1_base = w_off + W1_OFFSET;
    let b1_base = w_off + B1_OFFSET;
    let w2_base = w_off + W2_OFFSET;
    let b2_base = w_off + B2_OFFSET;
    let gs = params.gs_strength;
    let h_n = min(hidden_n[i], BRAIN_HIDDEN);
    let do_gs = gs > 0.0 && h_n > 1u;

    // ---- L1 ----
    for (var e: u32 = tid; e < W1_LEN; e = e + WG_SIZE) {
        stage[e] = brain_weights[w1_base + e];
    }
    workgroupBarrier();
    if (do_gs) {
        // Active range only — dead-zone rows / recurrent columns carry
        // CPPN-materialised garbage on freshly-born cells.
        if (tid == 0u) {
            gram_schmidt(h_n, BRAIN_INPUTS, BRAIN_INPUTS_SENSORY + h_n, gs);
        }
        workgroupBarrier();
    }
    if (tid < BRAIN_HIDDEN) {
        scale_row(tid * BRAIN_INPUTS, BRAIN_INPUTS, cap, decay_keep, floor);
    }
    workgroupBarrier();
    for (var e: u32 = tid; e < W1_LEN; e = e + WG_SIZE) {
        brain_weights[w1_base + e] = stage[e];
    }
    workgroupBarrier();

    // ---- L2 (reuses the stage) ----
    for (var e: u32 = tid; e < W2_LEN; e = e + WG_SIZE) {
        stage[e] = brain_weights[w2_base + e];
    }
    workgroupBarrier();
    if (do_gs) {
        if (tid == 0u) {
            gram_schmidt(BRAIN_OUTPUTS, BRAIN_HIDDEN, h_n, gs);
        }
        workgroupBarrier();
    }
    if (tid < BRAIN_OUTPUTS) {
        scale_row(tid * BRAIN_HIDDEN, BRAIN_HIDDEN, cap, decay_keep, floor);
    }
    workgroupBarrier();
    for (var e: u32 = tid; e < W2_LEN; e = e + WG_SIZE) {
        brain_weights[w2_base + e] = stage[e];
    }

    // Bias decay (no L2 cap — biases are scalars, not a row): pure
    // `b *= (1 - decay)` so an unreinforced bias drifts back toward 0.
    if (tid < BRAIN_HIDDEN) {
        let idx = b1_base + tid;
        brain_weights[idx] = brain_weights[idx] * decay_keep;
    }
    if (tid < BRAIN_OUTPUTS) {
        let idx = b2_base + tid;
        brain_weights[idx] = brain_weights[idx] * decay_keep;
    }
}
