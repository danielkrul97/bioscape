// Sprint 138: homeostatic synaptic scaling. Per cell we walk the active w1
// rows `[0, hidden_n)` over columns `[0, BRAIN_INPUTS_SENSORY + hidden_n)`
// and every w2 row over columns `[0, hidden_n)`. Rows whose L2 norm exceeds
// `cap` get scaled down to `cap`. Dead-zone rows / columns hold inert
// CPPN-decoded values the forward pass never reads; they must not enter the
// norms nor be rescaled.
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
const BRAIN_OUTPUTS: u32 = 17u;
const W1_OFFSET: u32 = 0u;
const B1_OFFSET: u32 = 3825u;        // BRAIN_HIDDEN * BRAIN_INPUTS
const W2_OFFSET: u32 = 3870u;        // B1_OFFSET + BRAIN_HIDDEN
const B2_OFFSET: u32 = 4635u;        // W2_OFFSET + BRAIN_OUTPUTS * BRAIN_HIDDEN
const WEIGHTS_PER_CELL: u32 = 4652u; // B2_OFFSET + BRAIN_OUTPUTS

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
const W2_LEN: u32 = 765u;            // BRAIN_OUTPUTS * BRAIN_HIDDEN
const WG_SIZE: u32 = 64u;

// Two entry points sharing one bind group:
// - `gram_schmidt` (thread per cell, GS ticks only) orthogonalises rows in
//   place in global memory. MGS is a serial chain per cell; one lane per cell
//   lets all cells run concurrently, while a lane-0-per-workgroup variant was
//   capped at ~4 resident workgroups per SM by the 15 KB stage (~50 ms GS
//   ticks).
// - `synaptic_scale` (workgroup per cell, every tick) stages the weight block
//   through workgroup memory with coalesced loads/stores; every per-row
//   reduction runs in the original serial order over shared memory, so the
//   pair is byte-identical to the former single thread-per-cell kernel.
var<workgroup> stage: array<f32, W1_LEN>;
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
    let h_n = min(hidden_n[i], BRAIN_HIDDEN);
    let active_inputs = BRAIN_INPUTS_SENSORY + h_n;

    // ---- L1 ----
    for (var e: u32 = tid; e < W1_LEN; e = e + WG_SIZE) {
        stage[e] = brain_weights[w1_base + e];
    }
    workgroupBarrier();
    if (tid < h_n) {
        scale_row(tid * BRAIN_INPUTS, active_inputs, cap, decay_keep, floor);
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
    if (tid < BRAIN_OUTPUTS) {
        scale_row(tid * BRAIN_HIDDEN, h_n, cap, decay_keep, floor);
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

@compute @workgroup_size(64)
fn gram_schmidt(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.num_cells) {
        return;
    }
    let w_off = i * WEIGHTS_PER_CELL;
    let w1_base = w_off + W1_OFFSET;
    let w2_base = w_off + W2_OFFSET;

    // Gram-Schmidt decorrelation (modified GS, in place). Each active row is
    // partially orthogonalised against the lower-indexed rows, then
    // renormalised to its pre-GS L2 norm so no neuron is zeroed. This is the
    // explicit weight-space deflation term the Oja + lateral-inhibition stack
    // was missing: per-neuron Oja drives every hidden neuron to the *same*
    // principal component, so the layer collapses to rank 1; lateral
    // inhibition is 96 % common-mode (deleted by the next LayerNorm) and
    // cannot decorrelate weight directions. GS acts directly on that
    // collapsed dimension. Active range only — dead-zone rows / recurrent
    // columns carry CPPN-materialised garbage on freshly-born cells and must
    // not enter the dot products. Reads of rows `< h` see this invocation's
    // own earlier writes (program-order coherent within a single invocation).
    let gs = params.gs_strength;
    let h_n = min(hidden_n[i], BRAIN_HIDDEN);
    let active_inputs = BRAIN_INPUTS_SENSORY + h_n;
    if (gs > 0.0 && h_n > 1u) {
        // L1: w1 rows [1, h_n) against rows [0, h), columns [0, active_inputs).
        for (var h: u32 = 1u; h < h_n; h = h + 1u) {
            let row_base = w1_base + h * BRAIN_INPUTS;
            var rowh: array<f32, BRAIN_INPUTS>;
            var orig_sq: f32 = 0.0;
            for (var j: u32 = 0u; j < active_inputs; j = j + 1u) {
                let v = brain_weights[row_base + j];
                rowh[j] = v;
                orig_sq = orig_sq + v * v;
            }
            for (var k: u32 = 0u; k < h; k = k + 1u) {
                let k_base = w1_base + k * BRAIN_INPUTS;
                var dot: f32 = 0.0;
                var ksq: f32 = 0.0;
                for (var j: u32 = 0u; j < active_inputs; j = j + 1u) {
                    let kv = brain_weights[k_base + j];
                    dot = dot + rowh[j] * kv;
                    ksq = ksq + kv * kv;
                }
                if (ksq > 1e-12) {
                    let coef = gs * dot / ksq;
                    for (var j: u32 = 0u; j < active_inputs; j = j + 1u) {
                        rowh[j] = rowh[j] - coef * brain_weights[k_base + j];
                    }
                }
            }
            var new_sq: f32 = 0.0;
            for (var j: u32 = 0u; j < active_inputs; j = j + 1u) {
                new_sq = new_sq + rowh[j] * rowh[j];
            }
            if (new_sq > 1e-8) {
                let renorm = min(sqrt(orig_sq / new_sq), 3.0);
                for (var j: u32 = 0u; j < active_inputs; j = j + 1u) {
                    brain_weights[row_base + j] = rowh[j] * renorm;
                }
            }
        }
        // L2: w2 rows [1, BRAIN_OUTPUTS) against rows [0, o), columns [0, h_n).
        for (var o: u32 = 1u; o < BRAIN_OUTPUTS; o = o + 1u) {
            let row_base = w2_base + o * BRAIN_HIDDEN;
            var rowo: array<f32, BRAIN_HIDDEN>;
            var orig_sq2: f32 = 0.0;
            for (var j: u32 = 0u; j < h_n; j = j + 1u) {
                let v = brain_weights[row_base + j];
                rowo[j] = v;
                orig_sq2 = orig_sq2 + v * v;
            }
            for (var k: u32 = 0u; k < o; k = k + 1u) {
                let k_base = w2_base + k * BRAIN_HIDDEN;
                var dot2: f32 = 0.0;
                var ksq2: f32 = 0.0;
                for (var j: u32 = 0u; j < h_n; j = j + 1u) {
                    let kv = brain_weights[k_base + j];
                    dot2 = dot2 + rowo[j] * kv;
                    ksq2 = ksq2 + kv * kv;
                }
                if (ksq2 > 1e-12) {
                    let coef = gs * dot2 / ksq2;
                    for (var j: u32 = 0u; j < h_n; j = j + 1u) {
                        rowo[j] = rowo[j] - coef * brain_weights[k_base + j];
                    }
                }
            }
            var new_sq2: f32 = 0.0;
            for (var j: u32 = 0u; j < h_n; j = j + 1u) {
                new_sq2 = new_sq2 + rowo[j] * rowo[j];
            }
            if (new_sq2 > 1e-8) {
                let renorm = min(sqrt(orig_sq2 / new_sq2), 3.0);
                for (var j: u32 = 0u; j < h_n; j = j + 1u) {
                    brain_weights[row_base + j] = rowo[j] * renorm;
                }
            }
        }
    }
}
