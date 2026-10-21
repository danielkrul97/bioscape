// Per-cell brain forward pass: one workgroup of 64 threads per cell. Thread
// `tid` owns hidden neuron `tid` (L1 dot product) and output `tid` (L2 dot
// product); lane 0 runs the sequential lateral-inhibition / LayerNorm
// reductions in the same order as the former single-thread kernel. 1500
// workgroups keep the GPU busy where 24 workgroups of one-cell-per-thread
// left ~90% of it idle; the shared-memory operands change FMA contraction,
// so results are not bit-identical to the single-thread version.
//
// Weights layout must match the Rust packing
// in `lib::gpu` — keep BRAIN_WEIGHTS_PER_CELL in sync.
//
// Bindings:
//   1 inputs    N × BRAIN_INPUTS  (AoS)
//   2 weights   N × WEIGHTS_PER_CELL (AoS); per-cell layout:
//       [0..3240)    w1 row-major (HIDDEN × INPUTS)
//       [3240..3285) b1
//       [3285..3825) w2 row-major (OUTPUTS × HIDDEN)
//       [3825..3837) b2
//   3 hidden    N × BRAIN_HIDDEN  (write-back)
//   4 outputs   N × BRAIN_OUTPUTS (write-back)
//   5 hidden_n  N × u32 — per-cell active neuron count
//
// The shader iterates the full BRAIN_HIDDEN range but gates by `hidden_n`:
// hidden slots `h ≥ h_n` are forced to 0 after pass 1, so their w2 columns
// and their recurrent input columns (`BRAIN_INPUTS_SENSORY + h`) multiply
// zeros, and their w1 rows' pre-activations are discarded. Dead-zone weights
// may hold non-zero CPPN-decoded values; they are ignored, not zeroed.
//
// Sprint 189: LayerNorm before tanh. Pre-activations (`w·x + b`) are
// normalized to mean=0 / std=1 over the active range (L1: [0, h_n),
// L2: [0, BRAIN_OUTPUTS)) before passing through tanh. This breaks the
// recurrent-saturation feedback loop where saturated hidden activations
// (±1) fed back as recurrent inputs and saturated the next-tick preact.
// Math: `normed = (pre - mean) / sqrt(var + eps)`; the tanh that follows
// only saturates on |normed| > ~2.3, which (since std=1) is a tail event
// not the typical case.
//
// Sprint 192: lateral inhibition on L1 preacts. Before LayerNorm,
// subtract `α × mean_{h' ≠ h}(softplus(pre[h']))` from each pre[h].
// Effect: strongly active neurons cast a larger inhibitory shadow on
// the rest of the layer; weakly active neurons get suppressed more
// than they inhibit. Tiny preact differences at the input of this
// stage get amplified at its output, which keeps the Hebbian update
// per-neuron-distinct on the next tick — without this, runtime
// convergence to a 14+11 bipolar split (one cluster +0.72, other
// −0.83) reasserted itself within ~6000 ticks even after S188-S191.

const BRAIN_INPUTS: u32 = 85u;
const BRAIN_HIDDEN: u32 = 45u;
const BRAIN_OUTPUTS: u32 = 17u;
const W1_OFFSET: u32 = 0u;
const B1_OFFSET: u32 = 3825u;
const W2_OFFSET: u32 = 3870u;
const B2_OFFSET: u32 = 4635u;
const WEIGHTS_PER_CELL: u32 = 4652u;
const WG_SIZE: u32 = 64u;

struct Params {
    num_cells: u32,
    lateral_inhibition_alpha: f32,
    pad1: u32,
    pad2: u32,
}

fn softplus(x: f32) -> f32 {
    let capped = min(x, 20.0);
    return log(1.0 + exp(capped));
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> inputs: array<f32>;
@group(0) @binding(2) var<storage, read> weights: array<f32>;
@group(0) @binding(3) var<storage, read_write> hidden: array<f32>;
@group(0) @binding(4) var<storage, read_write> outputs: array<f32>;
@group(0) @binding(5) var<storage, read> hidden_n: array<u32>;

fn tanh_fast(x: f32) -> f32 {
    let cx = clamp(x, -3.0, 3.0);
    let x2 = cx * cx;
    return cx * (27.0 + x2) / (27.0 + 9.0 * x2);
}

var<workgroup> in_shared: array<f32, BRAIN_INPUTS>;
var<workgroup> pre_hid_shared: array<f32, BRAIN_HIDDEN>;
var<workgroup> hidden_shared: array<f32, BRAIN_HIDDEN>;
var<workgroup> pre_out_shared: array<f32, BRAIN_OUTPUTS>;
var<workgroup> sp_cache: array<f32, BRAIN_HIDDEN>;
var<workgroup> softplus_sum: f32;
var<workgroup> l1_mean: f32;
var<workgroup> l1_inv_std: f32;
var<workgroup> l2_mean: f32;
var<workgroup> l2_inv_std: f32;

@compute @workgroup_size(64)
fn forward(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let cell = wg.x;
    if (cell >= params.num_cells) {
        return;
    }
    let tid = lid.x;
    let h_n = hidden_n[cell];

    let w_off = cell * WEIGHTS_PER_CELL;
    let i_off = cell * BRAIN_INPUTS;
    let h_off = cell * BRAIN_HIDDEN;
    let o_off = cell * BRAIN_OUTPUTS;
    let w1_base = w_off + W1_OFFSET;
    let b1_base = w_off + B1_OFFSET;
    let w2_base = w_off + W2_OFFSET;
    let b2_base = w_off + B2_OFFSET;

    if (tid < BRAIN_INPUTS) {
        in_shared[tid] = inputs[i_off + tid];
    }
    let tid2 = tid + WG_SIZE;
    if (tid2 < BRAIN_INPUTS) {
        in_shared[tid2] = inputs[i_off + tid2];
    }
    workgroupBarrier();

    if (tid < h_n) {
        let row_base = w1_base + tid * BRAIN_INPUTS;
        var sum: f32 = weights[b1_base + tid];
        for (var i: u32 = 0u; i < BRAIN_INPUTS; i = i + 1u) {
            sum = sum + weights[row_base + i] * in_shared[i];
        }
        pre_hid_shared[tid] = sum;
    }
    workgroupBarrier();

    let alpha = params.lateral_inhibition_alpha;
    if (alpha > 0.0 && h_n > 1u) {
        if (tid < h_n) {
            sp_cache[tid] = softplus(pre_hid_shared[tid]);
        }
        workgroupBarrier();
        if (tid == 0u) {
            var sp: f32 = 0.0;
            for (var h: u32 = 0u; h < h_n; h = h + 1u) {
                sp = sp + sp_cache[h];
            }
            softplus_sum = sp;
        }
        workgroupBarrier();
        if (tid < h_n) {
            let others = softplus_sum - sp_cache[tid];
            let inv_others = 1.0 / f32(h_n - 1u);
            pre_hid_shared[tid] = pre_hid_shared[tid] - alpha * others * inv_others;
        }
        workgroupBarrier();
    }

    if (tid == 0u) {
        var sum_h: f32 = 0.0;
        for (var h: u32 = 0u; h < h_n; h = h + 1u) {
            sum_h = sum_h + pre_hid_shared[h];
        }
        let inv_hn = 1.0 / max(f32(h_n), 1.0);
        let mean = sum_h * inv_hn;
        var var_sum: f32 = 0.0;
        for (var h: u32 = 0u; h < h_n; h = h + 1u) {
            let d = pre_hid_shared[h] - mean;
            var_sum = var_sum + d * d;
        }
        l1_mean = mean;
        l1_inv_std = inverseSqrt(var_sum * inv_hn + 1e-6);
    }
    workgroupBarrier();

    if (tid < h_n) {
        let normed = (pre_hid_shared[tid] - l1_mean) * l1_inv_std;
        let act = tanh_fast(normed);
        hidden_shared[tid] = act;
        hidden[h_off + tid] = act;
    } else if (tid < BRAIN_HIDDEN) {
        hidden_shared[tid] = 0.0;
        hidden[h_off + tid] = 0.0;
    }
    workgroupBarrier();

    if (tid < BRAIN_OUTPUTS) {
        let row_base = w2_base + tid * BRAIN_HIDDEN;
        var sum: f32 = weights[b2_base + tid];
        for (var h: u32 = 0u; h < BRAIN_HIDDEN; h = h + 1u) {
            sum = sum + weights[row_base + h] * hidden_shared[h];
        }
        pre_out_shared[tid] = sum;
    }
    workgroupBarrier();

    if (tid == 0u) {
        var sum_o: f32 = 0.0;
        for (var o: u32 = 0u; o < BRAIN_OUTPUTS; o = o + 1u) {
            sum_o = sum_o + pre_out_shared[o];
        }
        let inv_on = 1.0 / f32(BRAIN_OUTPUTS);
        let mean = sum_o * inv_on;
        var var_sum: f32 = 0.0;
        for (var o: u32 = 0u; o < BRAIN_OUTPUTS; o = o + 1u) {
            let d = pre_out_shared[o] - mean;
            var_sum = var_sum + d * d;
        }
        l2_mean = mean;
        l2_inv_std = inverseSqrt(var_sum * inv_on + 1e-6);
    }
    workgroupBarrier();

    if (tid < BRAIN_OUTPUTS) {
        let normed = (pre_out_shared[tid] - l2_mean) * l2_inv_std;
        outputs[o_off + tid] = tanh_fast(normed);
    }
}
