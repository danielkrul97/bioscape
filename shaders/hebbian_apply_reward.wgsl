// Wave 7: per-event trace-based Hebbian reward apply (mirror of CPU
// `Brain::hebbian_apply_reward`). Runs after `hebbian_step` has decayed +
// accumulated traces over recent ticks; only cells with non-zero reward
// (this tick's eat / predation / novelty events) actually mutate weights.
//
// Sprint 190: Oja's rule — the additive Hebbian term gets a multiplicative
// regularisation that pulls each weight toward `trace / post²`:
//
//   lr = learning_rate · reward
//   w1[h][in] += lr · trace_w1[h][in] − |lr| · last_hidden[h]² · w1[h][in];
//   b1[h]     += lr · last_hidden[h]    // biases unchanged (no Oja term)
//   w2[o][h]  += lr · trace_w2[o][h]  − |lr| · last_outputs[o]² · w2[o][h];
//   b2[o]     += lr · last_outputs[o]
//
// The regulariser uses |lr| so a negative reward still decays weights toward
// `trace / post²`; with a signed coefficient it would inflate saturated rows.
//
// Mathematical effect: Δw = 0 at `w = trace / post²`, so weights converge
// to a finite equilibrium even without the L2 cap / scaling pair. Side
// effect across hidden neurons: each tends to align with a *different*
// principal component of the input distribution (Oja's classical PCA
// result), which is the decorrelation pressure absent from plain Hebbian.
// Combined with the existing `synaptic_scale + weight_decay` defense, the
// stack now (a) bounds weights mathematically, (b) bounds them via a
// hard L2 cap, (c) drifts them toward zero via decay, and (d) decorrelates
// neurons across the population.
//
// Sprint 137: `lr` comes from a per-cell `learning_rates` storage binding,
// not a uniform scalar — each cell scales its Hebbian update with its
// genome `learning_rate`. The legacy `hebbian.wgsl` parity-test path keeps
// the uniform scalar.

const BRAIN_INPUTS: u32 = 85u;
const BRAIN_HIDDEN: u32 = 45u;
const BRAIN_OUTPUTS: u32 = 17u;
const W1_OFFSET: u32 = 0u;
const B1_OFFSET: u32 = 3825u;
const W2_OFFSET: u32 = 3870u;
const B2_OFFSET: u32 = 4635u;
const WEIGHTS_PER_CELL: u32 = 4652u;

struct ApplyParams {
    num_cells: u32,
    _pad_lr: u32,
    num_rewarded: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<uniform> params: ApplyParams;
@group(0) @binding(1) var<storage, read> last_hidden: array<f32>;
@group(0) @binding(2) var<storage, read> last_outputs: array<f32>;
@group(0) @binding(3) var<storage, read> rewards: array<f32>;
@group(0) @binding(4) var<storage, read_write> brain_weights: array<f32>;
@group(0) @binding(5) var<storage, read> brain_traces: array<f32>;
@group(0) @binding(6) var<storage, read> learning_rates: array<f32>;
// Compact list of the cells with a non-zero reward this dispatch; the host
// launches exactly `num_rewarded` workgroups so no lane is spent on idle cells.
@group(0) @binding(7) var<storage, read> rewarded_idx: array<u32>;

const WG_SIZE: u32 = 64u;

// One workgroup per rewarded cell; the 64 threads sweep each weight row over
// its contiguous elements so loads/stores coalesce. A single thread per cell
// walking 4 560 weights serially made every reward dispatch cost ~0.5 ms even
// for a handful of rewarded cells. Per-element arithmetic is unchanged.
@compute @workgroup_size(64)
fn hebbian_apply_reward(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let k = wg.x;
    if (k >= params.num_rewarded) {
        return;
    }
    let i = rewarded_idx[k];
    if (i >= params.num_cells) {
        return;
    }
    let reward = rewards[i];
    if (reward == 0.0) {
        return;
    }
    let tid = lid.x;
    let tid2 = tid + WG_SIZE;
    let lr = learning_rates[i] * reward;
    let lr_abs = abs(lr);
    let w_off = i * WEIGHTS_PER_CELL;
    let t_off = i * WEIGHTS_PER_CELL;
    let hid_off = i * BRAIN_HIDDEN;
    let out_off = i * BRAIN_OUTPUTS;

    // L1 weights: Oja-regularised trace update, row by row.
    let w1_base = w_off + W1_OFFSET;
    let b1_base = w_off + B1_OFFSET;
    let t1_base = t_off + W1_OFFSET;
    for (var h: u32 = 0u; h < BRAIN_HIDDEN; h = h + 1u) {
        let row_base = w1_base + h * BRAIN_INPUTS;
        let trow_base = t1_base + h * BRAIN_INPUTS;
        let post = last_hidden[hid_off + h];
        let oja_coef = post * post;
        if (tid < BRAIN_INPUTS) {
            let w_idx = row_base + tid;
            let w_old = brain_weights[w_idx];
            brain_weights[w_idx] =
                w_old + lr * brain_traces[trow_base + tid] - lr_abs * oja_coef * w_old;
        }
        if (tid2 < BRAIN_INPUTS) {
            let w_idx = row_base + tid2;
            let w_old = brain_weights[w_idx];
            brain_weights[w_idx] =
                w_old + lr * brain_traces[trow_base + tid2] - lr_abs * oja_coef * w_old;
        }
    }
    // L1 biases ride on the activation directly (no trace, no Oja term).
    if (tid < BRAIN_HIDDEN) {
        let post = last_hidden[hid_off + tid];
        brain_weights[b1_base + tid] = brain_weights[b1_base + tid] + lr * post;
    }

    // L2 weights + biases, same shape.
    let w2_base = w_off + W2_OFFSET;
    let b2_base = w_off + B2_OFFSET;
    let t2_base = t_off + W2_OFFSET;
    for (var o: u32 = 0u; o < BRAIN_OUTPUTS; o = o + 1u) {
        let row_base = w2_base + o * BRAIN_HIDDEN;
        let trow_base = t2_base + o * BRAIN_HIDDEN;
        let post = last_outputs[out_off + o];
        let oja_coef = post * post;
        if (tid < BRAIN_HIDDEN) {
            let w_idx = row_base + tid;
            let w_old = brain_weights[w_idx];
            brain_weights[w_idx] =
                w_old + lr * brain_traces[trow_base + tid] - lr_abs * oja_coef * w_old;
        }
    }
    if (tid < BRAIN_OUTPUTS) {
        let post = last_outputs[out_off + tid];
        brain_weights[b2_base + tid] = brain_weights[b2_base + tid] + lr * post;
    }
}
