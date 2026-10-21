// Wave 7: per-tick eligibility-trace decay + accumulate (mirror of CPU
// `Brain::hebbian_step`). Runs every tick once `last_inputs/hidden/outputs`
// reflect this tick's brain forward pass; no weight changes happen here,
// only trace bookkeeping. Reward application is a separate dispatch
// (`hebbian_apply_reward.wgsl`) that fires on event.
//
//   trace_w1[h][in] = decay · trace_w1[h][in] + last_hidden[h] · last_inputs[in]
//   trace_w2[o][h]  = decay · trace_w2[o][h]  + last_outputs[o] · last_hidden[h]
//
// Decomposition: 1 cell = 1 workgroup of 64 threads. The threads first load
// `last_inputs` / `last_hidden` / `last_outputs` into workgroup-shared memory,
// then walk the trace rows one at a time with all 64 threads cooperating on
// each row's CONTIGUOUS elements (`row_base + tid`), so consecutive threads
// touch consecutive trace addresses (coalesced loads/stores). The earlier
// row-per-thread layout put adjacent threads 340 B apart and made this the
// single most expensive dispatch of the tick (~8 ms at 1500 cells); the
// per-element arithmetic is unchanged, so results are byte-identical.

const BRAIN_INPUTS: u32 = 85u;       // 27 + 2 bond inbox + 4 vibration + 6 whisker + 45 recurrent
const BRAIN_HIDDEN: u32 = 45u;
const BRAIN_OUTPUTS: u32 = 17u;      // 12 motor/morph + 2 handshake + 1 vibration emit + 2 bond message
// Trace buffer layout mirrors brain_weights: w1 first (rows × inputs), then
// w2 (rows × hidden). Bias slots are present (so the same WEIGHTS_PER_CELL
// stride works) but always zero — caller MUST NOT rely on traces for biases.
const W1_OFFSET: u32 = 0u;
const B1_OFFSET: u32 = 3825u;        // BRAIN_HIDDEN * BRAIN_INPUTS
const W2_OFFSET: u32 = 3870u;        // B1_OFFSET + BRAIN_HIDDEN
const B2_OFFSET: u32 = 4635u;        // W2_OFFSET + BRAIN_OUTPUTS * BRAIN_HIDDEN
const WEIGHTS_PER_CELL: u32 = 4652u; // B2_OFFSET + BRAIN_OUTPUTS

const WG_SIZE: u32 = 64u;

struct StepParams {
    num_cells: u32,
    dt: f32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> params: StepParams;
@group(0) @binding(1) var<storage, read> last_inputs: array<f32>;
@group(0) @binding(2) var<storage, read> last_hidden: array<f32>;
@group(0) @binding(3) var<storage, read> last_outputs: array<f32>;
@group(0) @binding(4) var<storage, read_write> brain_traces: array<f32>;
@group(0) @binding(5) var<storage, read> trace_decays: array<f32>;

var<workgroup> in_shared: array<f32, BRAIN_INPUTS>;
var<workgroup> hid_shared: array<f32, BRAIN_HIDDEN>;
var<workgroup> out_shared: array<f32, BRAIN_OUTPUTS>;

@compute @workgroup_size(64)
fn hebbian_step(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let i = wg.x;
    if (i >= params.num_cells) {
        return;
    }
    let tid = lid.x;
    let tid2 = tid + WG_SIZE;
    let inp_off = i * BRAIN_INPUTS;
    let hid_off = i * BRAIN_HIDDEN;
    let out_off = i * BRAIN_OUTPUTS;
    let t_off = i * WEIGHTS_PER_CELL;

    if (tid < BRAIN_INPUTS) {
        in_shared[tid] = last_inputs[inp_off + tid];
    }
    if (tid2 < BRAIN_INPUTS) {
        in_shared[tid2] = last_inputs[inp_off + tid2];
    }
    if (tid < BRAIN_HIDDEN) {
        hid_shared[tid] = last_hidden[hid_off + tid];
    }
    if (tid < BRAIN_OUTPUTS) {
        out_shared[tid] = last_outputs[out_off + tid];
    }
    workgroupBarrier();

    let decay = max(0.0, 1.0 - trace_decays[i] * params.dt);

    // L1 trace_w1[h][in] = decay · trace + hidden[h] · inputs[in], one row at
    // a time, the 64 threads spread over the row's inputs.
    for (var h: u32 = 0u; h < BRAIN_HIDDEN; h = h + 1u) {
        let post = hid_shared[h];
        let row_base = t_off + W1_OFFSET + h * BRAIN_INPUTS;
        if (tid < BRAIN_INPUTS) {
            let idx = row_base + tid;
            brain_traces[idx] = decay * brain_traces[idx] + post * in_shared[tid];
        }
        if (tid2 < BRAIN_INPUTS) {
            let idx = row_base + tid2;
            brain_traces[idx] = decay * brain_traces[idx] + post * in_shared[tid2];
        }
    }

    // L2 trace_w2[o][h] = decay · trace + outputs[o] · hidden[h].
    for (var o: u32 = 0u; o < BRAIN_OUTPUTS; o = o + 1u) {
        let post = out_shared[o];
        let row_base = t_off + W2_OFFSET + o * BRAIN_HIDDEN;
        if (tid < BRAIN_HIDDEN) {
            let idx = row_base + tid;
            brain_traces[idx] = decay * brain_traces[idx] + post * hid_shared[tid];
        }
    }
}
