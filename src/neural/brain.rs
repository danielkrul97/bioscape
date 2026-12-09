use rand::RngExt;
use serde::{Deserialize, Serialize};
use wide::f32x8;

use super::activation::{tanh_fast_scalar, tanh_fast_simd};
use super::cppn::Cppn;
use crate::gpu::{B1_OFFSET, B2_OFFSET, W2_OFFSET};
use crate::*;

/// Amplitude of the per-weight gaussian perturbation added on top of
/// CPPN-derived weights in `Brain::from_cppn`. The substrate maps nearby
/// hidden coordinates to nearly identical weight rows; without an explicit
/// symmetry break Hebbian + Oja only amplify the variance the substrate
/// already carries and most hidden neurons converge onto identical
/// responses. `0.05` keeps the CPPN-encoded structure dominant at gen 0
/// while guaranteeing no two rows are bit-equal.
pub const INIT_JITTER_SIGMA: f32 = 0.05;
/// Seed of the counter-based jitter hash. Hashing the flat weight index
/// (instead of advancing an RNG stream) lets the CPU decoder and
/// `shaders/cppn_from_cppn.wgsl` compute identical jitter independently,
/// and keeps `Brain::from_cppn` a pure function of its `Cppn`.
pub const INIT_JITTER_SEED: u32 = 0xb13c_a591;

#[inline]
fn lowbias32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    x
}

/// Uniform in (0, 1]. Numerator and power-of-two divisor are both exact in
/// f32, so CPU and GPU agree bit for bit before the transcendental step.
#[inline]
fn jitter_uniform(x: u32) -> f32 {
    let h = lowbias32(lowbias32(x ^ INIT_JITTER_SEED));
    ((h >> 8) + 1) as f32 / 16_777_216.0
}

/// Symmetry-breaking perturbation for the weight at flat offset `idx` of the
/// packed brain block (w1 row-major, b1, w2 row-major, b2). Box–Muller over
/// two hashed uniforms; mirrored in `shaders/cppn_from_cppn.wgsl`.
pub fn init_jitter(idx: u32) -> f32 {
    let u1 = jitter_uniform(idx);
    let u2 = jitter_uniform(idx.wrapping_add(0x9e37_79b9));
    (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos() * INIT_JITTER_SIGMA
}

/// Gen-0 output biases that give a fresh brain a usable default behaviour
/// (moves, emits, bonds, calls, stays silent on vibration). Rationale per
/// slot lives on the constants in `params/brain.rs`; mirrored in
/// `shaders/cppn_from_cppn.wgsl`.
pub fn apply_innate_biases(b2: &mut [f32; BRAIN_OUTPUTS]) {
    b2[1] += INNATE_THRUST_BIAS;
    b2[2] += INNATE_PHEROMONE_BIAS;
    b2[6] += INNATE_ATTACK_BIAS;
    b2[9] += INNATE_BOND_BIAS;
    b2[10] += INNATE_PHEROMONE_AUX_BIAS;
    b2[11] += INNATE_PHEROMONE_AUX_BIAS;
    b2[HANDSHAKE_A_OUTPUT] += INNATE_HANDSHAKE_A_BIAS;
    b2[HANDSHAKE_B_OUTPUT] += INNATE_HANDSHAKE_B_BIAS;
    // Bond-message outputs (BOND_MSG_OUTPUT_BASE..) deliberately carry no
    // innate bias: the pack channel starts silent and neutral.
    b2[VIBRATION_EMIT_OUTPUT] += INNATE_VIBRATION_EMIT_BIAS;
}

/// Sprint 144: per-cell neuron compute model. `Perceptron` is the pre-S144
/// rate-coded tanh path (default); `Izhikevich` switches the hidden layer
/// to a spiking model (membrane potential + recovery variable + sub-timestep
/// integration). S144 just plumbs the enum through Genome; the actual
/// Izhikevich forward arrives in S146 (CPU) and S147 (GPU).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u32)]
pub enum NeuronModel {
    Perceptron = 0,
    Izhikevich = 1,
}

impl Default for NeuronModel {
    fn default() -> Self {
        NeuronModel::Perceptron
    }
}

impl NeuronModel {
    /// GPU side stores the model as `u32` per cell; this is the canonical
    /// encoding for that buffer.
    pub fn as_u32(self) -> u32 {
        self as u32
    }

    pub fn from_u32(v: u32) -> Self {
        match v {
            1 => NeuronModel::Izhikevich,
            _ => NeuronModel::Perceptron,
        }
    }

    /// Signal carried by one hidden activation, in `[0, 1]`: `|h|` for the
    /// tanh perceptron, firing rate `(h + 1) / 2` for Izhikevich, whose
    /// silence encodes as `h = −1` and must not count as activity.
    pub fn activity(self, h: f32) -> f32 {
        match self {
            NeuronModel::Perceptron => h.abs(),
            NeuronModel::Izhikevich => (h + 1.0) * 0.5,
        }
    }
}

/// One Kahan compensated add of `addend` into 8-lane SIMD accumulator
/// `acc` with 8-lane compensation `comp`. Mirrors the scalar GPU-shader
/// loop step in `shaders/brain_forward.wgsl` so error budgets line up
/// across compute paths.
#[inline(always)]
fn kahan_step_simd(addend: f32x8, acc: &mut f32x8, comp: &mut f32x8) {
    let y = addend - *comp;
    let t = *acc + y;
    *comp = (t - *acc) - y;
    *acc = t;
}

/// Horizontally combine an 8-lane Kahan accumulator into a scalar using
/// the same compensated-summation pattern. Per-lane partial sums merge in
/// fixed order (lane 0 → lane 7) so different runs produce identical
/// last-bit results given identical lane contents.
#[inline(always)]
fn kahan_reduce_lanes(acc: f32x8) -> f32 {
    let arr = acc.to_array();
    let mut sum = 0.0_f32;
    let mut comp = 0.0_f32;
    for &x in &arr {
        let y = x - comp;
        let t = sum + y;
        comp = (t - sum) - y;
        sum = t;
    }
    sum
}

/// Sprint 189: LayerNorm — mean-centre + unit-variance the first `n` slots
/// of `xs` in place. Mirror of the GPU forward shader (`shaders/
/// brain_forward.wgsl`); CPU and GPU must produce bit-close results so
/// the parity tests stay green. Inactive slots (`i ≥ n`) are untouched
/// and excluded from the mean / variance estimate.
#[inline]
fn layer_norm_in_place(xs: &mut [f32], n: usize) {
    if n == 0 {
        return;
    }
    let inv_n = 1.0_f32 / n as f32;
    let mut sum = 0.0_f32;
    for &x in &xs[..n] {
        sum += x;
    }
    let mean = sum * inv_n;
    let mut var_sum = 0.0_f32;
    for &x in &xs[..n] {
        let d = x - mean;
        var_sum += d * d;
    }
    let inv_std = 1.0_f32 / (var_sum * inv_n + 1e-6_f32).sqrt();
    for x in &mut xs[..n] {
        *x = (*x - mean) * inv_std;
    }
}

/// Sprint 192: numerically stable softplus mirroring the GPU helper in
/// `brain_forward.wgsl`. The `min(x, 20)` clamp keeps `exp()` from
/// blowing past f32 range; above 20 the function is indistinguishable
/// from `x` itself in IEEE-754 anyway.
#[inline]
fn softplus_stable(x: f32) -> f32 {
    let capped = x.min(20.0);
    (1.0 + capped.exp()).ln()
}

/// Sprint 192: subtractive lateral inhibition on a preact vector. Each
/// `xs[i]` (for `i < n`) is reduced by `α × mean_{j ≠ i}(softplus(xs[j]))`.
/// Strongly-positive entries dominate the inhibition pool and force
/// weakly-positive entries closer to zero — over many ticks this keeps
/// the Hebbian update per-neuron-distinct, preventing the row-collapse
/// that returns after S188-S191 alone (~6000 ticks observed).
#[inline]
fn lateral_inhibition_in_place(xs: &mut [f32], n: usize, alpha: f32) {
    if alpha <= 0.0 || n < 2 {
        return;
    }
    let mut sp_sum = 0.0_f32;
    let mut sp_self = [0.0_f32; BRAIN_HIDDEN];
    for i in 0..n {
        let sp = softplus_stable(xs[i]);
        sp_self[i] = sp;
        sp_sum += sp;
    }
    let inv_others = 1.0_f32 / (n - 1) as f32;
    for i in 0..n {
        let others = sp_sum - sp_self[i];
        xs[i] -= alpha * others * inv_others;
    }
}

impl Brain {
    /// All-zero brain. Used as a placeholder when the caller knows the
    /// brain will be materialised by the very next operation (e.g.,
    /// `Genome::crossover` returns this so the chained `.mutate()` can fill
    /// in the real weights via `Brain::from_cppn` once — instead of twice).
    pub const fn zeros() -> Self {
        Brain {
            hidden_n: BRAIN_HIDDEN_DEFAULT as u32,
            w1: [[0.0; BRAIN_INPUTS]; BRAIN_HIDDEN],
            b1: [0.0; BRAIN_HIDDEN],
            w2: [[0.0; BRAIN_HIDDEN]; BRAIN_OUTPUTS],
            b2: [0.0; BRAIN_OUTPUTS],
            trace_w1: [[0.0; BRAIN_INPUTS]; BRAIN_HIDDEN],
            trace_w2: [[0.0; BRAIN_HIDDEN]; BRAIN_OUTPUTS],
            membrane: [IZH_V_REST; BRAIN_HIDDEN],
            recovery: [0.0; BRAIN_HIDDEN],
            last_pre_spike_ticks: [0; BRAIN_INPUTS],
            last_post_spike_ticks: [0; BRAIN_HIDDEN],
            pre_trace: [0.0; BRAIN_INPUTS],
            post_trace: [0.0; BRAIN_HIDDEN],
        }
    }

    /// Derive brain weights from a CPPN substrate query. For each
    /// (input, hidden) and (hidden, output) pair the CPPN is queried with
    /// both substrate coordinates and a sentinel input (1.0); the output
    /// supplies a weight and a link-existence bit. Biases come from a
    /// self-loop query (from = to, sentinel = 0). `hidden_n` is the active
    /// hidden-neuron count carried by the genome (inherited + mutated);
    /// it is clamped to `[BRAIN_HIDDEN_MIN, BRAIN_HIDDEN]`. Weights for all
    /// `BRAIN_HIDDEN` storage rows are always painted — `hidden_n` only
    /// gates how many the forward pass reads.
    ///
    /// All 4197 substrate queries go through `Cppn::forward_batch_x8`.
    /// Trailing partial batches (BRAIN_HIDDEN=45 has a 5-tail in L2 weights;
    /// the bias passes have 5- and 4-tails) are padded with copies of the
    /// last valid input so the SIMD lanes always do useful work; the
    /// padded outputs are discarded.
    pub fn from_cppn(cppn: &Cppn, hidden_n: u32) -> Brain {
        // Pre-compute substrate coordinates — otherwise input coords are
        // recomputed BRAIN_HIDDEN times, hidden coords BRAIN_OUTPUTS times.
        let input_coords: [_; BRAIN_INPUTS] = std::array::from_fn(substrate_input_coords);
        let hidden_coords: [_; BRAIN_HIDDEN] = std::array::from_fn(substrate_hidden_coords);
        let output_coords: [_; BRAIN_OUTPUTS] = std::array::from_fn(substrate_output_coords);

        let mut w1 = [[0.0_f32; BRAIN_INPUTS]; BRAIN_HIDDEN];
        let mut b1 = [0.0_f32; BRAIN_HIDDEN];
        let mut w2 = [[0.0_f32; BRAIN_HIDDEN]; BRAIN_OUTPUTS];
        let mut b2 = [0.0_f32; BRAIN_OUTPUTS];

        let mut inputs_buf = [[0.0_f32; CPPN_INPUTS]; 8];

        // L1: input → hidden weights. BRAIN_INPUTS may have a tail (e.g. 74 =
        // 9×8 + 2). Trailing partial batch padded by replicating last valid
        // input; padded outputs are discarded.
        for h in 0..BRAIN_HIDDEN {
            let to_c = hidden_coords[h];
            let mut i = 0usize;
            while i < BRAIN_INPUTS {
                let count = (BRAIN_INPUTS - i).min(8);
                for k in 0..count {
                    let from_c = input_coords[i + k];
                    inputs_buf[k] = [
                        from_c[0], from_c[1], from_c[2], to_c[0], to_c[1], to_c[2], 1.0,
                    ];
                }
                let pad = inputs_buf[count - 1];
                inputs_buf[count..].fill(pad);
                let out = cppn.forward_batch_x8(&inputs_buf);
                for k in 0..count {
                    if out[k][1] >= CPPN_LINK_EXISTS_THRESHOLD {
                        w1[h][i + k] = out[k][0];
                    }
                }
                i += 8;
            }
        }

        // L1 biases: BRAIN_HIDDEN = 45 = 5 × 8 + 5 tail. Batch + pad.
        let mut h = 0usize;
        while h < BRAIN_HIDDEN {
            let count = (BRAIN_HIDDEN - h).min(8);
            for k in 0..count {
                let to_c = hidden_coords[h + k];
                inputs_buf[k] = [to_c[0], to_c[1], to_c[2], to_c[0], to_c[1], to_c[2], 0.0];
            }
            let pad = inputs_buf[count - 1];
            inputs_buf[count..].fill(pad);
            let out = cppn.forward_batch_x8(&inputs_buf);
            for k in 0..count {
                b1[h + k] = out[k][0] * 0.5;
            }
            h += 8;
        }

        // L2: hidden → output weights. BRAIN_HIDDEN = 45 has a 5-lane tail.
        for o in 0..BRAIN_OUTPUTS {
            let to_c = output_coords[o];
            let mut h = 0usize;
            while h < BRAIN_HIDDEN {
                let count = (BRAIN_HIDDEN - h).min(8);
                for k in 0..count {
                    let from_c = hidden_coords[h + k];
                    inputs_buf[k] = [
                        from_c[0], from_c[1], from_c[2], to_c[0], to_c[1], to_c[2], 1.0,
                    ];
                }
                let pad = inputs_buf[count - 1];
                inputs_buf[count..].fill(pad);
                let out = cppn.forward_batch_x8(&inputs_buf);
                for k in 0..count {
                    if out[k][1] >= CPPN_LINK_EXISTS_THRESHOLD {
                        w2[o][h + k] = out[k][0];
                    }
                }
                h += 8;
            }
        }

        // L2 biases: BRAIN_OUTPUTS = 12 = 1 × 8 + 4 tail. Batch + pad.
        let mut o = 0usize;
        while o < BRAIN_OUTPUTS {
            let count = (BRAIN_OUTPUTS - o).min(8);
            for k in 0..count {
                let to_c = output_coords[o + k];
                inputs_buf[k] = [to_c[0], to_c[1], to_c[2], to_c[0], to_c[1], to_c[2], 0.0];
            }
            let pad = inputs_buf[count - 1];
            inputs_buf[count..].fill(pad);
            let out = cppn.forward_batch_x8(&inputs_buf);
            for k in 0..count {
                b2[o + k] = out[k][0] * 0.5;
            }
            o += 8;
        }

        // Jitter lands on every slot, gated-off links included, so rows the
        // substrate left identical still diverge under Oja / Hebbian updates.
        for (h, row) in w1.iter_mut().enumerate() {
            for (i, w) in row.iter_mut().enumerate() {
                *w += init_jitter((h * BRAIN_INPUTS + i) as u32);
            }
            b1[h] += init_jitter((B1_OFFSET + h) as u32);
        }
        for (o, row) in w2.iter_mut().enumerate() {
            for (h, w) in row.iter_mut().enumerate() {
                *w += init_jitter((W2_OFFSET + o * BRAIN_HIDDEN + h) as u32);
            }
            b2[o] += init_jitter((B2_OFFSET + o) as u32);
        }
        // After the jitter so the biases dominate the symmetry-breaking noise.
        apply_innate_biases(&mut b2);

        Brain {
            hidden_n: hidden_n.clamp(BRAIN_HIDDEN_MIN as u32, BRAIN_HIDDEN as u32),
            w1,
            b1,
            w2,
            b2,
            trace_w1: [[0.0; BRAIN_INPUTS]; BRAIN_HIDDEN],
            trace_w2: [[0.0; BRAIN_HIDDEN]; BRAIN_OUTPUTS],
            membrane: [IZH_V_REST; BRAIN_HIDDEN],
            recovery: [0.0; BRAIN_HIDDEN],
            last_pre_spike_ticks: [0; BRAIN_INPUTS],
            last_post_spike_ticks: [0; BRAIN_HIDDEN],
            pre_trace: [0.0; BRAIN_INPUTS],
            post_trace: [0.0; BRAIN_HIDDEN],
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Brain {
    /// Active hidden neuron count (≤ BRAIN_HIDDEN storage). forward, mutate,
    /// crossover, and hebbian iterate only `[0..hidden_n]`; the dead zone
    /// `[hidden_n..BRAIN_HIDDEN]` stays at zero and contributes nothing.
    /// This is the one piece of brain topology evolved at the genome level:
    /// `Genome::crossover` inherits it from a parent and `mutate_no_brain`
    /// applies a ±1 random-walk step (`hidden_n_step_rate`). `from_cppn`
    /// re-paints the weights every reproduction but takes `hidden_n` as a
    /// parameter so the evolved size survives. (The `Brain::add_neuron` /
    /// `split_link` / `remove_neuron` methods predate CPPN encoding and are
    /// no longer on the reproduction path — from_cppn overwrites weights.)
    #[serde(default = "default_hidden_n")]
    pub hidden_n: u32,
    #[serde(with = "serde_arrays_w1")]
    pub w1: [[f32; BRAIN_INPUTS]; BRAIN_HIDDEN],
    #[serde(with = "serde_arr_hidden")]
    pub b1: [f32; BRAIN_HIDDEN],
    #[serde(with = "serde_arrays_w2")]
    pub w2: [[f32; BRAIN_HIDDEN]; BRAIN_OUTPUTS],
    pub b2: [f32; BRAIN_OUTPUTS],
    /// Wave 3 eligibility trace shadow buffers — same shape as `w1`/`w2`.
    /// Each tick, `hebbian_step` decays and accumulates `pre × post` into
    /// these slots. When a reward event fires (eat / predation / novelty),
    /// `hebbian_apply_reward` does `w += lr · reward · trace` instead of
    /// the classic instantaneous `w += lr · reward · pre · post`. Effective
    /// reward window scales with `1 / decay_per_sec` — sparse-reward maze
    /// goal-reaching can credit motor outputs from many ticks earlier.
    /// Defaults to all-zeros for old checkpoints so they keep loading.
    #[serde(default = "default_trace_w1", with = "serde_arrays_w1")]
    pub trace_w1: [[f32; BRAIN_INPUTS]; BRAIN_HIDDEN],
    #[serde(default = "default_trace_w2", with = "serde_arrays_w2")]
    pub trace_w2: [[f32; BRAIN_HIDDEN]; BRAIN_OUTPUTS],
    /// Sprint 145: per-hidden-neuron Izhikevich membrane potential `v`
    /// (in mV-ish units; the canonical Izhikevich 2003 model uses
    /// `v_rest = -65`). For `NeuronModel::Perceptron` cells these slots
    /// are unused and stay at the resting potential. S146 onward (CPU) and
    /// S147 (GPU) consume them on `NeuronModel::Izhikevich` cells. Pre-S145
    /// checkpoints deserialize at the resting potential default.
    #[serde(default = "default_membrane", with = "serde_arr_hidden")]
    pub membrane: [f32; BRAIN_HIDDEN],
    /// Sprint 145: per-hidden-neuron Izhikevich recovery variable `u`.
    /// Default 0 (canonical reset value). Same model gating as `membrane`.
    #[serde(default = "default_recovery", with = "serde_arr_hidden")]
    pub recovery: [f32; BRAIN_HIDDEN],
    /// Sprint 153: last simulation tick at which each input fired a spike
    /// (threshold-encoded from continuous activations). `0` initially —
    /// callers treat 0 as "never fired" because tick 0 is the simulation
    /// start. STDP weight update (S155) computes `Δt = tick − pre_spike`
    /// to apply the timing-dependent curve. Skipped from serde — fresh on
    /// checkpoint load, recovers within a few ticks of spike-encoded input.
    #[serde(skip, default = "default_pre_spike_ticks")]
    pub last_pre_spike_ticks: [u32; BRAIN_INPUTS],
    /// Sprint 153: last tick each hidden neuron crossed the Izhikevich
    /// spike threshold. Updated in `forward_izhikevich_with_state`. Same
    /// "0 = never fired" convention as pre-spike ticks.
    #[serde(skip, default = "default_post_spike_ticks")]
    pub last_post_spike_ticks: [u32; BRAIN_HIDDEN],
    /// Sprint 154: per-input decaying spike trace for STDP. Bumps by 1 on
    /// pre-spike, decays each tick by `exp(-dt / stdp_tau_ticks)`. The
    /// classical "trace-based STDP" formulation: combining `pre_trace[i]`
    /// at the moment of a post-spike with `a_plus` gives LTP magnitude in
    /// O(neurons), avoiding the O(synapses) cost of per-synapse traces.
    #[serde(default = "default_pre_trace", with = "serde_arr_inputs")]
    pub pre_trace: [f32; BRAIN_INPUTS],
    /// Sprint 154: matching post-spike trace for LTD path.
    #[serde(default = "default_post_trace", with = "serde_arr_hidden")]
    pub post_trace: [f32; BRAIN_HIDDEN],
}

fn default_pre_trace() -> [f32; BRAIN_INPUTS] {
    [0.0; BRAIN_INPUTS]
}

fn default_post_trace() -> [f32; BRAIN_HIDDEN] {
    [0.0; BRAIN_HIDDEN]
}

fn default_pre_spike_ticks() -> [u32; BRAIN_INPUTS] {
    [0; BRAIN_INPUTS]
}

fn default_post_spike_ticks() -> [u32; BRAIN_HIDDEN] {
    [0; BRAIN_HIDDEN]
}

/// Sprint 145: canonical Izhikevich 2003 resting potential. Pre-S145
/// checkpoints serde-default into this so the membrane buffer starts at
/// rest, exactly where a fresh Izhikevich cell would begin.
pub const IZH_V_REST: f32 = -65.0;

/// Sprint 146: canonical Izhikevich 2003 regular-spiking parameters.
/// `a` = recovery time constant, `b` = recovery sensitivity to membrane,
/// `c` = post-spike membrane reset, `d` = post-spike recovery jump.
/// Threshold for spike emission is 30 mV.
pub const IZH_A: f32 = 0.02;
pub const IZH_B: f32 = 0.2;
pub const IZH_C: f32 = -65.0;
pub const IZH_D: f32 = 8.0;
pub const IZH_SPIKE_THRESHOLD: f32 = 30.0;

/// Sprint 146: sub-step count per simulation tick for Izhikevich. Each
/// tick covers `IZH_TICK_MS` ms of biological time split into
/// `IZH_SUBSTEPS` Euler integration steps. 32 sub-steps × 0.5 ms = 16 ms
/// matches the 60 Hz simulation tick. The `0.04 v²` term makes the ODE
/// stiff — 2 ms steps were numerically unstable (caused spurious spikes
/// even at zero input). 0.5 ms is the canonical Izhikevich recommendation.
/// S151 may push this lower if precision becomes a blocker.
pub const IZH_SUBSTEPS: usize = 32;
pub const IZH_TICK_MS: f32 = 16.0;
pub const IZH_DT_PER_SUBSTEP_MS: f32 = IZH_TICK_MS / IZH_SUBSTEPS as f32;

/// Spike count per tick that maps to hidden `+1` (125 Hz). Regular-spiking
/// neurons reach ~1 spike/tick at currents brains actually produce, so
/// normalising by `IZH_SUBSTEPS` (32) pinned every hidden at ≈ −1.
pub const IZH_FULL_SCALE_SPIKES: f32 = 2.0;

/// Mirror of `brain_forward_izhikevich.wgsl`.
pub fn izhikevich_activation(spike_count: u32) -> f32 {
    2.0 * (spike_count as f32 / IZH_FULL_SCALE_SPIKES).min(1.0) - 1.0
}

fn default_membrane() -> [f32; BRAIN_HIDDEN] {
    [IZH_V_REST; BRAIN_HIDDEN]
}

fn default_recovery() -> [f32; BRAIN_HIDDEN] {
    [0.0; BRAIN_HIDDEN]
}

fn default_trace_w1() -> [[f32; BRAIN_INPUTS]; BRAIN_HIDDEN] {
    [[0.0; BRAIN_INPUTS]; BRAIN_HIDDEN]
}

fn default_trace_w2() -> [[f32; BRAIN_HIDDEN]; BRAIN_OUTPUTS] {
    [[0.0; BRAIN_HIDDEN]; BRAIN_OUTPUTS]
}

fn default_hidden_n() -> u32 {
    BRAIN_HIDDEN_DEFAULT as u32
}

// Serde 1 has native const-generic support for `[T; N]`, but nested fixed
// arrays (`[[f32; 36]; 16]`) need a manual workaround — encode as flat
// `Vec<f32>`, reconstruct on the way back.
pub mod serde_arrays_w1 {
    use super::{BRAIN_HIDDEN, BRAIN_INPUTS};
    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    pub fn serialize<S: Serializer>(
        w: &[[f32; BRAIN_INPUTS]; BRAIN_HIDDEN],
        s: S,
    ) -> Result<S::Ok, S::Error> {
        let flat: Vec<f32> = w.iter().flat_map(|row| row.iter().copied()).collect();
        flat.serialize(s)
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(
        d: D,
    ) -> Result<[[f32; BRAIN_INPUTS]; BRAIN_HIDDEN], D::Error> {
        let flat: Vec<f32> = Vec::deserialize(d)?;
        if flat.len() != BRAIN_HIDDEN * BRAIN_INPUTS {
            return Err(serde::de::Error::custom("w1 length mismatch"));
        }
        let mut out = [[0.0_f32; BRAIN_INPUTS]; BRAIN_HIDDEN];
        for (i, row) in out.iter_mut().enumerate() {
            row.copy_from_slice(&flat[i * BRAIN_INPUTS..(i + 1) * BRAIN_INPUTS]);
        }
        Ok(out)
    }
}

pub mod serde_arrays_w2 {
    use super::{BRAIN_HIDDEN, BRAIN_OUTPUTS};
    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    pub fn serialize<S: Serializer>(
        w: &[[f32; BRAIN_HIDDEN]; BRAIN_OUTPUTS],
        s: S,
    ) -> Result<S::Ok, S::Error> {
        let flat: Vec<f32> = w.iter().flat_map(|row| row.iter().copied()).collect();
        flat.serialize(s)
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(
        d: D,
    ) -> Result<[[f32; BRAIN_HIDDEN]; BRAIN_OUTPUTS], D::Error> {
        let flat: Vec<f32> = Vec::deserialize(d)?;
        if flat.len() != BRAIN_OUTPUTS * BRAIN_HIDDEN {
            return Err(serde::de::Error::custom("w2 length mismatch"));
        }
        let mut out = [[0.0_f32; BRAIN_HIDDEN]; BRAIN_OUTPUTS];
        for (i, row) in out.iter_mut().enumerate() {
            row.copy_from_slice(&flat[i * BRAIN_HIDDEN..(i + 1) * BRAIN_HIDDEN]);
        }
        Ok(out)
    }
}

// Serde's native `[T; N]` impl only covers N ≤ 32 — these wrappers handle
// `BRAIN_INPUTS` and `BRAIN_HIDDEN` which exceed that.
pub mod serde_arr_inputs {
    use super::BRAIN_INPUTS;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    pub fn serialize<S: Serializer>(a: &[f32; BRAIN_INPUTS], s: S) -> Result<S::Ok, S::Error> {
        a.as_slice().serialize(s)
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<[f32; BRAIN_INPUTS], D::Error> {
        let v: Vec<f32> = Vec::deserialize(d)?;
        if v.len() != BRAIN_INPUTS {
            return Err(serde::de::Error::custom("inputs length mismatch"));
        }
        let mut a = [0.0_f32; BRAIN_INPUTS];
        a.copy_from_slice(&v);
        Ok(a)
    }
}

pub mod serde_arr_hidden {
    use super::BRAIN_HIDDEN;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    pub fn serialize<S: Serializer>(a: &[f32; BRAIN_HIDDEN], s: S) -> Result<S::Ok, S::Error> {
        a.as_slice().serialize(s)
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<[f32; BRAIN_HIDDEN], D::Error> {
        let v: Vec<f32> = Vec::deserialize(d)?;
        if v.len() != BRAIN_HIDDEN {
            return Err(serde::de::Error::custom("hidden length mismatch"));
        }
        let mut a = [0.0_f32; BRAIN_HIDDEN];
        a.copy_from_slice(&v);
        Ok(a)
    }
}

impl Brain {
    pub fn random(rng: &mut impl RngExt) -> Self {
        Self::random_with_hidden(rng, BRAIN_HIDDEN_DEFAULT as u32)
    }

    /// Variable-size random init. `hidden_n` neurons are populated; the rest
    /// of the storage is zero and stays inert in forward passes. RNG draws
    /// happen only inside the active region: the same seed with
    /// `hidden_n = BRAIN_HIDDEN_DEFAULT` reproduces the pre-storage-bump
    /// sequence byte-identical.
    pub fn random_with_hidden(rng: &mut impl RngExt, hidden_n: u32) -> Self {
        debug_assert!(
            (hidden_n as usize) >= BRAIN_HIDDEN_MIN && (hidden_n as usize) <= BRAIN_HIDDEN,
            "hidden_n {} out of [{}, {}]",
            hidden_n,
            BRAIN_HIDDEN_MIN,
            BRAIN_HIDDEN
        );
        let h_n = hidden_n as usize;
        // Active input width = sensory inputs + recurrent slots for live
        // hiddens. With h_n = 16 default, 20 + 16 = 36 — matches the
        // pre-storage-bump RNG sequence.
        let active_inputs = BRAIN_INPUTS_SENSORY + h_n;
        let mut w1 = [[0.0; BRAIN_INPUTS]; BRAIN_HIDDEN];
        let mut b1 = [0.0; BRAIN_HIDDEN];
        let mut w2 = [[0.0; BRAIN_HIDDEN]; BRAIN_OUTPUTS];
        let mut b2 = [0.0; BRAIN_OUTPUTS];
        for i in 0..h_n {
            for w in w1[i].iter_mut().take(active_inputs) {
                *w = gaussian(rng);
            }
            b1[i] = gaussian(rng);
        }
        for (row, bias) in w2.iter_mut().zip(b2.iter_mut()) {
            for w in row.iter_mut().take(h_n) {
                *w = gaussian(rng);
            }
            *bias = gaussian(rng);
        }
        apply_innate_biases(&mut b2);
        Self {
            hidden_n,
            w1,
            b1,
            w2,
            b2,
            trace_w1: [[0.0; BRAIN_INPUTS]; BRAIN_HIDDEN],
            trace_w2: [[0.0; BRAIN_HIDDEN]; BRAIN_OUTPUTS],
            membrane: [IZH_V_REST; BRAIN_HIDDEN],
            recovery: [0.0; BRAIN_HIDDEN],
            last_pre_spike_ticks: [0; BRAIN_INPUTS],
            last_post_spike_ticks: [0; BRAIN_HIDDEN],
            pre_trace: [0.0; BRAIN_INPUTS],
            post_trace: [0.0; BRAIN_HIDDEN],
        }
    }

    pub fn forward(&self, inputs: &[f32; BRAIN_INPUTS]) -> [f32; BRAIN_OUTPUTS] {
        self.forward_with_state(inputs, LATERAL_INHIBITION_ALPHA).1
    }

    /// Sprint 146: Izhikevich forward. `pre_hidden = w1·inputs + b1`
    /// becomes the injection current `I` for the diff equations, integrated
    /// over `IZH_SUBSTEPS` sub-steps per tick. Membrane / recovery state
    /// persists across ticks (mutates `self.membrane` / `self.recovery`).
    /// Hidden activation = `2 × min(spike_count / IZH_FULL_SCALE_SPIKES, 1) − 1`
    /// so the downstream `w2` motor layer sees roughly the same `[-1, +1]`
    /// range as the perceptron path.
    /// Sprint 153: also threshold-encodes inputs into `last_pre_spike_ticks`
    /// and records every post-neuron spike into `last_post_spike_ticks` so
    /// the future STDP rule (S155) has the timing information it needs.
    /// `tick` is the current simulation tick — caller threads through.
    pub fn forward_izhikevich_with_state(
        &mut self,
        inputs: &[f32; BRAIN_INPUTS],
        tick: u32,
        lateral_alpha: f32,
    ) -> ([f32; BRAIN_HIDDEN], [f32; BRAIN_OUTPUTS]) {
        let h_n = self.hidden_n as usize;

        // Sprint 153: pre-spike encoding. Any input crossing the threshold
        // this tick stamps its `last_pre_spike_ticks` slot — the STDP rule
        // measures `Δt = tick − last_pre_spike` against the post-spike time.
        for j in 0..BRAIN_INPUTS {
            if inputs[j] > SPIKE_ENCODE_THRESHOLD {
                self.last_pre_spike_ticks[j] = tick;
            }
        }

        // L1 matvec (same dot product as perceptron pre-activation) →
        // injection current. Plain scalar loop here: Izhikevich is not the
        // perf-critical path in S146 (Perceptron lineages dominate), and a
        // scalar loop matches the GPU shader S147 will mirror.
        let mut current = [0.0_f32; BRAIN_HIDDEN];
        for i in 0..h_n {
            let row = &self.w1[i];
            let mut acc = 0.0_f32;
            for j in 0..BRAIN_INPUTS {
                acc += row[j] * inputs[j];
            }
            current[i] = acc + self.b1[i];
        }

        // Sprint 192: lateral inhibition on injection current. Mirror of
        // GPU `brain_forward_izhikevich.wgsl`. With `α = 0` this is a
        // no-op and the path stays byte-identical with pre-S192 behaviour.
        // Only the active range [0, h_n) participates — dead-zone w1/b1
        // are CPPN-materialised (non-zero) for post-mating children, so
        // iterating BRAIN_HIDDEN here would mix CPPN garbage into the
        // softplus pool. Same `tid < h_n` gating as the Perceptron path.
        lateral_inhibition_in_place(&mut current, h_n, lateral_alpha);

        // Sub-step Euler integration of the (v, u) ODE.
        let dt = IZH_DT_PER_SUBSTEP_MS;
        let mut spike_counts = [0_u32; BRAIN_HIDDEN];
        for _ in 0..IZH_SUBSTEPS {
            for i in 0..h_n {
                let v = self.membrane[i];
                let u = self.recovery[i];
                let dv = 0.04 * v * v + 5.0 * v + 140.0 - u + current[i];
                let du = IZH_A * (IZH_B * v - u);
                let v_new = v + dv * dt;
                let u_new = u + du * dt;
                if v_new >= IZH_SPIKE_THRESHOLD {
                    self.membrane[i] = IZH_C;
                    self.recovery[i] = u_new + IZH_D;
                    spike_counts[i] += 1;
                    // Sprint 153: a post-spike happened this sub-step — the
                    // resolution we record is the whole tick (sufficient for
                    // STDP windows ≥ 1 tick).
                    self.last_post_spike_ticks[i] = tick;
                } else {
                    self.membrane[i] = v_new;
                    self.recovery[i] = u_new;
                }
            }
        }

        // Map spike count to hidden activation in [-1, +1].
        let mut hidden = [0.0_f32; BRAIN_HIDDEN];
        for i in 0..h_n {
            hidden[i] = izhikevich_activation(spike_counts[i]);
        }

        // L2 matvec + LayerNorm + tanh — identical shape to perceptron
        // path so `w2`/`b2` evolved under perceptron can run with
        // Izhikevich hidden. Sprint 189: same LayerNorm contract as the
        // perceptron output layer (`Brain::forward_with_state`).
        let mut pre_out = [0.0_f32; BRAIN_OUTPUTS];
        for o in 0..BRAIN_OUTPUTS {
            let row = &self.w2[o];
            let mut acc = 0.0_f32;
            for j in 0..h_n {
                acc += row[j] * hidden[j];
            }
            pre_out[o] = acc + self.b2[o];
        }
        layer_norm_in_place(&mut pre_out, BRAIN_OUTPUTS);
        let mut outputs = [0.0_f32; BRAIN_OUTPUTS];
        for o in 0..BRAIN_OUTPUTS {
            outputs[o] = tanh_fast_scalar(pre_out[o]);
        }

        (hidden, outputs)
    }

    /// Forward pass that also returns hidden activations (needed for Hebbian
    /// updates).
    ///
    /// Matvec uses **Kahan compensated summation** in 8-lane SIMD parallel
    /// across the dot-product, then a sequential Kahan horizontal reduce.
    /// The compensation term bounds the per-dot-product error to O(ε)
    /// regardless of summation order — that is what shrinks the CPU/GPU
    /// brain-forward drift after the V8 RNG unification closed Brownian as
    /// a divergence source. Trade-off: no FMA in the inner product (Kahan
    /// requires separate mul + add to keep the compensation term valid),
    /// but the dependency chain stays SIMD-pipelined.
    ///
    /// tanh activation is still vectorized via `tanh_fast` over the active
    /// hidden range.
    // L1_TAIL/L2_TAIL branches are statically dead when BRAIN_INPUTS /
    // BRAIN_HIDDEN are multiples of 8, but kept defensive in case the
    // dimensions change. Clippy lints flag the dead branch as unreachable.
    #[allow(clippy::absurd_extreme_comparisons, clippy::out_of_bounds_indexing)]
    pub fn forward_with_state(
        &self,
        inputs: &[f32; BRAIN_INPUTS],
        lateral_alpha: f32,
    ) -> ([f32; BRAIN_HIDDEN], [f32; BRAIN_OUTPUTS]) {
        const L1_FULL: usize = BRAIN_INPUTS / 8;
        const L1_TAIL: usize = BRAIN_INPUTS % 8;
        const L1_LANES: usize = L1_FULL + (L1_TAIL != 0) as usize;
        const L2_FULL: usize = BRAIN_HIDDEN / 8;
        const L2_TAIL: usize = BRAIN_HIDDEN % 8;
        const L2_LANES: usize = L2_FULL + (L2_TAIL != 0) as usize;

        let h_n = self.hidden_n as usize;

        // Pack inputs into f32x8 lanes; tail zero-padded.
        let mut input_lanes = [f32x8::ZERO; L1_LANES];
        for k in 0..L1_FULL {
            input_lanes[k] = f32x8::new(inputs[k * 8..(k + 1) * 8].try_into().unwrap());
        }
        if L1_TAIL > 0 {
            let mut tail = [0.0_f32; 8];
            tail[..L1_TAIL].copy_from_slice(&inputs[L1_FULL * 8..]);
            input_lanes[L1_FULL] = f32x8::new(tail);
        }

        // L1 matvec with Kahan compensated summation in each SIMD lane.
        let mut pre_hidden = [0.0_f32; BRAIN_HIDDEN];
        for i in 0..h_n {
            let row = &self.w1[i];
            let mut acc = f32x8::ZERO;
            let mut comp = f32x8::ZERO;
            for k in 0..L1_FULL {
                let w = f32x8::new(row[k * 8..(k + 1) * 8].try_into().unwrap());
                kahan_step_simd(w * input_lanes[k], &mut acc, &mut comp);
            }
            if L1_TAIL > 0 {
                let mut tail = [0.0_f32; 8];
                tail[..L1_TAIL].copy_from_slice(&row[L1_FULL * 8..]);
                kahan_step_simd(f32x8::new(tail) * input_lanes[L1_FULL], &mut acc, &mut comp);
            }
            pre_hidden[i] = self.b1[i] + kahan_reduce_lanes(acc);
        }

        // Sprint 192: lateral inhibition before LayerNorm. Mirror of the
        // GPU forward shader; strongly-active neurons inhibit weakly-active
        // ones, amplifying init-jitter diversity so Hebbian updates stay
        // per-neuron-distinct over many ticks.
        lateral_inhibition_in_place(&mut pre_hidden, h_n, lateral_alpha);

        // Sprint 189: LayerNorm over the active hidden range before tanh —
        // breaks the recurrent-saturation feedback loop. Mirror of the GPU
        // path in `shaders/brain_forward.wgsl`.
        layer_norm_in_place(&mut pre_hidden, h_n);

        // Vectorized tanh in chunks of 8 over active hiddens; scalar tail.
        let mut hidden = [0.0_f32; BRAIN_HIDDEN];
        let full_chunks = h_n / 8;
        for c in 0..full_chunks {
            let start = c * 8;
            let arr: [f32; 8] = pre_hidden[start..start + 8].try_into().unwrap();
            let activated = tanh_fast_simd(f32x8::new(arr)).to_array();
            hidden[start..start + 8].copy_from_slice(&activated);
        }
        for i in full_chunks * 8..h_n {
            hidden[i] = tanh_fast_scalar(pre_hidden[i]);
        }

        // Pack hidden into lanes for L2.
        let mut hidden_lanes = [f32x8::ZERO; L2_LANES];
        for k in 0..L2_FULL {
            hidden_lanes[k] = f32x8::new(hidden[k * 8..(k + 1) * 8].try_into().unwrap());
        }
        if L2_TAIL > 0 {
            let mut tail = [0.0_f32; 8];
            tail[..L2_TAIL].copy_from_slice(&hidden[L2_FULL * 8..]);
            hidden_lanes[L2_FULL] = f32x8::new(tail);
        }

        // L2 matvec with Kahan compensated summation; BRAIN_OUTPUTS is small
        // so we still do scalar tanh per output at the end.
        let mut pre_out = [0.0_f32; BRAIN_OUTPUTS];
        for ((o, row), &bias) in pre_out.iter_mut().zip(self.w2.iter()).zip(self.b2.iter()) {
            let mut acc = f32x8::ZERO;
            let mut comp = f32x8::ZERO;
            for k in 0..L2_FULL {
                let w = f32x8::new(row[k * 8..(k + 1) * 8].try_into().unwrap());
                kahan_step_simd(w * hidden_lanes[k], &mut acc, &mut comp);
            }
            if L2_TAIL > 0 {
                let mut tail = [0.0_f32; 8];
                tail[..L2_TAIL].copy_from_slice(&row[L2_FULL * 8..]);
                kahan_step_simd(
                    f32x8::new(tail) * hidden_lanes[L2_FULL],
                    &mut acc,
                    &mut comp,
                );
            }
            *o = bias + kahan_reduce_lanes(acc);
        }
        // Sprint 189: LayerNorm output preacts before tanh. Same parity
        // contract as the L1 path above.
        layer_norm_in_place(&mut pre_out, BRAIN_OUTPUTS);
        let mut out = [0.0_f32; BRAIN_OUTPUTS];
        for (o, &p) in out.iter_mut().zip(pre_out.iter()) {
            *o = tanh_fast_scalar(p);
        }
        (hidden, out)
    }

    /// Reward-modulated Hebbian update with Oja correction:
    /// `Δw = lr · reward · post · (pre − post · w)`
    /// `   = lr · reward · post · pre  −  lr · reward · post² · w`.
    /// The first term is classic Hebb; the second pulls every weight
    /// toward `pre / post`, giving a finite equilibrium without needing
    /// the L2 cap to clip overshoots. Across hidden neurons the rule
    /// promotes principal-component-like decorrelation (Oja 1982).
    /// Biases keep classic Hebb (no `w` to regularise).
    ///
    /// Pre/post activations come from a stored prior forward pass, so credit
    /// assignment is myopic (1-tick window). Reward fires on biologically
    /// meaningful events (eating, predation kills).
    ///
    /// Updates iterate the full row width via `f32x8`. Dead-zone neurons
    /// (`hidden = 0`) self-cancel both terms (`Δw = 0`).
    #[allow(clippy::absurd_extreme_comparisons, clippy::out_of_bounds_indexing)]
    pub fn hebbian_update(
        &mut self,
        last_inputs: &[f32; BRAIN_INPUTS],
        last_hidden: &[f32; BRAIN_HIDDEN],
        last_outputs: &[f32; BRAIN_OUTPUTS],
        reward: f32,
        learning_rate: f32,
    ) {
        const L1_FULL: usize = BRAIN_INPUTS / 8;
        const L1_TAIL: usize = BRAIN_INPUTS % 8;
        const L2_FULL: usize = BRAIN_HIDDEN / 8;
        const L2_TAIL: usize = BRAIN_HIDDEN % 8;

        let lr = learning_rate * reward;
        let h_n = self.hidden_n as usize;

        // L1: w1[i][j] += lr · post · pre − lr · post² · w1[i][j].
        for i in 0..h_n {
            let post = last_hidden[i];
            let lr_post = f32x8::splat(lr * post);
            let lr_post_sq = f32x8::splat(lr * post * post);
            let row = &mut self.w1[i];
            for k in 0..L1_FULL {
                let w = f32x8::new(row[k * 8..(k + 1) * 8].try_into().unwrap());
                let x = f32x8::new(last_inputs[k * 8..(k + 1) * 8].try_into().unwrap());
                // updated = w + lr_post * x - lr_post_sq * w
                //         = w * (1 - lr_post_sq) + lr_post * x
                let updated = (w - lr_post_sq * w + lr_post * x).to_array();
                row[k * 8..(k + 1) * 8].copy_from_slice(&updated);
            }
            if L1_TAIL > 0 {
                let mut tail_w = [0.0_f32; 8];
                let mut tail_x = [0.0_f32; 8];
                tail_w[..L1_TAIL].copy_from_slice(&row[L1_FULL * 8..]);
                tail_x[..L1_TAIL].copy_from_slice(&last_inputs[L1_FULL * 8..]);
                let w = f32x8::new(tail_w);
                let x = f32x8::new(tail_x);
                let updated = (w - lr_post_sq * w + lr_post * x).to_array();
                row[L1_FULL * 8..].copy_from_slice(&updated[..L1_TAIL]);
            }
            self.b1[i] += lr * post;
        }

        // L2: w2[o][j] += lr · post · pre − lr · post² · w2[o][j],
        // where post = last_outputs[o], pre = last_hidden[j].
        for (o, row) in self.w2.iter_mut().enumerate() {
            let post = last_outputs[o];
            let lr_post = f32x8::splat(lr * post);
            let lr_post_sq = f32x8::splat(lr * post * post);
            for k in 0..L2_FULL {
                let w = f32x8::new(row[k * 8..(k + 1) * 8].try_into().unwrap());
                let h = f32x8::new(last_hidden[k * 8..(k + 1) * 8].try_into().unwrap());
                let updated = (w - lr_post_sq * w + lr_post * h).to_array();
                row[k * 8..(k + 1) * 8].copy_from_slice(&updated);
            }
            if L2_TAIL > 0 {
                let mut tail_w = [0.0_f32; 8];
                let mut tail_h = [0.0_f32; 8];
                tail_w[..L2_TAIL].copy_from_slice(&row[L2_FULL * 8..]);
                tail_h[..L2_TAIL].copy_from_slice(&last_hidden[L2_FULL * 8..]);
                let w = f32x8::new(tail_w);
                let h = f32x8::new(tail_h);
                let updated = (w - lr_post_sq * w + lr_post * h).to_array();
                row[L2_FULL * 8..].copy_from_slice(&updated[..L2_TAIL]);
            }
        }
        for (b, &o) in self.b2.iter_mut().zip(last_outputs.iter()) {
            *b += lr * o;
        }
    }

    /// Wave 3: per-tick eligibility-trace decay + accumulate. Runs every
    /// tick after the brain forward pass; no weight changes happen here —
    /// just trace bookkeeping. `decay = (1 − decay_per_sec · dt)`. Applied
    /// `trace = decay · trace + pre · post`. When a reward event later
    /// fires `hebbian_apply_reward`, the cell can credit motor outputs from
    /// many ticks earlier (effective window ~ 1 / decay_per_sec). Iterates
    /// only the active hidden range to leave dead-zone weights at 0.
    pub fn hebbian_step(
        &mut self,
        last_inputs: &[f32; BRAIN_INPUTS],
        last_hidden: &[f32; BRAIN_HIDDEN],
        last_outputs: &[f32; BRAIN_OUTPUTS],
        dt: f32,
        decay_per_sec: f32,
    ) {
        let decay = (1.0 - decay_per_sec * dt).max(0.0);
        let h_n = self.hidden_n as usize;
        let active_inputs = BRAIN_INPUTS_SENSORY + h_n;
        for i in 0..h_n {
            let post = last_hidden[i];
            for j in 0..active_inputs {
                self.trace_w1[i][j] = decay * self.trace_w1[i][j] + post * last_inputs[j];
            }
        }
        for (o, row) in self.trace_w2.iter_mut().enumerate() {
            let post = last_outputs[o];
            for j in 0..h_n {
                row[j] = decay * row[j] + post * last_hidden[j];
            }
        }
    }

    /// Wave 3: apply a reward event against the accumulated eligibility
    /// trace. `Δw[i,j] = lr · reward · trace[i,j]`. Fires on eat / predation
    /// / novelty events. Does not reset traces — they keep decaying tick by
    /// tick, so a long reward streak reinforces the same recent motor
    /// pattern multiple times. Bias terms ride on `last_hidden` /
    /// `last_outputs` since traces only cover weights, not biases.
    pub fn hebbian_apply_reward(
        &mut self,
        last_hidden: &[f32; BRAIN_HIDDEN],
        last_outputs: &[f32; BRAIN_OUTPUTS],
        reward: f32,
        learning_rate: f32,
    ) {
        let lr = learning_rate * reward;
        // The Oja regulariser `−|lr| · post² · w` must stay a decay toward
        // `trace / post²` for negative rewards too; a signed coefficient would
        // inflate saturated rows on every damage event. Mirror of
        // `shaders/hebbian_apply_reward.wgsl`.
        let lr_abs = lr.abs();
        let h_n = self.hidden_n as usize;
        let active_inputs = BRAIN_INPUTS_SENSORY + h_n;
        for i in 0..h_n {
            let post = last_hidden[i];
            let oja_coef = post * post;
            for j in 0..active_inputs {
                let w = self.w1[i][j];
                self.w1[i][j] = w + lr * self.trace_w1[i][j] - lr_abs * oja_coef * w;
            }
            self.b1[i] += lr * post;
        }
        for (o, row) in self.w2.iter_mut().enumerate() {
            let post = last_outputs[o];
            let oja_coef = post * post;
            for j in 0..h_n {
                let w = row[j];
                row[j] = w + lr * self.trace_w2[o][j] - lr_abs * oja_coef * w;
            }
            self.b2[o] += lr * post;
        }
    }

    /// Sprint 154: STDP trace step. Decays `pre_trace` and `post_trace`
    /// according to the cell's `stdp_tau_ticks`, then bumps any trace
    /// slot whose corresponding spike-time array matches the current
    /// `tick` (i.e., the neuron fired this tick). Single combined pass so
    /// we walk each array once per tick.
    pub fn stdp_step(&mut self, tick: u32, tau_ticks: f32) {
        let decay = (-1.0_f32 / tau_ticks.max(MIN_STDP_TAU_TICKS)).exp();
        for j in 0..BRAIN_INPUTS {
            self.pre_trace[j] *= decay;
            if self.last_pre_spike_ticks[j] == tick {
                self.pre_trace[j] += 1.0;
            }
        }
        for h in 0..BRAIN_HIDDEN {
            self.post_trace[h] *= decay;
            if self.last_post_spike_ticks[h] == tick {
                self.post_trace[h] += 1.0;
            }
        }
    }

    /// Sprint 156: reward-modulated STDP — gates the S155 rule by an
    /// external `reward` scalar (typically the per-tick value from the
    /// S133 reward funnel). Reward 0 → no weight change; reward > 0
    /// boosts the LTP/LTD magnitudes uniformly. Three-factor learning
    /// in the simplest form (timing × pair × reward).
    pub fn stdp_apply_rewarded(&mut self, tick: u32, a_plus: f32, a_minus: f32, reward: f32) {
        if reward == 0.0 {
            return;
        }
        self.stdp_apply(tick, a_plus * reward, a_minus * reward);
    }

    /// Sprint 155: classical pair-based STDP rule. Walks every spike that
    /// happened this tick and updates the relevant `w1` synapses via
    /// per-neuron traces:
    /// - LTP: a post-spike at hidden neuron h reaches back via `pre_trace[i]`
    ///   for every input i (large trace = pre fired recently → strengthen).
    /// - LTD: a pre-spike at input i reaches forward via `post_trace[h]`
    ///   for every hidden h (post fired recently → pre was late, weaken).
    /// Iterates only `[0..hidden_n]` (S80 dead zone), so split-link grown
    /// brains pay only for their active synapses. STDP only modifies `w1`
    /// (input → hidden); `w2` keeps its rate-Hebbian path from S133.
    pub fn stdp_apply(&mut self, tick: u32, a_plus: f32, a_minus: f32) {
        let h_n = self.hidden_n as usize;
        // LTP path: any hidden neuron that spiked this tick gets all of its
        // input weights nudged up by `a_plus × pre_trace[i]`.
        for h in 0..h_n {
            if self.last_post_spike_ticks[h] != tick {
                continue;
            }
            for j in 0..BRAIN_INPUTS {
                self.w1[h][j] += a_plus * self.pre_trace[j];
            }
        }
        // LTD path: any input that spiked this tick weakens its outgoing
        // synapses by `a_minus × post_trace[h]` for each post neuron.
        for j in 0..BRAIN_INPUTS {
            if self.last_pre_spike_ticks[j] != tick {
                continue;
            }
            for h in 0..h_n {
                self.w1[h][j] -= a_minus * self.post_trace[h];
            }
        }
    }

    /// Sprint 138: row-wise L2 norm cap (synaptic scaling). For each `w1[i]`
    /// and `w2[o]` row, if `||row||_2 > cap`, scale the row to `cap`. Bias
    /// vectors are not touched. Mirrors `synaptic_scale.wgsl` for parity.
    pub fn synaptic_scale(&mut self, cap: f32) {
        let h_n = self.hidden_n as usize;
        let active_inputs = BRAIN_INPUTS_SENSORY + h_n;
        let cap_sq = cap * cap;
        for i in 0..h_n {
            let mut sum_sq = 0.0_f32;
            for j in 0..active_inputs {
                sum_sq += self.w1[i][j] * self.w1[i][j];
            }
            if sum_sq > cap_sq {
                let scale = cap / sum_sq.sqrt();
                for j in 0..active_inputs {
                    self.w1[i][j] *= scale;
                }
            }
        }
        for o in 0..BRAIN_OUTPUTS {
            let row = &mut self.w2[o];
            let mut sum_sq = 0.0_f32;
            for j in 0..h_n {
                sum_sq += row[j] * row[j];
            }
            if sum_sq > cap_sq {
                let scale = cap / sum_sq.sqrt();
                for j in 0..h_n {
                    row[j] *= scale;
                }
            }
        }
    }

    pub fn mutate(&self, rng: &mut impl RngExt, sigma: f32) -> Self {
        let mut out = *self;
        let h_n = self.hidden_n as usize;
        let active_inputs = BRAIN_INPUTS_SENSORY + h_n;
        for i in 0..h_n {
            for j in 0..active_inputs {
                out.w1[i][j] += gaussian(rng) * sigma;
            }
            out.b1[i] += gaussian(rng) * sigma;
        }
        for (row, bias) in out.w2.iter_mut().zip(out.b2.iter_mut()) {
            for j in 0..h_n {
                row[j] += gaussian(rng) * sigma;
            }
            *bias += gaussian(rng) * sigma;
        }
        out
    }

    /// Structural mutation: append one hidden neuron. Returns `false` if
    /// `hidden_n` is already at the cap.
    ///
    /// NEAT-style minimal-disruption init:
    /// - `w1[new_idx][0..active_inputs]` = small gaussian (drift)
    /// - `b1[new_idx]` = small gaussian
    /// - `w2[*][new_idx]` = small gaussian (output contribution starts small)
    /// - Existing neurons untouched: their `w1[i][BRAIN_INPUTS_SENSORY + new_idx]`
    ///   stays 0 (no incoming connection from the new recurrent slot until
    ///   weight mutation or selection wires it in).
    ///
    /// `active_inputs = BRAIN_INPUTS_SENSORY + (hidden_n + 1)` includes the
    /// new neuron's own recurrent slot — it can connect to its own memory.
    pub fn add_neuron(&mut self, rng: &mut impl RngExt, sigma: f32) -> bool {
        let new_idx = self.hidden_n as usize;
        if new_idx >= BRAIN_HIDDEN {
            return false;
        }
        let active_inputs = BRAIN_INPUTS_SENSORY + new_idx + 1;
        for j in 0..active_inputs {
            self.w1[new_idx][j] = gaussian(rng) * sigma;
        }
        self.b1[new_idx] = gaussian(rng) * sigma;
        for o in 0..BRAIN_OUTPUTS {
            self.w2[o][new_idx] = gaussian(rng) * sigma;
        }
        self.hidden_n += 1;
        true
    }

    /// Classic NEAT split-link. Picks a random (input, hidden) pair with
    /// |w| > threshold, disables the direct path (w → 0), and inserts a new
    /// hidden neuron k between them so the same signal flows via a
    /// recurrent hop: `w1[k][input] = 1.0`,
    /// `w1[h_target][BRAIN_INPUTS_SENSORY + k] = original_w`. Returns
    /// `true` if the mutation was applied.
    ///
    /// **Topology-preserving (approximately):** post-split, the next-tick
    /// signal at h_target equals `original_w · tanh(input)`, vs. the
    /// pre-split `original_w · input`. For small inputs `tanh(x) ≈ x`, so
    /// behaviour drifts only mildly; selection re-tunes from there.
    pub fn split_link(&mut self, rng: &mut impl RngExt, threshold: f32) -> bool {
        let new_idx = self.hidden_n as usize;
        if new_idx >= BRAIN_HIDDEN {
            return false;
        }
        let h_n = self.hidden_n as usize;
        let active_inputs = BRAIN_INPUTS_SENSORY + h_n;
        let mut candidates: Vec<(usize, usize, f32)> = Vec::new();
        for h in 0..h_n {
            for i in 0..active_inputs {
                let w = self.w1[h][i];
                if w.abs() > threshold {
                    candidates.push((h, i, w));
                }
            }
        }
        if candidates.is_empty() {
            return false;
        }
        let pick = rng.random_range(0..candidates.len());
        let (h_target, i_src, w_orig) = candidates[pick];
        self.w1[h_target][i_src] = 0.0;
        // Wire input i_src → new hidden k via w1[k][i_src] = 1.0.
        // k → h_target uses the recurrent path: k's tanh output reaches
        // h_target on the next tick through inputs[BRAIN_INPUTS_SENSORY + k].
        self.w1[new_idx][i_src] = 1.0;
        self.b1[new_idx] = 0.0;
        let rec_idx = BRAIN_INPUTS_SENSORY + new_idx;
        if rec_idx < BRAIN_INPUTS {
            self.w1[h_target][rec_idx] = w_orig;
        }
        self.hidden_n += 1;
        true
    }

    /// Structural mutation: remove a uniformly-random hidden neuron. The
    /// removed slot is zeroed and the last live neuron is swapped into its
    /// place to keep `[0..hidden_n]` dense. Returns `false` at the floor.
    ///
    /// Note: recurrent slot indices shift after the swap, which is a slight
    /// semantic disruption — selection is expected to compensate.
    pub fn remove_neuron(&mut self, rng: &mut impl RngExt) -> bool {
        let h_n = self.hidden_n as usize;
        if h_n <= BRAIN_HIDDEN_MIN {
            return false;
        }
        let pick = rng.random_range(0..h_n);
        for j in 0..BRAIN_INPUTS {
            self.w1[pick][j] = 0.0;
        }
        self.b1[pick] = 0.0;
        for o in 0..BRAIN_OUTPUTS {
            self.w2[o][pick] = 0.0;
        }
        let last = h_n - 1;
        if pick != last {
            self.w1[pick] = self.w1[last];
            self.b1[pick] = self.b1[last];
            for o in 0..BRAIN_OUTPUTS {
                self.w2[o][pick] = self.w2[o][last];
            }
            for j in 0..BRAIN_INPUTS {
                self.w1[last][j] = 0.0;
            }
            self.b1[last] = 0.0;
            for o in 0..BRAIN_OUTPUTS {
                self.w2[o][last] = 0.0;
            }
        }
        self.hidden_n -= 1;
        true
    }

    /// Per-row uniform crossover. Each hidden neuron's `w1` row + `b1` scalar
    /// comes from one parent (50/50); same for output neurons. Per-row rather
    /// than per-weight preserves coordinated patterns inside a single
    /// neuron's receptive field.
    ///
    /// Structural mutations may diverge `hidden_n` between parents. Child
    /// inherits `min(a.hidden_n, b.hidden_n)`; the smaller-`hidden_n` parent
    /// is the base (its dead-zone weights are already zero), with per-row
    /// crossover over the shared range.
    pub fn crossover(a: &Brain, b: &Brain, rng: &mut impl RngExt) -> Brain {
        let h_n = a.hidden_n.min(b.hidden_n) as usize;
        let (base, other) = if a.hidden_n <= b.hidden_n {
            (a, b)
        } else {
            (b, a)
        };
        let mut out = *base;
        out.hidden_n = h_n as u32;
        for i in 0..h_n {
            if rng.random::<bool>() {
                out.w1[i] = other.w1[i];
                out.b1[i] = other.b1[i];
            }
        }
        for i in 0..BRAIN_OUTPUTS {
            if rng.random::<bool>() {
                out.w2[i] = other.w2[i];
                out.b2[i] = other.b2[i];
            }
        }
        out
    }
}
