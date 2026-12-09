use super::*;
use crate::{Brain, BRAIN_HIDDEN, BRAIN_INPUTS, BRAIN_INPUTS_SENSORY, BRAIN_OUTPUTS};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use wgpu::util::DeviceExt;

fn try_ctx() -> Option<GpuContext> {
    match GpuContext::new() {
        Ok(c) => Some(c),
        Err(e) => {
            eprintln!("skip: no GPU adapter ({e})");
            None
        }
    }
}

fn brain_max_diff(a: &Brain, b: &Brain) -> f32 {
    let mut max_diff = 0.0_f32;
    for h in 0..BRAIN_HIDDEN {
        for i in 0..BRAIN_INPUTS {
            max_diff = max_diff.max((a.w1[h][i] - b.w1[h][i]).abs());
        }
        max_diff = max_diff.max((a.b1[h] - b.b1[h]).abs());
    }
    for o in 0..BRAIN_OUTPUTS {
        for h in 0..BRAIN_HIDDEN {
            max_diff = max_diff.max((a.w2[o][h] - b.w2[o][h]).abs());
        }
        max_diff = max_diff.max((a.b2[o] - b.b2[o]).abs());
    }
    max_diff
}

#[test]
fn synaptic_scale_gpu_ignores_dead_zone_columns_and_rows() {
    let ctx = match try_ctx() {
        Some(c) => c,
        None => return,
    };
    let cells = CellsGpu::with_context(&ctx, 1);
    let mut scale = SynapticScaleGpu::with_context(&ctx).expect("scale init");
    let hidden_n: u32 = 25;
    let h_n = hidden_n as usize;
    let active_inputs = BRAIN_INPUTS_SENSORY + h_n;
    let dead_inputs = BRAIN_INPUTS - active_inputs;
    let dead_hidden = BRAIN_HIDDEN - h_n;

    let mut brain = Brain::zeros();
    brain.hidden_n = hidden_n;
    // Row 0: active part norm 1 (inside [floor, cap]), dead-zone part norm 10.
    let active_val = 1.0 / (active_inputs as f32).sqrt();
    let dead_val = 10.0 / (dead_inputs as f32).sqrt();
    for j in 0..active_inputs {
        brain.w1[0][j] = active_val;
    }
    for j in active_inputs..BRAIN_INPUTS {
        brain.w1[0][j] = dead_val;
    }
    // Row 1: active part norm 5 → capped to 2; dead-zone part untouched.
    let big_val = 5.0 / (active_inputs as f32).sqrt();
    for j in 0..active_inputs {
        brain.w1[1][j] = big_val;
    }
    for j in active_inputs..BRAIN_INPUTS {
        brain.w1[1][j] = dead_val;
    }
    // Dead-zone row: norm 10 across the full width, must stay untouched.
    let dead_row = h_n + 3;
    for j in 0..BRAIN_INPUTS {
        brain.w1[dead_row][j] = 10.0 / (BRAIN_INPUTS as f32).sqrt();
    }
    // w2 row 0: active columns norm 1, dead-zone columns norm 10.
    let w2_active = 1.0 / (h_n as f32).sqrt();
    let w2_dead = 10.0 / (dead_hidden as f32).sqrt();
    for j in 0..h_n {
        brain.w2[0][j] = w2_active;
    }
    for j in h_n..BRAIN_HIDDEN {
        brain.w2[0][j] = w2_dead;
    }
    cells.upload_brains([&brain]);
    let hidden_n_buf = ctx
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("test-hidden-n"),
            contents: bytemuck::bytes_of(&hidden_n),
            usage: wgpu::BufferUsages::STORAGE,
        });

    scale.dispatch(&cells, 1, 2.0, 0.0, 0.0, 0.5, &hidden_n_buf);
    let out = cells.download_brains(1).remove(0);

    for j in 0..BRAIN_INPUTS {
        assert!(
            (out.w1[0][j] - brain.w1[0][j]).abs() < 1e-6,
            "w1[0][{j}] changed: {} -> {}",
            brain.w1[0][j],
            out.w1[0][j]
        );
        assert!(
            (out.w1[dead_row][j] - brain.w1[dead_row][j]).abs() < 1e-6,
            "dead row w1[{dead_row}][{j}] changed: {} -> {}",
            brain.w1[dead_row][j],
            out.w1[dead_row][j]
        );
    }
    let capped = big_val * 2.0 / 5.0;
    for j in 0..active_inputs {
        assert!(
            (out.w1[1][j] - capped).abs() < 1e-5,
            "w1[1][{j}] = {}, want {capped}",
            out.w1[1][j]
        );
    }
    for j in active_inputs..BRAIN_INPUTS {
        assert!(
            (out.w1[1][j] - dead_val).abs() < 1e-6,
            "dead column w1[1][{j}] changed: {dead_val} -> {}",
            out.w1[1][j]
        );
    }
    for j in 0..BRAIN_HIDDEN {
        assert!(
            (out.w2[0][j] - brain.w2[0][j]).abs() < 1e-6,
            "w2[0][{j}] changed: {} -> {}",
            brain.w2[0][j],
            out.w2[0][j]
        );
    }
}

#[test]
fn hebbian_apply_reward_gpu_matches_cpu_for_negative_reward() {
    let ctx = match try_ctx() {
        Some(c) => c,
        None => return,
    };
    let n = 4;
    let cells = CellsGpu::with_context(&ctx, n);
    let mut hebb = HebbianGpu::with_context(&ctx, n).expect("hebbian init");
    let mut rng = StdRng::seed_from_u64(0x0BA5);
    // Full-width brains so CPU and GPU walk identical weight ranges.
    let mut brains: Vec<Brain> = (0..n)
        .map(|_| Brain::random_with_hidden(&mut rng, BRAIN_HIDDEN as u32))
        .collect();
    for b in brains.iter_mut() {
        for row in b.trace_w1.iter_mut() {
            for v in row.iter_mut() {
                *v = rng.random_range(-1.0_f32..1.0);
            }
        }
        for row in b.trace_w2.iter_mut() {
            for v in row.iter_mut() {
                *v = rng.random_range(-1.0_f32..1.0);
            }
        }
    }
    let hidden: Vec<[f32; BRAIN_HIDDEN]> = (0..n)
        .map(|_| {
            let mut a = [0.0_f32; BRAIN_HIDDEN];
            for v in a.iter_mut() {
                *v = rng.random_range(-1.0_f32..1.0);
            }
            a
        })
        .collect();
    let outputs: Vec<[f32; BRAIN_OUTPUTS]> = (0..n)
        .map(|_| {
            let mut a = [0.0_f32; BRAIN_OUTPUTS];
            for v in a.iter_mut() {
                *v = rng.random_range(-1.0_f32..1.0);
            }
            a
        })
        .collect();
    let rewards = [-1.0_f32, -2.0, 0.5, -0.25];
    let rates = [0.05_f32, 0.02, 0.1, 0.08];

    cells.upload_brains(brains.iter());
    // Traces share the weight-block layout; the bias slots stay zero.
    let mut traces: Vec<f32> = Vec::new();
    for b in &brains {
        for row in b.trace_w1.iter() {
            traces.extend_from_slice(row);
        }
        traces.resize(traces.len() + BRAIN_HIDDEN, 0.0);
        for row in b.trace_w2.iter() {
            traces.extend_from_slice(row);
        }
        traces.resize(traces.len() + BRAIN_OUTPUTS, 0.0);
    }
    ctx.queue.write_buffer(
        cells.brain_traces_buffer(),
        0,
        bytemuck::cast_slice(&traces),
    );
    ctx.queue
        .write_buffer(cells.last_hidden_buffer(), 0, bytemuck::cast_slice(&hidden));
    ctx.queue.write_buffer(
        cells.last_outputs_buffer(),
        0,
        bytemuck::cast_slice(&outputs),
    );
    cells.upload_learning_rates(&rates);
    hebb.dispatch_apply_reward_persistent(&cells, &rewards);
    let gpu = cells.download_brains(n);

    for i in 0..n {
        let mut cpu = brains[i];
        cpu.hebbian_apply_reward(&hidden[i], &outputs[i], rewards[i], rates[i]);
        let d = brain_max_diff(&cpu, &gpu[i]);
        assert!(d < 1e-4, "cell {i} (reward {}): max |Δw| = {d}", rewards[i]);
    }
}
