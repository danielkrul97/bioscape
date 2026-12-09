use super::*;
use crate::SmellField;

fn try_ctx() -> Option<GpuContext> {
    match GpuContext::new() {
        Ok(c) => Some(c),
        Err(e) => {
            eprintln!("skip: no GPU adapter ({e})");
            None
        }
    }
}

#[test]
fn field_gpu_deposit_keeps_negative_sources() {
    let ctx = match try_ctx() {
        Some(c) => c,
        None => return,
    };
    let resolution = [8usize, 8, 2];
    let world_half = [80.0_f32, 80.0, 10.0];
    let cell_size = [20.0_f32, 20.0, 10.0];
    let mut gpu = FieldGpu::with_context(&ctx, resolution, world_half, 8).expect("field init");
    let mut cpu = SmellField::new(resolution, world_half);

    let amp = 1.5_f32;
    let warm = [-70.0_f32, -70.0, -5.0];
    let cool = [30.0_f32, 10.0, 5.0];
    let mixed = [70.0_f32, 70.0, -5.0];
    for (pos, amount) in [(warm, amp), (cool, -amp), (mixed, amp), (mixed, -amp)] {
        gpu.add_source(pos, amount);
        cpu.add_source(pos, amount);
    }
    // Zero diffusion + zero decay: the grid after one step is exactly the deposit.
    gpu.step(0.0, 0.0, 0.1);
    cpu.step(0.0, 0.0, 0.1);
    let gpu_grid = gpu.download();
    let cpu_grid = cpu.grid_ref();
    assert_eq!(gpu_grid.len(), cpu_grid.len());

    let voxel = |p: [f32; 3]| -> usize {
        let xi = ((p[0] + world_half[0]) / cell_size[0]).floor() as usize;
        let yi = ((p[1] + world_half[1]) / cell_size[1]).floor() as usize;
        let zi = ((p[2] + world_half[2]) / cell_size[2]).floor() as usize;
        zi * resolution[0] * resolution[1] + yi * resolution[0] + xi
    };
    let warm_v = gpu_grid[voxel(warm)];
    let cool_v = gpu_grid[voxel(cool)];
    let mixed_v = gpu_grid[voxel(mixed)];
    assert!(
        (warm_v - amp).abs() < 1e-5,
        "warm voxel = {warm_v}, want {amp}"
    );
    assert!(
        (cool_v + amp).abs() < 1e-5,
        "cool voxel = {cool_v}, want {}",
        -amp
    );
    assert!(mixed_v.abs() < 1e-5, "mixed voxel = {mixed_v}, want 0");
    for (i, (c, g)) in cpu_grid.iter().zip(gpu_grid.iter()).enumerate() {
        assert!((c - g).abs() < 1e-5, "voxel {i}: cpu={c} gpu={g}");
    }
}

/// Upwind advection must carry the field along the flow for either sign
/// (a signed CFL used to push negative flow downstream and anti-diffuse).
#[test]
fn field_gpu_advects_along_negative_and_positive_flow() {
    let ctx = match try_ctx() {
        Some(c) => c,
        None => return,
    };
    let resolution = [32usize, 4, 2];
    let world_half = [320.0_f32, 40.0, 10.0];
    let cell_x = 2.0 * world_half[0] / resolution[0] as f32;
    let n = resolution.iter().product::<usize>();
    let (dt, steps) = (1.0_f32 / 60.0, 100);
    for vx in [-60.0_f32, 60.0] {
        let mut gpu = FieldGpu::with_context(&ctx, resolution, world_half, 8).expect("field init");
        gpu.upload_flow_field(&vec![[vx, 0.0, 0.0]; n]);
        gpu.add_source([cell_x * 0.5, 0.0, 0.0], 1.0);
        for _ in 0..steps {
            gpu.step(0.0, 0.0, dt);
        }
        let grid = gpu.download();
        let (mut mass, mut moment, mut min) = (0.0_f32, 0.0_f32, f32::MAX);
        for (idx, &v) in grid.iter().enumerate() {
            mass += v;
            moment += v * (idx % resolution[0]) as f32;
            min = min.min(v);
        }
        let shift = moment / mass - (resolution[0] / 2) as f32;
        let expected = vx * dt * steps as f32 / cell_x;
        assert!((shift - expected).abs() < 0.5, "vx={vx}: shift {shift} voxels, want {expected}");
        assert!(min > -1e-6, "vx={vx}: negative concentration {min}");
    }
}

/// The flow had a velocity jump at the world seam (wavenumbers not fitting
/// the torus) and per-voxel renormalisation broke its zero divergence.
#[test]
fn curl_flow_is_seamless_and_divergence_free() {
    let res = [64usize, 32, 1];
    let half = crate::WORLD_HALF;
    let flow = generate_curl_flow_field(res, half, crate::FLOW_MAGNITUDE, crate::FLOW_SCALE);
    let at = |i: usize, j: usize| flow[(j % res[1]) * res[0] + (i % res[0])];
    let (cs_x, cs_y) = (2.0 * half[0] / res[0] as f32, 2.0 * half[1] / res[1] as f32);
    let (mut max_jump, mut max_div, mut sum_sq) = (0.0f32, 0.0f32, 0.0f32);
    for j in 0..res[1] {
        for i in 0..res[0] {
            let v = at(i, j);
            sum_sq += v[0] * v[0] + v[1] * v[1];
            let (vr, vu) = (at(i + 1, j), at(i, j + 1));
            let jump = (vr[0] - v[0]).hypot(vr[1] - v[1]).max((vu[0] - v[0]).hypot(vu[1] - v[1]));
            max_jump = max_jump.max(jump);
            let (vl, vd) = (at(i + res[0] - 1, j), at(i, j + res[1] - 1));
            let div = (vr[0] - vl[0]) / (2.0 * cs_x) + (vu[1] - vd[1]) / (2.0 * cs_y);
            max_div = max_div.max(div.abs());
        }
    }
    let rms = (sum_sq / (res[0] * res[1]) as f32).sqrt();
    assert!((rms - crate::FLOW_MAGNITUDE).abs() < 1e-3, "rms {rms}");
    // Smooth everywhere including across the seam: neighbours differ by a
    // small fraction of the flow speed; the old field jumped ~6–16 u/s.
    assert!(max_jump < 0.5 * crate::FLOW_MAGNITUDE, "max neighbour jump {max_jump}");
    assert!(max_div < 0.01, "max |div v| {max_div} 1/s");
}
