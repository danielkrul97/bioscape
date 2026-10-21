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
