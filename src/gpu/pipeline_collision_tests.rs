//! Parity tests for the fused-tick collision path: spatial hash built from an
//! on-device position buffer, and the on-device delta apply + velocity cap.

use super::*;
use crate::{
    ADHESION_CROSS_TYPE, ADHESION_RANGE_FACTOR, ADHESION_STRENGTH, BOND_BREAK_FACTOR, BRAIN_HIDDEN,
    BRAIN_INPUTS, BRAIN_OUTPUTS, CELL_RADIUS, COLLISION_RESTITUTION, GRID_CELL_SIZE,
    MAX_BONDS_PER_CELL, MAX_COLLISION_CONTACTS_PER_CELL, VELOCITY_CAP_FACTOR, WORLD_HALF,
};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use wgpu::util::DeviceExt;

const CS: f32 = GRID_CELL_SIZE;
const HALF_XY: [f32; 2] = [WORLD_HALF[0], WORLD_HALF[1]];

fn try_ctx() -> Option<GpuContext> {
    match GpuContext::new() {
        Ok(c) => Some(c),
        Err(e) => {
            eprintln!("skip: no GPU adapter ({e})");
            None
        }
    }
}

fn read_u32(ctx: &GpuContext, src: &wgpu::Buffer, bytes: u64) -> Vec<u32> {
    let staging = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("test-staging"),
        size: bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("test-readback"),
        });
    encoder.copy_buffer_to_buffer(src, 0, &staging, 0, bytes);
    ctx.queue.submit(Some(encoder.finish()));
    let slice = staging.slice(..);
    slice.map_async(wgpu::MapMode::Read, |_| {});
    ctx.device
        .poll(wgpu::PollType::wait_indefinitely())
        .unwrap();
    let out = {
        let data = slice.get_mapped_range().unwrap();
        bytemuck::cast_slice::<u8, u32>(&data).to_vec()
    };
    staging.unmap();
    out
}

fn download_pos_vel(cells: &CellsGpu, n: usize) -> (Vec<[f32; 3]>, Vec<[f32; 3]>) {
    let mut inputs: Vec<[f32; BRAIN_INPUTS]> = Vec::new();
    let mut hidden: Vec<[f32; BRAIN_HIDDEN]> = Vec::new();
    let mut outputs: Vec<[f32; BRAIN_OUTPUTS]> = Vec::new();
    let mut velocities: Vec<[f32; 3]> = Vec::new();
    let mut angular: Vec<f32> = Vec::new();
    let mut pitch_vel: Vec<f32> = Vec::new();
    let mut headings: Vec<f32> = Vec::new();
    let mut pitches: Vec<f32> = Vec::new();
    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut ages: Vec<u32> = Vec::new();
    let mut cooldowns: Vec<u32> = Vec::new();
    let mut energies: Vec<f32> = Vec::new();
    cells.download_full_batch_into(
        n,
        false,
        &mut inputs,
        &mut hidden,
        &mut outputs,
        &mut velocities,
        &mut angular,
        &mut pitch_vel,
        &mut headings,
        &mut pitches,
        &mut positions,
        &mut ages,
        &mut cooldowns,
        &mut energies,
    );
    (positions, velocities)
}

#[test]
fn spatial_hash_from_buffer_matches_upload() {
    let Some(ctx) = try_ctx() else { return };
    let n = 200;
    let mut rng = StdRng::seed_from_u64(7);
    let positions: Vec<[f32; 3]> = (0..n)
        .map(|_| {
            [
                rng.random_range(-HALF_XY[0]..HALF_XY[0]),
                rng.random_range(-HALF_XY[1]..HALF_XY[1]),
                rng.random_range(-WORLD_HALF[2]..WORLD_HALF[2]),
            ]
        })
        .collect();
    let offsets_bytes = ((GPU_HASH_NUM_BUCKETS + 1) * 4) as u64;
    let sorted_bytes = (n * 4) as u64;

    let mut from_upload = SpatialHashGpu::with_context(&ctx, n, CS, HALF_XY).expect("hash");
    let mut encoder = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("hash-upload"),
        });
    from_upload.dispatch_into(&mut encoder, &positions);
    ctx.queue.submit(Some(encoder.finish()));
    let offsets_a = read_u32(&ctx, from_upload.offsets_buffer(), offsets_bytes);
    let sorted_a = read_u32(&ctx, from_upload.sorted_buffer(), sorted_bytes);

    let src = ctx
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("test-positions"),
            contents: bytemuck::cast_slice(&positions),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
    // Undersized on purpose: the device copy must land in the buffer that
    // `ensure_capacity` allocates, not the one it replaces.
    let mut from_buffer = SpatialHashGpu::with_context(&ctx, 16, CS, HALF_XY).expect("hash");
    let mut encoder = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("hash-from-buffer"),
        });
    from_buffer.dispatch_from_buffer_into(&mut encoder, &src, n);
    ctx.queue.submit(Some(encoder.finish()));
    assert_eq!(from_buffer.epoch(), 1, "capacity growth expected");
    let offsets_b = read_u32(&ctx, from_buffer.offsets_buffer(), offsets_bytes);
    let sorted_b = read_u32(&ctx, from_buffer.sorted_buffer(), sorted_bytes);

    assert_eq!(offsets_a, offsets_b, "offsets differ");
    assert_eq!(sorted_a, sorted_b, "sorted differ");
    assert_eq!(offsets_a[GPU_HASH_NUM_BUCKETS] as usize, n);
    let mut seen = sorted_a.clone();
    seen.sort_unstable();
    assert_eq!(seen, (0..n as u32).collect::<Vec<_>>(), "not a permutation");
    for b in 0..GPU_HASH_NUM_BUCKETS {
        for k in offsets_a[b]..offsets_a[b + 1] {
            let i = sorted_a[k as usize] as usize;
            assert_eq!(
                SpatialHashGpu::bucket_id_of(positions[i], CS, HALF_XY),
                b as u32,
                "cell {i} in wrong bucket"
            );
        }
    }
}

struct CollisionFixture {
    cells: CellsGpu,
    hash: SpatialHashGpu,
    col: CollisionGpu,
    eff_radii: Vec<f32>,
    max_axes: Vec<f32>,
    body_dims: Vec<f32>,
    adhesion_types: Vec<u32>,
    bond_partner_idx: Vec<i32>,
    bond_stiffness: Vec<f32>,
    bond_damping: Vec<f32>,
    bond_rest_cos: Vec<f32>,
}

impl CollisionFixture {
    fn new(
        ctx: &GpuContext,
        positions: &[[f32; 3]],
        velocities: &[[f32; 3]],
        max_speeds: &[f32],
    ) -> Self {
        let n = positions.len();
        let slots = MAX_BONDS_PER_CELL;
        let cells = CellsGpu::with_context(ctx, n);
        cells.upload_positions(positions);
        cells.upload_velocities(velocities);
        let ones = vec![1.0_f32; n];
        let zeros = vec![0.0_f32; n];
        cells.upload_metadata(&ones, &zeros, max_speeds, &ones, &ones);
        cells.upload_heading_pitch(&zeros, &zeros);
        let hash = SpatialHashGpu::with_context(ctx, n, CS, HALF_XY).expect("hash");
        let col = CollisionGpu::with_context(
            ctx,
            n,
            CS,
            CELL_RADIUS,
            COLLISION_RESTITUTION,
            AdhesionParams {
                strength: ADHESION_STRENGTH,
                cross_type: ADHESION_CROSS_TYPE,
                range_factor: ADHESION_RANGE_FACTOR,
            },
            BondParams {
                bonds_per_cell: slots as u32,
                break_factor: BOND_BREAK_FACTOR,
            },
            MAX_COLLISION_CONTACTS_PER_CELL,
            HALF_XY,
        )
        .expect("collision init");
        Self {
            cells,
            hash,
            col,
            eff_radii: vec![1.0; n],
            max_axes: vec![1.0; n],
            body_dims: vec![1.0; n * 3],
            adhesion_types: vec![0; n],
            bond_partner_idx: vec![-1; n * slots],
            bond_stiffness: vec![0.0; n * slots],
            bond_damping: vec![0.0; n * slots],
            bond_rest_cos: vec![0.0; n * slots * slots],
        }
    }

    /// hash-from-device → collision → apply, one submission; returns the
    /// deltas the apply pass consumed.
    fn run(&mut self, ctx: &GpuContext, n: usize) -> CollisionResult {
        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("fused-collision"),
            });
        self.hash
            .dispatch_from_buffer_into(&mut encoder, self.cells.position_buffer(), n);
        self.col.dispatch_into_cells(
            &mut encoder,
            &self.cells,
            n,
            &self.eff_radii,
            &self.max_axes,
            &self.body_dims,
            &self.adhesion_types,
            &self.bond_partner_idx,
            &self.bond_stiffness,
            &self.bond_damping,
            &self.bond_rest_cos,
            &self.hash,
        );
        self.col
            .apply_deltas_into(&mut encoder, &self.cells, n, VELOCITY_CAP_FACTOR);
        ctx.queue.submit(Some(encoder.finish()));
        self.col.await_result(n)
    }
}

/// Exact mirror of the CPU Phase-2 loop in `World::resolve_collisions`.
fn cpu_apply(
    positions: &[[f32; 3]],
    velocities: &[[f32; 3]],
    max_speeds: &[f32],
    res: &CollisionResult,
) -> (Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<bool>) {
    let n = positions.len();
    let mut pos_out = Vec::with_capacity(n);
    let mut vel_out = Vec::with_capacity(n);
    let mut capped = Vec::with_capacity(n);
    for i in 0..n {
        let mut p = positions[i];
        let mut v = velocities[i];
        let d = res.position_deltas[i];
        let dv = res.velocity_deltas[i];
        p[0] += d[0];
        p[1] += d[1];
        p[2] += d[2];
        v[0] += dv[0];
        v[1] += dv[1];
        v[2] += dv[2];
        let v_mag_sq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
        let v_cap = max_speeds[i] * VELOCITY_CAP_FACTOR;
        let v_cap_sq = v_cap * v_cap;
        let cap = v_mag_sq > v_cap_sq && v_mag_sq > 1e-8;
        if cap {
            let scale = v_cap / v_mag_sq.sqrt();
            v[0] *= scale;
            v[1] *= scale;
            v[2] *= scale;
        }
        pos_out.push(p);
        vel_out.push(v);
        capped.push(cap);
    }
    (pos_out, vel_out, capped)
}

/// 8 × 4 grid of cell pairs, far enough apart that pairs never interact.
/// Even pairs overlap (gap 6 < pair_r 10); odd pairs sit outside adhesion
/// range (gap 40 > 10 × ADHESION_RANGE_FACTOR).
fn pair_grid(rng: &mut StdRng, n_pairs: usize, overlap_gap: f32, far_gap: f32) -> Vec<[f32; 3]> {
    let mut positions = Vec::with_capacity(n_pairs * 2);
    for p in 0..n_pairs {
        let cx = -525.0 + 150.0 * (p % 8) as f32;
        let cy = -180.0 + 120.0 * (p / 8) as f32;
        let gap = if p % 2 == 0 { overlap_gap } else { far_gap };
        let jitter = rng.random_range(-1.0_f32..1.0);
        positions.push([cx - 0.5 * gap, cy + jitter, 0.0]);
        positions.push([cx + 0.5 * gap, cy - jitter, 0.0]);
    }
    positions
}

fn vel3(rng: &mut StdRng, amp: f32) -> [f32; 3] {
    [
        rng.random_range(-amp..amp),
        rng.random_range(-amp..amp),
        rng.random_range(-amp * 0.2..amp * 0.2),
    ]
}

#[test]
fn apply_deltas_matches_cpu_apply() {
    let Some(ctx) = try_ctx() else { return };
    let n = 64;
    let mut rng = StdRng::seed_from_u64(11);
    let positions = pair_grid(&mut rng, n / 2, 6.0, 40.0);
    // Every 8th cell (offset 1) is the second member of an overlapping pair
    // and gets a velocity far beyond its tiny cap, so the capped cells also
    // carry nonzero collision deltas.
    let is_fast = |i: usize| i % 8 == 1;
    let velocities: Vec<[f32; 3]> = (0..n)
        .map(|i| {
            if is_fast(i) {
                vel3(&mut rng, 40.0)
            } else {
                vel3(&mut rng, 3.0)
            }
        })
        .collect();
    let max_speeds: Vec<f32> = (0..n)
        .map(|i| if is_fast(i) { 2.0 } else { 50.0 })
        .collect();

    let mut fx = CollisionFixture::new(&ctx, &positions, &velocities, &max_speeds);
    let res = fx.run(&ctx, n);
    let (gpu_pos, gpu_vel) = download_pos_vel(&fx.cells, n);
    let (cpu_pos, cpu_vel, capped) = cpu_apply(&positions, &velocities, &max_speeds, &res);

    let nonzero_deltas = res
        .position_deltas
        .iter()
        .filter(|d| **d != [0.0; 3])
        .count();
    assert!(nonzero_deltas >= 16, "only {nonzero_deltas} cells moved");
    for i in 0..n {
        assert_eq!(capped[i], is_fast(i), "cell {i}: cap set mismatch");
        if is_fast(i) {
            assert_ne!(
                res.position_deltas[i], [0.0; 3],
                "fast cell {i} did not collide"
            );
        }
    }

    for i in 0..n {
        assert_eq!(gpu_pos[i], cpu_pos[i], "cell {i} position");
        if capped[i] {
            let norm = (cpu_vel[i][0] * cpu_vel[i][0]
                + cpu_vel[i][1] * cpu_vel[i][1]
                + cpu_vel[i][2] * cpu_vel[i][2])
                .sqrt();
            for k in 0..3 {
                let err = (gpu_vel[i][k] - cpu_vel[i][k]).abs() / norm;
                assert!(
                    err < 1e-5,
                    "cell {i} capped velocity k={k}: gpu {:?} cpu {:?} (rel err {err})",
                    gpu_vel[i],
                    cpu_vel[i]
                );
            }
        } else {
            assert_eq!(gpu_vel[i], cpu_vel[i], "cell {i} velocity");
        }
    }
}

#[test]
fn apply_deltas_zero_deltas_is_identity() {
    let Some(ctx) = try_ctx() else { return };
    let n = 48;
    let mut rng = StdRng::seed_from_u64(13);
    let positions: Vec<[f32; 3]> = (0..n)
        .map(|i| {
            [
                -700.0 + 200.0 * (i % 8) as f32 + rng.random_range(-5.0_f32..5.0),
                -300.0 + 120.0 * (i / 8) as f32 + rng.random_range(-5.0_f32..5.0),
                rng.random_range(-20.0_f32..20.0),
            ]
        })
        .collect();
    let velocities: Vec<[f32; 3]> = (0..n).map(|_| vel3(&mut rng, 3.0)).collect();
    let max_speeds = vec![50.0_f32; n];

    let mut fx = CollisionFixture::new(&ctx, &positions, &velocities, &max_speeds);
    let res = fx.run(&ctx, n);
    assert!(res.position_deltas.iter().all(|d| *d == [0.0; 3]));
    assert!(res.velocity_deltas.iter().all(|d| *d == [0.0; 3]));
    assert!(res.contact_count.iter().all(|c| *c == 0));

    let (gpu_pos, gpu_vel) = download_pos_vel(&fx.cells, n);
    assert_eq!(gpu_pos, positions);
    assert_eq!(gpu_vel, velocities);
}
