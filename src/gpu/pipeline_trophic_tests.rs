//! Parity tests for the fused-tick trophic path: predate / eat_food /
//! food_spawn reading cell state straight from `CellsGpu` buffers must be
//! bit-identical to the legacy slice-upload path.

use super::*;
use crate::*;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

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

fn hash_for(ctx: &GpuContext, positions: &[[f32; 3]]) -> SpatialHashGpu {
    let mut hash =
        SpatialHashGpu::with_context(ctx, positions.len().max(1), CS, HALF_XY).expect("hash");
    hash.dispatch(positions);
    hash
}

fn cells_gpu_with_pose(
    ctx: &GpuContext,
    positions: &[[f32; 3]],
    headings: &[f32],
    pitches: &[f32],
) -> CellsGpu {
    let cells = CellsGpu::with_context(ctx, positions.len());
    cells.upload_positions(positions);
    cells.upload_heading_pitch(headings, pitches);
    cells
}

fn bond_buffer(ctx: &GpuContext, bond_idx: &[i32]) -> wgpu::Buffer {
    let buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("trophic-test-bond-partner-idx"),
        size: (bond_idx.len() * std::mem::size_of::<i32>()) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    ctx.queue
        .write_buffer(&buf, 0, bytemuck::cast_slice(bond_idx));
    buf
}

fn encoder(ctx: &GpuContext) -> wgpu::CommandEncoder {
    ctx.device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("trophic-test-encoder"),
        })
}

#[test]
fn predate_from_cells_matches_upload_path() {
    let Some(ctx) = try_ctx() else { return };
    let mut rng = StdRng::seed_from_u64(2026);
    let n = 96;
    // Dense cloud so plenty of pairs overlap.
    let positions: Vec<[f32; 3]> = (0..n)
        .map(|_| {
            [
                rng.random_range(-60.0_f32..60.0),
                rng.random_range(-60.0_f32..60.0),
                rng.random_range(-2.0_f32..2.0),
            ]
        })
        .collect();
    let eff_radii: Vec<f32> = (0..n).map(|_| rng.random_range(0.5_f32..2.0)).collect();
    let headings: Vec<f32> = (0..n)
        .map(|_| rng.random_range(0.0_f32..core::f32::consts::TAU))
        .collect();
    let pitches: Vec<f32> = (0..n)
        .map(|_| rng.random_range(-core::f32::consts::FRAC_PI_4..core::f32::consts::FRAC_PI_4))
        .collect();
    let spike_counts: Vec<u32> = (0..n)
        .map(|i| {
            if i % 5 == 0 {
                0
            } else {
                rng.random_range(1..=SPIKE_SLOTS as u32)
            }
        })
        .collect();
    let spikes_packed: Vec<[f32; 4]> = (0..n * SPIKE_SLOTS)
        .map(|_| {
            [
                rng.random_range(0.0_f32..1.0),
                rng.random_range(-core::f32::consts::PI..core::f32::consts::PI),
                rng.random_range(-core::f32::consts::FRAC_PI_2..core::f32::consts::FRAC_PI_2),
                rng.random_range(0.0_f32..1.0),
            ]
        })
        .collect();
    // Full brain output rows: the attack slot mixes negative (must not
    // attack), sub-gate and above-gate values; the neighbouring slots are
    // saturated in opposite directions so an off-by-one stride/offset
    // changes the attacker set.
    let last_outputs: Vec<[f32; BRAIN_OUTPUTS]> = (0..n)
        .map(|i| {
            let mut row = [0.0_f32; BRAIN_OUTPUTS];
            for v in row.iter_mut() {
                *v = rng.random_range(-1.0_f32..1.0);
            }
            row[ATTACK_OUTPUT] = match i % 4 {
                0 => rng.random_range(-1.0_f32..-0.2),
                1 => rng.random_range(0.0_f32..ATTACK_THRESHOLD * 0.5),
                _ => rng.random_range(ATTACK_THRESHOLD * 2.0..1.0),
            };
            row[ATTACK_OUTPUT - 1] = 1.0;
            row[ATTACK_OUTPUT + 1] = -1.0;
            row
        })
        .collect();
    let attack_signals: Vec<f32> = last_outputs
        .iter()
        .map(|row| row[ATTACK_OUTPUT].max(0.0))
        .collect();
    let attack_gates = vec![ATTACK_THRESHOLD; n];
    let size_ratios = vec![SIZE_RATIO_THRESHOLD; n];
    let defense_pool: Vec<f32> = (0..n)
        .map(|i| {
            if i % 3 == 0 {
                rng.random_range(0.0_f32..0.5)
            } else {
                0.0
            }
        })
        .collect();
    let lineage_ids: Vec<u32> = (0..n as u32).collect();
    // A few bonded pairs exercise the tissue-exclusion and cluster-radius paths.
    let mut bond_idx = vec![-1_i32; n * MAX_BONDS_PER_CELL];
    for (a, b) in [(2usize, 7usize), (10, 11), (30, 45), (50, 51)] {
        bond_idx[a * MAX_BONDS_PER_CELL] = b as i32;
        bond_idx[b * MAX_BONDS_PER_CELL] = a as i32;
    }
    let bond_buf = bond_buffer(&ctx, &bond_idx);
    let params = PredateParamsGpu {
        cell_size: CS,
        cell_radius_const: CELL_RADIUS,
        defense_floor: 0.4,
        herd_radius_sq: HERD_RADIUS * HERD_RADIUS,
        predation_gain: PREDATION_GAIN_PER_TICK,
        predation_drain: PREDATION_DRAIN_PER_TICK,
        spike_dot_threshold: SPIKE_DOT_THRESHOLD,
        spike_bonus: SPIKE_PREDATION_BONUS,
        dilution_k: DILUTION_K,
        bonds_per_cell: MAX_BONDS_PER_CELL as u32,
        world_half_x: WORLD_HALF[0],
        world_half_y: WORLD_HALF[1],
        flank_bonus: PACK_FLANK_BONUS,
        flank_min_cos: PACK_FLANK_MIN_COS,
        ..PredateParamsGpu::default()
    };
    let hash = hash_for(&ctx, &positions);

    let mut legacy = PredateGpu::with_context(&ctx, n).expect("predate init");
    let expected = legacy.compute(
        &positions,
        &crate::gpu::predate::sphere_bodies(&eff_radii),
        &headings,
        &pitches,
        &spikes_packed,
        &spike_counts,
        &attack_signals,
        &attack_gates,
        &size_ratios,
        &defense_pool,
        &lineage_ids,
        &hash,
        &bond_buf,
        params,
    );
    assert!(expected.total_events > 0, "scene must produce attacks");
    for i in (0..n).step_by(4) {
        assert_eq!(
            expected.attacker_event_count[i], 0,
            "cell {i} has a negative attack output and must not attack"
        );
    }

    // Fresh instance: its pose buffers start zeroed, so a skipped copy
    // cannot be masked by the legacy upload above.
    let cells = cells_gpu_with_pose(&ctx, &positions, &headings, &pitches);
    ctx.queue.write_buffer(
        cells.last_outputs_buffer(),
        0,
        bytemuck::cast_slice(&last_outputs),
    );
    let mut fused = PredateGpu::with_context(&ctx, n).expect("predate init");
    let mut enc = encoder(&ctx);
    fused.encode_from_cells(
        &mut enc,
        &cells,
        n,
        &crate::gpu::predate::sphere_bodies(&eff_radii),
        &spikes_packed,
        &spike_counts,
        &attack_gates,
        &size_ratios,
        &defense_pool,
        &lineage_ids,
        &hash,
        &bond_buf,
        params,
    );
    ctx.queue.submit(Some(enc.finish()));
    let got = fused.await_result();

    assert_eq!(got.total_events, expected.total_events);
    assert_eq!(got.herd_counts, expected.herd_counts);
    assert_eq!(got.energy_delta, expected.energy_delta);
    assert_eq!(got.damage_delta, expected.damage_delta);
    assert_eq!(got.attacker_event_count, expected.attacker_event_count);
    assert_eq!(got.attacker_gain_sum, expected.attacker_gain_sum);
    assert_eq!(got.victim_attacker_count, expected.victim_attacker_count);
    assert_eq!(got.victim_attackers, expected.victim_attackers);
    assert_eq!(got.flank_victims, expected.flank_victims);
}

#[test]
fn eat_food_from_cells_matches_upload_path() {
    let Some(ctx) = try_ctx() else { return };
    let mut rng = StdRng::seed_from_u64(31);
    let n = 64;
    let nf = 160;
    let positions: Vec<[f32; 3]> = (0..n)
        .map(|_| {
            [
                rng.random_range(-100.0_f32..100.0),
                rng.random_range(-100.0_f32..100.0),
                rng.random_range(-20.0_f32..20.0),
            ]
        })
        .collect();
    let headings: Vec<f32> = (0..n)
        .map(|_| rng.random_range(0.0_f32..core::f32::consts::TAU))
        .collect();
    let pitches: Vec<f32> = (0..n).map(|_| rng.random_range(-0.5_f32..0.5)).collect();
    // Elongated bodies: the eat ellipsoid depends on heading / pitch, so a
    // stale pose changes which foods are inside.
    let body_dims: Vec<[f32; 3]> = (0..n)
        .map(|_| {
            [
                rng.random_range(1.5_f32..3.0),
                rng.random_range(0.4_f32..0.9),
                rng.random_range(0.4_f32..0.9),
            ]
        })
        .collect();
    let max_axes: Vec<f32> = body_dims.iter().map(|d| d[0].max(d[1]).max(d[2])).collect();
    let carnivore: Vec<f32> = (0..n)
        .map(|i| {
            if i % 4 == 0 {
                0.0
            } else {
                rng.random_range(0.0_f32..1.0)
            }
        })
        .collect();
    // Half the foods sit within a body length of a random cell, the rest
    // anywhere in the cloud → a mix of hits and misses.
    let foods: Vec<[f32; 3]> = (0..nf)
        .map(|k| {
            if k % 2 == 0 {
                let c = positions[rng.random_range(0..n)];
                [
                    c[0] + rng.random_range(-12.0_f32..12.0),
                    c[1] + rng.random_range(-12.0_f32..12.0),
                    c[2] + rng.random_range(-6.0_f32..6.0),
                ]
            } else {
                [
                    rng.random_range(-100.0_f32..100.0),
                    rng.random_range(-100.0_f32..100.0),
                    rng.random_range(-20.0_f32..20.0),
                ]
            }
        })
        .collect();
    let kinds: Vec<u32> = (0..nf).map(|k| (k % 3 == 0) as u32).collect();
    let ages: Vec<u32> = (0..nf).map(|_| rng.random_range(0..5000)).collect();
    let (mx, my, mz) = (4_usize, 4_usize, 2_usize);
    let field: Vec<f32> = (0..mx * my * mz)
        .map(|_| rng.random_range(0.0_f32..1.0))
        .collect();
    let params = EatFoodParamsGpu {
        cell_size: CS,
        eat_radius: EAT_RADIUS,
        world_half_x: WORLD_HALF[0],
        world_half_y: WORLD_HALF[1],
        world_half_z: WORLD_HALF[2],
        world_map_nx: mx as u32,
        world_map_ny: my as u32,
        world_map_nz: mz as u32,
        fixed_timestep_hz: FIXED_TIMESTEP_HZ,
        plant_food_value: PLANT_FOOD_VALUE,
        carrion_food_value: CARRION_FOOD_VALUE,
        food_decay_per_sec: FOOD_DECAY_PER_SEC,
        world_map_food_floor: WORLD_MAP_FOOD_FLOOR,
        world_map_food_amp: WORLD_MAP_FOOD_AMP,
        ..EatFoodParamsGpu::default()
    };
    let food_hash = hash_for(&ctx, &foods);

    let mut legacy = EatFoodGpu::with_context(&ctx, n, nf, field.len() as u64).expect("eat init");
    legacy.upload_world_map(&field);
    legacy.encode(
        &positions, &headings, &pitches, &body_dims, &carnivore, &max_axes, &foods, &kinds, &ages,
        &food_hash, params,
    );
    let expected = legacy.await_result();
    let hits = expected.food_idx.iter().filter(|&&f| f < nf as u32).count();
    assert!(hits > 0, "scene must have at least one cell on food");
    assert!(hits < n, "scene must have at least one cell off food");

    let cells = cells_gpu_with_pose(&ctx, &positions, &headings, &pitches);
    let mut fused = EatFoodGpu::with_context(&ctx, n, nf, field.len() as u64).expect("eat init");
    fused.upload_world_map(&field);
    let mut enc = encoder(&ctx);
    fused.encode_from_cells(
        &mut enc, &cells, n, &body_dims, &carnivore, &max_axes, &foods, &kinds, &ages, &food_hash,
        params,
    );
    ctx.queue.submit(Some(enc.finish()));
    let got = fused.await_result();

    assert_eq!(got.food_idx, expected.food_idx);
    assert_eq!(got.value, expected.value);
}

#[test]
fn food_spawn_from_cells_matches_compute() {
    let Some(ctx) = try_ctx() else { return };
    let mut rng = StdRng::seed_from_u64(99);
    let k = 1024;
    let n = 600;
    let positions: Vec<[f32; 3]> = (0..n)
        .map(|_| {
            [
                rng.random_range(-WORLD_HALF[0]..WORLD_HALF[0]),
                rng.random_range(-WORLD_HALF[1]..WORLD_HALF[1]),
                rng.random_range(-WORLD_HALF[2]..WORLD_HALF[2]),
            ]
        })
        .collect();
    let max_axes: Vec<f32> = (0..n)
        .map(|_| rng.random_range(1.0_f32..MAX_BODY_LENGTH))
        .collect();
    let seeds: Vec<[u32; 4]> = (0..k)
        .map(|_| {
            [
                rng.random::<u32>() | 1,
                rng.random::<u32>(),
                rng.random::<u32>(),
                rng.random::<u32>(),
            ]
        })
        .collect();
    let (mx, my, mz) = (8_usize, 8_usize, 2_usize);
    let field: Vec<f32> = (0..mx * my * mz)
        .map(|_| rng.random_range(0.0_f32..1.0))
        .collect();
    let params = FoodSpawnParamsGpu {
        rejection_strength: FOOD_REJECTION_STRENGTH,
        eat_radius: EAT_RADIUS,
        cell_size: CS,
        world_half_x: WORLD_HALF[0],
        world_half_y: WORLD_HALF[1],
        world_half_z: WORLD_HALF[2],
        world_map_nx: mx as u32,
        world_map_ny: my as u32,
        world_map_nz: mz as u32,
        obstacle_nx: 1,
        obstacle_ny: 1,
        obstacle_nz: 1,
        generation: 3,
        food_patch_contrast: FOOD_PATCH_CONTRAST,
        food_patch_scale_x: FOOD_PATCH_SCALE,
        food_patch_scale_y: FOOD_PATCH_SCALE,
        food_patch_drift: FOOD_PATCH_DRIFT,
        ..FoodSpawnParamsGpu::default()
    };
    let hash = hash_for(&ctx, &positions);

    let mut legacy =
        FoodSpawnGpu::with_context(&ctx, k, n, field.len() as u64, 0, 0).expect("spawn init");
    legacy.upload_world_map(&field);
    legacy.seed_attempts(&seeds);
    let expected = legacy.compute(k, &positions, &max_axes, &hash, params);
    assert!(
        expected.valid_mask.contains(&0),
        "some attempts must be rejected"
    );
    assert!(
        expected.valid_mask.contains(&1),
        "some attempts must be valid"
    );

    let cells = cells_gpu_with_pose(&ctx, &positions, &vec![0.0; n], &vec![0.0; n]);
    let mut fused =
        FoodSpawnGpu::with_context(&ctx, k, n, field.len() as u64, 0, 0).expect("spawn init");
    fused.upload_world_map(&field);
    fused.seed_attempts(&seeds);
    let mut enc = encoder(&ctx);
    fused.encode_from_cells(&mut enc, &cells, k, n, &max_axes, &hash, params);
    ctx.queue.submit(Some(enc.finish()));
    let got = fused.await_result();

    assert_eq!(got.valid_mask, expected.valid_mask);
    assert_eq!(got.candidate_positions, expected.candidate_positions);
}

/// Runs one food-spawn dispatch over a fixed random scene. `regrowth` is the
/// field to gate with, `None` leaves the gate disabled.
fn food_spawn_with_regrowth(ctx: &GpuContext, regrowth: Option<&ResourceField>) -> FoodSpawnResult {
    let mut rng = StdRng::seed_from_u64(1234);
    let k = 2048;
    let n = 300;
    let positions: Vec<[f32; 3]> = (0..n)
        .map(|_| {
            [
                rng.random_range(-WORLD_HALF[0]..WORLD_HALF[0]),
                rng.random_range(-WORLD_HALF[1]..WORLD_HALF[1]),
                rng.random_range(-WORLD_HALF[2]..WORLD_HALF[2]),
            ]
        })
        .collect();
    let max_axes: Vec<f32> = (0..n)
        .map(|_| rng.random_range(1.0_f32..MAX_BODY_LENGTH))
        .collect();
    let seeds: Vec<[u32; 4]> = (0..k)
        .map(|_| {
            [
                rng.random::<u32>() | 1,
                rng.random::<u32>(),
                rng.random::<u32>(),
                rng.random::<u32>(),
            ]
        })
        .collect();
    let (mx, my, mz) = (8_usize, 8_usize, 2_usize);
    let map: Vec<f32> = (0..mx * my * mz)
        .map(|_| rng.random_range(0.0_f32..1.0))
        .collect();
    let shape = ResourceField::new(WORLD_HALF[0], WORLD_HALF[1]);
    let params = FoodSpawnParamsGpu {
        rejection_strength: FOOD_REJECTION_STRENGTH,
        eat_radius: EAT_RADIUS,
        cell_size: CS,
        world_half_x: WORLD_HALF[0],
        world_half_y: WORLD_HALF[1],
        world_half_z: WORLD_HALF[2],
        world_map_nx: mx as u32,
        world_map_ny: my as u32,
        world_map_nz: mz as u32,
        obstacle_nx: 1,
        obstacle_ny: 1,
        obstacle_nz: 1,
        generation: 3,
        food_patch_contrast: FOOD_PATCH_CONTRAST,
        food_patch_scale_x: FOOD_PATCH_SCALE,
        food_patch_scale_y: FOOD_PATCH_SCALE,
        food_patch_drift: FOOD_PATCH_DRIFT,
        regrowth_enabled: regrowth.is_some() as u32,
        regrowth_nx: shape.nx as u32,
        regrowth_ny: shape.ny as u32,
        regrowth_cell_size: shape.cell_size,
        ..FoodSpawnParamsGpu::default()
    };
    let hash = hash_for(ctx, &positions);
    let mut spawn = FoodSpawnGpu::with_context(
        ctx,
        k,
        n,
        map.len() as u64,
        0,
        shape.as_slice().len() as u64,
    )
    .expect("spawn init");
    spawn.upload_world_map(&map);
    if let Some(field) = regrowth {
        spawn.upload_regrowth(field.as_slice());
    }
    spawn.seed_attempts(&seeds);
    spawn.compute(k, &positions, &max_axes, &hash, params)
}

fn uniform_field(value: f32) -> ResourceField {
    let mut f = ResourceField::new(WORLD_HALF[0], WORLD_HALF[1]);
    deplete_where(&mut f, 1.0 - value, |_, _| true);
    f
}

fn deplete_where(f: &mut ResourceField, amount: f32, pick: impl Fn(usize, usize) -> bool) {
    for yi in 0..f.ny {
        for xi in 0..f.nx {
            if pick(xi, yi) {
                let x = -f.half_x + (xi as f32 + 0.5) * f.cell_size;
                let y = -f.half_y + (yi as f32 + 0.5) * f.cell_size;
                f.deplete([x, y, 0.0], amount);
            }
        }
    }
}

#[test]
fn food_spawn_regrowth_gate_matches_field() {
    let Some(ctx) = try_ctx() else { return };
    let disabled = food_spawn_with_regrowth(&ctx, None);
    let valid = |r: &FoodSpawnResult| r.valid_mask.iter().filter(|&&m| m != 0).count();
    assert!(valid(&disabled) > 100, "scene must accept a fair share");

    let empty = food_spawn_with_regrowth(&ctx, Some(&uniform_field(0.0)));
    assert_eq!(valid(&empty), 0, "r = 0 everywhere rejects every attempt");
    assert_eq!(empty.candidate_positions, disabled.candidate_positions);

    let full = food_spawn_with_regrowth(&ctx, Some(&uniform_field(1.0)));
    assert_eq!(full.valid_mask, disabled.valid_mask, "r = 1 never rejects");
    assert_eq!(full.candidate_positions, disabled.candidate_positions);

    // West half barren, east half full: the gate must follow the CPU indexing.
    let mut half = ResourceField::new(WORLD_HALF[0], WORLD_HALF[1]);
    let nx = half.nx;
    deplete_where(&mut half, 1.0, |xi, _| xi < nx / 2);
    let split = food_spawn_with_regrowth(&ctx, Some(&half));
    let mut checked_east = 0;
    for (i, p) in split.candidate_positions.iter().enumerate() {
        if p[0].abs() < 1e-3 {
            continue;
        }
        if half.get(p[0], p[1]) == 0.0 {
            assert_eq!(split.valid_mask[i], 0, "west attempt {i} at {p:?} accepted");
        } else {
            assert_eq!(
                split.valid_mask[i], disabled.valid_mask[i],
                "east attempt {i}"
            );
            checked_east += disabled.valid_mask[i] as usize;
        }
    }
    assert!(checked_east > 0 && valid(&split) == checked_east);
}
