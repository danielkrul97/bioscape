//! Toroidal seam coverage of the GPU neighbour walks: cells on opposite sides
//! of the world wrap must hash, collide, see, eat and attack across the seam,
//! and an oversized search radius must never visit a bucket twice.

use super::*;
use crate::*;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

const CS: f32 = GRID_CELL_SIZE;
const HALF_XY: [f32; 2] = [WORLD_HALF[0], WORLD_HALF[1]];

fn gpu_or_skip() -> Option<GpuContext> {
    match GpuContext::new() {
        Ok(c) => Some(c),
        Err(e) => {
            eprintln!("skip: no GPU adapter ({e})");
            None
        }
    }
}

fn build_hash(ctx: &GpuContext, positions: &[[f32; 3]]) -> SpatialHashGpu {
    let mut hash =
        SpatialHashGpu::with_context(ctx, positions.len().max(1), CS, HALF_XY).expect("hash");
    let _ = hash.rebuild(positions);
    hash
}

fn min_image_xyz(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    min_image_delta(a, b, WORLD_HALF)
}

fn approx3(a: [f32; 3], b: [f32; 3]) -> bool {
    (0..3).all(|k| (a[k] - b[k]).abs() < 1e-4)
}

#[test]
fn spatial_hash_seam_buckets_match_cpu_mirror() {
    let Some(ctx) = gpu_or_skip() else { return };
    let positions = [
        [-960.0, -540.0, 0.0],
        [959.9, 539.9, 0.0],
        [0.0, 0.0, 0.0],
        [-959.0, 539.0, 0.0],
    ];
    let expected_xy = [(0, 0), (29, 15), (15, 8), (0, 15)];
    let mut hash = SpatialHashGpu::with_context(&ctx, positions.len(), CS, HALF_XY).expect("hash");
    let (offsets, sorted) = hash.rebuild(&positions);
    let bz = GPU_HASH_GRID_NZ / 2;
    for (i, &(bx, by)) in expected_xy.iter().enumerate() {
        let b = (bx + by * GPU_HASH_GRID_NX + bz * GPU_HASH_GRID_NX * GPU_HASH_GRID_NY) as usize;
        assert_eq!(
            SpatialHashGpu::bucket_id_of(positions[i], CS, HALF_XY),
            b as u32,
            "cpu mirror i={i}"
        );
        let slice = &sorted[offsets[b] as usize..offsets[b + 1] as usize];
        assert_eq!(slice, &[i as u32], "gpu bucket i={i}");
    }
}

fn run_collision(ctx: &GpuContext, positions: &[[f32; 3]]) -> CollisionResult {
    let n = positions.len();
    let slots = MAX_BONDS_PER_CELL;
    let velocities = vec![[0.0_f32; 3]; n];
    let eff_radii = vec![1.0_f32; n];
    let max_axes = vec![1.0_f32; n];
    let headings = vec![0.0_f32; n];
    let body_dims = vec![1.0_f32; n * 3];
    let adhesion_types = vec![0u32; n];
    let bond_partner_idx = vec![-1_i32; n * slots];
    let bond_stiffness = vec![0.0_f32; n * slots];
    let bond_damping = vec![0.0_f32; n * slots];
    let masses = vec![1.0_f32; n];
    let bond_rest_cos = vec![0.0_f32; n * slots * slots];
    let hash = build_hash(ctx, positions);
    let mut col = CollisionGpu::with_context(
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
    col.compute(
        positions,
        &velocities,
        &eff_radii,
        &max_axes,
        &headings,
        &body_dims,
        &adhesion_types,
        &bond_partner_idx,
        &bond_stiffness,
        &bond_damping,
        &masses,
        &bond_rest_cos,
        &hash,
    )
}

#[test]
fn collision_depenetrates_across_seam() {
    let Some(ctx) = gpu_or_skip() else { return };
    // Unit bodies → pair_r = 2·CELL_RADIUS = 10. Each seam pair is 2 units
    // apart on the torus; the last two cells are an isolated control.
    let positions = [
        [-959.0, 0.0, 0.0],
        [959.0, 0.0, 0.0],
        [0.0, -539.0, 0.0],
        [0.0, 539.0, 0.0],
        [-400.0, 0.0, 0.0],
        [400.0, 200.0, 0.0],
    ];
    let res = run_collision(&ctx, &positions);
    let d = &res.position_deltas;
    // overlap = 10 − 2 = 8, half of it per cell, pushed away from the partner.
    let push = 4.0_f32;
    assert!(approx3(d[0], [push, 0.0, 0.0]), "x seam cell 0: {:?}", d[0]);
    assert!(
        approx3(d[1], [-push, 0.0, 0.0]),
        "x seam cell 1: {:?}",
        d[1]
    );
    assert!(approx3(d[2], [0.0, push, 0.0]), "y seam cell 2: {:?}", d[2]);
    assert!(
        approx3(d[3], [0.0, -push, 0.0]),
        "y seam cell 3: {:?}",
        d[3]
    );
    assert_eq!(res.contact_count[0], 1, "x seam contact event");
    assert_eq!(res.contact_count[2], 1, "y seam contact event");
    for (i, delta) in d.iter().enumerate().skip(4) {
        assert_eq!(*delta, [0.0; 3], "control cell {i} moved");
        assert_eq!(res.velocity_deltas[i], [0.0; 3], "control cell {i} nudged");
        assert_eq!(res.contact_count[i], 0, "control cell {i} contact");
    }
}

fn run_sensor(
    ctx: &GpuContext,
    positions: &[[f32; 3]],
    vision_radii: &[f32],
    food_positions: &[[f32; 3]],
) -> Vec<SensorRow> {
    let n = positions.len();
    let eff_radii = vec![1.0_f32; n];
    let headings = vec![0.0_f32; n];
    let pitches = vec![0.0_f32; n];
    let cell_hash = build_hash(ctx, positions);
    let food_hash = build_hash(ctx, food_positions);
    let field_res = [8usize, 8, 2];
    let mk_field = || FieldGpu::with_context(ctx, field_res, WORLD_HALF, 16).expect("field");
    let smell = mk_field();
    let pheromone = mk_field();
    let vibration = mk_field();
    let mut sensor =
        SensorGatherGpu::with_context(ctx, n, food_positions.len().max(1)).expect("sensor init");
    let whisker = crate::test_helpers::whisker_state_buf(&ctx.device, n);
    let params = SensorParamsGpu {
        hash_cell_size: CS,
        world_half_x: WORLD_HALF[0],
        world_half_y: WORLD_HALF[1],
        world_half_z: WORLD_HALF[2],
        field_res_x: field_res[0] as u32,
        field_res_y: field_res[1] as u32,
        field_res_z: field_res[2] as u32,
        field_eps: 4.0,
        field_world_half_x: WORLD_HALF[0],
        field_world_half_y: WORLD_HALF[1],
        field_world_half_z: WORLD_HALF[2],
        ..SensorParamsGpu::default()
    };
    sensor.compute(
        positions,
        &eff_radii,
        vision_radii,
        food_positions,
        &headings,
        &pitches,
        &cell_hash,
        &food_hash,
        &smell,
        &pheromone,
        &pheromone,
        &pheromone,
        &vibration,
        &whisker,
        params,
    )
}

#[test]
fn sensor_gather_sees_across_seam() {
    let Some(ctx) = gpu_or_skip() else { return };
    let positions = [
        [-955.0, 0.0, 0.0],
        [955.0, 0.0, 0.0],
        [0.0, -535.0, 0.0],
        [0.0, 535.0, 0.0],
        // Decoy 55 units from cell 0: inside the bucket walk, outside vision.
        [-900.0, 0.0, 0.0],
    ];
    let vision = vec![40.0_f32; positions.len()];
    let foods = [[958.0, 0.0, 0.0], [0.0, 538.0, 0.0]];
    let rows = run_sensor(&ctx, &positions, &vision, &foods);

    let check = |i: usize, cell: [f32; 3], food: [f32; 3]| {
        let row = &rows[i];
        assert_eq!(row.neighbors_in_vision, 1, "i={i} neighbors");
        let (d, r) = row.nearest_cell.expect("nearest cell across the seam");
        assert!(approx3(d, cell), "i={i} nearest cell {d:?}");
        assert_eq!(r, 1.0, "i={i} nearest cell radius");
        let f = row.nearest_food.expect("nearest food across the seam");
        assert!(approx3(f, food), "i={i} nearest food {f:?}");
    };
    check(0, [-10.0, 0.0, 0.0], [-7.0, 0.0, 0.0]);
    check(1, [10.0, 0.0, 0.0], [3.0, 0.0, 0.0]);
    check(2, [0.0, -10.0, 0.0], [0.0, -7.0, 0.0]);
    check(3, [0.0, 10.0, 0.0], [0.0, 3.0, 0.0]);
    assert_eq!(rows[4].neighbors_in_vision, 0, "decoy neighbors");
    assert!(rows[4].nearest_cell.is_none(), "decoy nearest cell");
    assert!(rows[4].nearest_food.is_none(), "decoy nearest food");
}

#[test]
fn sensor_gather_large_vision_counts_each_cell_once() {
    let Some(ctx) = gpu_or_skip() else { return };
    let mut rng = StdRng::seed_from_u64(31);
    let n = 48_usize;
    let positions: Vec<[f32; 3]> = (0..n)
        .map(|_| {
            [
                rng.random_range(-WORLD_HALF[0]..WORLD_HALF[0]),
                rng.random_range(-WORLD_HALF[1]..WORLD_HALF[1]),
                rng.random_range(-WORLD_HALF[2]..WORLD_HALF[2]),
            ]
        })
        .collect();
    // Even cells see the whole world; odd cells get a radius that spans more
    // than the 16 y buckets but fewer than the 30 x buckets, so the walk span
    // is capped on one axis only.
    let vision: Vec<f32> = (0..n)
        .map(|i| if i % 2 == 0 { 3000.0 } else { 700.0 })
        .collect();
    let foods = [[0.0, 0.0, 0.0]];
    let rows = run_sensor(&ctx, &positions, &vision, &foods);
    for (i, row) in rows.iter().enumerate() {
        let vr2 = vision[i] * vision[i];
        let brute = (0..n)
            .filter(|&j| j != i)
            .filter(|&j| {
                let d = min_image_xyz(positions[i], positions[j]);
                d[0] * d[0] + d[1] * d[1] + d[2] * d[2] <= vr2
            })
            .count() as u32;
        if i % 2 == 0 {
            assert_eq!(brute, n as u32 - 1, "i={i} whole-world brute force");
        }
        assert_eq!(
            row.neighbors_in_vision, brute,
            "i={i} vr={} neighbor count",
            vision[i]
        );
    }
}

#[test]
fn predate_attacks_across_seam() {
    let Some(ctx) = gpu_or_skip() else { return };
    // Attacker (r=2) and victim (r=1) 4 units apart on the torus, pair_r = 15.
    let positions = [
        [-958.0, 0.0, 0.0],
        [958.0, 0.0, 0.0],
        [0.0, -538.0, 0.0],
        [0.0, 538.0, 0.0],
    ];
    let n = positions.len();
    let eff_radii = [2.0_f32, 1.0, 2.0, 1.0];
    let headings = [0.0_f32; 4];
    let pitches = [0.0_f32; 4];
    let spikes_packed = vec![[0.0_f32; 4]; n * SPIKE_SLOTS];
    let spike_counts = vec![0u32; n];
    let attack_signals = [1.0_f32, 0.0, 1.0, 0.0];
    let attack_gates = vec![ATTACK_THRESHOLD; n];
    let size_ratios = vec![SIZE_RATIO_THRESHOLD; n];
    let defense_pool = vec![0.0_f32; n];
    let lineage_ids: Vec<u32> = (0..n as u32).collect();
    let bond_idx = vec![-1_i32; n * MAX_BONDS_PER_CELL];
    let bond_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("seam-test-bond-partner-idx"),
        size: (bond_idx.len() * std::mem::size_of::<i32>()) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    ctx.queue
        .write_buffer(&bond_buf, 0, bytemuck::cast_slice(&bond_idx));
    let hash = build_hash(&ctx, &positions);
    let mut pred = PredateGpu::with_context(&ctx, n).expect("predate init");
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
        ..PredateParamsGpu::default()
    };
    let res = pred.compute(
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
    // 2026-10: attackers are not a protective herd for their victim, so the
    // victims (1, 3) see no herd while the attackers (0, 2) still see one.
    assert_eq!(
        res.herd_counts,
        vec![1, 0, 1, 0],
        "herd walk across the seam"
    );
    assert_eq!(res.total_events, 2, "one attack event per seam pair");
    let gain = PREDATION_GAIN_PER_TICK;
    for (a, v) in [(0_usize, 1_usize), (2, 3)] {
        assert!(
            (res.energy_delta[a] - gain).abs() < 1e-3,
            "attacker {a} gain {}",
            res.energy_delta[a]
        );
        assert!(
            (res.damage_delta[v] - PREDATION_DRAIN_PER_TICK).abs() < 1e-3,
            "victim {v} damage {}",
            res.damage_delta[v]
        );
        assert_eq!(res.damage_delta[a], 0.0, "attacker {a} undamaged");
    }
}

/// A spike grabs food within `SPIKE_GRAB_RADIUS` (× the complexity factor) of
/// its rod, beyond the body's eat ellipsoid; the CPU mirror agrees.
#[test]
fn eat_food_spike_rod_grabs_food_beyond_the_body() {
    let Some(ctx) = gpu_or_skip() else { return };
    // Unit bodies (eat zone 8 u) with one spike along +x: rod 5 → 12.5 u.
    let g = SPIKE_GRAB_RADIUS;
    let cells = [[0.0, 0.0, 0.0], [300.0, 0.0, 0.0], [0.0, 300.0, 0.0], [-300.0, 0.0, 0.0], [300.0, 300.0, 0.0]];
    let offsets = [
        [12.5 + 0.9 * g, 0.0, 0.0],
        [12.5 + 1.1 * g, 0.0, 0.0],
        [10.0, 0.9 * g, 0.0],
        [12.5 + 1.8 * g, 0.0, 0.0],
        [12.5 + 0.9 * g, 0.0, 0.0],
    ];
    let complexity = [0.0, 0.0, 0.0, 1.0, 0.0];
    let want = [true, false, true, true, false];
    let n = cells.len();
    let foods: Vec<[f32; 3]> = (0..n).map(|i| core::array::from_fn(|k| cells[i][k] + offsets[i][k])).collect();
    let mut rods = vec![[0.0f32; 4]; n * SPIKE_SLOTS];
    for i in 0..n - 1 {
        rods[i * SPIKE_SLOTS] = [1.5, 0.0, 0.0, complexity[i]];
    }
    let field = vec![1.0_f32; 2];
    let food_hash = build_hash(&ctx, &foods);
    let mut eat = EatFoodGpu::with_context(&ctx, n, n, field.len() as u64).expect("eat init");
    eat.upload_world_map(&field);
    eat.upload_spike_rods(&rods);
    let params = EatFoodParamsGpu {
        cell_size: CS,
        eat_radius: EAT_RADIUS,
        world_half_x: WORLD_HALF[0],
        world_half_y: WORLD_HALF[1],
        world_half_z: WORLD_HALF[2],
        world_map_nx: 2,
        world_map_ny: 1,
        world_map_nz: 1,
        fixed_timestep_hz: FIXED_TIMESTEP_HZ,
        plant_food_value: PLANT_FOOD_VALUE,
        ..EatFoodParamsGpu::default()
    };
    let res = eat.compute(
        &cells, &vec![0.0; n], &vec![0.0; n], &vec![[1.0; 3]; n], &vec![0.0; n], &vec![1.0; n],
        &foods, &vec![0; n], &vec![0; n], &food_hash, params,
    );
    for i in 0..n {
        let ate = res.food_idx[i] == i as u32;
        assert_eq!(ate, want[i], "cell {i}: food idx {}", res.food_idx[i]);
        let mut cell = crate::test_helpers::base_cell();
        cell.position = cells[i];
        cell.phenotype.body_length = 1.0;
        cell.phenotype.body_width = 1.0;
        cell.phenotype.body_height = 1.0;
        cell.phenotype.spike_count = u8::from(i < n - 1);
        cell.phenotype.spikes[0] = Spike { length: 1.5, azimuth_offset: 0.0, elevation_offset: 0.0, complexity: complexity[i] };
        let food = Food { position: foods[i], age_ticks: 0, kind: FoodKind::default() };
        assert!(!cell.eat_test(&food, EAT_RADIUS), "cell {i}: food inside the body eat zone");
        assert_eq!(cell.eat_test_with_spikes(&food, EAT_RADIUS), want[i], "CPU mirror, cell {i}");
    }
}

#[test]
fn eat_food_finds_food_across_seam_and_samples_food_z() {
    let Some(ctx) = gpu_or_skip() else { return };
    // Unit bodies → eat ellipsoid semi-axes = EAT_RADIUS (8). Foods sit 5
    // units away across the x / y seam; the third pair lies at z = −90 where
    // the world map's lower layer applies. The last cell is a control.
    let cells = [
        [-957.0, 0.0, 0.0],
        [0.0, -537.0, 0.0],
        [300.0, -300.0, -90.0],
        [300.0, 300.0, 0.0],
    ];
    let foods = [[958.0, 0.0, 0.0], [0.0, 538.0, 0.0], [302.0, -300.0, -90.0]];
    let n = cells.len();
    let nf = foods.len();
    let headings = vec![0.0_f32; n];
    let pitches = vec![0.0_f32; n];
    let body_dims = vec![[1.0_f32; 3]; n];
    let carnivore = vec![0.0_f32; n];
    let max_axes = vec![1.0_f32; n];
    let kinds = vec![0u32; nf];
    let ages = vec![0u32; nf];
    // World map 4×4×2: richness 0 in the lower z layer, 1 in the upper one.
    let (mx, my, mz) = (4_usize, 4_usize, 2_usize);
    let mut field = vec![0.0_f32; mx * my * mz];
    for v in field[mx * my..].iter_mut() {
        *v = 1.0;
    }
    let food_hash = build_hash(&ctx, &foods);
    let mut eat = EatFoodGpu::with_context(&ctx, n, nf, field.len() as u64).expect("eat init");
    eat.upload_world_map(&field);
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
    let res = eat.compute(
        &cells, &headings, &pitches, &body_dims, &carnivore, &max_axes, &foods, &kinds, &ages,
        &food_hash, params,
    );
    let rich = PLANT_FOOD_VALUE * (WORLD_MAP_FOOD_FLOOR + WORLD_MAP_FOOD_AMP);
    let poor = PLANT_FOOD_VALUE * WORLD_MAP_FOOD_FLOOR;
    assert_eq!(res.food_idx[0], 0, "x seam food");
    assert!(
        (res.value[0] - rich).abs() < 1e-3,
        "x seam value {}",
        res.value[0]
    );
    assert_eq!(res.food_idx[1], 1, "y seam food");
    assert!(
        (res.value[1] - rich).abs() < 1e-3,
        "y seam value {}",
        res.value[1]
    );
    assert_eq!(res.food_idx[2], 2, "lower-layer food");
    assert!(
        (res.value[2] - poor).abs() < 1e-3,
        "richness must be sampled at the food's own z: {}",
        res.value[2]
    );
    assert_eq!(res.food_idx[3], nf as u32, "control cell ate nothing");
    assert_eq!(res.value[3], 0.0, "control cell value");
}
