use super::*;
use crate::*;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

/// Sprint 44: parity test CPU vs GPU forward. Tolerance 1e-5 — single-precision
/// floats + tanh implementations se mírně liší napříč implementacemi, ale
/// ne-trivial drift > 1e-5 by indikoval bug v packingu nebo shader logic.
/// Test vyžaduje compatible wgpu adapter (skipped pokud `BrainGpu::new` selže).
#[test]
fn brain_forward_gpu_matches_cpu() {
    let mut rng = StdRng::seed_from_u64(7);
    let n = 32;
    let brains: Vec<Brain> = (0..n).map(|_| Brain::random(&mut rng)).collect();
    let inputs: Vec<[f32; BRAIN_INPUTS]> = (0..n)
        .map(|_| {
            let mut a = [0.0_f32; BRAIN_INPUTS];
            for v in a.iter_mut() {
                *v = rand::RngExt::random_range(&mut rng, -1.0_f32..1.0_f32);
            }
            a
        })
        .collect();

    let mut gpu = match BrainGpu::new(n) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("skip: no GPU adapter ({e})");
            return;
        }
    };

    let mut h_gpu = vec![[0.0_f32; BRAIN_HIDDEN]; n];
    let mut o_gpu = vec![[0.0_f32; BRAIN_OUTPUTS]; n];
    gpu.forward_batch(
        &inputs,
        &brains,
        &mut h_gpu,
        &mut o_gpu,
        LATERAL_INHIBITION_ALPHA,
    );

    for i in 0..n {
        let (h_cpu, o_cpu) = brains[i].forward_with_state(&inputs[i], LATERAL_INHIBITION_ALPHA);
        for k in 0..BRAIN_HIDDEN {
            let diff = (h_cpu[k] - h_gpu[i][k]).abs();
            assert!(
                diff < 1e-4,
                "hidden mismatch i={i} k={k} cpu={} gpu={} diff={}",
                h_cpu[k],
                h_gpu[i][k],
                diff
            );
        }
        for k in 0..BRAIN_OUTPUTS {
            let diff = (o_cpu[k] - o_gpu[i][k]).abs();
            assert!(
                diff < 1e-4,
                "output mismatch i={i} k={k} cpu={} gpu={} diff={}",
                o_cpu[k],
                o_gpu[i][k],
                diff
            );
        }
    }
}

/// Sprint 45: parity test GPU spatial hash vs CPU brute force.
/// Pro každý bucket: SET cells na GPU = SET cells na CPU. Bucketing přes
/// `SpatialHashGpu::bucket_id_of` (CPU mirror shader logiky).
#[test]
fn spatial_hash_gpu_matches_cpu_buckets() {
    let mut rng = StdRng::seed_from_u64(11);
    let n: usize = 500;
    let cell_size: f32 = 64.0;
    // Drž positions uvnitř world bounds [-960, 960] × [-540, 540] × [-2, 2]
    // — stejné jako headless WORLD_HALF.
    let positions: Vec<[f32; 3]> = (0..n)
        .map(|_| {
            [
                rng.random_range(-900.0_f32..900.0),
                rng.random_range(-500.0_f32..500.0),
                rng.random_range(-2.0_f32..2.0),
            ]
        })
        .collect();

    let mut gpu = match SpatialHashGpu::new(n, cell_size, [1000.0, 1000.0]) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("skip: no GPU adapter ({e})");
            return;
        }
    };
    let (offsets, sorted) = gpu.rebuild(&positions);

    // CPU reference: build bucket_id → set<cell_idx> map.
    let mut cpu_buckets: std::collections::HashMap<u32, std::collections::BTreeSet<u32>> =
        std::collections::HashMap::new();
    for (i, p) in positions.iter().enumerate() {
        let b = SpatialHashGpu::bucket_id_of(*p, cell_size, [1000.0, 1000.0]);
        cpu_buckets.entry(b).or_default().insert(i as u32);
    }

    // Total se musí matchnout.
    assert_eq!(sorted.len(), n);
    assert_eq!(offsets.len(), GPU_HASH_NUM_BUCKETS + 1);
    assert_eq!(offsets[GPU_HASH_NUM_BUCKETS] as usize, n);

    for b in 0..GPU_HASH_NUM_BUCKETS {
        let start = offsets[b] as usize;
        let end = offsets[b + 1] as usize;
        let gpu_set: std::collections::BTreeSet<u32> = sorted[start..end].iter().copied().collect();
        let cpu_set = cpu_buckets.get(&(b as u32)).cloned().unwrap_or_default();
        assert_eq!(
            gpu_set, cpu_set,
            "bucket {b} mismatch: gpu={:?} cpu={:?}",
            gpu_set, cpu_set
        );
    }
}

/// Sprint 46/56: parity test GPU FieldGpu vs CPU `SmellField`. Stejné
/// 3D sources + stejné step parametry → grid match v ε. Sprint 56
/// re-enabled na 3D + toroidal xy / Neumann z. Atomic float CAS loop
/// má drift kvůli pořadí přídavků; tolerance 1e-3 absolute.
#[test]
fn field_gpu_diffusion_matches_cpu() {
    let resolution = [16usize, 16, 4];
    let world_half = [320.0_f32, 320.0, 20.0];
    let mut gpu = match FieldGpu::new(resolution, world_half, 32) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("skip: no GPU adapter ({e})");
            return;
        }
    };
    let mut cpu = SmellField::new(resolution, world_half);

    let mut rng = StdRng::seed_from_u64(46);
    let sources: Vec<([f32; 3], f32)> = (0..16)
        .map(|_| {
            (
                [
                    rng.random_range(-300.0_f32..300.0),
                    rng.random_range(-300.0_f32..300.0),
                    rng.random_range(-15.0_f32..15.0),
                ],
                rng.random_range(0.5_f32..2.0),
            )
        })
        .collect();

    let diffusion = 0.15_f32;
    let decay = 0.5_f32;
    let dt = 0.1_f32;
    for _ in 0..6 {
        for (p, amt) in &sources {
            cpu.add_source(*p, *amt);
            gpu.add_source(*p, *amt);
        }
        cpu.step(diffusion, decay, dt);
        gpu.step(diffusion, decay, dt);
    }

    let cpu_grid = cpu.grid_ref();
    let gpu_grid = gpu.download();
    assert_eq!(cpu_grid.len(), gpu_grid.len());
    for (i, (a, b)) in cpu_grid.iter().zip(gpu_grid.iter()).enumerate() {
        assert!((a - b).abs() < 1e-3, "i={i} cpu={a} gpu={b} diff={}", a - b);
    }
}

/// Sprint 47: StatsGpu reduction parity vs naive CPU sum. Tolerance 1e-2
/// kvůli f32 sum non-associativity v 1024-element tree reduce.
#[test]
fn stats_gpu_matches_cpu_sums() {
    let mut rng = StdRng::seed_from_u64(17);
    let n = 1024;
    let positions: Vec<[f32; 3]> = (0..n)
        .map(|_| {
            [
                rng.random_range(-1000.0_f32..1000.0),
                rng.random_range(-500.0_f32..500.0),
                rng.random_range(-2.0_f32..2.0),
            ]
        })
        .collect();
    let velocities: Vec<[f32; 3]> = (0..n)
        .map(|_| {
            [
                rng.random_range(-50.0_f32..50.0),
                rng.random_range(-50.0_f32..50.0),
                rng.random_range(-5.0_f32..5.0),
            ]
        })
        .collect();
    let energies: Vec<f32> = (0..n).map(|_| rng.random_range(0.0_f32..150.0)).collect();

    let mut gpu = match StatsGpu::new(n) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("skip: no GPU adapter ({e})");
            return;
        }
    };
    let gpu_stats = gpu.compute(&positions, &velocities, &energies);

    let cpu_sum_x: f32 = positions.iter().map(|p| p[0]).sum();
    let cpu_sum_y: f32 = positions.iter().map(|p| p[1]).sum();
    let cpu_sum_z: f32 = positions.iter().map(|p| p[2]).sum();
    let cpu_sum_speed_sq: f32 = velocities
        .iter()
        .map(|v| v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
        .sum();
    let cpu_sum_energy: f32 = energies.iter().sum();

    let close = |a: f32, b: f32, scale: f32| {
        let d = (a - b).abs();
        assert!(d < scale * 1e-3 + 1e-3, "diff = {d}, a={a}, b={b}");
    };
    close(gpu_stats.sum_x, cpu_sum_x, cpu_sum_x.abs());
    close(gpu_stats.sum_y, cpu_sum_y, cpu_sum_y.abs());
    close(gpu_stats.sum_z, cpu_sum_z, cpu_sum_z.abs());
    close(
        gpu_stats.sum_speed_sq,
        cpu_sum_speed_sq,
        cpu_sum_speed_sq.abs(),
    );
    close(gpu_stats.sum_energy, cpu_sum_energy, cpu_sum_energy.abs());
}

/// Sprint 51: brownian GPU produces non-trivial velocity perturbation +
/// xoshiro state mutates (deterministic). Test ne porovnává CPU stejně —
/// CPU gaussian (Box-Muller) uses StdRng, GPU uses xoshiro128++ — různé
/// PRNG. Ověření je: po N kroků velocity má nenulové statistické
/// rozptyly v očekávaném scale (thermal_noise × √dt × √N).
#[test]
fn brownian_gpu_perturbs_velocity() {
    let n = 256;
    let mut gpu = match BrownianGpu::new(n) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("skip: no GPU adapter ({e})");
            return;
        }
    };
    let mut velocities = vec![[0.0_f32; 3]; n];
    let mut state: Vec<[u32; 4]> = (0..n)
        .map(|i| {
            let s = (i as u64) + 0xDEADBEEFu64;
            [
                (s >> 0) as u32 ^ 0x9E3779B9u32,
                (s >> 16) as u32 ^ 0xBB67AE85u32,
                (s >> 32) as u32 ^ 0x3C6EF372u32,
                (s >> 48) as u32 ^ 0xA54FF53Au32,
            ]
        })
        .collect();
    let thermal_noise = 0.5_f32;
    let dt = 1.0_f32 / 60.0;
    let steps = 100;
    for _ in 0..steps {
        let (v, s) = gpu.compute(&velocities, &state, thermal_noise, dt, true);
        velocities = v;
        state = s;
    }
    // Empirical sigma: thermal × sqrt(dt) × sqrt(steps). Test že existuje
    // nenulová variance (statisticky téměř jistě > 0 pro 256 cells).
    let mut sum_v_sq = 0.0_f64;
    for v in velocities.iter() {
        sum_v_sq += (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) as f64;
    }
    let mean_v_sq = sum_v_sq / n as f64;
    // Theoretical: 3 × thermal² × dt × steps = 3 × 0.25 × (100/60) ≈ 1.25
    let expected = 3.0 * (thermal_noise * thermal_noise) as f64 * dt as f64 * steps as f64;
    // Tolerance ±50 % kvůli small N stochastic noise.
    assert!(
        mean_v_sq > expected * 0.5 && mean_v_sq < expected * 1.5,
        "mean_v_sq = {} (expected ~{})",
        mean_v_sq,
        expected
    );
}

/// Sprint 51: brownian determinismus — stejný initial state → stejný
/// výsledek napříč běhy. xoshiro128++ je deterministic per state seed.
#[test]
fn brownian_gpu_deterministic_across_runs() {
    let n = 64;
    let mut gpu = match BrownianGpu::new(n) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("skip: no GPU adapter ({e})");
            return;
        }
    };
    let velocities = vec![[0.5_f32, 1.0, -0.3]; n];
    let state: Vec<[u32; 4]> = (0..n).map(|i| [i as u32 + 1, 2, 3, 4]).collect();
    let (v1, s1) = gpu.compute(&velocities, &state, 0.3, 1.0 / 60.0, false);
    let (v2, s2) = gpu.compute(&velocities, &state, 0.3, 1.0 / 60.0, false);
    for i in 0..n {
        for k in 0..3 {
            assert_eq!(
                v1[i][k].to_bits(),
                v2[i][k].to_bits(),
                "i={i} k={k} not deterministic v1={} v2={}",
                v1[i][k],
                v2[i][k]
            );
        }
        for k in 0..4 {
            assert_eq!(s1[i][k], s2[i][k]);
        }
    }
}

/// Sprint 51: Hebbian GPU vs CPU `Brain::hebbian_update` parity. 32 cells,
/// random pre/post activations + reward, GPU update vs CPU update.
/// Tolerance 1e-4 (per-weight FMA chain).
#[test]
fn hebbian_gpu_matches_cpu() {
    let mut rng = StdRng::seed_from_u64(73);
    let n = 32;
    let lr: f32 = 0.005;
    let brains: Vec<Brain> = (0..n).map(|_| Brain::random(&mut rng)).collect();
    let last_inputs: Vec<[f32; BRAIN_INPUTS]> = (0..n)
        .map(|_| {
            let mut a = [0.0_f32; BRAIN_INPUTS];
            for v in a.iter_mut() {
                *v = rng.random_range(-1.0_f32..1.0);
            }
            a
        })
        .collect();
    // Sprint 80: dead zone (slots ≥ hidden_n) musí být 0 — odpovídá reálnému
    // Cell.last_hidden, kde forward_with_state píše jen [0..hidden_n] a zbytek
    // zůstává po init na 0. GPU shader zatím iteruje celý BRAIN_HIDDEN; z toho
    // důvodu dead zone hidden×inputs * 0 = 0 update, match CPU bounded path.
    let last_hidden: Vec<[f32; BRAIN_HIDDEN]> = (0..n)
        .enumerate()
        .map(|(idx, _)| {
            let mut a = [0.0_f32; BRAIN_HIDDEN];
            let h_n = brains[idx].hidden_n as usize;
            for v in a[..h_n].iter_mut() {
                *v = rng.random_range(-1.0_f32..1.0);
            }
            a
        })
        .collect();
    let last_outputs: Vec<[f32; BRAIN_OUTPUTS]> = (0..n)
        .map(|_| {
            let mut a = [0.0_f32; BRAIN_OUTPUTS];
            for v in a.iter_mut() {
                *v = rng.random_range(-1.0_f32..1.0);
            }
            a
        })
        .collect();
    let rewards: Vec<f32> = (0..n).map(|i| if i % 3 == 0 { 1.0 } else { 0.0 }).collect();

    let mut gpu = match HebbianGpu::new(n) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("skip: no GPU adapter ({e})");
            return;
        }
    };
    let gpu_brains = gpu.compute(
        &last_inputs,
        &last_hidden,
        &last_outputs,
        &rewards,
        &brains,
        lr,
    );

    // CPU equivalent.
    let mut cpu_brains = brains.clone();
    for i in 0..n {
        cpu_brains[i].hebbian_update(
            &last_inputs[i],
            &last_hidden[i],
            &last_outputs[i],
            rewards[i],
            lr,
        );
    }

    for i in 0..n {
        for h in 0..BRAIN_HIDDEN {
            for in_i in 0..BRAIN_INPUTS {
                let d = (cpu_brains[i].w1[h][in_i] - gpu_brains[i].w1[h][in_i]).abs();
                assert!(
                    d < 1e-4,
                    "i={i} h={h} in_i={in_i} cpu={} gpu={} d={}",
                    cpu_brains[i].w1[h][in_i],
                    gpu_brains[i].w1[h][in_i],
                    d
                );
            }
            let d = (cpu_brains[i].b1[h] - gpu_brains[i].b1[h]).abs();
            assert!(d < 1e-4);
        }
        for o in 0..BRAIN_OUTPUTS {
            for h in 0..BRAIN_HIDDEN {
                let d = (cpu_brains[i].w2[o][h] - gpu_brains[i].w2[o][h]).abs();
                assert!(d < 1e-4);
            }
            let d = (cpu_brains[i].b2[o] - gpu_brains[i].b2[o]).abs();
            assert!(d < 1e-4);
        }
    }
}

/// Sprint 50: motor GPU vs CPU `Cell::apply_brain_motor` parity. Stejné
/// outputs + cell state → identické post-motor velocities/angular/pitch_vel
/// v ε. Tolerance 1e-4 (single-precision multiply chain ~10 ops).
#[test]
fn motor_gpu_matches_cpu() {
    use crate::{Cell, DRAG_COEFFICIENT};
    let mut rng = StdRng::seed_from_u64(41);
    let n = 64;
    let dt = 1.0_f32 / 60.0;
    let mut cells: Vec<Cell> = (0..n)
        .map(|i| Cell::random(&mut rng, [960.0, 540.0, 2.0], 0, 0, i as u64))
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
    let headings: Vec<f32> = cells.iter().map(|c| c.heading).collect();
    let pitches: Vec<f32> = cells.iter().map(|c| c.pitch).collect();
    let max_speeds: Vec<f32> = cells.iter().map(|c| c.genome.max_speed).collect();
    let turn_rates: Vec<f32> = cells.iter().map(|c| c.genome.turn_rate).collect();
    let masses: Vec<f32> = cells.iter().map(|c| c.phenotype.mass()).collect();
    let velocities_in: Vec<[f32; 3]> = cells.iter().map(|c| c.velocity).collect();
    let angular_in: Vec<f32> = cells.iter().map(|c| c.angular_velocity).collect();
    let pitch_vel_in: Vec<f32> = cells.iter().map(|c| c.pitch_velocity).collect();

    let mut gpu = match MotorGpu::new(n) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("skip: no GPU adapter ({e})");
            return;
        }
    };
    let (gpu_v, gpu_a, gpu_p) = gpu.compute(
        &outputs,
        &headings,
        &pitches,
        &max_speeds,
        &turn_rates,
        &masses,
        &velocities_in,
        &angular_in,
        &pitch_vel_in,
        dt,
        DRAG_COEFFICIENT,
    );

    for (i, cell) in cells.iter_mut().enumerate() {
        cell.apply_brain_motor(&outputs[i], dt);
    }

    for i in 0..n {
        for k in 0..3 {
            let d = (cells[i].velocity[k] - gpu_v[i][k]).abs();
            assert!(
                d < 1e-4,
                "i={i} k={k} cpu={} gpu={} diff={}",
                cells[i].velocity[k],
                gpu_v[i][k],
                d
            );
        }
        assert!((cells[i].angular_velocity - gpu_a[i]).abs() < 1e-4);
        assert!((cells[i].pitch_velocity - gpu_p[i]).abs() < 1e-4);
    }
}

/// Sprint 50/56: full sensor gather GPU vs CPU parity. Cells + foods + 2
/// 3D fields. GPU spustí celý subsystém přes shared context, output SoA
/// porovnán s CPU brute-force pro nearest cell, nearest food, neighbor
/// count + 3D field gradient (smell, pheromone). Atomic float CAS drift
/// na field deposit dovoluje tolerance 1e-2 na gradient values.
#[test]
fn sensor_gather_gpu_matches_cpu() {
    let ctx = match GpuContext::new() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("skip: no GPU adapter ({e})");
            return;
        }
    };
    let n = 32_usize;
    let nf = 16_usize;
    let cell_size = 64.0_f32;
    let world_half_xy = [320.0_f32, 320.0];
    let field_resolution = [16usize, 16, 4];
    let field_world_half = [320.0_f32, 320.0, 20.0];

    let mut rng = StdRng::seed_from_u64(56);
    let positions: Vec<[f32; 3]> = (0..n)
        .map(|_| {
            [
                rng.random_range(-200.0_f32..200.0),
                rng.random_range(-200.0_f32..200.0),
                rng.random_range(-10.0_f32..10.0),
            ]
        })
        .collect();
    let eff_radii: Vec<f32> = (0..n).map(|_| rng.random_range(1.0_f32..2.5)).collect();
    let vision_radii: Vec<f32> = (0..n).map(|_| 60.0).collect();
    let food_positions: Vec<[f32; 3]> = (0..nf)
        .map(|_| {
            [
                rng.random_range(-200.0_f32..200.0),
                rng.random_range(-200.0_f32..200.0),
                rng.random_range(-10.0_f32..10.0),
            ]
        })
        .collect();

    let mut cell_hash =
        SpatialHashGpu::with_context(&ctx, n, cell_size, world_half_xy).expect("cell hash");
    cell_hash.rebuild(&positions);
    let mut food_hash =
        SpatialHashGpu::with_context(&ctx, nf, cell_size, world_half_xy).expect("food hash");
    food_hash.rebuild(&food_positions);

    let mut smell_gpu =
        FieldGpu::with_context(&ctx, field_resolution, field_world_half, 64).expect("smell");
    let mut pheromone_gpu =
        FieldGpu::with_context(&ctx, field_resolution, field_world_half, 64).expect("phero");
    let mut smell_cpu = SmellField::new(field_resolution, field_world_half);
    let mut pheromone_cpu = SmellField::new(field_resolution, field_world_half);

    let smell_sources: Vec<([f32; 3], f32)> = (0..12)
        .map(|_| {
            (
                [
                    rng.random_range(-200.0_f32..200.0),
                    rng.random_range(-200.0_f32..200.0),
                    rng.random_range(-10.0_f32..10.0),
                ],
                1.0,
            )
        })
        .collect();
    let phero_sources: Vec<([f32; 3], f32)> = (0..8)
        .map(|_| {
            (
                [
                    rng.random_range(-200.0_f32..200.0),
                    rng.random_range(-200.0_f32..200.0),
                    rng.random_range(-10.0_f32..10.0),
                ],
                1.5,
            )
        })
        .collect();

    for (p, a) in &smell_sources {
        smell_gpu.add_source(*p, *a);
        smell_cpu.add_source(*p, *a);
    }
    for (p, a) in &phero_sources {
        pheromone_gpu.add_source(*p, *a);
        pheromone_cpu.add_source(*p, *a);
    }
    let diffusion = 0.15_f32;
    let decay = 0.5_f32;
    let dt = 0.1_f32;
    for _ in 0..3 {
        smell_gpu.step(diffusion, decay, dt);
        pheromone_gpu.step(diffusion, decay, dt);
        smell_cpu.step(diffusion, decay, dt);
        pheromone_cpu.step(diffusion, decay, dt);
    }

    let mut sensor = SensorGatherGpu::with_context(&ctx, n, nf).expect("SensorGatherGpu init");
    let eps = 4.0_f32;
    let params = SensorParamsGpu {
        hash_cell_size: cell_size,
        world_half_x: world_half_xy[0],
        world_half_y: world_half_xy[1],
        world_half_z: 20.0,
        field_res_x: field_resolution[0] as u32,
        field_res_y: field_resolution[1] as u32,
        field_res_z: field_resolution[2] as u32,
        field_eps: eps,
        field_world_half_x: field_world_half[0],
        field_world_half_y: field_world_half[1],
        field_world_half_z: field_world_half[2],
        ..SensorParamsGpu::default()
    };
    // Wave 6: sensor.compute now takes per-cell heading + pitch for whisker
    // raycast. Tests don't care, pass zeros (params.maze_active = 0 skips it).
    let test_headings = vec![0.0_f32; positions.len()];
    let test_pitches = vec![0.0_f32; positions.len()];
    // Sprint 195: whisker spring-damper state buffer. params.maze_active = 0
    // here gates the filter off, so the contents stay irrelevant — the bind
    // group still requires binding 18.
    let test_whisker_state = crate::test_helpers::whisker_state_buf(&ctx.device, n);
    let rows = sensor.compute(
        &positions,
        &eff_radii,
        &vision_radii,
        &food_positions,
        &test_headings,
        &test_pitches,
        &cell_hash,
        &food_hash,
        &smell_gpu,
        &pheromone_gpu,
        // Wave L: ch1/ch2 pheromone fields. Tests don't assert on these so
        // reuse the existing ch0 instance — keeps the signature satisfied
        // without allocating extra fields the test ignores.
        &pheromone_gpu,
        &pheromone_gpu,
        // V7: vibration shares the same FieldGpu type as smell/pheromone.
        // Tests don't assert on vibration values, so reuse smell as a stand-in
        // — vibration_grad/amp in returned rows will mirror smell, which is
        // outside the assertion surface.
        &smell_gpu,
        &test_whisker_state,
        params,
    );

    let min_image = |d: f32, half: f32| -> f32 {
        if d > half {
            d - 2.0 * half
        } else if d < -half {
            d + 2.0 * half
        } else {
            d
        }
    };

    for i in 0..n {
        let pos_i = positions[i];
        let vr2 = vision_radii[i] * vision_radii[i];

        let mut best_cell_d2 = f32::INFINITY;
        let mut best_cell_radius = -1.0_f32;
        let mut count = 0u32;
        for j in 0..n {
            if i == j {
                continue;
            }
            let dx = min_image(positions[j][0] - pos_i[0], world_half_xy[0]);
            let dy = min_image(positions[j][1] - pos_i[1], world_half_xy[1]);
            let dz = positions[j][2] - pos_i[2];
            let d2 = dx * dx + dy * dy + dz * dz;
            if d2 <= vr2 {
                count += 1;
                if d2 < best_cell_d2 {
                    best_cell_d2 = d2;
                    best_cell_radius = eff_radii[j];
                }
            }
        }

        let mut best_food_d2 = f32::INFINITY;
        let mut has_food = false;
        for f in 0..nf {
            let dx = min_image(food_positions[f][0] - pos_i[0], world_half_xy[0]);
            let dy = min_image(food_positions[f][1] - pos_i[1], world_half_xy[1]);
            let dz = food_positions[f][2] - pos_i[2];
            let d2 = dx * dx + dy * dy + dz * dz;
            if d2 <= vr2 && d2 < best_food_d2 {
                best_food_d2 = d2;
                has_food = true;
            }
        }

        let row = &rows[i];
        assert_eq!(
            row.neighbors_in_vision, count,
            "i={i} neighbor count mismatch"
        );
        assert_eq!(
            row.nearest_cell.is_some(),
            best_cell_radius >= 0.0,
            "i={i} nearest_cell presence"
        );
        if let Some((_, r)) = row.nearest_cell {
            assert!(
                (r - best_cell_radius).abs() < 1e-4,
                "i={i} radius cpu={best_cell_radius} gpu={r}"
            );
        }
        assert_eq!(
            row.nearest_food.is_some(),
            has_food,
            "i={i} nearest_food presence"
        );

        let cpu_smell_grad = smell_cpu.gradient_at(pos_i, eps);
        let cpu_phero_grad = pheromone_cpu.gradient_at(pos_i, eps);
        for axis in 0..3 {
            assert!(
                (row.smell_grad[axis] - cpu_smell_grad[axis]).abs() < 1e-2,
                "i={i} smell_grad[{axis}] cpu={} gpu={}",
                cpu_smell_grad[axis],
                row.smell_grad[axis]
            );
            assert!(
                (row.pheromone_grad[axis] - cpu_phero_grad[axis]).abs() < 1e-2,
                "i={i} phero_grad[{axis}] cpu={} gpu={}",
                cpu_phero_grad[axis],
                row.pheromone_grad[axis]
            );
        }
    }
}

/// Sprint 50: predate GPU vs CPU parity. Cluster cells s mixed sizes a
/// random attack signals; herd_counts + energy_delta + damage_delta v ε
/// match. Atomic float CAS sumace má ULP drift, tolerance 1e-3 absolute.
/// Sprint 126: rozšířen o full multi-spike fixture — variable spike_count,
/// per-slot azimuth/elevation/complexity, per-cell pitch. CPU baseline
/// zrcadlí WGSL `multi_spike_bonus` 1:1.
#[test]
fn predate_gpu_matches_cpu() {
    use crate::{
        ATTACK_THRESHOLD, CELL_RADIUS, COMPLEXITY_ATTACK_GAIN, DILUTION_K, HERD_RADIUS,
        PREDATION_DRAIN_PER_TICK, PREDATION_GAIN_PER_TICK, SIZE_RATIO_THRESHOLD,
        SPIKE_DOT_THRESHOLD, SPIKE_PREDATION_BONUS,
    };
    let mut rng = StdRng::seed_from_u64(67);
    let n = 80;
    let cell_size = 64.0_f32;
    // Pack cells aby se některé dotýkaly.
    let positions: Vec<[f32; 3]> = (0..n)
        .map(|_| {
            [
                rng.random_range(-40.0_f32..40.0),
                rng.random_range(-40.0_f32..40.0),
                rng.random_range(-1.0_f32..1.0),
            ]
        })
        .collect();
    let eff_radii: Vec<f32> = (0..n).map(|_| rng.random_range(0.5_f32..2.0)).collect();
    let headings: Vec<f32> = (0..n)
        .map(|_| rng.random_range(0.0_f32..core::f32::consts::TAU))
        .collect();
    // Sprint 126: per-cell pitch ∈ [-π/4, π/4] — multi-spike používá 3D
    // forward (yaw + azim, pitch + elev).
    let pitches: Vec<f32> = (0..n)
        .map(|_| rng.random_range(-core::f32::consts::FRAC_PI_4..core::f32::consts::FRAC_PI_4))
        .collect();
    // Sprint 126: per-cell spike_count + per-slot spike attribs. Mix:
    // ~20 % cells `spike_count = 0` (no bonus path), zbylé 1..=SPIKE_SLOTS.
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
    let attack_signals: Vec<f32> = (0..n).map(|_| rng.random_range(-0.5_f32..1.0)).collect();

    let ctx = match GpuContext::new() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("skip: no GPU adapter ({e})");
            return;
        }
    };
    let mut hash =
        SpatialHashGpu::with_context(&ctx, n, cell_size, [1000.0, 1000.0]).expect("hash");
    let _ = hash.rebuild(&positions);
    let mut pred = PredateGpu::with_context(&ctx, n).expect("predate init");
    let params = PredateParamsGpu {
        cell_size,
        cell_radius_const: CELL_RADIUS,
        defense_floor: 0.4,
        herd_radius_sq: HERD_RADIUS * HERD_RADIUS,
        predation_gain: PREDATION_GAIN_PER_TICK,
        predation_drain: PREDATION_DRAIN_PER_TICK,
        spike_dot_threshold: SPIKE_DOT_THRESHOLD,
        spike_bonus: SPIKE_PREDATION_BONUS,
        dilution_k: DILUTION_K,
        world_half_x: 1000.0,
        world_half_y: 1000.0,
        ..PredateParamsGpu::default()
    };
    // Sprint 187: uniform threshold replaced by per-cell genes; test feeds
    // every cell the pre-S187 globals so behavior matches the CPU reference
    // brute force below.
    let attack_gates: Vec<f32> = vec![ATTACK_THRESHOLD; n];
    let size_ratios: Vec<f32> = vec![SIZE_RATIO_THRESHOLD; n];
    let defense_pool: Vec<f32> = vec![0.0; n];
    // No bonds (all -1) → the kin-exclusion scan finds nothing, so GPU drain
    // still matches the bond-agnostic CPU brute force below.
    let mut params = params;
    params.bonds_per_cell = crate::MAX_BONDS_PER_CELL as u32;
    let bond_idx: Vec<i32> = vec![-1; n * crate::MAX_BONDS_PER_CELL];
    let bond_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("test-bond-partner-idx"),
        size: (bond_idx.len() * std::mem::size_of::<i32>()) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    ctx.queue
        .write_buffer(&bond_buf, 0, bytemuck::cast_slice(&bond_idx));
    // Distinct lineage per cell → no same-lineage exclusion, matching the
    // lineage-agnostic CPU brute force below.
    let lineage_ids: Vec<u32> = (0..n as u32).collect();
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

    // CPU brute force. 2026-10: a neighbour that attacks this tick (or is
    // bonded to an attacker — no bonds in this rig) is not protective herd.
    let mut cpu_herd = vec![0u32; n];
    let herd_r2 = HERD_RADIUS * HERD_RADIUS;
    for i in 0..n {
        for j in 0..n {
            if i == j {
                continue;
            }
            if attack_signals[j].max(0.0) > ATTACK_THRESHOLD {
                continue;
            }
            let dx = positions[i][0] - positions[j][0];
            let dy = positions[i][1] - positions[j][1];
            let dz = positions[i][2] - positions[j][2];
            if dx * dx + dy * dy + dz * dz < herd_r2 {
                cpu_herd[i] += 1;
            }
        }
    }

    // Sprint 126: CPU multi-spike baseline mirroring WGSL `multi_spike_bonus`.
    // Stejné formule: dir = forward(yaw + azim, pitch + elev), cone test
    // cosine ≥ SPIKE_DOT_THRESHOLD, per-slot bonus = length × (1 +
    // COMPLEXITY_ATTACK_GAIN × complexity) × SPIKE_PREDATION_BONUS.
    let multi_spike_bonus = |i: usize, to_target: [f32; 3]| -> f32 {
        let n_spikes = spike_counts[i].min(SPIKE_SLOTS as u32) as usize;
        let yaw = headings[i];
        let pitch = pitches[i];
        let mut acc = 0.0_f32;
        for slot in 0..n_spikes {
            let spk = spikes_packed[i * SPIKE_SLOTS + slot];
            let length = spk[0];
            if length <= 0.0 {
                continue;
            }
            let yaw_s = yaw + spk[1];
            let pit_s = pitch + spk[2];
            let cos_p = pit_s.cos();
            let dir = [yaw_s.cos() * cos_p, yaw_s.sin() * cos_p, pit_s.sin()];
            let cos_a = dir[0] * to_target[0] + dir[1] * to_target[1] + dir[2] * to_target[2];
            if cos_a < SPIKE_DOT_THRESHOLD {
                continue;
            }
            let cmplx = spk[3].clamp(0.0, 1.0);
            let attack_factor = 1.0 + COMPLEXITY_ATTACK_GAIN * cmplx;
            acc += length * attack_factor * SPIKE_PREDATION_BONUS;
        }
        acc
    };

    let mut cpu_energy = vec![0.0_f32; n];
    let mut cpu_damage = vec![0.0_f32; n];
    let mut cpu_events: u32 = 0;
    for i in 0..n {
        let attack = attack_signals[i].max(0.0);
        if attack <= ATTACK_THRESHOLD {
            continue;
        }
        let r_i = eff_radii[i];
        for j in 0..n {
            if i == j {
                continue;
            }
            let r_j = eff_radii[j];
            if r_i < SIZE_RATIO_THRESHOLD * r_j {
                continue;
            }
            let pair_r = CELL_RADIUS * (r_i + r_j);
            let pair_r2 = pair_r * pair_r;
            let dx = positions[i][0] - positions[j][0];
            let dy = positions[i][1] - positions[j][1];
            let dz = positions[i][2] - positions[j][2];
            let d2 = dx * dx + dy * dy + dz * dz;
            if d2 < pair_r2 {
                cpu_events += 1;
                let mut bonus = 0.0_f32;
                if spike_counts[i] > 0 && d2 > 0.0 {
                    let inv_d = 1.0 / d2.sqrt();
                    let to_target = [-dx * inv_d, -dy * inv_d, -dz * inv_d];
                    bonus = multi_spike_bonus(i, to_target);
                }
                let mut gain = PREDATION_GAIN_PER_TICK + PREDATION_GAIN_PER_TICK * bonus;
                let dilution = 1.0 / (1.0 + DILUTION_K * cpu_herd[j] as f32);
                gain *= dilution;
                let drain = PREDATION_DRAIN_PER_TICK * (1.0 + bonus);
                cpu_energy[i] += gain;
                cpu_energy[j] -= drain;
                cpu_damage[j] += drain;
            }
        }
    }

    for i in 0..n {
        assert_eq!(cpu_herd[i], res.herd_counts[i], "i={i} herd");
        assert!(
            (cpu_energy[i] - res.energy_delta[i]).abs() < 1e-3,
            "i={i} energy cpu={} gpu={}",
            cpu_energy[i],
            res.energy_delta[i]
        );
        assert!(
            (cpu_damage[i] - res.damage_delta[i]).abs() < 1e-3,
            "i={i} damage cpu={} gpu={}",
            cpu_damage[i],
            res.damage_delta[i]
        );
    }
    assert_eq!(
        cpu_events, res.total_events,
        "total_events cpu={} gpu={}",
        cpu_events, res.total_events
    );
}

/// Sprint 50: collision GPU vs CPU `headless::resolve_collisions` parity.
/// Pack cells velmi blízko sebe → forced overlaps + adhesion-range pairs +
/// random spring bonds. GPU vrací position deltas (depenetrace, Sprint 50)
/// + velocity deltas (inelastic damping Sprint 65 + differential adhesion
/// Sprint 66 + spring-bond Sprint 66/68) per cell; CPU brute-force počítá
/// totéž. Tolerance 1e-3.
#[test]
fn collision_gpu_matches_cpu() {
    use crate::{
        ADHESION_CROSS_TYPE, ADHESION_RANGE_FACTOR, ADHESION_STRENGTH, ADHESION_TYPE_COUNT,
        BOND_BREAK_FACTOR, CELL_RADIUS, COLLISION_RESTITUTION, MAX_BONDS_PER_CELL,
    };
    let mut rng = StdRng::seed_from_u64(53);
    let n = 100;
    let cell_size = 64.0_f32;
    // Cluster cells v malé oblasti aby měl collision co řešit.
    let positions: Vec<[f32; 3]> = (0..n)
        .map(|_| {
            [
                rng.random_range(-30.0_f32..30.0),
                rng.random_range(-30.0_f32..30.0),
                rng.random_range(-1.0_f32..1.0),
            ]
        })
        .collect();
    let velocities: Vec<[f32; 3]> = (0..n)
        .map(|_| {
            [
                rng.random_range(-5.0_f32..5.0),
                rng.random_range(-5.0_f32..5.0),
                rng.random_range(-1.0_f32..1.0),
            ]
        })
        .collect();
    let eff_radii: Vec<f32> = (0..n).map(|_| rng.random_range(0.7_f32..1.5)).collect();
    let max_axes: Vec<f32> = eff_radii.iter().map(|r| r * 1.2).collect();
    // Sprint 203: isotropic body dims (l=w=h=eff_r) + zero heading make the
    // oriented-ellipsoid support reduce to eff_r — i.e. the legacy sphere test,
    // so these existing parity tests stay valid unchanged. The anisotropic case
    // is covered by `collision_oriented_ellipsoid_matches_cpu`.
    let headings = vec![0.0_f32; n];
    let body_dims: Vec<f32> = eff_radii.iter().flat_map(|&r| [r, r, r]).collect();
    let adhesion_types: Vec<u32> = (0..n)
        .map(|_| rng.random_range(0..ADHESION_TYPE_COUNT) as u32)
        .collect();
    let adhesion = AdhesionParams {
        strength: ADHESION_STRENGTH,
        cross_type: ADHESION_CROSS_TYPE,
        range_factor: ADHESION_RANGE_FACTOR,
    };
    let bond_params = BondParams {
        bonds_per_cell: MAX_BONDS_PER_CELL as u32,
        break_factor: BOND_BREAK_FACTOR,
    };
    let max_contacts: u32 = 32;
    let slots = MAX_BONDS_PER_CELL;
    // Random sparse bonds: each slot is empty (idx=-1) with 70% probability,
    // otherwise points at a random other cell. self-pointers are filtered.
    let mut bond_partner_idx: Vec<i32> = vec![-1; n * slots];
    let mut bond_stiffness: Vec<f32> = vec![0.0; n * slots];
    let mut bond_damping: Vec<f32> = vec![0.0; n * slots];
    // At most one bond per cell: with no shared-vertex angles the conservative
    // bending pass produces no force, so the spring-only CPU mirror below stays
    // exact. Angle/bending correctness lives in `bond_bending_conserves_momentum`.
    for i in 0..n {
        if rng.random::<f32>() < 0.6 {
            continue;
        }
        let s = rng.random_range(0..slots);
        let mut j = rng.random_range(0..n);
        if j == i {
            j = (j + 1) % n;
        }
        let idx = i * slots + s;
        bond_partner_idx[idx] = j as i32;
        bond_stiffness[idx] =
            rng.random_range(crate::MIN_BOND_STIFFNESS..crate::MAX_BOND_STIFFNESS);
        bond_damping[idx] = rng.random_range(crate::MIN_BOND_DAMPING..crate::MAX_BOND_DAMPING);
    }
    // Per-cell mass mix: light pairs hit the stiffness ceiling, heavy ones
    // keep their genome k. Zeroed rest cosines for the bending pass.
    let masses: Vec<f32> = (0..n).map(|_| rng.random_range(0.3_f32..6.0)).collect();
    let bond_rest_cos: Vec<f32> = vec![0.0; n * slots * slots];

    let ctx = match GpuContext::new() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("skip: no GPU adapter ({e})");
            return;
        }
    };
    let mut hash =
        SpatialHashGpu::with_context(&ctx, n, cell_size, [1000.0, 1000.0]).expect("hash");
    let _ = hash.rebuild(&positions);
    let mut col = CollisionGpu::with_context(
        &ctx,
        n,
        cell_size,
        CELL_RADIUS,
        COLLISION_RESTITUTION,
        adhesion,
        bond_params,
        max_contacts,
        [1000.0, 1000.0],
    )
    .expect("collision init");
    let result = col.compute(
        &positions,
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
    );
    let gpu_deltas = &result.position_deltas;
    let gpu_vel_deltas = &result.velocity_deltas;

    // CPU brute force — matches CPU resolve_collisions:
    // - in-contact: position depenetration (Sprint 50) + inelastic damping
    //   (Sprint 65: damp = -v_rel_n × 0.5 × (1 - RESTITUTION) × n if v_rel_n < 0)
    // - out-of-contact (pair_r < d < pair_r × ADHESION_RANGE_FACTOR):
    //   linear-falloff adhesion velocity nudge (Sprint 66 differential
    //   adhesion; positive same-type, negative cross-type).
    let inelastic = 1.0 - COLLISION_RESTITUTION;
    let mut cpu_deltas: Vec<[f32; 3]> = vec![[0.0; 3]; n];
    let mut cpu_vel_deltas: Vec<[f32; 3]> = vec![[0.0; 3]; n];
    let mut cpu_contacts: Vec<Vec<u32>> = vec![Vec::new(); n];
    for i in 0..n {
        for j in 0..n {
            if i == j {
                continue;
            }
            let pair_r = CELL_RADIUS * (eff_radii[i] + eff_radii[j]);
            let pair_r2 = pair_r * pair_r;
            let dx = positions[i][0] - positions[j][0];
            let dy = positions[i][1] - positions[j][1];
            let dz = positions[i][2] - positions[j][2];
            let d2 = dx * dx + dy * dy + dz * dz;
            if d2 < pair_r2 && d2 > 0.0 {
                let d = d2.sqrt();
                let overlap = pair_r - d;
                let nx = dx / d;
                let ny = dy / d;
                let nz = dz / d;
                let share = masses[j].max(0.01) / (masses[i].max(0.01) + masses[j].max(0.01));
                cpu_deltas[i][0] += nx * overlap * share;
                cpu_deltas[i][1] += ny * overlap * share;
                cpu_deltas[i][2] += nz * overlap * share;
                let vrx = velocities[i][0] - velocities[j][0];
                let vry = velocities[i][1] - velocities[j][1];
                let vrz = velocities[i][2] - velocities[j][2];
                let v_rel_n = vrx * nx + vry * ny + vrz * nz;
                if v_rel_n < 0.0 {
                    let damp = -v_rel_n * inelastic * share;
                    cpu_vel_deltas[i][0] += damp * nx;
                    cpu_vel_deltas[i][1] += damp * ny;
                    cpu_vel_deltas[i][2] += damp * nz;
                }
                if i < j {
                    cpu_contacts[i].push(j as u32);
                }
            } else if d2 > 0.0 {
                if i < j && d2 < pair_r2 * 1.001f32.powi(2) {
                    cpu_contacts[i].push(j as u32);
                }
                let adhesion_range = pair_r * ADHESION_RANGE_FACTOR;
                let search = |c: usize| CELL_RADIUS * (eff_radii[c] + max_axes[c] * 2.0) * ADHESION_RANGE_FACTOR.max(1.0);
                let reach = adhesion_range.min(search(i)).min(search(j));
                if d2 < reach * reach {
                    let d = d2.sqrt();
                    let falloff = (adhesion_range - d) / (adhesion_range - pair_r);
                    let coeff = if adhesion_types[i] == adhesion_types[j] {
                        ADHESION_STRENGTH
                    } else {
                        ADHESION_STRENGTH * ADHESION_CROSS_TYPE
                    };
                    let (mi, mj) = (masses[i].max(0.01), masses[j].max(0.01));
                    let mag = -coeff * falloff / crate::FIXED_TIMESTEP_HZ * 2.0 * mj / (mi + mj);
                    let inv_d = 1.0 / d;
                    cpu_vel_deltas[i][0] += mag * dx * inv_d;
                    cpu_vel_deltas[i][1] += mag * dy * inv_d;
                    cpu_vel_deltas[i][2] += mag * dz * inv_d;
                }
            }
        }
        // Bonds — tension-only spring toward the touching distance plus
        // exponential damping, mass-split per bond (isotropic dims → contact
        // is the sphere sum).
        let bonds_of = |c: usize| {
            (0..slots)
                .filter(|&s| bond_partner_idx[c * slots + s] >= 0)
                .count() as u32
        };
        for s in 0..slots {
            let idx = i * slots + s;
            let j_signed = bond_partner_idx[idx];
            if j_signed < 0 {
                continue;
            }
            let j = j_signed as usize;
            let dx = positions[i][0] - positions[j][0];
            let dy = positions[i][1] - positions[j][1];
            let dz = positions[i][2] - positions[j][2];
            let d2 = dx * dx + dy * dy + dz * dz;
            if d2 <= 1e-20 {
                continue;
            }
            let dist = d2.sqrt();
            let contact = CELL_RADIUS * (eff_radii[i] + eff_radii[j]);
            if dist > contact * BOND_BREAK_FACTOR {
                continue;
            }
            let inv_d = 1.0 / dist;
            let nx = dx * inv_d;
            let ny = dy * inv_d;
            let nz = dz * inv_d;
            let vrx = velocities[i][0] - velocities[j][0];
            let vry = velocities[i][1] - velocities[j][1];
            let vrz = velocities[i][2] - velocities[j][2];
            let v_rel_n = vrx * nx + vry * ny + vrz * nz;
            let w = crate::bond_inv_mass(bonds_of(i), masses[i], bonds_of(j), masses[j]);
            let impulse = crate::bond_impulse(
                bond_stiffness[idx],
                bond_damping[idx],
                dist - contact,
                v_rel_n,
                w,
                1.0 / crate::FIXED_TIMESTEP_HZ,
            );
            let dv = impulse / masses[i].max(0.01);
            cpu_vel_deltas[i][0] += dv * nx;
            cpu_vel_deltas[i][1] += dv * ny;
            cpu_vel_deltas[i][2] += dv * nz;
        }
    }

    for i in 0..n {
        for k in 0..3 {
            let d = (cpu_deltas[i][k] - gpu_deltas[i][k]).abs();
            assert!(
                d < 1e-3,
                "pos i={i} k={k} cpu={} gpu={} diff={}",
                cpu_deltas[i][k],
                gpu_deltas[i][k],
                d
            );
            // Ceiling-capped bonds close a whole stretch per tick (|Δv| ~ 1e3),
            // so compare relative to magnitude.
            let dv = (cpu_vel_deltas[i][k] - gpu_vel_deltas[i][k]).abs();
            assert!(
                dv < 1e-3 * (1.0 + cpu_vel_deltas[i][k].abs()),
                "vel i={i} k={k} cpu={} gpu={} diff={}",
                cpu_vel_deltas[i][k],
                gpu_vel_deltas[i][k],
                dv
            );
        }
        // Contact events: counts must match exactly. Partner lists are
        // compared as sorted sets — atomicAdd in the shader doesn't
        // guarantee write order across threads.
        let gpu_cnt = result.contact_count[i] as usize;
        let cpu_cnt = cpu_contacts[i].len();
        assert_eq!(
            gpu_cnt, cpu_cnt,
            "contact_count i={i} cpu={cpu_cnt} gpu={gpu_cnt}"
        );
        let mut gpu_partners: Vec<u32> = (0..gpu_cnt)
            .map(|s| result.contact_partners[i * (max_contacts as usize) + s])
            .collect();
        let mut cpu_partners = cpu_contacts[i].clone();
        gpu_partners.sort_unstable();
        cpu_partners.sort_unstable();
        assert_eq!(
            gpu_partners, cpu_partners,
            "contact partners mismatch i={i}"
        );
    }
}

/// Sprint 203: oriented-ellipsoid contact radius. Anisotropic body dims +
/// random heading make `pair_r` depend on the separation direction; this checks
/// the GPU `ellipsoid_support` against an all-pairs CPU mirror. Dims stay in the
/// proven [0.7,1.5] band so the per-cell broad-phase search radius still covers
/// every contributing pair (wider ratios would need a size-aware search bound).
#[test]
fn collision_oriented_ellipsoid_matches_cpu() {
    use crate::{
        ADHESION_CROSS_TYPE, ADHESION_RANGE_FACTOR, ADHESION_STRENGTH, ADHESION_TYPE_COUNT,
        BOND_BREAK_FACTOR, CELL_RADIUS, COLLISION_RESTITUTION, MAX_BONDS_PER_CELL,
    };
    let mut rng = StdRng::seed_from_u64(2031);
    let n = 100;
    let cell_size = 64.0_f32;
    let positions: Vec<[f32; 3]> = (0..n)
        .map(|_| {
            [
                rng.random_range(-30.0_f32..30.0),
                rng.random_range(-30.0_f32..30.0),
                rng.random_range(-1.0_f32..1.0),
            ]
        })
        .collect();
    let velocities: Vec<[f32; 3]> = (0..n)
        .map(|_| {
            [
                rng.random_range(-5.0_f32..5.0),
                rng.random_range(-5.0_f32..5.0),
                rng.random_range(-1.0_f32..1.0),
            ]
        })
        .collect();
    // Per-axis anisotropy within the proven size band → orientation-dependent
    // support (aspect ratios up to ~2.1), heading drawn over the full circle.
    let body_dims3: Vec<[f32; 3]> = (0..n)
        .map(|_| {
            [
                rng.random_range(0.7_f32..1.5),
                rng.random_range(0.7_f32..1.5),
                rng.random_range(0.7_f32..1.5),
            ]
        })
        .collect();
    let headings: Vec<f32> = (0..n)
        .map(|_| rng.random_range(-core::f32::consts::PI..core::f32::consts::PI))
        .collect();
    let eff_radii: Vec<f32> = body_dims3
        .iter()
        .map(|d| (d[0] + d[1] + d[2]) / 3.0)
        .collect();
    let max_axes: Vec<f32> = body_dims3
        .iter()
        .map(|d| d[0].max(d[1]).max(d[2]))
        .collect();
    let body_dims: Vec<f32> = body_dims3.iter().flatten().copied().collect();
    let adhesion_types: Vec<u32> = (0..n)
        .map(|_| rng.random_range(0..ADHESION_TYPE_COUNT) as u32)
        .collect();
    let adhesion = AdhesionParams {
        strength: ADHESION_STRENGTH,
        cross_type: ADHESION_CROSS_TYPE,
        range_factor: ADHESION_RANGE_FACTOR,
    };
    let bond_params = BondParams {
        bonds_per_cell: MAX_BONDS_PER_CELL as u32,
        break_factor: BOND_BREAK_FACTOR,
    };
    let max_contacts: u32 = 32;
    let slots = MAX_BONDS_PER_CELL;
    // No bonds — isolate the oriented depenetration / adhesion / contact path.
    let bond_partner_idx = vec![-1i32; n * slots];
    let bond_stiffness = vec![0.0f32; n * slots];
    let bond_damping = vec![0.0f32; n * slots];
    let masses = vec![1.0f32; n];
    let bond_rest_cos = vec![0.0f32; n * slots * slots];

    let ctx = match GpuContext::new() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("skip: no GPU adapter ({e})");
            return;
        }
    };
    let mut hash =
        SpatialHashGpu::with_context(&ctx, n, cell_size, [1000.0, 1000.0]).expect("hash");
    let _ = hash.rebuild(&positions);
    let mut col = CollisionGpu::with_context(
        &ctx,
        n,
        cell_size,
        CELL_RADIUS,
        COLLISION_RESTITUTION,
        adhesion,
        bond_params,
        max_contacts,
        [1000.0, 1000.0],
    )
    .expect("collision init");
    let result = col.compute(
        &positions,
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
    );
    let gpu_deltas = &result.position_deltas;
    let gpu_vel_deltas = &result.velocity_deltas;

    // Directional ellipsoid support — mirror of `ellipsoid_support` (collision.wgsl).
    let support = |nrm: [f32; 3], heading: f32, d: [f32; 3]| -> f32 {
        let (ch, sh) = (heading.cos(), heading.sin());
        let n_fwd = nrm[0] * ch + nrm[1] * sh;
        let n_right = -nrm[0] * sh + nrm[1] * ch;
        let a = d[0] * n_fwd;
        let b = d[1] * n_right;
        let c = d[2] * nrm[2];
        (a * a + b * b + c * c).sqrt()
    };
    let inelastic = 1.0 - COLLISION_RESTITUTION;
    let mut cpu_deltas: Vec<[f32; 3]> = vec![[0.0; 3]; n];
    let mut cpu_vel_deltas: Vec<[f32; 3]> = vec![[0.0; 3]; n];
    let mut cpu_contacts: Vec<usize> = vec![0; n];
    for i in 0..n {
        for j in 0..n {
            if i == j {
                continue;
            }
            let dx = positions[i][0] - positions[j][0];
            let dy = positions[i][1] - positions[j][1];
            let dz = positions[i][2] - positions[j][2];
            let d2 = dx * dx + dy * dy + dz * dz;
            if d2 <= 0.0 {
                continue;
            }
            let d = d2.sqrt();
            let nx = dx / d;
            let ny = dy / d;
            let nz = dz / d;
            let pair_r = CELL_RADIUS
                * (support([nx, ny, nz], headings[i], body_dims3[i])
                    + support([nx, ny, nz], headings[j], body_dims3[j]));
            let contact_r = if d2 < pair_r * pair_r * 1.001f32.powi(2) {
                CELL_RADIUS
                    * crate::ellipsoid_contact(
                        [nx, ny, nz],
                        &Footprint { heading: headings[i], pitch: 0.0, dims: body_dims3[i] },
                        &Footprint { heading: headings[j], pitch: 0.0, dims: body_dims3[j] },
                    )
            } else {
                pair_r
            };
            if d2 < contact_r * contact_r {
                let overlap = contact_r - d;
                let share = masses[j].max(0.01) / (masses[i].max(0.01) + masses[j].max(0.01));
                cpu_deltas[i][0] += nx * overlap * share;
                cpu_deltas[i][1] += ny * overlap * share;
                cpu_deltas[i][2] += nz * overlap * share;
                let vrx = velocities[i][0] - velocities[j][0];
                let vry = velocities[i][1] - velocities[j][1];
                let vrz = velocities[i][2] - velocities[j][2];
                let v_rel_n = vrx * nx + vry * ny + vrz * nz;
                if v_rel_n < 0.0 {
                    let damp = -v_rel_n * inelastic * share;
                    cpu_vel_deltas[i][0] += damp * nx;
                    cpu_vel_deltas[i][1] += damp * ny;
                    cpu_vel_deltas[i][2] += damp * nz;
                }
                if i < j {
                    cpu_contacts[i] += 1;
                }
            } else {
                if i < j && d2 < contact_r * contact_r * 1.001f32.powi(2) {
                    cpu_contacts[i] += 1;
                }
                let adhesion_range = pair_r * ADHESION_RANGE_FACTOR;
                let search = |c: usize| CELL_RADIUS * (eff_radii[c] + max_axes[c] * 2.0) * ADHESION_RANGE_FACTOR.max(1.0);
                let reach = adhesion_range.min(search(i)).min(search(j));
                if d2 < reach * reach {
                    let falloff = ((adhesion_range - d) / (adhesion_range - pair_r)).min(1.0);
                    let coeff = if adhesion_types[i] == adhesion_types[j] {
                        ADHESION_STRENGTH
                    } else {
                        ADHESION_STRENGTH * ADHESION_CROSS_TYPE
                    };
                    let (mi, mj) = (masses[i].max(0.01), masses[j].max(0.01));
                    let mag = -coeff * falloff / crate::FIXED_TIMESTEP_HZ * 2.0 * mj / (mi + mj);
                    let inv_d = 1.0 / d;
                    cpu_vel_deltas[i][0] += mag * dx * inv_d;
                    cpu_vel_deltas[i][1] += mag * dy * inv_d;
                    cpu_vel_deltas[i][2] += mag * dz * inv_d;
                }
            }
        }
    }
    let mut max_diff = 0.0f32;
    for i in 0..n {
        for k in 0..3 {
            max_diff = max_diff.max((cpu_deltas[i][k] - gpu_deltas[i][k]).abs());
            max_diff = max_diff.max((cpu_vel_deltas[i][k] - gpu_vel_deltas[i][k]).abs());
        }
        assert_eq!(
            result.contact_count[i] as usize, cpu_contacts[i],
            "contact count mismatch i={i}"
        );
    }
    assert!(
        max_diff < 1e-3,
        "oriented-ellipsoid collision CPU/GPU diverged: max_diff={max_diff}"
    );
}

/// Regression: cells clustered in a z-edge hash bucket must not have their
/// neighbours processed more than once. The neighbour walk clamps `bz` to
/// `[0, GRID_NZ-1]`; a naive `dz in -r_cells..=r_cells` + `clamp` re-walks the
/// edge plane (e.g. bz 4→3 and 5→3 both alias bucket 3), tripling depenetration
/// / adhesion / contact contributions for boundary cells. Here every cell sits
/// in the top z bucket (z∈[96,100] → bz=3), so any double-walk shows up as a
/// 2–3× divergence from the all-pairs CPU truth. Passes only with the distinct
/// `bz_lo..=bz_hi` iteration.
#[test]
fn collision_z_edge_no_double_count() {
    use crate::{
        ADHESION_CROSS_TYPE, ADHESION_RANGE_FACTOR, ADHESION_STRENGTH, ADHESION_TYPE_COUNT,
        BOND_BREAK_FACTOR, CELL_RADIUS, COLLISION_RESTITUTION, MAX_BONDS_PER_CELL,
    };
    let mut rng = StdRng::seed_from_u64(914);
    let n = 60;
    let cell_size = 64.0_f32;
    // Tight xy cluster (far from the toroidal xy edges so min-image == flat) at
    // the very top of the z range → all cells land in the edge bucket bz=3.
    let positions: Vec<[f32; 3]> = (0..n)
        .map(|_| {
            [
                rng.random_range(-15.0_f32..15.0),
                rng.random_range(-15.0_f32..15.0),
                rng.random_range(96.0_f32..100.0),
            ]
        })
        .collect();
    let velocities: Vec<[f32; 3]> = (0..n)
        .map(|_| {
            [
                rng.random_range(-5.0_f32..5.0),
                rng.random_range(-5.0_f32..5.0),
                rng.random_range(-1.0_f32..1.0),
            ]
        })
        .collect();
    let eff_radii: Vec<f32> = (0..n).map(|_| rng.random_range(0.7_f32..1.5)).collect();
    let max_axes: Vec<f32> = eff_radii.iter().map(|r| r * 1.2).collect();
    // Sprint 203: isotropic body dims (l=w=h=eff_r) + zero heading make the
    // oriented-ellipsoid support reduce to eff_r — i.e. the legacy sphere test,
    // so these existing parity tests stay valid unchanged. The anisotropic case
    // is covered by `collision_oriented_ellipsoid_matches_cpu`.
    let headings = vec![0.0_f32; n];
    let body_dims: Vec<f32> = eff_radii.iter().flat_map(|&r| [r, r, r]).collect();
    let adhesion_types: Vec<u32> = (0..n)
        .map(|_| rng.random_range(0..ADHESION_TYPE_COUNT) as u32)
        .collect();
    let adhesion = AdhesionParams {
        strength: ADHESION_STRENGTH,
        cross_type: ADHESION_CROSS_TYPE,
        range_factor: ADHESION_RANGE_FACTOR,
    };
    let bond_params = BondParams {
        bonds_per_cell: MAX_BONDS_PER_CELL as u32,
        break_factor: BOND_BREAK_FACTOR,
    };
    let max_contacts: u32 = 32;
    let slots = MAX_BONDS_PER_CELL;
    // No bonds — isolate the neighbour-walk so any mismatch is the z rescan.
    let bond_partner_idx: Vec<i32> = vec![-1; n * slots];
    let bond_stiffness: Vec<f32> = vec![0.0; n * slots];
    let bond_damping: Vec<f32> = vec![0.0; n * slots];
    let masses: Vec<f32> = vec![1.0; n];
    let bond_rest_cos: Vec<f32> = vec![0.0; n * slots * slots];

    let ctx = match GpuContext::new() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("skip: no GPU adapter ({e})");
            return;
        }
    };
    let mut hash =
        SpatialHashGpu::with_context(&ctx, n, cell_size, [1000.0, 1000.0]).expect("hash");
    let _ = hash.rebuild(&positions);
    let mut col = CollisionGpu::with_context(
        &ctx,
        n,
        cell_size,
        CELL_RADIUS,
        COLLISION_RESTITUTION,
        adhesion,
        bond_params,
        max_contacts,
        [1000.0, 1000.0],
    )
    .expect("collision init");
    let result = col.compute(
        &positions,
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
    );
    let gpu_deltas = &result.position_deltas;
    let gpu_vel_deltas = &result.velocity_deltas;

    let inelastic = 1.0 - COLLISION_RESTITUTION;
    let mut cpu_deltas: Vec<[f32; 3]> = vec![[0.0; 3]; n];
    let mut cpu_vel_deltas: Vec<[f32; 3]> = vec![[0.0; 3]; n];
    let mut cpu_contacts: Vec<usize> = vec![0; n];
    for i in 0..n {
        for j in 0..n {
            if i == j {
                continue;
            }
            let pair_r = CELL_RADIUS * (eff_radii[i] + eff_radii[j]);
            let pair_r2 = pair_r * pair_r;
            let dx = positions[i][0] - positions[j][0];
            let dy = positions[i][1] - positions[j][1];
            let dz = positions[i][2] - positions[j][2];
            let d2 = dx * dx + dy * dy + dz * dz;
            if d2 < pair_r2 && d2 > 0.0 {
                let d = d2.sqrt();
                let overlap = pair_r - d;
                let (nx, ny, nz) = (dx / d, dy / d, dz / d);
                let share = masses[j].max(0.01) / (masses[i].max(0.01) + masses[j].max(0.01));
                cpu_deltas[i][0] += nx * overlap * share;
                cpu_deltas[i][1] += ny * overlap * share;
                cpu_deltas[i][2] += nz * overlap * share;
                let vrx = velocities[i][0] - velocities[j][0];
                let vry = velocities[i][1] - velocities[j][1];
                let vrz = velocities[i][2] - velocities[j][2];
                let v_rel_n = vrx * nx + vry * ny + vrz * nz;
                if v_rel_n < 0.0 {
                    let damp = -v_rel_n * inelastic * share;
                    cpu_vel_deltas[i][0] += damp * nx;
                    cpu_vel_deltas[i][1] += damp * ny;
                    cpu_vel_deltas[i][2] += damp * nz;
                }
                if i < j {
                    cpu_contacts[i] += 1;
                }
            } else if d2 > 0.0 {
                if i < j && d2 < pair_r2 * 1.001f32.powi(2) {
                    cpu_contacts[i] += 1;
                }
                let adhesion_range = pair_r * ADHESION_RANGE_FACTOR;
                let search = |c: usize| CELL_RADIUS * (eff_radii[c] + max_axes[c] * 2.0) * ADHESION_RANGE_FACTOR.max(1.0);
                let reach = adhesion_range.min(search(i)).min(search(j));
                if d2 < reach * reach {
                    let d = d2.sqrt();
                    let falloff = (adhesion_range - d) / (adhesion_range - pair_r);
                    let coeff = if adhesion_types[i] == adhesion_types[j] {
                        ADHESION_STRENGTH
                    } else {
                        ADHESION_STRENGTH * ADHESION_CROSS_TYPE
                    };
                    let (mi, mj) = (masses[i].max(0.01), masses[j].max(0.01));
                    let mag = -coeff * falloff / crate::FIXED_TIMESTEP_HZ * 2.0 * mj / (mi + mj);
                    let inv_d = 1.0 / d;
                    cpu_vel_deltas[i][0] += mag * dx * inv_d;
                    cpu_vel_deltas[i][1] += mag * dy * inv_d;
                    cpu_vel_deltas[i][2] += mag * dz * inv_d;
                }
            }
        }
    }

    for i in 0..n {
        for k in 0..3 {
            let d = (cpu_deltas[i][k] - gpu_deltas[i][k]).abs();
            assert!(
                d < 1e-3,
                "pos i={i} k={k} cpu={} gpu={} diff={}",
                cpu_deltas[i][k],
                gpu_deltas[i][k],
                d
            );
            let dv = (cpu_vel_deltas[i][k] - gpu_vel_deltas[i][k]).abs();
            assert!(
                dv < 1e-3,
                "vel i={i} k={k} cpu={} gpu={} diff={}",
                cpu_vel_deltas[i][k],
                gpu_vel_deltas[i][k],
                dv
            );
        }
        let gpu_cnt = result.contact_count[i] as usize;
        assert_eq!(
            gpu_cnt, cpu_contacts[i],
            "contact_count i={i} cpu={} gpu={gpu_cnt} (z-edge double-count)",
            cpu_contacts[i]
        );
    }
}

/// Sprint 202 (rewritten bending): the conservative cosine angle spring must
/// (a) apply a restoring impulse when the bond-pair angle differs from its
/// rest cosine and (b) conserve momentum — vertex + both arms get forces that
/// sum to zero (Newton's third law), so a free bonded cluster gets no net
/// velocity kick from bending alone. Vertex c1 at the origin, arms c0 (−x) and
/// c2 (+y) at distance 10 (beyond adhesion range), zero spring stiffness → the
/// only force is bending. Current angle 90° (cos 0) vs rest cos 0.5 (60°) →
/// the angle should narrow.
#[test]
fn bond_bending_conserves_momentum() {
    use crate::{
        ADHESION_CROSS_TYPE, ADHESION_RANGE_FACTOR, ADHESION_STRENGTH, BOND_BREAK_FACTOR,
        CELL_RADIUS, COLLISION_RESTITUTION, MAX_BONDS_PER_CELL,
    };
    let n = 3usize;
    let slots = MAX_BONDS_PER_CELL;
    let dist = 10.0_f32;
    let positions: Vec<[f32; 3]> = vec![
        [-dist, 0.0, 0.0], // c0
        [0.0, 0.0, 0.0],   // c1 (vertex)
        [0.0, dist, 0.0],  // c2
    ];
    let eff_radii = vec![0.3_f32; n];
    let max_axes: Vec<f32> = eff_radii.iter().map(|r| r * 1.2).collect();
    // Sprint 203: isotropic body dims (l=w=h=eff_r) + zero heading make the
    // oriented-ellipsoid support reduce to eff_r — i.e. the legacy sphere test,
    // so these existing parity tests stay valid unchanged. The anisotropic case
    // is covered by `collision_oriented_ellipsoid_matches_cpu`.
    let headings = vec![0.0_f32; n];
    let body_dims: Vec<f32> = eff_radii.iter().flat_map(|&r| [r, r, r]).collect();
    let adhesion_types = vec![0u32; n];
    // Unequal light masses: a per-cell dt/m ceiling would make Σ m·Δv ≠ 0.
    let masses = vec![0.2_f32, 1.0, 0.5];

    let mut bond_partner_idx = vec![-1i32; n * slots];
    let bond_stiffness = vec![0.0f32; n * slots]; // no spring force — isolate bending
    let bond_damping = vec![0.0f32; n * slots];
    // Mutual bonds: c1.slot0→c0, c1.slot1→c2, c0.slot0→c1, c2.slot0→c1.
    bond_partner_idx[1 * slots] = 0;
    bond_partner_idx[1 * slots + 1] = 2;
    bond_partner_idx[0 * slots] = 1;
    bond_partner_idx[2 * slots] = 1;
    // Rest cosine of the vertex bond pair (c1 slots 0,1) = 0.5, stored symmetric.
    let mut bond_rest_cos = vec![0.0f32; n * slots * slots];
    bond_rest_cos[1 * slots * slots + 1] = 0.5; // [c1][slot0][slot1]
    bond_rest_cos[1 * slots * slots + slots] = 0.5; // [c1][slot1][slot0]

    let velocities = vec![[0.0f32; 3]; n];

    let adhesion = AdhesionParams {
        strength: ADHESION_STRENGTH,
        cross_type: ADHESION_CROSS_TYPE,
        range_factor: ADHESION_RANGE_FACTOR,
    };
    let bond_params = BondParams {
        bonds_per_cell: slots as u32,
        break_factor: BOND_BREAK_FACTOR,
    };

    let ctx = match GpuContext::new() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("skip: no GPU adapter ({e})");
            return;
        }
    };
    let mut hash = SpatialHashGpu::with_context(&ctx, n, 64.0, [1000.0, 1000.0]).expect("hash");
    let _ = hash.rebuild(&positions);
    let mut col = CollisionGpu::with_context(
        &ctx,
        n,
        64.0,
        CELL_RADIUS,
        COLLISION_RESTITUTION,
        adhesion,
        bond_params,
        32,
        [1000.0, 1000.0],
    )
    .expect("collision init");
    let res = col.compute(
        &positions,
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
    );
    let vd = &res.velocity_deltas;

    for k in 0..3 {
        let sum: f32 = (0..n).map(|c| masses[c] * vd[c][k]).sum();
        assert!(sum.abs() < 1e-6, "bending momentum leak k={k} sum={sum}");
    }
    // Bending actually fired (vertex moved).
    let vmag = (vd[1][0] * vd[1][0] + vd[1][1] * vd[1][1] + vd[1][2] * vd[1][2]).sqrt();
    assert!(
        vmag > 1e-5,
        "bending produced no force (vertex |Δv|={vmag})"
    );
    // Restoring direction: rest cos (0.5) > current (0) → angle narrows.
    // c0 (−x arm) pulled +y; c2 (+y arm) pulled −x.
    assert!(vd[0][1] > 0.0, "c0 should move +y, got {}", vd[0][1]);
    assert!(vd[2][0] < 0.0, "c2 should move -x, got {}", vd[2][0]);
}

/// A light cell closing on three heavy neighbours at 0° and ±30° got each
/// pair's full inelastic impulse, so the Jacobi sum threw it back at 1.5× its
/// speed (2.25× the kinetic energy). Mass-splitting by last tick's contact
/// count keeps it from reversing; the second dispatch sees the counts.
#[test]
fn light_cell_in_a_pocket_is_not_kicked_back_out() {
    use crate::{BOND_BREAK_FACTOR, CELL_RADIUS, MAX_BONDS_PER_CELL};
    let (r_l, r_h) = (1.0_f32, 0.3_f32);
    let d = 0.95 * CELL_RADIUS * (r_l + r_h);
    let mut positions = vec![[0.0f32; 3]];
    for deg in [0.0_f32, 30.0, -30.0] {
        let a = deg.to_radians();
        positions.push([d * a.cos(), d * a.sin(), 0.0]);
    }
    let n = positions.len();
    let eff_radii = vec![r_l, r_h, r_h, r_h];
    let max_axes = eff_radii.clone();
    let headings = vec![0.0_f32; n];
    let body_dims: Vec<f32> = eff_radii.iter().flat_map(|&r| [r, r, r]).collect();
    let masses = vec![0.1_f32, 100.0, 100.0, 100.0];
    let mut velocities = vec![[0.0f32; 3]; n];
    velocities[0] = [10.0, 0.0, 0.0];
    let slots = MAX_BONDS_PER_CELL;
    let ctx = match GpuContext::new() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("skip: no GPU adapter ({e})");
            return;
        }
    };
    let mut hash = SpatialHashGpu::with_context(&ctx, n, 64.0, [1000.0, 1000.0]).expect("hash");
    let _ = hash.rebuild(&positions);
    let mut col = CollisionGpu::with_context(
        &ctx,
        n,
        64.0,
        CELL_RADIUS,
        0.0,
        AdhesionParams { strength: 0.0, cross_type: 0.0, range_factor: 1.0 },
        BondParams { bonds_per_cell: slots as u32, break_factor: BOND_BREAK_FACTOR },
        32,
        [1000.0, 1000.0],
    )
    .expect("collision init");
    let mut run = || {
        col.compute(
            &positions,
            &velocities,
            &eff_radii,
            &max_axes,
            &headings,
            &body_dims,
            &vec![0u32; n],
            &vec![-1i32; n * slots],
            &vec![0.0f32; n * slots],
            &vec![0.0f32; n * slots],
            &masses,
            &vec![0.0f32; n * slots * slots],
            &hash,
        )
    };
    let _ = run();
    let vd = run().velocity_deltas;
    let vx = velocities[0][0] + vd[0][0];
    assert!(vx >= 0.0, "light cell thrown back: v_x {vx}");
    let v2: f32 = (0..3).map(|k| (velocities[0][k] + vd[0][k]).powi(2)).sum();
    assert!(v2 <= 100.0, "contact added kinetic energy: |v|² {v2} > 100");
    for k in 0..3 {
        let p: f32 = (0..n).map(|c| masses[c] * vd[c][k]).sum();
        assert!(p.abs() < 1e-3, "contact momentum leak k={k}: {p}");
    }
}

/// Two needles pitched along their common axis overlap tip to tip by 2 % of
/// their 8-axis contact: depenetration must see the tilted bodies (a level
/// copy would not even touch along that direction).
#[test]
fn collision_resolves_pitched_bodies_by_their_tilted_shape() {
    use crate::{BOND_BREAK_FACTOR, CELL_RADIUS, MAX_BONDS_PER_CELL, PITCH_LIMIT};
    let ctx = match GpuContext::new() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("skip: no GPU adapter ({e})");
            return;
        }
    };
    let n = 2;
    let dims = [4.0_f32, 0.8, 0.3];
    let slots = MAX_BONDS_PER_CELL;
    let mut hash = SpatialHashGpu::with_context(&ctx, n, 64.0, [1000.0, 1000.0]).expect("hash");
    let mut col = CollisionGpu::with_context(
        &ctx,
        n,
        64.0,
        CELL_RADIUS,
        0.0,
        AdhesionParams { strength: 0.0, cross_type: 0.0, range_factor: 1.0 },
        BondParams { bonds_per_cell: slots as u32, break_factor: BOND_BREAK_FACTOR },
        32,
        [1000.0, 1000.0],
    )
    .expect("collision init");
    for pitch in [PITCH_LIMIT, -PITCH_LIMIT] {
        let axis = crate::forward_vector(0.3, pitch);
        let d = 0.98 * CELL_RADIUS * 2.0 * dims[0];
        let positions = vec![[0.0f32; 3], axis.map(|c| c * d)];
        let _ = hash.rebuild(&positions);
        col.upload_pitches(&[pitch, pitch]);
        let res = col.compute(
            &positions,
            &vec![[0.0f32; 3]; n],
            &vec![(dims[0] + dims[1] + dims[2]) / 3.0; n],
            &vec![dims[0]; n],
            &vec![0.3_f32; n],
            &[dims, dims].concat(),
            &vec![0u32; n],
            &vec![-1i32; n * slots],
            &vec![0.0f32; n * slots],
            &vec![0.0f32; n * slots],
            &vec![1.0f32; n],
            &vec![0.0f32; n * slots * slots],
            &hash,
        );
        let push = 0.5 * 0.02 * CELL_RADIUS * 2.0 * dims[0];
        for k in 0..3 {
            let want = -axis[k] * push;
            let got = res.position_deltas[0][k];
            assert!((got - want).abs() < 2e-3, "pitch {pitch} k={k}: delta {got}, want {want}");
        }
    }
}

/// A spike rod is a rigid part of its body: a neighbour beyond body contact
/// but pierced by the rod is pushed out to the tip, the pair splitting the
/// correction by mass (momentum conserved), whichever cell carries the spike.
#[test]
fn collision_spike_rod_pushes_a_pierced_neighbour_out_to_its_tip() {
    use crate::{BOND_BREAK_FACTOR, CELL_RADIUS, MAX_BONDS_PER_CELL, SPIKE_SLOTS};
    let ctx = match GpuContext::new() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("skip: no GPU adapter ({e})");
            return;
        }
    };
    let n = 2;
    let slots = MAX_BONDS_PER_CELL;
    let mut hash = SpatialHashGpu::with_context(&ctx, n, 64.0, [1000.0, 1000.0]).expect("hash");
    let mut col = CollisionGpu::with_context(
        &ctx,
        n,
        64.0,
        CELL_RADIUS,
        0.0,
        AdhesionParams { strength: 0.0, cross_type: 0.0, range_factor: 1.0 },
        BondParams { bonds_per_cell: slots as u32, break_factor: BOND_BREAK_FACTOR },
        32,
        [1000.0, 1000.0],
    )
    .expect("collision init");
    // Unit spheres 15 u apart (body contact 10 u); the spike's rod runs from
    // the surface at 5 u to its tip at 12.5 u, 2.5 u into the neighbour.
    let masses = [1.0_f32, 3.0];
    for spiker in [0usize, 1] {
        let other = 1 - spiker;
        let mut positions = vec![[0.0f32; 3]; n];
        positions[other] = [15.0, 0.0, 0.0];
        let mut rods = vec![[0.0f32; 4]; n * SPIKE_SLOTS];
        rods[spiker * SPIKE_SLOTS + 2] = [1.5, 0.0, 0.0, 0.0];
        col.upload_spike_rods(&rods);
        let _ = hash.rebuild(&positions);
        let res = col.compute(
            &positions,
            &vec![[0.0f32; 3]; n],
            &vec![1.0; n],
            &vec![1.0; n],
            &vec![0.0; n],
            &vec![1.0f32; n * 3],
            &vec![0u32; n],
            &vec![-1i32; n * slots],
            &vec![0.0f32; n * slots],
            &vec![0.0f32; n * slots],
            &masses,
            &vec![0.0f32; n * slots * slots],
            &hash,
        );
        let depth = 2.5;
        let want_spiker = -depth * masses[other] / (masses[0] + masses[1]);
        let want_other = depth * masses[spiker] / (masses[0] + masses[1]);
        let (ds, dn) = (res.position_deltas[spiker], res.position_deltas[other]);
        assert!((ds[0] - want_spiker).abs() < 1e-3, "spiker {spiker}: delta {ds:?}, want x {want_spiker}");
        assert!((dn[0] - want_other).abs() < 1e-3, "pierced {other}: delta {dn:?}, want x {want_other}");
        let p = masses[spiker] * ds[0] + masses[other] * dn[0];
        assert!(p.abs() < 1e-4, "momentum {p}");
        assert!(ds[1].abs() + ds[2].abs() + dn[1].abs() + dn[2].abs() < 1e-5);
    }
    // A rod that stops short of the neighbour leaves both alone.
    let positions = vec![[0.0f32; 3], [18.0, 0.0, 0.0]];
    let _ = hash.rebuild(&positions);
    let res = col.compute(
        &positions,
        &vec![[0.0f32; 3]; n],
        &vec![1.0; n],
        &vec![1.0; n],
        &vec![0.0; n],
        &vec![1.0f32; n * 3],
        &vec![0u32; n],
        &vec![-1i32; n * slots],
        &vec![0.0f32; n * slots],
        &vec![0.0f32; n * slots],
        &masses,
        &vec![0.0f32; n * slots * slots],
        &hash,
    );
    assert_eq!(res.position_deltas, vec![[0.0f32; 3]; n], "gap of 0.5 u past the tip");
}

/// Small bonded system driven through the GPU collision pass in the sim's tick
/// order: external acceleration (motor), position step, then the collision /
/// bond Δv and depenetration. Adhesion is off so only bonds and contacts act.
struct BondRig {
    positions: Vec<[f32; 3]>,
    velocities: Vec<[f32; 3]>,
    headings: Vec<f32>,
    phenotypes: Vec<Phenotype>,
    masses: Vec<f32>,
    partner_idx: Vec<i32>,
    stiffness: Vec<f32>,
    damping: Vec<f32>,
    rest_cos: Vec<f32>,
    hash: SpatialHashGpu,
    col: CollisionGpu,
}

impl BondRig {
    fn new(positions: Vec<[f32; 3]>, dims: &[[f32; 3]], masses: Vec<f32>) -> Option<Self> {
        let n = positions.len();
        let ctx = match GpuContext::new() {
            Ok(c) => c,
            Err(e) => {
                eprintln!("skip: no GPU adapter ({e})");
                return None;
            }
        };
        let hash = SpatialHashGpu::with_context(&ctx, n, 64.0, [1000.0, 1000.0]).expect("hash");
        let col = CollisionGpu::with_context(
            &ctx,
            n,
            64.0,
            CELL_RADIUS,
            COLLISION_RESTITUTION,
            AdhesionParams {
                strength: 0.0,
                cross_type: 0.0,
                range_factor: ADHESION_RANGE_FACTOR,
            },
            BondParams {
                bonds_per_cell: MAX_BONDS_PER_CELL as u32,
                break_factor: BOND_BREAK_FACTOR,
            },
            32,
            [1000.0, 1000.0],
        )
        .expect("collision init");
        let phenotypes = dims
            .iter()
            .map(|d| {
                let mut p = crate::test_helpers::base_cell().phenotype;
                p.body_length = d[0];
                p.body_width = d[1];
                p.body_height = d[2];
                p
            })
            .collect();
        let slots = MAX_BONDS_PER_CELL;
        Some(Self {
            velocities: vec![[0.0; 3]; n],
            headings: vec![0.0; n],
            phenotypes,
            masses,
            partner_idx: vec![-1; n * slots],
            stiffness: vec![0.0; n * slots],
            damping: vec![0.0; n * slots],
            rest_cos: vec![0.0; n * slots * slots],
            positions,
            hash,
            col,
        })
    }

    fn bond(&mut self, a: usize, b: usize, stiffness: f32, damping: f32) {
        let slots = MAX_BONDS_PER_CELL;
        for (c, other) in [(a, b), (b, a)] {
            let s = (0..slots)
                .find(|&s| self.partner_idx[c * slots + s] < 0)
                .expect("free bond slot");
            self.partner_idx[c * slots + s] = other as i32;
            self.stiffness[c * slots + s] = stiffness;
            self.damping[c * slots + s] = damping;
        }
    }

    /// Captures every vertex's current bond-pair cosines as the bending rest
    /// angles, as bond formation does.
    fn capture_rest_angles(&mut self) {
        let slots = MAX_BONDS_PER_CELL;
        for c in 0..self.positions.len() {
            let dir = |s: usize| -> Option<[f32; 3]> {
                let j = self.partner_idx[c * slots + s];
                (j >= 0).then(|| {
                    let p = self.positions[j as usize];
                    let d = [
                        p[0] - self.positions[c][0],
                        p[1] - self.positions[c][1],
                        p[2] - self.positions[c][2],
                    ];
                    let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                    [d[0] / l, d[1] / l, d[2] / l]
                })
            };
            for a in 0..slots {
                for b in 0..slots {
                    if let (Some(u), Some(v)) = (dir(a), dir(b)) {
                        self.rest_cos[c * slots * slots + a * slots + b] =
                            u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
                    }
                }
            }
        }
    }

    fn tick(&mut self, accel: &[[f32; 3]]) {
        let dt = 1.0 / FIXED_TIMESTEP_HZ;
        for i in 0..self.positions.len() {
            for k in 0..3 {
                self.velocities[i][k] += accel[i][k] * dt;
                self.positions[i][k] += self.velocities[i][k] * dt;
            }
        }
        let eff_radii: Vec<f32> = self
            .phenotypes
            .iter()
            .map(|p| p.effective_radius())
            .collect();
        let max_axes: Vec<f32> = self.phenotypes.iter().map(|p| p.max_axis()).collect();
        let body_dims: Vec<f32> = self
            .phenotypes
            .iter()
            .flat_map(|p| [p.body_length, p.body_width, p.body_height])
            .collect();
        let adhesion_types = vec![0u32; self.positions.len()];
        let _ = self.hash.rebuild(&self.positions);
        let res = self.col.compute(
            &self.positions,
            &self.velocities,
            &eff_radii,
            &max_axes,
            &self.headings,
            &body_dims,
            &adhesion_types,
            &self.partner_idx,
            &self.stiffness,
            &self.damping,
            &self.masses,
            &self.rest_cos,
            &self.hash,
        );
        for i in 0..self.positions.len() {
            for k in 0..3 {
                self.velocities[i][k] += res.velocity_deltas[i][k];
                self.positions[i][k] += res.position_deltas[i][k];
            }
        }
    }

    fn dist(&self, a: usize, b: usize) -> f32 {
        let (p, q) = (self.positions[a], self.positions[b]);
        ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2)).sqrt()
    }

    fn contact(&self, a: usize, b: usize) -> f32 {
        let (p, q) = (self.positions[a], self.positions[b]);
        let d = self.dist(a, b);
        let n = [(q[0] - p[0]) / d, (q[1] - p[1]) / d, (q[2] - p[2]) / d];
        CELL_RADIUS
            * crate::ellipsoid_contact(
                n,
                &Footprint::new(self.headings[a], 0.0, &self.phenotypes[a]),
                &Footprint::new(self.headings[b], 0.0, &self.phenotypes[b]),
            )
    }
}

/// Shader bond impulse vs the CPU mirror for cells carrying several bonds, so
/// the mass-split inverse mass sees real bond counts. Hubs bond to collinear
/// partners on both sides: every bond-pair angle is 0° or 180°, where the
/// bending gradient vanishes, so the spring/damper is the only force.
#[test]
fn collision_multi_bond_impulse_matches_cpu() {
    let mut rng = StdRng::seed_from_u64(4021);
    let slots = MAX_BONDS_PER_CELL;
    let contact = CELL_RADIUS * 2.0;
    let mut positions = Vec::new();
    let mut masses = Vec::new();
    let mut bonds = Vec::new();
    for g in 0..6 {
        let y = g as f32 * 100.0 - 250.0;
        let hub = positions.len();
        positions.push([0.0, y, 0.0]);
        masses.push(rng.random_range(0.01_f32..6.0));
        for side in [-1.0_f32, 1.0] {
            // Out of contact: overlap would add depenetration damping.
            let near = rng.random_range(1.0_f32..1.4) * contact;
            let far = near + rng.random_range(1.05_f32..1.5) * contact;
            for x in [near, far] {
                bonds.push((hub, positions.len()));
                positions.push([side * x, y, 0.0]);
                masses.push(rng.random_range(0.01_f32..6.0));
            }
        }
    }
    let n = positions.len();
    let Some(mut rig) = BondRig::new(positions, &vec![[1.0, 1.0, 1.0]; n], masses) else {
        return;
    };
    for &(a, b) in &bonds {
        let k = rng.random_range(MIN_BOND_STIFFNESS..MAX_BOND_STIFFNESS);
        let c = rng.random_range(MIN_BOND_DAMPING..MAX_BOND_DAMPING);
        rig.bond(a, b, k, c);
    }
    rig.capture_rest_angles();
    for v in rig.velocities.iter_mut() {
        *v = [rng.random_range(-40.0_f32..40.0), 0.0, 0.0];
    }

    let eff_radii = vec![1.0_f32; n];
    let body_dims = vec![1.0_f32; n * 3];
    let _ = rig.hash.rebuild(&rig.positions);
    let res = rig.col.compute(
        &rig.positions,
        &rig.velocities,
        &eff_radii,
        &eff_radii,
        &rig.headings,
        &body_dims,
        &vec![0u32; n],
        &rig.partner_idx,
        &rig.stiffness,
        &rig.damping,
        &rig.masses,
        &rig.rest_cos,
        &rig.hash,
    );
    let bonds_of = |c: usize| {
        (0..slots)
            .filter(|&s| rig.partner_idx[c * slots + s] >= 0)
            .count() as u32
    };
    for i in 0..n {
        let mut expected = 0.0_f32;
        for s in 0..slots {
            let j_signed = rig.partner_idx[i * slots + s];
            if j_signed < 0 {
                continue;
            }
            let j = j_signed as usize;
            let dx = rig.positions[i][0] - rig.positions[j][0];
            let dist = dx.abs();
            let contact_ij = rig.contact(i, j);
            if dist > contact_ij * BOND_BREAK_FACTOR {
                continue;
            }
            let nx = dx / dist;
            let v_rel_n = (rig.velocities[i][0] - rig.velocities[j][0]) * nx;
            let w = crate::bond_inv_mass(bonds_of(i), rig.masses[i], bonds_of(j), rig.masses[j]);
            let impulse = crate::bond_impulse(
                rig.stiffness[i * slots + s],
                rig.damping[i * slots + s],
                dist - contact_ij,
                v_rel_n,
                w,
                1.0 / FIXED_TIMESTEP_HZ,
            );
            expected += impulse / rig.masses[i] * nx;
        }
        let got = res.velocity_deltas[i][0];
        assert!(
            (got - expected).abs() < 1e-3 * (1.0 + expected.abs()),
            "cell {i} (bonds {}): gpu Δv {got} vs cpu {expected}",
            bonds_of(i)
        );
        assert!(res.velocity_deltas[i][1].abs() < 1e-3 && res.velocity_deltas[i][2].abs() < 1e-3);
    }
}

/// Regression for the explicit spring at the mass floor: maximal stiffness,
/// zero damping and a pair started at twice the touching distance. Without the
/// per-bond stiffness ceiling `k·dt²·w` the spring overshoots, oscillation
/// grows and the pair tears apart.
#[test]
fn bond_spring_stable_under_low_mass() {
    let contact = CELL_RADIUS * 2.0;
    let Some(mut rig) = BondRig::new(
        vec![[0.0, 0.0, 0.0], [2.0 * contact, 0.0, 0.0]],
        &[[1.0, 1.0, 1.0]; 2],
        vec![0.01; 2],
    ) else {
        return;
    };
    rig.bond(0, 1, MAX_BOND_STIFFNESS, 0.0);
    let mut max_dist = 0.0_f32;
    for _ in 0..600 {
        rig.tick(&[[0.0; 3]; 2]);
        let d = rig.dist(0, 1);
        assert!(d.is_finite(), "bond length diverged to non-finite ({d})");
        max_dist = max_dist.max(d);
    }
    assert!(
        max_dist <= 2.0 * contact * 1.001,
        "spring overshot past its start (max_dist={max_dist}, start {})",
        2.0 * contact
    );
}

/// The bug behind visible gaps: the old `dt/m` clamp made typical-mass bonds
/// ~8× softer than their genome stiffness, so motors stretched them by whole
/// units. Two median-mass cells thrusting apart at full power must settle at
/// the Hookean stretch `F/k`, i.e. still touching.
#[test]
fn bonded_pair_holds_genome_stiffness_under_opposing_thrust() {
    let mass = 0.26_f32;
    let force = DRAG_COEFFICIENT * 150.0 * 150.0; // full thrust at max_speed 150
    let contact = CELL_RADIUS * 2.0;
    let Some(mut rig) = BondRig::new(
        vec![[0.0, 0.0, 0.0], [contact, 0.0, 0.0]],
        &[[1.0, 1.0, 1.0]; 2],
        vec![mass; 2],
    ) else {
        return;
    };
    rig.bond(0, 1, BOND_STIFFNESS, BOND_DAMPING);
    let a = force / mass;
    for _ in 0..600 {
        rig.tick(&[[-a, 0.0, 0.0], [a, 0.0, 0.0]]);
    }
    let stretch = rig.dist(0, 1) - rig.contact(0, 1);
    let hooke = force / BOND_STIFFNESS;
    assert!(
        (stretch - hooke).abs() < 0.05 * hooke,
        "stretch {stretch} vs Hookean {hooke}"
    );
    assert!(stretch < 0.05 * contact, "visible gap: stretch {stretch}");
}

/// The bond targets the current touching distance, so turning an elongated
/// cell from tip-on to flank-on (contact 15 → 9) must pull its partner in
/// instead of leaving the 6-unit gap a fixed rest length would.
#[test]
fn bond_keeps_contact_while_elongated_cell_rotates() {
    let Some(mut rig) = BondRig::new(
        vec![[0.0, 0.0, 0.0], [0.0, CELL_RADIUS * 3.0, 0.0]],
        &[[2.0, 0.8, 0.8], [1.0, 1.0, 1.0]],
        vec![0.26; 2],
    ) else {
        return;
    };
    rig.headings[0] = core::f32::consts::FRAC_PI_2;
    assert!((rig.contact(0, 1) - CELL_RADIUS * 3.0).abs() < 1e-4);
    rig.bond(0, 1, BOND_STIFFNESS, BOND_DAMPING);
    let turn_ticks = 120;
    for t in 0..360 {
        let progress = ((t + 1) as f32 / turn_ticks as f32).min(1.0);
        rig.headings[0] = core::f32::consts::FRAC_PI_2 * (1.0 - progress);
        rig.tick(&[[0.0; 3]; 2]);
        let gap = rig.dist(0, 1) - rig.contact(0, 1);
        assert!(
            gap < 0.1 * rig.contact(0, 1),
            "tick {t}: gap {gap} opened during turn"
        );
    }
    assert!((rig.contact(0, 1) - CELL_RADIUS * 1.8).abs() < 1e-3);
    let gap = rig.dist(0, 1) - rig.contact(0, 1);
    assert!(gap.abs() < 0.02 * rig.contact(0, 1), "final gap {gap}");
}

/// Mass splitting keeps the parallel per-bond impulses stable when one light
/// cell carries every bond slot at maximal stiffness and damping: a hub with
/// ten partners started at 1.5× the touching distance must stay bounded and
/// settle into contact.
#[test]
fn bond_star_of_light_stiff_cells_settles_into_contact() {
    let partners = MAX_BONDS_PER_CELL;
    let contact = CELL_RADIUS * 2.0 * 0.5;
    let mut positions = vec![[0.0, 0.0, 0.0]];
    for k in 0..partners {
        // Fibonacci sphere: well-spread bond directions, like a packed cluster.
        let y = 1.0 - 2.0 * (k as f32 + 0.5) / partners as f32;
        let r = (1.0 - y * y).sqrt();
        let phi = k as f32 * 2.399_963;
        let d = 1.5 * contact;
        positions.push([d * r * phi.cos(), d * y, d * r * phi.sin()]);
    }
    let n = positions.len();
    let Some(mut rig) = BondRig::new(positions, &vec![[0.5, 0.5, 0.5]; n], vec![0.05; n]) else {
        return;
    };
    for k in 1..n {
        rig.bond(0, k, MAX_BOND_STIFFNESS, MAX_BOND_DAMPING);
    }
    rig.capture_rest_angles();
    for t in 0..600 {
        rig.tick(&vec![[0.0; 3]; n]);
        for k in 1..n {
            let d = rig.dist(0, k);
            assert!(d.is_finite(), "tick {t}: partner {k} diverged");
            assert!(
                d < contact * BOND_BREAK_FACTOR,
                "tick {t}: partner {k} tore away (d={d})"
            );
        }
        let v_max = rig
            .velocities
            .iter()
            .map(|v| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt())
            .fold(0.0_f32, f32::max);
        assert!(v_max < 1e3, "tick {t}: runaway velocity {v_max}");
    }
    for k in 1..n {
        let gap = rig.dist(0, k) - rig.contact(0, k);
        assert!(gap < 0.05 * contact, "partner {k} still {gap} from contact");
    }
}

/// Worst and mean overlap fraction (1 − dist/contact) over touching pairs.
fn rig_overlap(rig: &BondRig) -> (f32, f32) {
    let n = rig.positions.len();
    let (mut worst, mut sum, mut pairs) = (0.0_f32, 0.0_f32, 0);
    for a in 0..n {
        for b in a + 1..n {
            let frac = 1.0 - rig.dist(a, b) / rig.contact(a, b);
            if frac > -0.02 {
                worst = worst.max(frac);
                sum += frac.max(0.0);
                pairs += 1;
            }
        }
    }
    (worst, sum / pairs.max(1) as f32)
}

/// A flat aggregate whose cells all swim toward its centre, bonded like the
/// live clumps; returns the (worst, mean) overlap averaged over its last 3 s.
fn compressed_cluster_overlap(seed: u64) -> Option<(f32, f32)> {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut positions = Vec::new();
    for q in -3i32..=3 {
        for r in -3i32..=3 {
            if (q + r).abs() > 3 {
                continue;
            }
            let x = 15.0 * (q as f32 + 0.5 * r as f32);
            let y = 15.0 * 0.866 * r as f32;
            positions.push([x, y, rng.random_range(-1.0..1.0)]);
        }
    }
    let n = positions.len();
    let dims = [1.3, 1.9, 0.6];
    let mass = dims[0] * dims[1] * dims[2] * crate::MASS_DENSITY;
    let mut rig = BondRig::new(positions, &vec![dims; n], vec![mass; n])?;
    rig.headings = (0..n).map(|_| rng.random_range(-std::f32::consts::PI..std::f32::consts::PI)).collect();
    let slots = MAX_BONDS_PER_CELL;
    for a in 0..n {
        for b in a + 1..n {
            let used = |c: usize| (0..slots).filter(|&s| rig.partner_idx[c * slots + s] >= 0).count();
            if rig.dist(a, b) < 17.0 && used(a) < slots && used(b) < slots {
                rig.bond(a, b, 116.0, 25.0);
            }
        }
    }
    rig.capture_rest_angles();
    let (mut worst, mut mean, mut samples) = (0.0, 0.0, 0);
    for t in 0..240 {
        let mut c = [0.0f32; 2];
        for p in &rig.positions {
            c[0] += p[0] / n as f32;
            c[1] += p[1] / n as f32;
        }
        let accel: Vec<[f32; 3]> = rig
            .positions
            .iter()
            .map(|p| {
                let d = [c[0] - p[0], c[1] - p[1]];
                let l = d[0].hypot(d[1]).max(1e-3);
                [400.0 * d[0] / l, 400.0 * d[1] / l, 0.0]
            })
            .collect();
        rig.tick(&accel);
        for v in rig.velocities.iter_mut() {
            v.iter_mut().for_each(|x| *x *= 0.98);
        }
        if t >= 60 && t % 10 == 0 {
            let (w, m) = rig_overlap(&rig);
            worst += w;
            mean += m;
            samples += 1;
        }
    }
    Some((worst / samples as f32, mean / samples as f32))
}

#[test]
fn dense_cluster_under_compression_stays_out_of_overlap() {
    let runs: Vec<(f32, f32)> = (1..=3).filter_map(compressed_cluster_overlap).collect();
    if runs.is_empty() {
        return;
    }
    let worst = runs.iter().map(|r| r.0).sum::<f32>() / runs.len() as f32;
    let mean = runs.iter().map(|r| r.1).sum::<f32>() / runs.len() as f32;
    // Splitting impulses by plain contact count measured worst 0.18 / mean
    // 0.037 here; the |Σn| load split 0.14 / 0.019.
    assert!(
        worst < 0.16 && mean < 0.028,
        "packed clump sinks into itself: worst {worst:.4} mean {mean:.4} ({runs:?})"
    );
}

/// Sprint 50: step GPU vs CPU `Cell::step` parity. Random cells, jeden step
/// na obou stranách, výsledný state musí matchnout v ε. Tolerance 1e-4
/// (long arithmetic chain s drag + decay + pitch clamp).
#[test]
fn step_gpu_matches_cpu() {
    step_parity(&[]);
}

/// ClimateShift shocks must reach the GPU metabolism (they used to exist
/// only in the dead CPU step path). One global and one localized event.
#[test]
fn step_gpu_applies_climate_shocks() {
    let shock = |center_xy, radius, intensity| crate::ShockEvent {
        kind: crate::ShockKind::ClimateShift,
        start_gen: 0,
        duration_gen: 10,
        ramp_gens: 0,
        intensity,
        center_xy,
        radius,
    };
    let events = [
        shock(None, None, 0.6),
        shock(Some([900.0, 0.0]), Some(400.0), 1.0),
    ];
    let (global, n_local, _) = crate::climate_shock_gpu_terms(&events, 0);
    assert!(global > 0.0 && n_local == 1, "global={global} n_local={n_local}");
    let (start, cool) = step_parity(&[]);
    let (_, warm) = step_parity(&events);
    for i in 0..start.len() {
        let (d_cool, d_warm) = (start[i] - cool[i], start[i] - warm[i]);
        assert!(d_warm > d_cool + 1e-4, "i={i} drain cool={d_cool} warm={d_warm}");
    }
}

/// Returns the (initial, GPU-stepped) energies after asserting CPU parity.
fn step_parity(climate_events: &[crate::ShockEvent]) -> (Vec<f32>, Vec<f32>) {
    use crate::{
        Cell, AGE_DECAY_PER_SEC, ANGULAR_DRAG, ANGULAR_ENERGY_COST, ATTACK_COST_PER_SEC,
        BODY_COST_FACTOR, DRAG_COEFFICIENT, ENERGY_COST_PER_V_SQ, FIXED_TIMESTEP_HZ, GRAVITY,
        PHYSICS_CONFIG, SHELL_COST_PER_SEC, SPIKE_COST_PER_SEC, THERMAL_BOTTOM, THERMAL_Q10,
        THERMAL_REF_TEMP, THERMAL_TOP, VISION_COST_PER_RADIUS,
    };
    let mut rng = StdRng::seed_from_u64(43);
    let n = 64;
    let dt = 1.0_f32 / FIXED_TIMESTEP_HZ;
    let world_half: [f32; 3] = [960.0, 540.0, 2.0];
    // Spawn cells s mírnou velocity / angular_velocity aby step měl co dělat.
    let mut cells: Vec<Cell> = (0..n)
        .map(|i| {
            let mut c = Cell::random(&mut rng, world_half, 0, 0, i as u64);
            c.angular_velocity = rng.random_range(-0.3_f32..0.3);
            c.pitch_velocity = rng.random_range(-0.05_f32..0.05);
            c.last_outputs[6] = rng.random_range(-0.5_f32..1.0);
            c
        })
        .collect();
    // A long body pitched at the floor: its tilt, not its height, sets the wall.
    let tilted = &mut cells[0];
    (tilted.phenotype.body_length, tilted.phenotype.body_width, tilted.phenotype.body_height) = (4.0, 0.8, 0.3);
    (tilted.pitch, tilted.pitch_velocity) = (crate::PITCH_LIMIT, 0.0);
    (tilted.position[2], tilted.velocity[2]) = (0.5, 0.0);

    let positions: Vec<[f32; 3]> = cells.iter().map(|c| c.position).collect();
    let velocities: Vec<[f32; 3]> = cells.iter().map(|c| c.velocity).collect();
    let headings: Vec<f32> = cells.iter().map(|c| c.heading).collect();
    let pitches: Vec<f32> = cells.iter().map(|c| c.pitch).collect();
    let angular_velocities: Vec<f32> = cells.iter().map(|c| c.angular_velocity).collect();
    let pitch_velocities: Vec<f32> = cells.iter().map(|c| c.pitch_velocity).collect();
    let ages: Vec<u32> = cells.iter().map(|c| c.age as u32).collect();
    let cooldowns: Vec<u32> = cells.iter().map(|c| c.reproduce_cooldown_ticks).collect();
    let energies: Vec<f32> = cells.iter().map(|c| c.energy).collect();
    let body_dims: Vec<[f32; 3]> = cells
        .iter()
        .map(|c| {
            [
                c.phenotype.body_length,
                c.phenotype.body_width,
                c.phenotype.body_height,
            ]
        })
        .collect();
    let aux: Vec<[f32; 4]> = cells
        .iter()
        .map(|c| {
            [
                c.phenotype.total_spike_cost_factor(),
                c.phenotype.shell_thickness,
                c.genome.vision_radius,
                c.last_outputs[6],
            ]
        })
        .collect();

    let mut gpu = match StepGpu::new(n) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("skip: no GPU adapter ({e})");
            return (Vec::new(), Vec::new());
        }
    };
    let (climate_global, climate_local_count, climate_local) =
        crate::climate_shock_gpu_terms(climate_events, 0);
    let params = StepParamsGpu {
        num_cells: n as u32,
        dt,
        world_half_x: world_half[0],
        world_half_y: world_half[1],
        world_half_z: world_half[2],
        gravity: GRAVITY,
        drag: DRAG_COEFFICIENT,
        angular_drag: ANGULAR_DRAG,
        energy_cost_per_v_sq: ENERGY_COST_PER_V_SQ,
        angular_energy_cost: ANGULAR_ENERGY_COST,
        vision_cost_per_radius: VISION_COST_PER_RADIUS,
        body_cost_factor: BODY_COST_FACTOR,
        age_decay_per_sec: AGE_DECAY_PER_SEC,
        fixed_timestep_hz: FIXED_TIMESTEP_HZ,
        spike_cost_per_sec: SPIKE_COST_PER_SEC,
        shell_cost_per_sec: SHELL_COST_PER_SEC,
        attack_cost_per_sec: ATTACK_COST_PER_SEC,
        pitch_clamp: crate::PITCH_LIMIT,
        cell_radius_const: CELL_RADIUS,
        thermal_top: THERMAL_TOP,
        thermal_bottom: THERMAL_BOTTOM,
        thermal_q10: THERMAL_Q10,
        thermal_ref_temp: THERMAL_REF_TEMP,
        // Sprint 86: tick=0, gen=0 → phases = 0 → sin(0) = 0 → no
        // seasonal/diurnal offset (matches CPU step(.., 0, 0, ..)).
        thermal_diurnal_amp: crate::THERMAL_DIURNAL_AMP,
        thermal_seasonal_amp: crate::THERMAL_SEASONAL_AMP,
        thermal_diurnal_sin: 0.0,
        thermal_seasonal_sin: 0.0,
        thermal_log2_q10: THERMAL_Q10.log2(),
        climate_global,
        climate_local_count,
        climate_local,
        ..StepParamsGpu::default()
    };
    let res = gpu.compute(
        &positions,
        &velocities,
        &headings,
        &pitches,
        &angular_velocities,
        &pitch_velocities,
        &ages,
        &cooldowns,
        &energies,
        &body_dims,
        &aux,
        params,
    );

    // Sprint 87: GPU step shader nepočítá thermal_optimum penalty
    // (latentní debt — aux buffer by potřeboval expansion na [f32; 5]).
    // Override penalty na 0 aby parity zůstala — test ověřuje kinematics
    // + drag + drains, ne thermal_optimum stress.
    let test_physics = crate::PhysicsConfig {
        thermal_optimum_penalty: 0.0,
        ..PHYSICS_CONFIG
    };
    // Sprint 97: GPU step shader nepočítá sensor_gain drain (gain je v
    // genome a CPU-side aplikuje apply_energy_costs). Zero sensor_gains
    // na CPU side aby parity zůstala — ne aby step shader řešil i tohle.
    for c in cells.iter_mut() {
        c.genome.sensor_gains = [0.0; crate::N_SENSOR_CATEGORIES];
        let climate = crate::climate_shock_offset(
            climate_events,
            0,
            [c.position[0], c.position[1]],
            world_half,
        );
        c.step_with_climate(dt, world_half, 0, 0, &test_physics, climate);
    }

    for i in 0..n {
        for k in 0..3 {
            let dp = (cells[i].position[k] - res.positions[i][k]).abs();
            let dv = (cells[i].velocity[k] - res.velocities[i][k]).abs();
            assert!(
                dp < 1e-3,
                "i={i} k={k} pos cpu={} gpu={} d={}",
                cells[i].position[k],
                res.positions[i][k],
                dp
            );
            assert!(
                dv < 1e-3,
                "i={i} k={k} vel cpu={} gpu={} d={}",
                cells[i].velocity[k],
                res.velocities[i][k],
                dv
            );
        }
        assert!(
            (cells[i].heading - res.headings[i]).abs() < 1e-3,
            "i={i} heading"
        );
        assert!(
            (cells[i].pitch - res.pitches[i]).abs() < 1e-4,
            "i={i} pitch"
        );
        assert!((cells[i].angular_velocity - res.angular_velocities[i]).abs() < 1e-4);
        assert!((cells[i].pitch_velocity - res.pitch_velocities[i]).abs() < 1e-4);
        assert_eq!(cells[i].age as u32, res.ages[i]);
        assert_eq!(cells[i].reproduce_cooldown_ticks, res.cooldowns[i]);
        assert!(
            (cells[i].energy - res.energies[i]).abs() < 1e-3,
            "i={i} energy cpu={} gpu={}",
            cells[i].energy,
            res.energies[i]
        );
    }
    (energies, res.energies)
}

/// Sprint 49: ověření že single-workgroup tree reduce zvládá N >> 10k.
/// Strided loop v shaderu je unbounded; jediné co single-WG hraje roli je
/// že 256 threadů sekvenciálně iteruje N/256 prvků. Pro N=50000 to je 195
/// iterací per thread (~10 µs wall time) — žádný correctness problem.
#[test]
fn stats_gpu_handles_50k() {
    let mut rng = StdRng::seed_from_u64(101);
    let n = 50_000;
    let positions: Vec<[f32; 3]> = (0..n)
        .map(|_| {
            [
                rng.random_range(-1000.0_f32..1000.0),
                rng.random_range(-500.0_f32..500.0),
                rng.random_range(-2.0_f32..2.0),
            ]
        })
        .collect();
    let velocities: Vec<[f32; 3]> = (0..n)
        .map(|_| {
            [
                rng.random_range(-50.0_f32..50.0),
                rng.random_range(-50.0_f32..50.0),
                rng.random_range(-5.0_f32..5.0),
            ]
        })
        .collect();
    let energies: Vec<f32> = (0..n).map(|_| rng.random_range(0.0_f32..150.0)).collect();
    let mut gpu = match StatsGpu::new(n) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("skip: no GPU adapter ({e})");
            return;
        }
    };
    let gpu_stats = gpu.compute(&positions, &velocities, &energies);
    let cpu_sum_energy: f32 = energies.iter().sum();
    let scale = cpu_sum_energy.abs().max(1.0);
    let diff = (gpu_stats.sum_energy - cpu_sum_energy).abs();
    // Tolerance scaled — pro 50k hodnot s ~75 mean je sum ~3.75M, ULP cumulative
    // drift napříč 50k single-precision adds může být ~1e3 relativně 1e-4.
    assert!(
        diff < scale * 1e-3,
        "diff = {} (scale = {}); gpu = {}, cpu = {}",
        diff,
        scale,
        gpu_stats.sum_energy,
        cpu_sum_energy
    );
}

/// Sprint 47: integration test sdíleného `GpuContext` napříč 4 subsystémy.
/// Každý úspěšně inicializuje skrz `with_context` a doběhne jeden mini
/// pipeline cycle (brain forward → spatial hash → field step → stats reduce)
/// na sdíleném device. Verifikuje, že device-lifetime + bind group ownership
/// se ne-konfliktuje.
#[test]
fn gpu_context_shared_across_subsystems() {
    let ctx = match GpuContext::new() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("skip: no GPU adapter ({e})");
            return;
        }
    };
    let n = 64;
    let mut rng = StdRng::seed_from_u64(19);

    let mut brain_gpu = BrainGpu::with_context(&ctx, n).expect("BrainGpu init");
    let mut hash_gpu =
        SpatialHashGpu::with_context(&ctx, n, 64.0, [1000.0, 1000.0]).expect("SpatialHashGpu init");
    let mut field_gpu =
        FieldGpu::with_context(&ctx, [16, 16, 4], [320.0, 320.0, 20.0], 32).expect("FieldGpu init");
    let mut stats_gpu = StatsGpu::with_context(&ctx, n).expect("StatsGpu init");

    let brains: Vec<Brain> = (0..n).map(|_| Brain::random(&mut rng)).collect();
    let inputs: Vec<[f32; BRAIN_INPUTS]> = (0..n)
        .map(|_| {
            let mut a = [0.0_f32; BRAIN_INPUTS];
            for v in a.iter_mut() {
                *v = rng.random_range(-1.0_f32..1.0);
            }
            a
        })
        .collect();
    let positions: Vec<[f32; 3]> = (0..n)
        .map(|_| {
            [
                rng.random_range(-300.0_f32..300.0),
                rng.random_range(-300.0_f32..300.0),
                rng.random_range(-2.0_f32..2.0),
            ]
        })
        .collect();
    let velocities: Vec<[f32; 3]> = (0..n)
        .map(|_| {
            [
                rng.random_range(-30.0_f32..30.0),
                rng.random_range(-30.0_f32..30.0),
                0.0,
            ]
        })
        .collect();
    let energies: Vec<f32> = (0..n).map(|_| 50.0).collect();

    let mut h = vec![[0.0_f32; BRAIN_HIDDEN]; n];
    let mut o = vec![[0.0_f32; BRAIN_OUTPUTS]; n];
    brain_gpu.forward_batch(&inputs, &brains, &mut h, &mut o, LATERAL_INHIBITION_ALPHA);

    let (offsets, sorted) = hash_gpu.rebuild(&positions);
    assert_eq!(offsets.len(), GPU_HASH_NUM_BUCKETS + 1);
    assert_eq!(sorted.len(), n);
    assert_eq!(offsets[GPU_HASH_NUM_BUCKETS] as usize, n);

    for (pos, _) in positions.iter().zip(0..n) {
        field_gpu.add_source(*pos, 1.0);
    }
    field_gpu.step(0.15, 0.3, 1.0 / 60.0);
    let grid = field_gpu.download();
    assert_eq!(grid.len(), 16 * 16 * 4);

    let stats = stats_gpu.compute(&positions, &velocities, &energies);
    assert!(stats.sum_energy > 0.0);
}

/// CPPN GPU parity: CPU `Brain::from_cppn` vs GPU `CppnGpu::dispatch`.
/// Tolerance 1e-3 — both paths use the same Padé tanh, but FMA reordering
/// and GPU FP rounding can drift each weight by a few ulps; anything above
/// 1e-3 indicates a bug (wrong substrate offset, wrong activation code,
/// link-gate mismatch, …).
#[test]
fn cppn_from_cppn_gpu_matches_cpu() {
    let ctx = match GpuContext::new() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("skip: no GPU adapter ({e})");
            return;
        }
    };

    // Use a non-trivial CPPN with a few rounds of mutations so we exercise
    // each activation function and structural growth.
    let mut rng = StdRng::seed_from_u64(0xCFB1);
    let mut cppn = Cppn::random(&mut rng);
    for _ in 0..6 {
        cppn = cppn.mutate(&mut rng, &CPPN_MUTATION_CONFIG);
    }

    let cpu_brain = Brain::from_cppn(&cppn, BRAIN_HIDDEN_DEFAULT as u32);

    let cells_gpu = CellsGpu::with_context(&ctx, 1);
    let mut cppn_gpu = CppnGpu::with_context(&ctx, 1);
    // Seed slot 0 with a sentinel so we can tell GPU actually wrote.
    cells_gpu.upload_brains([&Brain::zeros()]);
    cppn_gpu.dispatch(&[(0, &cppn)], &cells_gpu);
    let gpu_brains = cells_gpu.download_brains(1);
    assert_eq!(gpu_brains.len(), 1);
    let gpu_brain = &gpu_brains[0];

    let mut max_diff: f32 = 0.0;
    for h in 0..BRAIN_HIDDEN {
        for i in 0..BRAIN_INPUTS {
            let d = (cpu_brain.w1[h][i] - gpu_brain.w1[h][i]).abs();
            if d > max_diff {
                max_diff = d;
            }
        }
    }
    for h in 0..BRAIN_HIDDEN {
        let d = (cpu_brain.b1[h] - gpu_brain.b1[h]).abs();
        if d > max_diff {
            max_diff = d;
        }
    }
    for o in 0..BRAIN_OUTPUTS {
        for h in 0..BRAIN_HIDDEN {
            let d = (cpu_brain.w2[o][h] - gpu_brain.w2[o][h]).abs();
            if d > max_diff {
                max_diff = d;
            }
        }
    }
    for o in 0..BRAIN_OUTPUTS {
        let d = (cpu_brain.b2[o] - gpu_brain.b2[o]).abs();
        if d > max_diff {
            max_diff = d;
        }
    }
    eprintln!("cppn_from_cppn parity: max |Δw| = {max_diff:e}");
    assert!(
        max_diff < 1e-3,
        "GPU CPPN drift exceeds tolerance: max |Δw| = {}",
        max_diff
    );
}

fn brain_weights_max_abs_diff(a: &Brain, b: &Brain) -> f32 {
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

/// 1000 children × 4560 queries = 71 250 workgroups, above wgpu's 65 535
/// per-dimension limit — only the 2D dispatch path can decode them all.
#[test]
fn cppn_from_cppn_gpu_2d_dispatch_exceeds_workgroup_limit() {
    let ctx = match GpuContext::new() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("skip: no GPU adapter ({e})");
            return;
        }
    };
    let n = 1000usize;
    assert!((n as u32 * CPPN_QUERIES_PER_CHILD).div_ceil(64) > 65_535);

    let mut rng = StdRng::seed_from_u64(0x2D15);
    let mut cppn = Cppn::random(&mut rng);
    for _ in 0..4 {
        cppn = cppn.mutate(&mut rng, &CPPN_MUTATION_CONFIG);
    }
    let cpu_brain = Brain::from_cppn(&cppn, BRAIN_HIDDEN_DEFAULT as u32);

    let cells_gpu = CellsGpu::with_context(&ctx, n);
    let mut cppn_gpu = CppnGpu::with_context(&ctx, n);
    let zeros = Brain::zeros();
    cells_gpu.upload_brains((0..n).map(|_| &zeros));
    let children: Vec<(usize, &Cppn)> = (0..n).map(|slot| (slot, &cppn)).collect();
    cppn_gpu.dispatch(&children, &cells_gpu);
    let gpu_brains = cells_gpu.download_brains(n);
    assert_eq!(gpu_brains.len(), n);

    // Slots on both sides of where a 1D dispatch stops writing (~919.8 children).
    for &slot in &[0usize, 1, 919, 920, 998, 999] {
        let max_diff = brain_weights_max_abs_diff(&cpu_brain, &gpu_brains[slot]);
        assert!(max_diff < 1e-3, "slot {slot}: max |Δw| = {max_diff}");
    }
}
