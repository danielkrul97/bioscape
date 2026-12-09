// Sprint 127: GPU predate dispatch benchmark. Měří overhead full multi-spike
// implementace (variable-length loop + 3D forward + complexity factor) vs
// zero-spike baseline (no inner spike loop, base predation gain only).
//
// Spuštění: `cargo bench --bench predate_gpu`. Pokud na hostu není GPU adapter,
// bench se skipne za běhu (runtime guard přes `GpuContext::new()`).

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use std::hint::black_box;

mod gpu_bench {
    use super::*;
    use bioscape::gpu::{GpuContext, PredateGpu, PredateParamsGpu, SpatialHashGpu};
    use bioscape::{
        ATTACK_THRESHOLD, CELL_RADIUS, DEFENSE_FLOOR, DILUTION_K, HERD_RADIUS, MAX_BONDS_PER_CELL,
        PACK_FLANK_BONUS, PACK_FLANK_MIN_COS, PREDATION_DRAIN_PER_TICK, PREDATION_GAIN_PER_TICK,
        SIZE_RATIO_THRESHOLD, SPIKE_DEFENSE_GAIN, SPIKE_DOT_THRESHOLD, SPIKE_PREDATION_BONUS,
        SPIKE_SLOTS,
    };
    use rand::rngs::StdRng;
    use rand::{RngExt, SeedableRng};
    use wgpu::util::DeviceExt;

    struct Fixture {
        positions: Vec<[f32; 3]>,
        bodies: Vec<[f32; 4]>,
        headings: Vec<f32>,
        pitches: Vec<f32>,
        spikes_packed: Vec<[f32; 4]>,
        spike_counts: Vec<u32>,
        attack_signals: Vec<f32>,
    }

    fn make_fixture(n: usize, seed: u64, all_zero_spike: bool) -> Fixture {
        let mut rng = StdRng::seed_from_u64(seed);
        let positions: Vec<[f32; 3]> = (0..n)
            .map(|_| {
                [
                    rng.random_range(-500.0_f32..500.0),
                    rng.random_range(-500.0_f32..500.0),
                    rng.random_range(-2.0_f32..2.0),
                ]
            })
            .collect();
        let bodies: Vec<[f32; 4]> = (0..n)
            .map(|_| {
                let r = rng.random_range(0.7_f32..1.3);
                [r, r, r, 0.0]
            })
            .collect();
        let headings: Vec<f32> = (0..n)
            .map(|_| rng.random_range(0.0_f32..core::f32::consts::TAU))
            .collect();
        let pitches: Vec<f32> = (0..n)
            .map(|_| rng.random_range(-core::f32::consts::FRAC_PI_4..core::f32::consts::FRAC_PI_4))
            .collect();
        let spike_counts: Vec<u32> = (0..n)
            .map(|_| {
                if all_zero_spike {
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
        // Aby se attack pass spustil pro většinu cells.
        let attack_signals: Vec<f32> = (0..n).map(|_| rng.random_range(0.3_f32..1.5)).collect();
        Fixture {
            positions,
            bodies,
            headings,
            pitches,
            spikes_packed,
            spike_counts,
            attack_signals,
        }
    }

    pub fn bench_predate(c: &mut Criterion) {
        let ctx = match GpuContext::new() {
            Ok(c) => c,
            Err(e) => {
                eprintln!("predate_gpu bench skipped: no GPU adapter ({e})");
                return;
            }
        };
        let cell_size = 64.0_f32;
        let world_half = [1000.0_f32, 1000.0];

        let mut group = c.benchmark_group("predate_gpu");
        for &n in &[1000_usize, 10000] {
            let fixture_full = make_fixture(n, 0xBEEF, false);
            let fixture_zero = make_fixture(n, 0xBEEF, true);
            let mut hash =
                SpatialHashGpu::with_context(&ctx, n, cell_size, world_half).expect("hash init");
            let _ = hash.rebuild(&fixture_full.positions);
            let mut pred = PredateGpu::with_context(&ctx, n).expect("predate init");
            let attack_gates = vec![ATTACK_THRESHOLD; n];
            let size_ratios = vec![SIZE_RATIO_THRESHOLD; n];
            let defense_pool = vec![0.0_f32; n];
            let lineage_ids: Vec<u32> = (0..n as u32).collect();
            let bond_buf = ctx
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("bench-no-bonds"),
                    contents: bytemuck::cast_slice(&vec![-1_i32; n * MAX_BONDS_PER_CELL]),
                    usage: wgpu::BufferUsages::STORAGE,
                });
            let params = PredateParamsGpu {
                cell_size,
                cell_radius_const: CELL_RADIUS,
                defense_floor: DEFENSE_FLOOR,
                herd_radius_sq: HERD_RADIUS * HERD_RADIUS,
                spike_defense: SPIKE_DEFENSE_GAIN,
                predation_gain: PREDATION_GAIN_PER_TICK,
                predation_drain: PREDATION_DRAIN_PER_TICK,
                spike_dot_threshold: SPIKE_DOT_THRESHOLD,
                spike_bonus: SPIKE_PREDATION_BONUS,
                dilution_k: DILUTION_K,
                bonds_per_cell: MAX_BONDS_PER_CELL as u32,
                world_half_x: world_half[0],
                world_half_y: world_half[1],
                flank_bonus: PACK_FLANK_BONUS,
                flank_min_cos: PACK_FLANK_MIN_COS,
                ..PredateParamsGpu::default()
            };

            for (name, fixture) in [
                ("full_multispike", &fixture_full),
                ("zero_spike_baseline", &fixture_zero),
            ] {
                group.bench_with_input(BenchmarkId::new(name, n), &n, |b, &_n| {
                    b.iter(|| {
                        black_box(pred.compute(
                            black_box(&fixture.positions),
                            black_box(&fixture.bodies),
                            black_box(&fixture.headings),
                            black_box(&fixture.pitches),
                            black_box(&fixture.spikes_packed),
                            black_box(&fixture.spike_counts),
                            black_box(&fixture.attack_signals),
                            &attack_gates,
                            &size_ratios,
                            &defense_pool,
                            &lineage_ids,
                            &hash,
                            &bond_buf,
                            params,
                        ))
                    });
                });
            }
        }
        group.finish();
    }
}

fn predate_benches(c: &mut Criterion) {
    gpu_bench::bench_predate(c);
}

criterion_group!(benches, predate_benches);
criterion_main!(benches);
