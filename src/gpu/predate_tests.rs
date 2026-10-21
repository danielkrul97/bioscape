use super::*;
use crate::{ATTACK_THRESHOLD, CELL_RADIUS, HERD_RADIUS, MAX_BONDS_PER_CELL, SPIKE_SLOTS};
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

#[test]
fn predate_gpu_records_smallest_attacker_indices_deterministically() {
    let ctx = match try_ctx() {
        Some(c) => c,
        None => return,
    };
    let n = 40;
    let victim = 20usize;
    let attackers = [30usize, 3, 17, 8, 35, 1, 26, 12, 39, 6, 23, 15];
    let cell_size = 64.0_f32;
    let world_half = 1000.0_f32;

    // Everyone parks far from the victim; the attackers then ring it at r=2.
    let mut positions: Vec<[f32; 3]> = (0..n)
        .map(|i| {
            [
                500.0 + (i % 10) as f32 * 40.0,
                -500.0 + (i / 10) as f32 * 40.0,
                0.0,
            ]
        })
        .collect();
    positions[victim] = [0.0, 0.0, 0.0];
    for (k, &a) in attackers.iter().enumerate() {
        let ang = k as f32 * core::f32::consts::TAU / attackers.len() as f32;
        positions[a] = [2.0 * ang.cos(), 2.0 * ang.sin(), 0.0];
    }
    let mut eff_radii = vec![1.0_f32; n];
    eff_radii[victim] = 0.5;
    let headings = vec![0.0_f32; n];
    let pitches = vec![0.0_f32; n];
    let spikes_packed = vec![[0.0_f32; 4]; n * SPIKE_SLOTS];
    let spike_counts = vec![0_u32; n];
    let mut attack_signals = vec![0.0_f32; n];
    for &a in &attackers {
        attack_signals[a] = 1.0;
    }
    let attack_gates = vec![ATTACK_THRESHOLD; n];
    let size_ratios = vec![1.0_f32; n];
    let defense_pool = vec![0.0_f32; n];
    let lineage_ids: Vec<u32> = (0..n as u32).collect();
    let bond_idx: Vec<i32> = vec![-1; n * MAX_BONDS_PER_CELL];
    let bond_buf = ctx
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("test-bond-partner-idx"),
            contents: bytemuck::cast_slice(&bond_idx),
            usage: wgpu::BufferUsages::STORAGE,
        });

    let mut hash = SpatialHashGpu::with_context(&ctx, n, cell_size, [world_half, world_half])
        .expect("hash init");
    let _ = hash.rebuild(&positions);
    let mut pred = PredateGpu::with_context(&ctx, n).expect("predate init");
    let params = PredateParamsGpu {
        cell_size,
        cell_radius_const: CELL_RADIUS,
        defense_floor: 0.4,
        herd_radius_sq: HERD_RADIUS * HERD_RADIUS,
        predation_gain: 1.0,
        predation_drain: 1.0,
        spike_dot_threshold: 0.5,
        spike_bonus: 0.0,
        dilution_k: 0.0,
        bonds_per_cell: MAX_BONDS_PER_CELL as u32,
        world_half_x: world_half,
        world_half_y: world_half,
        ..PredateParamsGpu::default()
    };

    let k = MAX_ATTACKERS_PER_VICTIM;
    let mut expected: Vec<u32> = attackers.iter().map(|&a| a as u32).collect();
    expected.sort_unstable();
    expected.truncate(k);

    let mut first_run: Option<Vec<u32>> = None;
    for run in 0..5 {
        let res = pred.compute(
            &positions,
            &eff_radii,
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
        assert_eq!(
            res.victim_attacker_count[victim] as usize,
            attackers.len(),
            "run {run}: attacker count"
        );
        let decoded: Vec<u32> = res.victim_attackers[victim * k..(victim + 1) * k]
            .iter()
            .map(|&raw| attacker_index(raw).expect("slot must be filled"))
            .collect();
        assert_eq!(decoded, expected, "run {run}: recorded attackers");
        match &first_run {
            None => first_run = Some(res.victim_attackers.clone()),
            Some(first) => assert_eq!(first, &res.victim_attackers, "run {run} differs"),
        }
    }
}

// ─── 2026-10 pack hunting: herd exclusion, cluster size gate, flank bonus ───

struct PackRig {
    ctx: GpuContext,
    n: usize,
    positions: Vec<[f32; 3]>,
    eff_radii: Vec<f32>,
    attack_signals: Vec<f32>,
    size_ratios: Vec<f32>,
    bond_idx: Vec<i32>,
    params: PredateParamsGpu,
}

impl PackRig {
    fn new(ctx: GpuContext, n: usize) -> Self {
        let cell_size = 64.0_f32;
        let world_half = 1000.0_f32;
        // Everyone parks far apart by default; tests move the actors.
        let positions: Vec<[f32; 3]> = (0..n)
            .map(|i| {
                [
                    400.0 + (i % 8) as f32 * 80.0,
                    -400.0 + (i / 8) as f32 * 80.0,
                    0.0,
                ]
            })
            .collect();
        Self {
            ctx,
            n,
            positions,
            eff_radii: vec![1.0; n],
            attack_signals: vec![0.0; n],
            size_ratios: vec![1.0; n],
            bond_idx: vec![-1; n * MAX_BONDS_PER_CELL],
            params: PredateParamsGpu {
                cell_size,
                cell_radius_const: CELL_RADIUS,
                defense_floor: 0.4,
                herd_radius_sq: HERD_RADIUS * HERD_RADIUS,
                predation_gain: 1.0,
                predation_drain: 1.0,
                spike_dot_threshold: 0.5,
                spike_bonus: 0.0,
                dilution_k: 0.0,
                bonds_per_cell: MAX_BONDS_PER_CELL as u32,
                world_half_x: world_half,
                world_half_y: world_half,
                flank_bonus: 0.0,
                flank_min_cos: 0.0,
                ..PredateParamsGpu::default()
            },
        }
    }

    fn bond(&mut self, a: usize, b: usize) {
        let slot_a = (0..MAX_BONDS_PER_CELL)
            .find(|&s| self.bond_idx[a * MAX_BONDS_PER_CELL + s] < 0)
            .unwrap();
        self.bond_idx[a * MAX_BONDS_PER_CELL + slot_a] = b as i32;
        let slot_b = (0..MAX_BONDS_PER_CELL)
            .find(|&s| self.bond_idx[b * MAX_BONDS_PER_CELL + s] < 0)
            .unwrap();
        self.bond_idx[b * MAX_BONDS_PER_CELL + slot_b] = a as i32;
    }

    fn run(&self) -> PredateResult {
        let n = self.n;
        let bond_buf = self
            .ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("test-bond-partner-idx"),
                contents: bytemuck::cast_slice(&self.bond_idx),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let mut hash = SpatialHashGpu::with_context(
            &self.ctx,
            n,
            self.params.cell_size,
            [self.params.world_half_x, self.params.world_half_y],
        )
        .expect("hash init");
        let _ = hash.rebuild(&self.positions);
        let mut pred = PredateGpu::with_context(&self.ctx, n).expect("predate init");
        pred.compute(
            &self.positions,
            &self.eff_radii,
            &vec![0.0_f32; n],
            &vec![0.0_f32; n],
            &vec![[0.0_f32; 4]; n * SPIKE_SLOTS],
            &vec![0_u32; n],
            &self.attack_signals,
            &vec![ATTACK_THRESHOLD; n],
            &self.size_ratios,
            &vec![0.0_f32; n],
            &(0..n as u32).collect::<Vec<u32>>(),
            &hash,
            &bond_buf,
            self.params,
        )
    }
}

/// Two attackers on one victim, one bystander bonded to an attacker and one
/// plain bystander, all inside the herd radius. Only the plain bystander may
/// count as the victim's herd: attackers and their partners are excluded, so
/// each attacker's diluted gain is 1 / (1 + k × 1), not 1 / (1 + k × 4).
#[test]
fn predate_gpu_herd_dilution_ignores_attackers_and_their_partners() {
    let Some(ctx) = try_ctx() else { return };
    let mut rig = PackRig::new(ctx, 8);
    let victim = 0;
    rig.positions[victim] = [0.0, 0.0, 0.0];
    rig.eff_radii[victim] = 0.5;
    rig.positions[1] = [2.0, 0.0, 0.0]; // attacker A
    rig.positions[2] = [-2.0, 0.0, 0.0]; // attacker B
    rig.attack_signals[1] = 1.0;
    rig.attack_signals[2] = 1.0;
    // Size ratio 1.5 with r = 1: only the r = 0.5 victim is prey, so the two
    // attackers (and the r = 1 bystanders) never hit each other.
    rig.size_ratios[1] = 1.5;
    rig.size_ratios[2] = 1.5;
    rig.positions[3] = [0.0, 20.0, 0.0]; // bystander bonded to A (in herd radius, out of contact)
    rig.bond(1, 3);
    rig.positions[4] = [0.0, -20.0, 0.0]; // plain bystander (counts as herd)
    rig.params.dilution_k = 0.5;
    let res = rig.run();
    assert_eq!(
        res.herd_counts[victim], 1,
        "only the plain bystander is herd"
    );
    assert_eq!(res.victim_attacker_count[victim], 2);
    let expect = 1.0 / (1.0 + 0.5 * 1.0);
    for a in [1usize, 2] {
        assert!(
            (res.attacker_gain_sum[a] - expect).abs() < 1e-5,
            "attacker {a} gain {} != {expect}",
            res.attacker_gain_sum[a]
        );
    }
    // Sanity: with the pack excluded the herd count is lower than the naive
    // neighbour count (4), i.e. the old self-dilution is gone.
    assert!(res.herd_counts[victim] < 4);
}

/// A lone small hunter fails the size gate against a slightly larger prey;
/// bonded to a partner its tissue radius cbrt(r³ + r³) passes it.
#[test]
fn predate_gpu_size_gate_uses_bonded_cluster_radius() {
    let Some(ctx) = try_ctx() else { return };
    let mut rig = PackRig::new(ctx, 4);
    let victim = 0;
    rig.positions[victim] = [0.0, 0.0, 0.0];
    rig.eff_radii[victim] = 1.2;
    rig.positions[1] = [2.4, 0.0, 0.0]; // attacker, r = 1.0 < 1.2: blocked alone
    rig.attack_signals[1] = 1.0;
    rig.positions[2] = [300.0, 300.0, 0.0]; // partner elsewhere, r = 1.0
    let alone = rig.run();
    assert_eq!(
        alone.attacker_event_count[1], 0,
        "solo small hunter must be gated"
    );
    rig.bond(1, 2);
    let tissue = rig.run();
    assert_eq!(
        tissue.attacker_event_count[1], 1,
        "cluster radius cbrt(2) ≈ 1.26 ≥ 1.2 opens the gate"
    );
    assert!(tissue.attacker_gain_sum[1] > 0.0);
    assert!(tissue.damage_delta[victim] > 0.0);
}

/// Two attackers from opposite sides earn the flank bonus (f = 1) on top of
/// the base gain and drain the victim extra; two from the same side do not.
/// Results are identical across repeated dispatches.
#[test]
fn predate_gpu_flank_bonus_rewards_attacks_from_two_sides() {
    let Some(ctx) = try_ctx() else { return };
    let mut rig = PackRig::new(ctx, 6);
    let victim = 0;
    rig.positions[victim] = [0.0, 0.0, 0.0];
    rig.eff_radii[victim] = 0.5;
    rig.positions[1] = [2.0, 0.0, 0.0];
    rig.positions[2] = [-2.0, 0.0, 0.0];
    rig.attack_signals[1] = 1.0;
    rig.attack_signals[2] = 1.0;
    rig.size_ratios[1] = 1.5; // r = 1 vs victim 0.5: prey; vs each other: not
    rig.size_ratios[2] = 1.5;
    rig.params.flank_bonus = 1.0;
    rig.params.flank_min_cos = 0.0;
    let first = rig.run();
    assert_eq!(first.flank_victims[victim], 1, "victim flanked");
    for a in [1usize, 2] {
        assert!(
            (first.energy_delta[a] - 2.0).abs() < 1e-5,
            "base 1 + flank bonus 1: {}",
            first.energy_delta[a]
        );
        assert!((first.attacker_gain_sum[a] - 2.0).abs() < 1e-5);
    }
    assert!(
        (first.damage_delta[victim] - 3.0).abs() < 1e-4,
        "two base drains + one flank drain: {}",
        first.damage_delta[victim]
    );
    let second = rig.run();
    assert_eq!(first.energy_delta, second.energy_delta);
    assert_eq!(first.damage_delta, second.damage_delta);
    assert_eq!(first.flank_victims, second.flank_victims);

    // Same side (cos ≈ 0.83 > 0): no flank, base gain only.
    rig.positions[2] = [1.66, 1.1, 0.0];
    let same_side = rig.run();
    assert_eq!(same_side.flank_victims[victim], 0);
    assert_eq!(same_side.victim_attacker_count[victim], 2);
    assert!((same_side.energy_delta[1] - 1.0).abs() < 1e-5);
    assert!((same_side.energy_delta[2] - 1.0).abs() < 1e-5);
    assert!((same_side.damage_delta[victim] - 2.0).abs() < 1e-4);
}
