use super::*;
use crate::{
    ATTACK_THRESHOLD, CELL_RADIUS, HERD_RADIUS, MAX_BONDS_PER_CELL, PREDATION_DRAIN_PER_TICK,
    PREDATION_GAIN_PER_TICK, SPIKE_SLOTS,
};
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
    /// Body dims per cell; `None` = sphere of `eff_radii[i]`.
    dims: Vec<Option<[f32; 3]>>,
    shells: Vec<f32>,
    defense_pool: Vec<f32>,
    attack_signals: Vec<f32>,
    size_ratios: Vec<f32>,
    bond_idx: Vec<i32>,
    headings: Vec<f32>,
    pitches: Vec<f32>,
    spikes_packed: Vec<[f32; 4]>,
    spike_counts: Vec<u32>,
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
            dims: vec![None; n],
            shells: vec![0.0; n],
            defense_pool: vec![0.0; n],
            attack_signals: vec![0.0; n],
            size_ratios: vec![1.0; n],
            bond_idx: vec![-1; n * MAX_BONDS_PER_CELL],
            headings: vec![0.0; n],
            pitches: vec![0.0; n],
            spikes_packed: vec![[0.0; 4]; n * SPIKE_SLOTS],
            spike_counts: vec![0; n],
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
        let bodies: Vec<[f32; 4]> = self
            .eff_radii
            .iter()
            .zip(&self.dims)
            .zip(&self.shells)
            .map(|((&r, d), &shell)| {
                let [l, w, h] = d.unwrap_or([r; 3]);
                [l, w, h, shell]
            })
            .collect();
        pred.compute(
            &self.positions,
            &bodies,
            &self.headings,
            &self.pitches,
            &self.spikes_packed,
            &self.spike_counts,
            &self.attack_signals,
            &vec![ATTACK_THRESHOLD; n],
            &self.size_ratios,
            &self.defense_pool,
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
        (first.damage_delta[victim] - 4.0).abs() < 1e-4,
        "two base drains + one flank drain per attacker: {}",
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

/// Three attackers besiege one victim with the production gain/drain ratio:
/// whatever the attackers gain together is at most `gain / drain` of what the
/// victim loses, so no energy is created by a surrounded kill.
#[test]
fn predate_gpu_siege_never_creates_energy() {
    let Some(ctx) = try_ctx() else { return };
    let mut rig = PackRig::new(ctx, 6);
    let victim = 0;
    rig.positions[victim] = [0.0, 0.0, 0.0];
    rig.eff_radii[victim] = 0.5;
    rig.positions[1] = [2.0, 0.0, 0.0];
    rig.positions[2] = [-1.0, 1.732, 0.0];
    rig.positions[3] = [-1.0, -1.732, 0.0];
    for a in 1..=3 {
        rig.attack_signals[a] = 1.0;
        rig.size_ratios[a] = 1.5;
    }
    rig.params.predation_gain = PREDATION_GAIN_PER_TICK;
    rig.params.predation_drain = PREDATION_DRAIN_PER_TICK;
    rig.params.flank_bonus = 1.0;
    rig.params.flank_min_cos = 0.0;
    let res = rig.run();
    assert_eq!(res.flank_victims[victim], 1, "victim flanked");
    let gained: f32 = (1..=3).map(|a| res.energy_delta[a]).sum();
    let lost = res.damage_delta[victim];
    assert!(gained > 0.0 && lost > 0.0);
    let ratio = PREDATION_GAIN_PER_TICK / PREDATION_DRAIN_PER_TICK;
    assert!(
        gained <= ratio * lost + 1e-3,
        "attackers gained {gained}, victim lost {lost}, ratio {ratio}"
    );
    assert!(
        (gained - ratio * lost).abs() < 1e-3,
        "without dilution the transfer is exactly gain/drain: {gained} vs {}",
        ratio * lost
    );
}

/// One attacker at +x of a victim whose single unit spine points along
/// `azimuth`; returns (victim drain, attacker gain).
fn bite_with_victim_spike(azimuth: f32, defense: f32) -> Option<(f32, f32)> {
    let ctx = try_ctx()?;
    let mut rig = PackRig::new(ctx, 2);
    let (victim, attacker) = (0, 1);
    rig.positions[victim] = [0.0, 0.0, 0.0];
    rig.positions[attacker] = [2.0, 0.0, 0.0];
    rig.eff_radii[victim] = 0.5;
    rig.attack_signals[attacker] = 1.0;
    rig.size_ratios[attacker] = 1.5;
    rig.spike_counts[victim] = 1;
    rig.spikes_packed[victim * SPIKE_SLOTS] = [1.0, azimuth, 0.0, 0.0];
    rig.params.spike_dot_threshold = 0.7;
    rig.params.spike_defense = defense;
    let res = rig.run();
    Some((res.damage_delta[victim], res.energy_delta[attacker]))
}

/// S231: a victim spine aimed at the attacker blunts the bite on both sides
/// of the transfer; one pointing away, or a zero gain, leaves the full drain.
#[test]
fn predate_gpu_victim_spike_aimed_at_attacker_blunts_the_bite() {
    let Some((full, full_gain)) = bite_with_victim_spike(core::f32::consts::PI, 1.0) else {
        return;
    };
    let (unarmed, _) = bite_with_victim_spike(0.0, 0.0).unwrap();
    let (aimed, aimed_gain) = bite_with_victim_spike(0.0, 1.0).unwrap();
    assert!((full - 1.0).abs() < 1e-4 && (full_gain - 1.0).abs() < 1e-4, "{full} {full_gain}");
    assert!((unarmed - full).abs() < 1e-5, "gain 0 must not change the drain: {unarmed}");
    assert!((aimed - 0.5).abs() < 1e-4, "a unit spine at gain 1 halves the bite: {aimed}");
    assert!((aimed_gain - 0.5).abs() < 1e-4, "the attacker's take shrinks alike: {aimed_gain}");
}

/// `size_gate_mode` picks which radii the gate compares: the attacker's tissue
/// opens it against a larger lone cell (mode 0), its own cell radius does not
/// (mode 1), and measuring the victim by its tissue too (mode 2) closes it
/// again once the victim has a partner.
#[test]
fn predate_gpu_size_gate_modes_compare_cell_or_tissue_radii() {
    let Some(ctx) = try_ctx() else { return };
    let mut rig = PackRig::new(ctx, 6);
    let victim = 0;
    rig.positions[victim] = [0.0, 0.0, 0.0];
    rig.eff_radii[victim] = 1.2;
    rig.positions[1] = [2.4, 0.0, 0.0]; // attacker, r = 1.0
    rig.attack_signals[1] = 1.0;
    rig.positions[2] = [300.0, 300.0, 0.0]; // attacker's partner, out of contact
    rig.bond(1, 2);
    rig.positions[3] = [-300.0, -300.0, 0.0]; // victim's partner, bonded below
    rig.params.size_gate_mode = 0;
    assert_eq!(rig.run().attacker_event_count[1], 1, "tissue cbrt(2) = 1.26 vs cell 1.2");
    rig.params.size_gate_mode = 1;
    assert_eq!(rig.run().attacker_event_count[1], 0, "cell 1.0 vs cell 1.2");
    rig.params.size_gate_mode = 2;
    assert_eq!(rig.run().attacker_event_count[1], 1, "tissue 1.26 vs lone cell 1.2");
    rig.bond(victim, 3);
    assert_eq!(
        rig.run().attacker_event_count[1],
        0,
        "tissue 1.26 vs victim tissue cbrt(1.2^3 + 1) = 1.40"
    );
}

/// Bite range follows the oriented body contact, not a sphere of averaged
/// radii: a needle touched end-on is in reach, a pancake seen from above
/// across a gap is not.
#[test]
fn predate_gpu_bite_range_uses_oriented_contact() {
    let Some(ctx) = try_ctx() else { return };
    let mut rig = PackRig::new(ctx, 2);
    let (victim, hunter) = (0, 1);
    rig.attack_signals[hunter] = 1.0;

    // Needle (3,1,1) along x, sphere r 2: contact 5·(3+2) = 25, the old
    // sphere range 5·(2 + 5/3) = 18.3.
    rig.positions[victim] = [0.0, 0.0, 0.0];
    rig.eff_radii[victim] = 5.0 / 3.0;
    rig.dims[victim] = Some([3.0, 1.0, 1.0]);
    rig.eff_radii[hunter] = 2.0;
    rig.positions[hunter] = [22.0, 0.0, 0.0];
    assert_eq!(rig.run().attacker_event_count[hunter], 1, "needle touched end-on");

    // Pancake (4,4,0.3), sphere r 3.5 above: contact 5·(3.5+0.3) = 19, the
    // old sphere range 5·(3.5 + 2.77) = 31.3.
    rig.eff_radii[victim] = (4.0 + 4.0 + 0.3) / 3.0;
    rig.dims[victim] = Some([4.0, 4.0, 0.3]);
    rig.eff_radii[hunter] = 3.5;
    rig.positions[hunter] = [0.0, 0.0, 25.0];
    assert_eq!(rig.run().attacker_event_count[hunter], 0, "bite across a gap");
}

/// A pitched needle reaches its tilted tip: the bite range follows the body
/// as drawn, not a level copy of it.
#[test]
fn predate_gpu_bite_range_follows_the_pitched_body() {
    let Some(ctx) = try_ctx() else { return };
    let mut rig = PackRig::new(ctx, 2);
    let (victim, hunter) = (0, 1);
    rig.attack_signals[hunter] = 1.0;
    rig.positions[victim] = [0.0, 0.0, 0.0];
    rig.dims[victim] = Some([4.0, 0.8, 0.3]);
    rig.eff_radii[victim] = (4.0 + 0.8 + 0.3) / 3.0;
    rig.headings[victim] = 0.4;
    rig.eff_radii[hunter] = 2.0;
    for pitch in [crate::PITCH_LIMIT, -crate::PITCH_LIMIT] {
        rig.pitches[victim] = pitch;
        let tip = crate::forward_vector(0.4, pitch);
        let contact = CELL_RADIUS * (4.0 + 2.0);
        rig.positions[hunter] = tip.map(|c| c * contact);
        assert_eq!(rig.run().attacker_event_count[hunter], 1, "touching the tilted tip, pitch {pitch}");
        rig.positions[hunter] = tip.map(|c| c * contact * 1.01);
        assert_eq!(rig.run().attacker_event_count[hunter], 0, "1 % gap, pitch {pitch}");
    }
}

/// A spike extends the bite range to its tip: a victim beyond body contact
/// is bitten when the rod touches it, not when it lies past the tip or off
/// the spike's line.
#[test]
fn predate_gpu_spike_tip_reaches_past_body_contact() {
    let Some(ctx) = try_ctx() else { return };
    let mut rig = PackRig::new(ctx, 2);
    let (victim, hunter) = (0, 1);
    rig.attack_signals[hunter] = 1.0;
    rig.positions[hunter] = [0.0, 0.0, 0.0];
    rig.eff_radii[hunter] = 2.0;
    rig.headings[hunter] = 0.5;
    rig.spike_counts[hunter] = 1;
    rig.spikes_packed[hunter * SPIKE_SLOTS] = [1.5, 0.0, 0.0, 0.0];
    // Body contact 15 u; rod from the surface at 10 u to the tip at 17.5 u.
    let along = crate::forward_vector(0.5, 0.0);
    let side = crate::forward_vector(0.5 + core::f32::consts::FRAC_PI_2, 0.0);
    rig.positions[victim] = along.map(|c| c * 22.0);
    assert_eq!(rig.run().attacker_event_count[hunter], 1, "tip 0.5 u into the victim");
    rig.positions[victim] = along.map(|c| c * 23.0);
    assert_eq!(rig.run().attacker_event_count[hunter], 0, "victim 0.5 u past the tip");
    rig.positions[victim] = side.map(|c| c * 22.0);
    assert_eq!(rig.run().attacker_event_count[hunter], 0, "victim off the spike line");
    rig.spike_counts[hunter] = 0;
    rig.positions[victim] = along.map(|c| c * 22.0);
    assert_eq!(rig.run().attacker_event_count[hunter], 0, "dormant spike gene has no reach");
}

/// Collision leaves a touching pair at exactly the contact distance, so the
/// bite test must count "just touching" as in range instead of leaving it to
/// rounding — and still refuse a real gap.
#[test]
fn predate_gpu_bites_a_pair_resting_exactly_at_contact() {
    let Some(ctx) = try_ctx() else { return };
    let mut rig = PackRig::new(ctx, 2);
    let (victim, hunter) = (0, 1);
    rig.attack_signals[hunter] = 1.0;
    rig.positions[victim] = [0.0, 0.0, 0.0];
    rig.eff_radii[victim] = 5.0 / 3.0;
    rig.dims[victim] = Some([3.0, 1.0, 1.0]);
    rig.headings[victim] = 0.7;
    rig.eff_radii[hunter] = 2.0;
    for k in 0..16 {
        let (az, el) = (k as f32 * 0.41, (k as f32 * 0.77).sin() * 0.6);
        let n = [az.cos() * el.cos(), az.sin() * el.cos(), el.sin()];
        let contact = crate::CELL_RADIUS
            * crate::ellipsoid_contact(
                n,
                &crate::Footprint::sphere(2.0),
                &crate::Footprint { heading: 0.7, pitch: 0.0, dims: [3.0, 1.0, 1.0] },
            );
        rig.positions[hunter] = n.map(|c| c * contact);
        assert_eq!(rig.run().attacker_event_count[hunter], 1, "touching, direction {k}");
        rig.positions[hunter] = n.map(|c| c * contact * 1.01);
        assert_eq!(rig.run().attacker_event_count[hunter], 0, "1 % gap, direction {k}");
    }
}

/// A shell soaks up `shell × absorb` of a bite and the attacker's gain shrinks
/// by the same factor (energy is only moved); a thick enough shell stops it.
#[test]
fn predate_gpu_shell_absorbs_bite_and_gain_alike() {
    let Some(ctx) = try_ctx() else { return };
    let mut rig = PackRig::new(ctx, 2);
    let (victim, hunter) = (0, 1);
    rig.positions[victim] = [0.0, 0.0, 0.0];
    rig.eff_radii[victim] = 0.5;
    rig.positions[hunter] = [2.0, 0.0, 0.0];
    rig.attack_signals[hunter] = 1.0;
    rig.params.predation_drain = 4.0;
    rig.params.predation_gain = 3.0;
    rig.params.shell_absorb = 2.0;

    let bare = rig.run();
    rig.shells[victim] = 0.5;
    let shelled = rig.run();
    let armor = (4.0 - 0.5 * 2.0) / 4.0;
    assert!((shelled.damage_delta[victim] - 4.0 * armor).abs() < 1e-4);
    assert!((bare.damage_delta[victim] - 4.0).abs() < 1e-4);
    assert!(
        (shelled.attacker_gain_sum[hunter] - bare.attacker_gain_sum[hunter] * armor).abs() < 1e-4
    );

    rig.shells[victim] = 2.5;
    let armored = rig.run();
    assert_eq!(armored.damage_delta[victim], 0.0);
    assert_eq!(armored.attacker_gain_sum[hunter], 0.0);
}

/// The thickest shell on top of full partner defense still lets a bite through.
#[test]
fn predate_gpu_shell_and_partner_defense_do_not_stack_to_immunity() {
    let Some(ctx) = try_ctx() else { return };
    let mut rig = PackRig::new(ctx, 2);
    let (victim, hunter) = (0, 1);
    rig.positions[victim] = [0.0, 0.0, 0.0];
    rig.eff_radii[victim] = 0.5;
    rig.positions[hunter] = [2.0, 0.0, 0.0];
    rig.attack_signals[hunter] = 1.0;
    rig.params.predation_drain = crate::PREDATION_DRAIN_PER_TICK;
    rig.params.shell_absorb = crate::SHELL_ABSORB_PER_TICK;
    rig.shells[victim] = crate::MAX_SHELL_THICKNESS;
    rig.defense_pool[victim] = 1.0;

    let hit = rig.run();
    let through = crate::PREDATION_DRAIN_PER_TICK
        - crate::MAX_SHELL_THICKNESS * crate::SHELL_ABSORB_PER_TICK;
    let expected = through * rig.params.defense_floor;
    assert!((hit.damage_delta[victim] - expected).abs() < 1e-3, "{}", hit.damage_delta[victim]);
    assert!(hit.attacker_gain_sum[hunter] > 0.0);
}
