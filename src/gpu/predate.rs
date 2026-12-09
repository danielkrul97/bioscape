use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use super::*;
use crate::*;

// GPU predate — runs the herd_count and attack compute passes. Multi-attacker
// → victim drain accumulates into `damage_delta` as fixed-point integers
// (`atomicAdd`, associative → deterministic); the host decodes it back below.

/// Fixed-point scale for `damage_delta` — must match `DAMAGE_FIXED_SCALE`
/// in `shaders/predate.wgsl`.
const DAMAGE_FIXED_SCALE: f32 = 1048576.0;

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, Pod, Zeroable)]
pub struct PredateParamsGpu {
    pub num_cells: u32,
    pub cell_size: f32,
    pub cell_radius_const: f32,
    /// Sprint 187: floor for the defense multiplier (was implicit `0.4` from
    /// `BOND_DEFENSE_FRAC × BOND_DEFENSE_CAP` cap). Per-genome defense pool
    /// can sum past `1.0`, so the shader needs an explicit clamp.
    pub defense_floor: f32,
    pub herd_radius_sq: f32,
    /// S231: `SPIKE_DEFENSE_GAIN` — a victim spine aimed at the attacker
    /// scales gain and drain by `1 / (1 + gain × aimed length)`; 0 disables.
    /// (Reuses the slot the pre-S187 global `attack_threshold` held.)
    pub spike_defense: f32,
    pub predation_gain: f32,
    pub predation_drain: f32,
    pub spike_dot_threshold: f32,
    pub spike_bonus: f32,
    pub dilution_k: f32,
    /// S213: per-cell bond slot count, mirrors `MAX_BONDS_PER_CELL`. Drives the
    /// attacker's bond-partner scan for tissue (kin) predation exclusion.
    pub bonds_per_cell: u32,
    pub world_half_x: f32,
    pub world_half_y: f32,
    /// 2026-10 flank bonus multiplier (`PACK_FLANK_BONUS`); 0 makes the
    /// `pack_bonus` pass a no-op.
    pub flank_bonus: f32,
    /// Max pairwise cosine between attacker directions that counts as a flank
    /// (`PACK_FLANK_MIN_COS`).
    pub flank_min_cos: f32,
    /// Attack signal of cell `k` lives at `attack_signals[k * attack_stride +
    /// attack_offset]`: `1 / 0` for the dense per-cell upload, `BRAIN_OUTPUTS /
    /// ATTACK_OUTPUT` when bound straight to `CellsGpu::last_outputs_buffer`.
    /// Both are set by the dispatch methods, not the caller.
    pub attack_stride: u32,
    pub attack_offset: u32,
    /// Size-gate operands (`SIZE_GATE_MODE`): 0 attacker tissue vs victim
    /// cell, 1 cell vs cell, 2 tissue vs tissue.
    pub size_gate_mode: u32,
    /// Damage each bite loses to the victim's shell, per unit thickness.
    pub shell_absorb: f32,
}

// Uniform blocks are laid out in 16 B units; the WGSL `PredateParams` mirror
// must stay in lockstep.
const _: () = assert!(std::mem::size_of::<PredateParamsGpu>() == 80);

/// Brain output slot the attack gate reads (`last_outputs[6]`, see the output
/// map in `params/brain.rs`).
pub const ATTACK_OUTPUT: usize = 6;

/// Per-victim attacker tracking depth — must match `predate.wgsl::MAX_ATTACKERS_PER_VICTIM`.
/// Pack metric requires a bonded pair among the attackers; K = 8 is enough to
/// catch one when a victim is mobbed without blowing up storage.
pub const MAX_ATTACKERS_PER_VICTIM: usize = 8;

/// Decode one `PredateResult::victim_attackers` slot into an attacker index.
pub fn attacker_index(raw: u32) -> Option<u32> {
    (raw != 0).then_some(!raw)
}

#[derive(Debug, Clone, Default)]
pub struct PredateResult {
    pub herd_counts: Vec<u32>,
    pub energy_delta: Vec<f32>,
    pub damage_delta: Vec<f32>,
    /// Wave H regression mitigation: per-tick total number of (attacker,
    /// victim) attack hits. Mirrors CPU `attack_events.len()` so
    /// `predation_events_gen` stays accurate on the GPU path.
    pub total_events: u32,
    /// Sprint 186: per-attacker hit count this dispatch. Used by CPU to
    /// split `bonded_attacks_gen` vs `solo_attacks_gen` by `cell.n_bonds()`.
    pub attacker_event_count: Vec<u32>,
    /// Sprint 186: per-attacker summed gain (post-spike-bonus, post-dilution).
    /// Feeds `bonded_attack_gain_sum_gen` / `solo_attack_gain_sum_gen`.
    pub attacker_gain_sum: Vec<f32>,
    /// Sprint 186: per-victim count of distinct attackers this dispatch.
    /// `>= 2` → swarm victim; `>= 1` contributes to `attack_victims_gen`.
    pub victim_attacker_count: Vec<u32>,
    /// Sprint 186: per-victim, the `MAX_ATTACKERS_PER_VICTIM` smallest attacker
    /// indices that hit, ascending. Stored as the complement key `!idx`; `0` =
    /// empty slot — decode with [`attacker_index`]. Flat layout
    /// `victim_attackers[j * K + k]`.
    pub victim_attackers: Vec<u32>,
    /// 2026-10: per-victim 1 when the victim was hit from ≥2 sides this tick
    /// (flank bonus fired; already folded into `energy_delta` /
    /// `attacker_gain_sum`).
    pub flank_victims: Vec<u32>,
}

pub struct PredateGpu {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    pipeline_bucket_min: wgpu::ComputePipeline,
    pipeline_herd: wgpu::ComputePipeline,
    pipeline_attack: wgpu::ComputePipeline,
    /// 2026-10: per-victim flank bonus pass (after `attack`).
    pipeline_pack: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    capacity: usize,
    params_buf: wgpu::Buffer,
    pos_buf: wgpu::Buffer,
    bodies_buf: wgpu::Buffer,
    headings_buf: wgpu::Buffer,
    /// Per-cell `SPIKE_SLOTS × vec4<f32>` (length, azim, elev, complexity).
    spikes_packed_buf: wgpu::Buffer,
    attack_buf: wgpu::Buffer,
    herd_buf: wgpu::Buffer,
    energy_gain_buf: wgpu::Buffer,
    damage_delta_buf: wgpu::Buffer,
    /// Per-cell active spike count (`u32`).
    spike_counts_buf: wgpu::Buffer,
    /// Per-cell pitch (rad) — multi-spike needs the full 3D forward
    /// direction (yaw + azim, pitch + elev).
    pitches_buf: wgpu::Buffer,
    attacker_event_count_buf: wgpu::Buffer,
    attacker_gain_sum_buf: wgpu::Buffer,
    victim_attacker_count_buf: wgpu::Buffer,
    victim_attackers_buf: wgpu::Buffer,
    /// NUM_BUCKETS × f32 — per-bucket minimum eff_radius used by the attack
    /// kernel's whole-bucket size-ratio prefilter. Recomputed each tick by
    /// the `bucket_min_radius` kernel right after the spatial hash rebuild.
    bucket_min_radius_buf: wgpu::Buffer,
    /// Sprint 187: per-cell attacker gate (replaces uniform attack_threshold).
    attack_gates_buf: wgpu::Buffer,
    /// Sprint 187: per-cell attacker size-ratio threshold (replaces uniform).
    predation_size_ratios_buf: wgpu::Buffer,
    /// Sprint 187: per-cell victim defense pool — CPU-aggregated sum of
    /// bonded partners' `genome.defense_contribution` (capped at
    /// `BOND_DEFENSE_CAP` partners). Shader applies
    /// `max(1.0 − defense_pool[j], defense_floor)` to drain + gain.
    defense_pool_buf: wgpu::Buffer,
    /// Axis C: per-cell lineage id (low 32 bits) for same-lineage (clonal
    /// organism) predation exclusion.
    lineage_ids_buf: wgpu::Buffer,
    herd_rb: wgpu::Buffer,
    energy_gain_rb: wgpu::Buffer,
    damage_rb: wgpu::Buffer,
    attacker_event_count_rb: wgpu::Buffer,
    attacker_gain_sum_rb: wgpu::Buffer,
    victim_attacker_count_rb: wgpu::Buffer,
    victim_attackers_rb: wgpu::Buffer,
    pos_packed: Vec<f32>,
    /// Genome / phenotype arrays rebuilt every tick but mostly unchanged;
    /// only changed rows are uploaded.
    bodies_m: RowMirror,
    spikes_packed_m: RowMirror,
    spike_counts_m: RowMirror,
    attack_gates_m: RowMirror,
    predation_size_ratios_m: RowMirror,
    lineage_ids_m: RowMirror,
    /// Cell count of the dispatch recorded by the last `record` and not yet
    /// read back by `await_result`.
    pending_cells: Option<usize>,
    bg: BindGroupCache,
}

/// Shell-less isotropic bodies of the given eff radii (the sphere bite test).
#[cfg(test)]
pub(crate) fn sphere_bodies(eff_radii: &[f32]) -> Vec<[f32; 4]> {
    eff_radii.iter().map(|&r| [r, r, r, 0.0]).collect()
}

impl PredateGpu {
    pub fn with_context(ctx: &GpuContext, capacity: usize) -> Result<Self, String> {
        Self::with_device_inner(Arc::clone(&ctx.device), Arc::clone(&ctx.queue), capacity)
    }

    pub fn new(capacity: usize) -> Result<Self, String> {
        let ctx = GpuContext::new()?;
        Self::with_device_inner(ctx.device, ctx.queue, capacity)
    }

    fn with_device_inner(
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        capacity: usize,
    ) -> Result<Self, String> {
        assert!(capacity > 0);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("predate"),
            source: wgpu::ShaderSource::Wgsl(
                concat!(
                    include_str!("../../shaders/ellipsoid.wgsl"),
                    include_str!("../../shaders/predate.wgsl")
                )
                .into(),
            ),
        });
        // 23 bindings: 1 uniform + 22 storage (= the device limit; the 2026-10
        // flank pass therefore reuses `energy_gain` / `attacker_gain_sum` as
        // fixed-point accumulators and bit 31 of `victim_attacker_count`).
        // Read-only: 1..=7, 11..=12, 18..=20 (per-cell aggression), 21
        // (bond_partner_idx), 22 (lineage_ids). Read_write: 8 (herd_counts),
        // 9..=10 (energy/damage atomic), 13..=16 (Sprint 186 diagnostics),
        // 17 (bucket min radius).
        let entries: Vec<wgpu::BindGroupLayoutEntry> = (0..23)
            .map(|i| {
                let ty = if i == 0 {
                    wgpu::BufferBindingType::Uniform
                } else if (1..=7).contains(&i)
                    || (11..=12).contains(&i)
                    || (18..=20).contains(&i)
                    || (21..=22).contains(&i)
                {
                    wgpu::BufferBindingType::Storage { read_only: true }
                } else {
                    wgpu::BufferBindingType::Storage { read_only: false }
                };
                wgpu::BindGroupLayoutEntry {
                    binding: i,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                }
            })
            .collect();
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("predate-bgl"),
            entries: &entries,
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("predate-pl"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let pipeline_bucket_min =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("predate-bucket-min-pipeline"),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some("bucket_min_radius"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });
        let pipeline_herd = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("predate-herd-pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("herd_count"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let pipeline_attack = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("predate-attack-pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("attack"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let pipeline_pack = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("predate-pack-bonus-pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("pack_bonus"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("predate-params"),
            contents: bytemuck::bytes_of(&PredateParamsGpu::default()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let f = std::mem::size_of::<f32>() as u64;
        let n = capacity as u64;
        let mk = |label: &str, size: u64, usage: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let stor_dst = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        let stor_dst_src = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC;
        let read = wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST;
        let pos_buf = mk("predate-pos", n * 3 * f, stor_dst);
        let bodies_buf = mk("predate-bodies", n * 4 * f, stor_dst);
        let headings_buf = mk("predate-heading", n * f, stor_dst);
        // SPIKE_SLOTS × vec4<f32> = 5 × 16 B = 80 B per cell.
        let spike_slots = SPIKE_SLOTS as u64;
        let spikes_packed_buf = mk("predate-spikes-packed", n * spike_slots * 4 * f, stor_dst);
        let attack_buf = mk("predate-attack", n * f, stor_dst);
        let herd_buf = mk("predate-herd", n * f, stor_dst_src);
        let energy_gain_buf = mk("predate-energy-gain", n * f, stor_dst_src);
        let damage_delta_buf = mk("predate-damage-delta", n * f, stor_dst_src);
        let spike_counts_buf = mk("predate-spike-counts", n * f, stor_dst);
        let pitches_buf = mk("predate-pitches", n * f, stor_dst);
        let attack_gates_buf = mk("predate-attack-gates", n * f, stor_dst);
        let predation_size_ratios_buf = mk("predate-predation-size-ratios", n * f, stor_dst);
        let defense_pool_buf = mk("predate-defense-pool", n * f, stor_dst);
        let lineage_ids_buf = mk("predate-lineage-ids", n * f, stor_dst);
        let attacker_event_count_buf = mk("predate-attacker-event-count", n * f, stor_dst_src);
        let attacker_gain_sum_buf = mk("predate-attacker-gain-sum", n * f, stor_dst_src);
        let victim_attacker_count_buf = mk("predate-victim-attacker-count", n * f, stor_dst_src);
        let victim_attackers_buf = mk(
            "predate-victim-attackers",
            n * MAX_ATTACKERS_PER_VICTIM as u64 * f,
            stor_dst_src,
        );
        // NUM_BUCKETS = GRID_NX * GRID_NY * GRID_NZ = 64 * 32 * 4 = 8192.
        // Keep in sync with the const in `predate.wgsl` / `spatial_hash.wgsl`.
        const NUM_BUCKETS: u64 = 8192;
        let bucket_min_radius_buf = mk("predate-bucket-min-radius", NUM_BUCKETS * f, stor_dst);
        let herd_rb = mk("predate-herd-rb", n * f, read);
        let energy_gain_rb = mk("predate-energy-gain-rb", n * f, read);
        let damage_rb = mk("predate-damage-rb", n * f, read);
        let attacker_event_count_rb = mk("predate-attacker-event-count-rb", n * f, read);
        let attacker_gain_sum_rb = mk("predate-attacker-gain-sum-rb", n * f, read);
        let victim_attacker_count_rb = mk("predate-victim-attacker-count-rb", n * f, read);
        let victim_attackers_rb = mk(
            "predate-victim-attackers-rb",
            n * MAX_ATTACKERS_PER_VICTIM as u64 * f,
            read,
        );

        Ok(Self {
            device,
            queue,
            pipeline_bucket_min,
            pipeline_herd,
            pipeline_attack,
            pipeline_pack,
            bind_group_layout,
            capacity,
            params_buf,
            pos_buf,
            bodies_buf,
            headings_buf,
            spikes_packed_buf,
            attack_buf,
            herd_buf,
            energy_gain_buf,
            damage_delta_buf,
            spike_counts_buf,
            pitches_buf,
            attacker_event_count_buf,
            attacker_gain_sum_buf,
            victim_attacker_count_buf,
            victim_attackers_buf,
            bucket_min_radius_buf,
            attack_gates_buf,
            predation_size_ratios_buf,
            defense_pool_buf,
            lineage_ids_buf,
            herd_rb,
            energy_gain_rb,
            damage_rb,
            attacker_event_count_rb,
            attacker_gain_sum_rb,
            victim_attacker_count_rb,
            victim_attackers_rb,
            pos_packed: Vec::new(),
            bodies_m: RowMirror::new(),
            spikes_packed_m: RowMirror::new(),
            spike_counts_m: RowMirror::new(),
            attack_gates_m: RowMirror::new(),
            predation_size_ratios_m: RowMirror::new(),
            lineage_ids_m: RowMirror::new(),
            pending_cells: None,
            bg: BindGroupCache::new(),
        })
    }

    /// Multi-spike attack pass. `bodies[i]` is `[length, width, height,
    /// shell_thickness]` (bite range = oriented body contact).
    /// `spikes_packed[i*SPIKE_SLOTS + slot]` is
    /// `[length, azimuth_offset, elevation_offset, complexity]`;
    /// `spike_counts[i]` marks how many slots are active (the rest stay
    /// zero-initialized); `pitches[i]` provides the 3D forward direction.
    /// Sprint 187: `attack_gates[i]` and `predation_size_ratios[i]` are
    /// per-attacker (replace pre-S187 uniform Params fields); `defense_pool[j]`
    /// is per-victim sum of bonded partners' `defense_contribution` (CPU
    /// aggregated each tick).
    #[allow(clippy::too_many_arguments)]
    pub fn compute(
        &mut self,
        positions: &[[f32; 3]],
        bodies: &[[f32; 4]],
        headings: &[f32],
        pitches: &[f32],
        spikes_packed: &[[f32; 4]],
        spike_counts: &[u32],
        attack_signals: &[f32],
        attack_gates: &[f32],
        predation_size_ratios: &[f32],
        defense_pool: &[f32],
        lineage_ids: &[u32],
        cell_hash: &SpatialHashGpu,
        bond_partner_idx_buf: &wgpu::Buffer,
        params: PredateParamsGpu,
    ) -> PredateResult {
        let n = positions.len();
        assert_eq!(headings.len(), n);
        assert_eq!(pitches.len(), n);
        assert_eq!(attack_signals.len(), n);
        let mut params = params;
        params.attack_stride = 1;
        params.attack_offset = 0;
        if !self.prepare(
            n,
            bodies,
            spikes_packed,
            spike_counts,
            attack_gates,
            predation_size_ratios,
            defense_pool,
            lineage_ids,
            params,
        ) {
            return PredateResult::default();
        }

        self.pos_packed.clear();
        self.pos_packed.reserve(n * 3);
        for p in positions {
            self.pos_packed.extend_from_slice(p);
        }
        self.queue
            .write_buffer(&self.pos_buf, 0, bytemuck::cast_slice(&self.pos_packed));
        self.queue
            .write_buffer(&self.headings_buf, 0, bytemuck::cast_slice(headings));
        self.queue
            .write_buffer(&self.attack_buf, 0, bytemuck::cast_slice(attack_signals));
        self.queue
            .write_buffer(&self.pitches_buf, 0, bytemuck::cast_slice(pitches));

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("predate-encoder"),
            });
        self.record(&mut encoder, n, None, cell_hash, bond_partner_idx_buf);
        self.queue.submit(Some(encoder.finish()));
        self.await_result()
    }

    /// Fused-tick variant of `compute`: positions / headings / pitches are
    /// copied on-device from `cells_gpu` (so they can be the output of
    /// earlier passes in the same encoder) and the attack strength is read
    /// straight out of `cells_gpu.last_outputs_buffer()`. Records into the
    /// caller's encoder without submitting; pair with `await_result` after
    /// the caller's submit.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_from_cells(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        cells_gpu: &CellsGpu,
        n: usize,
        bodies: &[[f32; 4]],
        spikes_packed: &[[f32; 4]],
        spike_counts: &[u32],
        attack_gates: &[f32],
        predation_size_ratios: &[f32],
        defense_pool: &[f32],
        lineage_ids: &[u32],
        cell_hash: &SpatialHashGpu,
        bond_partner_idx_buf: &wgpu::Buffer,
        params: PredateParamsGpu,
    ) {
        let mut params = params;
        params.attack_stride = BRAIN_OUTPUTS as u32;
        params.attack_offset = ATTACK_OUTPUT as u32;
        if !self.prepare(
            n,
            bodies,
            spikes_packed,
            spike_counts,
            attack_gates,
            predation_size_ratios,
            defense_pool,
            lineage_ids,
            params,
        ) {
            return;
        }
        let bytes = (n as u64) * 4;
        encoder.copy_buffer_to_buffer(cells_gpu.position_buffer(), 0, &self.pos_buf, 0, bytes * 3);
        encoder.copy_buffer_to_buffer(cells_gpu.heading_buffer(), 0, &self.headings_buf, 0, bytes);
        encoder.copy_buffer_to_buffer(cells_gpu.pitch_buffer(), 0, &self.pitches_buf, 0, bytes);
        self.record(
            encoder,
            n,
            Some(cells_gpu.last_outputs_buffer()),
            cell_hash,
            bond_partner_idx_buf,
        );
    }

    /// Validates, writes params and uploads the per-cell arrays common to
    /// both dispatch paths. Returns `false` for an empty population (nothing
    /// to dispatch).
    #[allow(clippy::too_many_arguments)]
    fn prepare(
        &mut self,
        n: usize,
        bodies: &[[f32; 4]],
        spikes_packed: &[[f32; 4]],
        spike_counts: &[u32],
        attack_gates: &[f32],
        predation_size_ratios: &[f32],
        defense_pool: &[f32],
        lineage_ids: &[u32],
        params: PredateParamsGpu,
    ) -> bool {
        assert!(n <= self.capacity, "predate capacity overflow");
        assert_eq!(bodies.len(), n);
        assert_eq!(spike_counts.len(), n);
        assert_eq!(spikes_packed.len(), n * SPIKE_SLOTS);
        assert_eq!(attack_gates.len(), n);
        assert_eq!(predation_size_ratios.len(), n);
        assert_eq!(defense_pool.len(), n);
        assert_eq!(lineage_ids.len(), n);
        self.pending_cells = None;
        if n == 0 {
            return false;
        }
        let mut params = params;
        params.num_cells = n as u32;

        self.queue
            .write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&params));
        self.bodies_m
            .upload(&self.queue, &self.bodies_buf, bodies, 1);
        self.spikes_packed_m.upload(
            &self.queue,
            &self.spikes_packed_buf,
            spikes_packed,
            SPIKE_SLOTS,
        );
        self.spike_counts_m
            .upload(&self.queue, &self.spike_counts_buf, spike_counts, 1);
        self.attack_gates_m
            .upload(&self.queue, &self.attack_gates_buf, attack_gates, 1);
        self.predation_size_ratios_m.upload(
            &self.queue,
            &self.predation_size_ratios_buf,
            predation_size_ratios,
            1,
        );
        self.queue.write_buffer(
            &self.defense_pool_buf,
            0,
            bytemuck::cast_slice(defense_pool),
        );
        self.lineage_ids_m
            .upload(&self.queue, &self.lineage_ids_buf, lineage_ids, 1);
        true
    }

    /// Records the clears, the four passes and the readback copies for `n`
    /// cells. `attack_src` overrides the dense `attack_buf` (the bind-group
    /// cache keys on buffer identity, so both sources coexist).
    fn record(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        n: usize,
        attack_src: Option<&wgpu::Buffer>,
        cell_hash: &SpatialHashGpu,
        bond_partner_idx_buf: &wgpu::Buffer,
    ) {
        let attack_buf = attack_src.unwrap_or(&self.attack_buf);
        let bind_group = self.bg.get(
            &self.device,
            &self.bind_group_layout,
            "predate-bg",
            &[
                &self.params_buf,
                &self.pos_buf,
                &self.bodies_buf,
                &self.headings_buf,
                &self.spikes_packed_buf,
                attack_buf,
                cell_hash.offsets_buffer(),
                cell_hash.sorted_buffer(),
                &self.herd_buf,
                &self.energy_gain_buf,
                &self.damage_delta_buf,
                &self.spike_counts_buf,
                &self.pitches_buf,
                &self.attacker_event_count_buf,
                &self.attacker_gain_sum_buf,
                &self.victim_attacker_count_buf,
                &self.victim_attackers_buf,
                &self.bucket_min_radius_buf,
                &self.attack_gates_buf,
                &self.predation_size_ratios_buf,
                &self.defense_pool_buf,
                bond_partner_idx_buf,
                &self.lineage_ids_buf,
            ],
        );

        // Atomic accumulators and diagnostics start from zero each dispatch.
        let zero_len = Some((n * 4) as u64);
        encoder.clear_buffer(&self.herd_buf, 0, zero_len);
        encoder.clear_buffer(&self.energy_gain_buf, 0, zero_len);
        encoder.clear_buffer(&self.damage_delta_buf, 0, zero_len);
        encoder.clear_buffer(&self.attacker_event_count_buf, 0, zero_len);
        encoder.clear_buffer(&self.attacker_gain_sum_buf, 0, zero_len);
        encoder.clear_buffer(&self.victim_attacker_count_buf, 0, zero_len);
        encoder.clear_buffer(
            &self.victim_attackers_buf,
            0,
            Some((n * MAX_ATTACKERS_PER_VICTIM * 4) as u64),
        );

        let workgroups = (n as u32).div_ceil(64);
        // NUM_BUCKETS = 8192 → 128 workgroups of 64 threads each.
        const NUM_BUCKETS_WG: u32 = 8192 / 64;
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("predate-bucket-min-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline_bucket_min);
            pass.set_bind_group(0, bind_group, &[]);
            pass.dispatch_workgroups(NUM_BUCKETS_WG, 1, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("predate-herd-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline_herd);
            pass.set_bind_group(0, bind_group, &[]);
            pass.dispatch_workgroups(workgroups, 1, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("predate-attack-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline_attack);
            pass.set_bind_group(0, bind_group, &[]);
            pass.dispatch_workgroups(workgroups, 1, 1);
        }
        {
            // 2026-10: flank bonus — reads the attacker slots the attack pass
            // just filled, so it must be its own pass.
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("predate-pack-bonus-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline_pack);
            pass.set_bind_group(0, bind_group, &[]);
            pass.dispatch_workgroups(workgroups, 1, 1);
        }
        let bytes = (n as u64) * 4;
        let victim_attackers_bytes = bytes * MAX_ATTACKERS_PER_VICTIM as u64;
        encoder.copy_buffer_to_buffer(&self.herd_buf, 0, &self.herd_rb, 0, bytes);
        encoder.copy_buffer_to_buffer(&self.energy_gain_buf, 0, &self.energy_gain_rb, 0, bytes);
        encoder.copy_buffer_to_buffer(&self.damage_delta_buf, 0, &self.damage_rb, 0, bytes);
        encoder.copy_buffer_to_buffer(
            &self.attacker_event_count_buf,
            0,
            &self.attacker_event_count_rb,
            0,
            bytes,
        );
        encoder.copy_buffer_to_buffer(
            &self.attacker_gain_sum_buf,
            0,
            &self.attacker_gain_sum_rb,
            0,
            bytes,
        );
        encoder.copy_buffer_to_buffer(
            &self.victim_attacker_count_buf,
            0,
            &self.victim_attacker_count_rb,
            0,
            bytes,
        );
        encoder.copy_buffer_to_buffer(
            &self.victim_attackers_buf,
            0,
            &self.victim_attackers_rb,
            0,
            victim_attackers_bytes,
        );
        self.pending_cells = Some(n);
    }

    /// Map and decode the readback of the last recorded dispatch (blocks
    /// until the GPU finished it). Empty when nothing was recorded.
    pub fn await_result(&mut self) -> PredateResult {
        let Some(n) = self.pending_cells.take() else {
            return PredateResult::default();
        };
        let bytes = (n as u64) * 4;
        let victim_attackers_bytes = bytes * MAX_ATTACKERS_PER_VICTIM as u64;

        let h = self.herd_rb.slice(0..bytes);
        let e = self.energy_gain_rb.slice(0..bytes);
        let d = self.damage_rb.slice(0..bytes);
        let aec = self.attacker_event_count_rb.slice(0..bytes);
        let ags = self.attacker_gain_sum_rb.slice(0..bytes);
        let vac = self.victim_attacker_count_rb.slice(0..bytes);
        let va = self.victim_attackers_rb.slice(0..victim_attackers_bytes);
        h.map_async(wgpu::MapMode::Read, |_| {});
        e.map_async(wgpu::MapMode::Read, |_| {});
        d.map_async(wgpu::MapMode::Read, |_| {});
        aec.map_async(wgpu::MapMode::Read, |_| {});
        ags.map_async(wgpu::MapMode::Read, |_| {});
        vac.map_async(wgpu::MapMode::Read, |_| {});
        va.map_async(wgpu::MapMode::Read, |_| {});
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();

        let attacker_event_count: Vec<u32> =
            bytemuck::cast_slice::<u8, u32>(&aec.get_mapped_range().unwrap()).to_vec();
        let total_events: u32 = attacker_event_count.iter().sum();
        // GPU now writes only the per-attacker gain (`energy_gain`, fixed-point:
        // base gain stored by `attack`, flank bonus added by `pack_bonus`) and
        // per-victim drain (`damage_delta`). Net per-cell `energy_delta` is
        // derived host-side so the shader can skip its second CAS smyčka.
        let energy_gain: Vec<f32> = bytemuck::cast_slice::<u8, u32>(&e.get_mapped_range().unwrap())
            .iter()
            .map(|&fixed| fixed as f32 / DAMAGE_FIXED_SCALE)
            .collect();
        let damage_delta: Vec<f32> =
            bytemuck::cast_slice::<u8, u32>(&d.get_mapped_range().unwrap())
                .iter()
                .map(|&fixed| fixed as f32 / DAMAGE_FIXED_SCALE)
                .collect();
        let energy_delta: Vec<f32> = energy_gain
            .iter()
            .zip(damage_delta.iter())
            .map(|(g, d)| g - d)
            .collect();
        let attacker_gain_sum: Vec<f32> =
            bytemuck::cast_slice::<u8, u32>(&ags.get_mapped_range().unwrap())
                .iter()
                .map(|&fixed| fixed as f32 / DAMAGE_FIXED_SCALE)
                .collect();
        // 2026-10: bit 31 of the per-victim attacker count = flank bonus fired.
        let raw_counts: Vec<u32> =
            bytemuck::cast_slice::<u8, u32>(&vac.get_mapped_range().unwrap()).to_vec();
        let victim_attacker_count: Vec<u32> = raw_counts.iter().map(|&v| v & 0x7fff_ffff).collect();
        let flank_victims: Vec<u32> = raw_counts.iter().map(|&v| v >> 31).collect();
        let res = PredateResult {
            herd_counts: bytemuck::cast_slice::<u8, u32>(&h.get_mapped_range().unwrap()).to_vec(),
            energy_delta,
            damage_delta,
            total_events,
            attacker_event_count,
            attacker_gain_sum,
            victim_attacker_count,
            victim_attackers: bytemuck::cast_slice::<u8, u32>(&va.get_mapped_range().unwrap())
                .to_vec(),
            flank_victims,
        };
        self.herd_rb.unmap();
        self.energy_gain_rb.unmap();
        self.damage_rb.unmap();
        self.attacker_event_count_rb.unmap();
        self.attacker_gain_sum_rb.unmap();
        self.victim_attacker_count_rb.unmap();
        self.victim_attackers_rb.unmap();
        res
    }
}
