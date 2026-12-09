use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use super::*;

// GPU collision pass — per-cell delta accumulation, chained off `SpatialHashGpu`.

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, Pod, Zeroable)]
struct CollisionParams {
    num_cells: u32,
    cell_size: f32,
    cell_radius_const: f32,
    collision_restitution: f32,
    world_half_x: f32,
    world_half_y: f32,
    adhesion_strength: f32,
    adhesion_cross_type: f32,
    adhesion_range_factor: f32,
    bond_break_factor: f32,
    bonds_per_cell: u32,
    max_contacts_per_cell: u32,
    /// Sprint 192: simulation timestep, used to convert Hookean bond force
    /// into a velocity delta (`Δv = F × dt / m`). Pre-S192 the shader
    /// applied `mag` directly as Δv, effectively running at 60× the spring
    /// constant the genome encodes — `VELOCITY_CAP_FACTOR` (S188) was the
    /// symptomatic workaround. Sprint 202 adds the `/m` term.
    dt: f32,
    /// Sprint 202 — bond bending stiffness/damping. Restoring angle-spring
    /// between two bonds sharing the same cell, with rest cosine captured
    /// at pair formation in `bond_rest_cos`.
    bond_bend_stiffness: f32,
    bond_bend_damping: f32,
    max_spike_length: f32,
    /// Per-bond `k·dt²·w` ceiling (`crate::BOND_SPRING_STABILITY_LIMIT`).
    bond_spring_limit: f32,
    max_body_axis: f32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, Pod, Zeroable)]
struct ApplyDeltasParams {
    num_cells: u32,
    velocity_cap_factor: f32,
    _pad0: u32,
    _pad1: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct AdhesionParams {
    pub strength: f32,
    pub cross_type: f32,
    pub range_factor: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct BondParams {
    pub bonds_per_cell: u32,
    pub break_factor: f32,
}

#[derive(Debug, Clone)]
pub struct CollisionResult {
    pub position_deltas: Vec<[f32; 3]>,
    pub velocity_deltas: Vec<[f32; 3]>,
    /// `contact_count[i]` = number of in-contact partners with idx > i.
    /// Truncated at `max_contacts_per_cell`; overflow drops events but the
    /// counter still reflects the true count for diagnostics.
    pub contact_count: Vec<u32>,
    /// Flat `contact_partners[i * max_contacts_per_cell + slot]` = partner
    /// idx (only the first `contact_count[i]` slots are valid).
    pub contact_partners: Vec<u32>,
}

pub struct CollisionGpu {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    capacity: usize,
    cell_size: f32,
    cell_radius_const: f32,
    collision_restitution: f32,
    adhesion: AdhesionParams,
    bonds: BondParams,
    max_contacts_per_cell: u32,
    world_half_xy: [f32; 2],
    params_buf: wgpu::Buffer,
    positions_buf: wgpu::Buffer,
    velocities_buf: wgpu::Buffer,
    eff_radii_buf: wgpu::Buffer,
    max_axes_buf: wgpu::Buffer,
    /// Sprint 203: per-cell heading + body dims for the oriented-ellipsoid
    /// contact radius (`ellipsoid_support` in collision.wgsl).
    headings_buf: wgpu::Buffer,
    /// Upload path only (the cells path binds `CellsGpu::pitch_buffer`):
    /// zero until [`Self::upload_pitches`], i.e. level bodies.
    pitches_buf: wgpu::Buffer,
    body_dims_buf: wgpu::Buffer,
    adhesion_types_buf: wgpu::Buffer,
    bond_partner_idx_buf: wgpu::Buffer,
    bond_stiffness_buf: wgpu::Buffer,
    bond_damping_buf: wgpu::Buffer,
    /// Sprint 202: per-cell mass for bond impulse `/m` conversion.
    masses_buf: wgpu::Buffer,
    /// Sprint 202: rest cosines between bond-pair slots on each cell.
    /// Layout: `bond_rest_cos[i * BPC * BPC + a * BPC + b]`. Only entries
    /// with `b > a` are read by the shader. Zero entries denote pairs that
    /// have not yet formed (skipped at shader runtime).
    bond_rest_cos_buf: wgpu::Buffer,
    contact_count_buf: wgpu::Buffer,
    contact_partners_buf: wgpu::Buffer,
    contact_load_prev_buf: wgpu::Buffer,
    contact_load_out_buf: wgpu::Buffer,
    deltas_buf: wgpu::Buffer,
    vel_deltas_buf: wgpu::Buffer,
    deltas_rb: wgpu::Buffer,
    vel_deltas_rb: wgpu::Buffer,
    contact_count_rb: wgpu::Buffer,
    contact_partners_rb: wgpu::Buffer,
    pos_packed: Vec<f32>,
    vel_packed: Vec<f32>,
    /// Callers rebuild these per-cell arrays every tick, but only a few rows
    /// change (morph, bond formation/break, slot swaps); the mirrors upload
    /// just those rows. The bond rest-cos matrix alone was 600 KB per tick.
    eff_radii_m: RowMirror,
    max_axes_m: RowMirror,
    body_dims_m: RowMirror,
    /// `SPIKE_SLOTS` rods per cell, zero until [`Self::upload_spike_rods`].
    spike_rods_buf: wgpu::Buffer,
    spike_rods_m: RowMirror,
    adhesion_types_m: RowMirror,
    bond_partner_idx_m: RowMirror,
    bond_stiffness_m: RowMirror,
    bond_damping_m: RowMirror,
    bond_rest_cos_m: RowMirror,
    cells_bg: BindGroupCache,
    apply_pipeline: wgpu::ComputePipeline,
    apply_bind_group_layout: wgpu::BindGroupLayout,
    apply_params_buf: wgpu::Buffer,
    apply_bg: BindGroupCache,
}

impl CollisionGpu {
    /// Bond partner-index buffer (`i * bonds_per_cell + slot`, -1 = empty),
    /// uploaded each tick. Shared read-only with the predation shader so an
    /// attacker can exclude its own bonded partners.
    pub fn bond_partner_idx_buffer(&self) -> &wgpu::Buffer {
        &self.bond_partner_idx_buf
    }

    #[allow(clippy::too_many_arguments)]
    pub fn with_context(
        ctx: &GpuContext,
        capacity: usize,
        cell_size: f32,
        cell_radius_const: f32,
        collision_restitution: f32,
        adhesion: AdhesionParams,
        bonds: BondParams,
        max_contacts_per_cell: u32,
        world_half_xy: [f32; 2],
    ) -> Result<Self, String> {
        Self::with_device_inner(
            Arc::clone(&ctx.device),
            Arc::clone(&ctx.queue),
            capacity,
            cell_size,
            cell_radius_const,
            collision_restitution,
            adhesion,
            bonds,
            max_contacts_per_cell,
            world_half_xy,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new(
        capacity: usize,
        cell_size: f32,
        cell_radius_const: f32,
        collision_restitution: f32,
        adhesion: AdhesionParams,
        bonds: BondParams,
        max_contacts_per_cell: u32,
        world_half_xy: [f32; 2],
    ) -> Result<Self, String> {
        let ctx = GpuContext::new()?;
        Self::with_device_inner(
            ctx.device,
            ctx.queue,
            capacity,
            cell_size,
            cell_radius_const,
            collision_restitution,
            adhesion,
            bonds,
            max_contacts_per_cell,
            world_half_xy,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn with_device_inner(
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        capacity: usize,
        cell_size: f32,
        cell_radius_const: f32,
        collision_restitution: f32,
        adhesion: AdhesionParams,
        bonds: BondParams,
        max_contacts_per_cell: u32,
        world_half_xy: [f32; 2],
    ) -> Result<Self, String> {
        assert!(capacity > 0);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("collision"),
            source: wgpu::ShaderSource::Wgsl(
                concat!(
                    include_str!("../../shaders/ellipsoid.wgsl"),
                    include_str!("../../shaders/collision.wgsl")
                )
                .into(),
            ),
        });
        let entries: Vec<wgpu::BindGroupLayoutEntry> = (0..23)
            .map(|i| {
                let ty = if i == 0 {
                    wgpu::BufferBindingType::Uniform
                } else if matches!(i, 6 | 8 | 13 | 14 | 20) {
                    wgpu::BufferBindingType::Storage { read_only: false }
                } else {
                    wgpu::BufferBindingType::Storage { read_only: true }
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
            label: Some("collision-bgl"),
            entries: &entries,
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("collision-pl"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("collision-pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("collision"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("collision-params"),
            contents: bytemuck::bytes_of(&CollisionParams::default()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let apply_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("collision-apply"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("../../shaders/collision_apply.wgsl").into(),
            ),
        });
        let apply_entries: Vec<wgpu::BindGroupLayoutEntry> = (0..6)
            .map(|i| {
                let ty = match i {
                    0 => wgpu::BufferBindingType::Uniform,
                    1 | 2 => wgpu::BufferBindingType::Storage { read_only: false },
                    _ => wgpu::BufferBindingType::Storage { read_only: true },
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
        let apply_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("collision-apply-bgl"),
                entries: &apply_entries,
            });
        let apply_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("collision-apply-pl"),
                bind_group_layouts: &[Some(&apply_bind_group_layout)],
                immediate_size: 0,
            });
        let apply_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("collision-apply-pipeline"),
            layout: Some(&apply_pipeline_layout),
            module: &apply_shader,
            entry_point: Some("apply_deltas"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let apply_params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("collision-apply-params"),
            contents: bytemuck::bytes_of(&ApplyDeltasParams::default()),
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
        let stor_src = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
        let read = wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST;
        let positions_buf = mk("collision-positions", n * 3 * f, stor_dst);
        let velocities_buf = mk("collision-velocities", n * 3 * f, stor_dst);
        let eff_radii_buf = mk("collision-eff-radii", n * f, stor_dst);
        let max_axes_buf = mk("collision-max-axes", n * f, stor_dst);
        let headings_buf = mk("collision-headings", n * f, stor_dst);
        let pitches_buf = mk("collision-pitches", n * f, stor_dst);
        let spike_rods_buf = mk("collision-spike-rods", n * crate::SPIKE_SLOTS as u64 * 4 * f, stor_dst);
        let body_dims_buf = mk("collision-body-dims", n * 3 * f, stor_dst);
        let adhesion_types_buf = mk("collision-adhesion-types", n * f, stor_dst);
        let bonds_total = n * (bonds.bonds_per_cell.max(1) as u64);
        let bond_partner_idx_buf = mk("collision-bond-partner-idx", bonds_total * f, stor_dst);
        let bond_stiffness_buf = mk("collision-bond-stiffness", bonds_total * f, stor_dst);
        let bond_damping_buf = mk("collision-bond-damping", bonds_total * f, stor_dst);
        let masses_buf = mk("collision-masses", n * f, stor_dst);
        // Default mass = 1.0 so a never-uploaded buffer still divides
        // by a finite scalar instead of zeroing impulses.
        queue.write_buffer(
            &masses_buf,
            0,
            bytemuck::cast_slice(&vec![1.0_f32; capacity]),
        );
        let bond_pairs_total = n * (bonds.bonds_per_cell.max(1) as u64).pow(2);
        let bond_rest_cos_buf = mk("collision-bond-rest-cos", bond_pairs_total * f, stor_dst);
        let stor_dst_src = stor_dst | wgpu::BufferUsages::COPY_SRC;
        let contacts_total = n * (max_contacts_per_cell.max(1) as u64);
        let contact_count_buf = mk("collision-contact-count", n * f, stor_dst_src);
        let contact_partners_buf = mk(
            "collision-contact-partners",
            contacts_total * f,
            stor_dst_src,
        );
        let contact_load_prev_buf = mk("collision-contact-load-prev", n * f, stor_dst);
        let contact_load_out_buf = mk("collision-contact-load-out", n * f, stor_src);
        let deltas_buf = mk("collision-deltas", n * 3 * f, stor_src);
        let vel_deltas_buf = mk("collision-vel-deltas", n * 3 * f, stor_src);
        let deltas_rb = mk("collision-deltas-rb", n * 3 * f, read);
        let vel_deltas_rb = mk("collision-vel-deltas-rb", n * 3 * f, read);
        let contact_count_rb = mk("collision-contact-count-rb", n * f, read);
        let contact_partners_rb = mk("collision-contact-partners-rb", contacts_total * f, read);

        Ok(Self {
            device,
            queue,
            pipeline,
            bind_group_layout,
            capacity,
            cell_size,
            cell_radius_const,
            collision_restitution,
            adhesion,
            bonds,
            max_contacts_per_cell,
            world_half_xy,
            params_buf,
            positions_buf,
            velocities_buf,
            eff_radii_buf,
            max_axes_buf,
            headings_buf,
            pitches_buf,
            body_dims_buf,
            adhesion_types_buf,
            bond_partner_idx_buf,
            bond_stiffness_buf,
            bond_damping_buf,
            masses_buf,
            bond_rest_cos_buf,
            contact_count_buf,
            contact_partners_buf,
            contact_load_prev_buf,
            contact_load_out_buf,
            deltas_buf,
            vel_deltas_buf,
            deltas_rb,
            vel_deltas_rb,
            contact_count_rb,
            contact_partners_rb,
            pos_packed: Vec::new(),
            vel_packed: Vec::new(),
            eff_radii_m: RowMirror::new(),
            max_axes_m: RowMirror::new(),
            body_dims_m: RowMirror::new(),
            spike_rods_buf,
            spike_rods_m: RowMirror::new(),
            adhesion_types_m: RowMirror::new(),
            bond_partner_idx_m: RowMirror::new(),
            bond_stiffness_m: RowMirror::new(),
            bond_damping_m: RowMirror::new(),
            bond_rest_cos_m: RowMirror::new(),
            cells_bg: BindGroupCache::new(),
            apply_pipeline,
            apply_bind_group_layout,
            apply_params_buf,
            apply_bg: BindGroupCache::new(),
        })
    }

    pub fn upload_pitches(&self, pitches: &[f32]) {
        self.queue
            .write_buffer(&self.pitches_buf, 0, bytemuck::cast_slice(pitches));
    }

    /// Per cell `SPIKE_SLOTS` × (length, azimuth, elevation, complexity), with
    /// length 0 past the active spike count. Kept until the next upload.
    pub fn upload_spike_rods(&mut self, rods: &[[f32; 4]]) {
        self.spike_rods_m
            .upload(&self.queue, &self.spike_rods_buf, rods, crate::SPIKE_SLOTS);
    }

    /// Convenience wrapper — owns the encoder + submit + readback in one call.
    /// Used by tests and any callsite that doesn't need to share an encoder
    /// with neighboring dispatches. For the hot `--gpu-full` path, callers
    /// (see `World::resolve_collisions_gpu_pass1`) compose
    /// `dispatch_into` + `queue.submit` + `await_result` themselves and merge
    /// the cell-hash dispatch into the same encoder.
    #[allow(clippy::too_many_arguments)]
    pub fn compute(
        &mut self,
        positions: &[[f32; 3]],
        velocities: &[[f32; 3]],
        eff_radii: &[f32],
        max_axes: &[f32],
        headings: &[f32],
        body_dims: &[f32],
        adhesion_types: &[u32],
        bond_partner_idx: &[i32],
        bond_stiffness: &[f32],
        bond_damping: &[f32],
        masses: &[f32],
        bond_rest_cos: &[f32],
        cell_hash: &SpatialHashGpu,
    ) -> CollisionResult {
        let n = positions.len();
        if n == 0 {
            return CollisionResult {
                position_deltas: Vec::new(),
                velocity_deltas: Vec::new(),
                contact_count: Vec::new(),
                contact_partners: Vec::new(),
            };
        }
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("collision-encoder"),
            });
        self.dispatch_into(
            &mut encoder,
            positions,
            velocities,
            eff_radii,
            max_axes,
            headings,
            body_dims,
            adhesion_types,
            bond_partner_idx,
            bond_stiffness,
            bond_damping,
            masses,
            bond_rest_cos,
            cell_hash,
        );
        self.queue.submit(Some(encoder.finish()));
        self.await_result(n)
    }

    /// Phase 1 of the split pipeline — uploads, dispatch, copy-to-readback,
    /// all encoded into the caller-owned `encoder`. Caller must `queue.submit`
    /// the encoder and then call [`await_result`] to map + read the data.
    /// Stable uploads (`eff_radii`, `max_axes`, `adhesion_types`) are
    /// content-cached: skipped when the new slice is byte-identical to the
    /// last upload.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_into(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        positions: &[[f32; 3]],
        velocities: &[[f32; 3]],
        eff_radii: &[f32],
        max_axes: &[f32],
        headings: &[f32],
        body_dims: &[f32],
        adhesion_types: &[u32],
        bond_partner_idx: &[i32],
        bond_stiffness: &[f32],
        bond_damping: &[f32],
        masses: &[f32],
        bond_rest_cos: &[f32],
        cell_hash: &SpatialHashGpu,
    ) {
        let n = positions.len();
        assert!(n <= self.capacity, "collision capacity overflow");
        assert_eq!(velocities.len(), n, "velocities length mismatch");
        assert_eq!(adhesion_types.len(), n, "adhesion_types length mismatch");
        assert_eq!(masses.len(), n, "masses length mismatch");
        let bonds_total = n * self.bonds.bonds_per_cell as usize;
        let bond_pairs_total = bonds_total * self.bonds.bonds_per_cell as usize;
        assert_eq!(
            bond_rest_cos.len(),
            bond_pairs_total,
            "bond_rest_cos length mismatch"
        );
        assert_eq!(
            bond_partner_idx.len(),
            bonds_total,
            "bond_partner_idx length mismatch"
        );
        assert_eq!(
            bond_stiffness.len(),
            bonds_total,
            "bond_stiffness length mismatch"
        );
        assert_eq!(
            bond_damping.len(),
            bonds_total,
            "bond_damping length mismatch"
        );
        if n == 0 {
            return;
        }
        self.pos_packed.clear();
        self.pos_packed.reserve(n * 3);
        for p in positions {
            self.pos_packed.extend_from_slice(p);
        }
        self.vel_packed.clear();
        self.vel_packed.reserve(n * 3);
        for v in velocities {
            self.vel_packed.extend_from_slice(v);
        }
        let params = CollisionParams {
            num_cells: n as u32,
            cell_size: self.cell_size,
            cell_radius_const: self.cell_radius_const,
            collision_restitution: self.collision_restitution,
            world_half_x: self.world_half_xy[0],
            world_half_y: self.world_half_xy[1],
            adhesion_strength: self.adhesion.strength,
            adhesion_cross_type: self.adhesion.cross_type,
            adhesion_range_factor: self.adhesion.range_factor,
            bond_break_factor: self.bonds.break_factor,
            bonds_per_cell: self.bonds.bonds_per_cell,
            max_contacts_per_cell: self.max_contacts_per_cell,
            dt: 1.0 / crate::FIXED_TIMESTEP_HZ,
            bond_bend_stiffness: crate::BOND_BENDING_STIFFNESS,
            bond_bend_damping: crate::BOND_BENDING_DAMPING,
            max_spike_length: crate::MAX_SPIKE_LENGTH,
            bond_spring_limit: crate::BOND_SPRING_STABILITY_LIMIT,
            max_body_axis: crate::MAX_BODY_LENGTH
                .max(crate::MAX_BODY_WIDTH)
                .max(crate::MAX_BODY_HEIGHT),
            _pad1: 0,
            _pad2: 0,
        };
        self.queue
            .write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&params));
        self.queue.write_buffer(
            &self.positions_buf,
            0,
            bytemuck::cast_slice(&self.pos_packed),
        );
        self.queue.write_buffer(
            &self.velocities_buf,
            0,
            bytemuck::cast_slice(&self.vel_packed),
        );
        self.queue
            .write_buffer(&self.masses_buf, 0, bytemuck::cast_slice(masses));
        // Sprint 203: heading changes every tick (always upload); body_dims
        // only on morph (content-cached like eff_radii / max_axes).
        self.queue
            .write_buffer(&self.headings_buf, 0, bytemuck::cast_slice(headings));
        self.body_dims_m
            .upload(&self.queue, &self.body_dims_buf, body_dims, 3);
        let bpc2 = self.bonds.bonds_per_cell as usize * self.bonds.bonds_per_cell as usize;
        self.bond_rest_cos_m
            .upload(&self.queue, &self.bond_rest_cos_buf, bond_rest_cos, bpc2);
        // Content-cached stable uploads — `eff_radii` / `max_axes` change on
        // `apply_morph` (rare), `adhesion_types` only on mutation. Comparing
        // the slice is ~1 µs at 1.5k cells, vs ~30 µs for `queue.write_buffer`.
        self.eff_radii_m
            .upload(&self.queue, &self.eff_radii_buf, eff_radii, 1);
        self.max_axes_m
            .upload(&self.queue, &self.max_axes_buf, max_axes, 1);
        self.adhesion_types_m
            .upload(&self.queue, &self.adhesion_types_buf, adhesion_types, 1);
        let bpc = self.bonds.bonds_per_cell as usize;
        self.bond_partner_idx_m.upload(
            &self.queue,
            &self.bond_partner_idx_buf,
            bond_partner_idx,
            bpc,
        );
        self.bond_stiffness_m
            .upload(&self.queue, &self.bond_stiffness_buf, bond_stiffness, bpc);
        self.bond_damping_m
            .upload(&self.queue, &self.bond_damping_buf, bond_damping, bpc);
        // Atomic counters and the partners array start clean each dispatch.
        let contacts_total = n * self.max_contacts_per_cell as usize;
        encoder.clear_buffer(&self.contact_count_buf, 0, Some((n * 4) as u64));
        encoder.clear_buffer(
            &self.contact_partners_buf,
            0,
            Some((contacts_total * 4) as u64),
        );

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("collision-bg"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.positions_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.eff_radii_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.max_axes_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: cell_hash.offsets_buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: cell_hash.sorted_buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: self.deltas_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: self.velocities_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: self.vel_deltas_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: self.adhesion_types_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 10,
                    resource: self.bond_partner_idx_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 11,
                    resource: self.bond_stiffness_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 12,
                    resource: self.bond_damping_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 13,
                    resource: self.contact_count_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 14,
                    resource: self.contact_partners_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 15,
                    resource: self.masses_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 16,
                    resource: self.bond_rest_cos_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 17,
                    resource: self.headings_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 18,
                    resource: self.body_dims_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 19,
                    resource: self.contact_load_prev_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 20,
                    resource: self.contact_load_out_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 21,
                    resource: self.pitches_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 22,
                    resource: self.spike_rods_buf.as_entire_binding(),
                },
            ],
        });

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("collision-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups((n as u32).div_ceil(64), 1, 1);
        }
        let bytes = (n as u64) * 3 * 4;
        let count_bytes = (n as u64) * 4;
        let partners_bytes = (n as u64) * (self.max_contacts_per_cell as u64) * 4;
        // shortcut: loads stay keyed by slot, so after a death compaction a
        // moved cell splits by its slot's old load for one tick (still the
        // same value at both ends of a pair, so momentum holds).
        encoder.copy_buffer_to_buffer(
            &self.contact_load_out_buf,
            0,
            &self.contact_load_prev_buf,
            0,
            count_bytes,
        );
        encoder.copy_buffer_to_buffer(&self.deltas_buf, 0, &self.deltas_rb, 0, bytes);
        encoder.copy_buffer_to_buffer(&self.vel_deltas_buf, 0, &self.vel_deltas_rb, 0, bytes);
        encoder.copy_buffer_to_buffer(
            &self.contact_count_buf,
            0,
            &self.contact_count_rb,
            0,
            count_bytes,
        );
        encoder.copy_buffer_to_buffer(
            &self.contact_partners_buf,
            0,
            &self.contact_partners_rb,
            0,
            partners_bytes,
        );
    }

    /// Variant of [`dispatch_into`] that reads `positions` / `velocities`
    /// directly from the persistent `CellsGpu` buffers instead of uploading
    /// them from CPU slices. After `run_brain_act` finishes (and the
    /// post-step `download_full_batch_into` sync), those two buffers hold
    /// the same values the CPU mirror has, and no CPU phase between
    /// `step` and `resolve_collisions` mutates them — so re-uploading is
    /// pure waste.
    ///
    /// `eff_radii` is still passed as a slice and uploaded through the
    /// internal cached buffer: `apply_morph` can change a cell's
    /// `phenotype.effective_radius()` between `brain_act` (which uploaded
    /// the previous-tick eff_radii to `cells.eff_radius_buf`) and this
    /// dispatch, so binding `cells.eff_radius_buffer()` directly would
    /// feed stale values to the pair_r threshold.
    /// `max_axes` / `adhesion_types` follow the same S191 content-cache
    /// path — most ticks skip the upload.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_into_cells(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        cells_gpu: &CellsGpu,
        n: usize,
        eff_radii: &[f32],
        max_axes: &[f32],
        body_dims: &[f32],
        adhesion_types: &[u32],
        bond_partner_idx: &[i32],
        bond_stiffness: &[f32],
        bond_damping: &[f32],
        bond_rest_cos: &[f32],
        cell_hash: &SpatialHashGpu,
    ) {
        assert!(n <= self.capacity, "collision capacity overflow");
        assert_eq!(eff_radii.len(), n, "eff_radii length mismatch");
        assert_eq!(adhesion_types.len(), n, "adhesion_types length mismatch");
        let bonds_total = n * self.bonds.bonds_per_cell as usize;
        let bond_pairs_total = bonds_total * self.bonds.bonds_per_cell as usize;
        assert_eq!(
            bond_rest_cos.len(),
            bond_pairs_total,
            "bond_rest_cos length mismatch"
        );
        assert_eq!(
            bond_partner_idx.len(),
            bonds_total,
            "bond_partner_idx length mismatch"
        );
        assert_eq!(
            bond_stiffness.len(),
            bonds_total,
            "bond_stiffness length mismatch"
        );
        assert_eq!(
            bond_damping.len(),
            bonds_total,
            "bond_damping length mismatch"
        );
        if n == 0 {
            return;
        }
        let params = CollisionParams {
            num_cells: n as u32,
            cell_size: self.cell_size,
            cell_radius_const: self.cell_radius_const,
            collision_restitution: self.collision_restitution,
            world_half_x: self.world_half_xy[0],
            world_half_y: self.world_half_xy[1],
            adhesion_strength: self.adhesion.strength,
            adhesion_cross_type: self.adhesion.cross_type,
            adhesion_range_factor: self.adhesion.range_factor,
            bond_break_factor: self.bonds.break_factor,
            bonds_per_cell: self.bonds.bonds_per_cell,
            max_contacts_per_cell: self.max_contacts_per_cell,
            dt: 1.0 / crate::FIXED_TIMESTEP_HZ,
            bond_bend_stiffness: crate::BOND_BENDING_STIFFNESS,
            bond_bend_damping: crate::BOND_BENDING_DAMPING,
            max_spike_length: crate::MAX_SPIKE_LENGTH,
            bond_spring_limit: crate::BOND_SPRING_STABILITY_LIMIT,
            max_body_axis: crate::MAX_BODY_LENGTH
                .max(crate::MAX_BODY_WIDTH)
                .max(crate::MAX_BODY_HEIGHT),
            _pad1: 0,
            _pad2: 0,
        };
        self.queue
            .write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&params));
        let bpc2 = self.bonds.bonds_per_cell as usize * self.bonds.bonds_per_cell as usize;
        self.bond_rest_cos_m
            .upload(&self.queue, &self.bond_rest_cos_buf, bond_rest_cos, bpc2);
        // Content-cached stable uploads — same logic as `dispatch_into`.
        self.eff_radii_m
            .upload(&self.queue, &self.eff_radii_buf, eff_radii, 1);
        self.max_axes_m
            .upload(&self.queue, &self.max_axes_buf, max_axes, 1);
        self.adhesion_types_m
            .upload(&self.queue, &self.adhesion_types_buf, adhesion_types, 1);
        let bpc = self.bonds.bonds_per_cell as usize;
        self.bond_partner_idx_m.upload(
            &self.queue,
            &self.bond_partner_idx_buf,
            bond_partner_idx,
            bpc,
        );
        self.bond_stiffness_m
            .upload(&self.queue, &self.bond_stiffness_buf, bond_stiffness, bpc);
        self.bond_damping_m
            .upload(&self.queue, &self.bond_damping_buf, bond_damping, bpc);
        let contacts_total = n * self.max_contacts_per_cell as usize;
        encoder.clear_buffer(&self.contact_count_buf, 0, Some((n * 4) as u64));
        encoder.clear_buffer(
            &self.contact_partners_buf,
            0,
            Some((contacts_total * 4) as u64),
        );
        // Sprint 203: body_dims content-cached (changes on morph only). Heading
        // is bound from the persistent cells buffer (holds the post-step value).
        self.body_dims_m
            .upload(&self.queue, &self.body_dims_buf, body_dims, 3);

        // Positions / velocities / mass / heading come from the persistent
        // `CellsGpu` buffers (uploaded in brain_act); eff_radii stays on the
        // internal content-cached buffer (see the doc comment above).
        let bind_group = self.cells_bg.get(
            &self.device,
            &self.bind_group_layout,
            "collision-bg-cells",
            &[
                &self.params_buf,
                cells_gpu.position_buffer(),
                &self.eff_radii_buf,
                &self.max_axes_buf,
                cell_hash.offsets_buffer(),
                cell_hash.sorted_buffer(),
                &self.deltas_buf,
                cells_gpu.velocities_buffer(),
                &self.vel_deltas_buf,
                &self.adhesion_types_buf,
                &self.bond_partner_idx_buf,
                &self.bond_stiffness_buf,
                &self.bond_damping_buf,
                &self.contact_count_buf,
                &self.contact_partners_buf,
                cells_gpu.mass_buffer(),
                &self.bond_rest_cos_buf,
                cells_gpu.heading_buffer(),
                &self.body_dims_buf,
                &self.contact_load_prev_buf,
                &self.contact_load_out_buf,
                cells_gpu.pitch_buffer(),
                &self.spike_rods_buf,
            ],
        );

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("collision-pass-cells"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, bind_group, &[]);
            pass.dispatch_workgroups((n as u32).div_ceil(64), 1, 1);
        }
        let bytes = (n as u64) * 3 * 4;
        let count_bytes = (n as u64) * 4;
        let partners_bytes = (n as u64) * (self.max_contacts_per_cell as u64) * 4;
        // shortcut: loads stay keyed by slot, so after a death compaction a
        // moved cell splits by its slot's old load for one tick (still the
        // same value at both ends of a pair, so momentum holds).
        encoder.copy_buffer_to_buffer(
            &self.contact_load_out_buf,
            0,
            &self.contact_load_prev_buf,
            0,
            count_bytes,
        );
        encoder.copy_buffer_to_buffer(&self.deltas_buf, 0, &self.deltas_rb, 0, bytes);
        encoder.copy_buffer_to_buffer(&self.vel_deltas_buf, 0, &self.vel_deltas_rb, 0, bytes);
        encoder.copy_buffer_to_buffer(
            &self.contact_count_buf,
            0,
            &self.contact_count_rb,
            0,
            count_bytes,
        );
        encoder.copy_buffer_to_buffer(
            &self.contact_partners_buf,
            0,
            &self.contact_partners_rb,
            0,
            partners_bytes,
        );
    }

    /// On-device Phase 2: `position += delta`, `velocity += vel_delta`, then
    /// cap `|v|` at `max_speed × velocity_cap_factor`, written in place into
    /// `cells_gpu`'s position / velocity buffers. Record after
    /// [`dispatch_into_cells`] (same or later submission); the delta readback
    /// copies it recorded are unaffected because they snapshot the deltas,
    /// not the positions.
    pub fn apply_deltas_into(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        cells_gpu: &CellsGpu,
        n: usize,
        velocity_cap_factor: f32,
    ) {
        assert!(n <= self.capacity, "collision capacity overflow");
        if n == 0 {
            return;
        }
        let params = ApplyDeltasParams {
            num_cells: n as u32,
            velocity_cap_factor,
            _pad0: 0,
            _pad1: 0,
        };
        self.queue
            .write_buffer(&self.apply_params_buf, 0, bytemuck::bytes_of(&params));
        let bind_group = self.apply_bg.get(
            &self.device,
            &self.apply_bind_group_layout,
            "collision-apply-bg",
            &[
                &self.apply_params_buf,
                cells_gpu.position_buffer(),
                cells_gpu.velocities_buffer(),
                &self.deltas_buf,
                &self.vel_deltas_buf,
                cells_gpu.max_speed_buffer(),
            ],
        );
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("collision-apply-pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.apply_pipeline);
        pass.set_bind_group(0, bind_group, &[]);
        pass.dispatch_workgroups((n as u32).div_ceil(64), 1, 1);
    }

    /// Phase 2 — poll + map + extract. Caller must have submitted the
    /// encoder from [`dispatch_into`] before calling this.
    pub fn await_result(&self, n: usize) -> CollisionResult {
        if n == 0 {
            return CollisionResult {
                position_deltas: Vec::new(),
                velocity_deltas: Vec::new(),
                contact_count: Vec::new(),
                contact_partners: Vec::new(),
            };
        }
        let bytes = (n as u64) * 3 * 4;
        let count_bytes = (n as u64) * 4;
        let partners_bytes = (n as u64) * (self.max_contacts_per_cell as u64) * 4;
        let pos_slice = self.deltas_rb.slice(0..bytes);
        let vel_slice = self.vel_deltas_rb.slice(0..bytes);
        let count_slice = self.contact_count_rb.slice(0..count_bytes);
        let partners_slice = self.contact_partners_rb.slice(0..partners_bytes);
        pos_slice.map_async(wgpu::MapMode::Read, |_| {});
        vel_slice.map_async(wgpu::MapMode::Read, |_| {});
        count_slice.map_async(wgpu::MapMode::Read, |_| {});
        partners_slice.map_async(wgpu::MapMode::Read, |_| {});
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        let pos_data = pos_slice.get_mapped_range().unwrap();
        let vel_data = vel_slice.get_mapped_range().unwrap();
        let count_data = count_slice.get_mapped_range().unwrap();
        let partners_data = partners_slice.get_mapped_range().unwrap();
        let pf: &[f32] = bytemuck::cast_slice(&pos_data);
        let vf: &[f32] = bytemuck::cast_slice(&vel_data);
        let pos_out: Vec<[f32; 3]> = (0..n)
            .map(|i| [pf[i * 3], pf[i * 3 + 1], pf[i * 3 + 2]])
            .collect();
        let vel_out: Vec<[f32; 3]> = (0..n)
            .map(|i| [vf[i * 3], vf[i * 3 + 1], vf[i * 3 + 2]])
            .collect();
        let contact_count: Vec<u32> = bytemuck::cast_slice::<u8, u32>(&count_data).to_vec();
        let contact_partners: Vec<u32> = bytemuck::cast_slice::<u8, u32>(&partners_data).to_vec();
        drop(pos_data);
        drop(vel_data);
        drop(count_data);
        drop(partners_data);
        self.deltas_rb.unmap();
        self.vel_deltas_rb.unmap();
        self.contact_count_rb.unmap();
        self.contact_partners_rb.unmap();
        CollisionResult {
            position_deltas: pos_out,
            velocity_deltas: vel_out,
            contact_count,
            contact_partners,
        }
    }
}
