use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use super::*;

// Wave J: GPU food rejection sampling. K parallel attempts → CPU picks valid
// candidates up to per-tick spawn budget. World map + obstacle mask uploaded
// once at init (rebuilt on maze curriculum changes via `upload_obstacle`);
// per-thread xoshiro state mutates across dispatches for fresh streams.

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, Pod, Zeroable)]
pub struct FoodSpawnParamsGpu {
    pub num_attempts: u32,
    pub rejection_strength: f32,
    pub eat_radius: f32,
    pub cell_size: f32,
    pub world_half_x: f32,
    pub world_half_y: f32,
    pub world_half_z: f32,
    pub num_cells: u32,
    pub world_map_nx: u32,
    pub world_map_ny: u32,
    pub world_map_nz: u32,
    pub obstacle_active: u32,
    pub obstacle_nx: u32,
    pub obstacle_ny: u32,
    pub obstacle_nz: u32,
    /// Patch wavenumber along y; `food_patch_scale_x` is the x one. Both
    /// come from `periodic_wavenumber` so the pattern is seamless on the torus.
    pub food_patch_scale_y: f32,
    /// Sprint 207: current generation — drives the drifting patch pattern in
    /// `food_spawn.wgsl`. The remaining three mirror the `FOOD_PATCH_*`
    /// constants. Four added fields keep the struct 16-byte aligned (80 B).
    pub generation: u32,
    pub food_patch_contrast: f32,
    pub food_patch_scale_x: f32,
    pub food_patch_drift: f32,
    /// `1` gates spawn acceptance by the uploaded `ResourceField` (binding 10);
    /// `0` skips the sample and its RNG draw entirely. Four fields keep the
    /// struct 16-byte aligned (96 B).
    pub regrowth_enabled: u32,
    pub regrowth_nx: u32,
    pub regrowth_ny: u32,
    pub regrowth_cell_size: f32,
}

#[derive(Debug, Clone, Default)]
pub struct FoodSpawnResult {
    pub candidate_positions: Vec<[f32; 3]>,
    pub valid_mask: Vec<u32>,
}

pub struct FoodSpawnGpu {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    /// Per-attempt xoshiro128++ state (vec4<u32>). Sized at construction;
    /// callers reseed via `seed_attempts` when the dispatch count changes
    /// or when reproducibility resets (e.g. `--checkpoint` load).
    capacity: usize,
    /// Number of u32 entries currently sitting in `world_map_buf` /
    /// `obstacle_mask_buf`. Both buffers are sized to the maximum supported
    /// grid res; uploads update a leading slice.
    params_buf: wgpu::Buffer,
    xoshiro_buf: wgpu::Buffer,
    world_map_buf: wgpu::Buffer,
    obstacle_buf: wgpu::Buffer,
    regrowth_buf: wgpu::Buffer,
    regrowth_capacity: usize,
    candidates_buf: wgpu::Buffer,
    valid_mask_buf: wgpu::Buffer,
    candidates_rb: wgpu::Buffer,
    valid_mask_rb: wgpu::Buffer,
    cell_capacity: usize,
    cell_positions_buf: wgpu::Buffer,
    cell_max_axes_buf: wgpu::Buffer,
    pos_packed: Vec<f32>,
    /// Attempt count of the dispatch recorded by the last `record` and not
    /// yet read back by `await_result`.
    pending_attempts: Option<usize>,
    bg: BindGroupCache,
}

impl FoodSpawnGpu {
    pub fn with_context(
        ctx: &GpuContext,
        capacity: usize,
        cell_capacity: usize,
        world_map_size: u64,
        obstacle_mask_size: u64,
        regrowth_size: u64,
    ) -> Result<Self, String> {
        Self::with_device_inner(
            Arc::clone(&ctx.device),
            Arc::clone(&ctx.queue),
            capacity,
            cell_capacity,
            world_map_size,
            obstacle_mask_size,
            regrowth_size,
        )
    }

    pub fn new(
        capacity: usize,
        cell_capacity: usize,
        world_map_size: u64,
        obstacle_mask_size: u64,
        regrowth_size: u64,
    ) -> Result<Self, String> {
        let ctx = GpuContext::new()?;
        Self::with_device_inner(
            ctx.device,
            ctx.queue,
            capacity,
            cell_capacity,
            world_map_size,
            obstacle_mask_size,
            regrowth_size,
        )
    }

    fn with_device_inner(
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        capacity: usize,
        cell_capacity: usize,
        world_map_size: u64,
        obstacle_mask_size: u64,
        regrowth_size: u64,
    ) -> Result<Self, String> {
        assert!(capacity > 0, "food_spawn capacity must be > 0");
        assert!(cell_capacity > 0, "food_spawn cell capacity must be > 0");
        assert!(world_map_size > 0, "world_map_size must be > 0");
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("food-spawn"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../../shaders/food_spawn.wgsl").into()),
        });
        // 11 bindings: 1 uniform + 10 storage. Read-write: xoshiro (1),
        // candidates (8), valid_mask (9). Read-only: everything else.
        let entries: Vec<wgpu::BindGroupLayoutEntry> = (0..11)
            .map(|i| {
                let ty = if i == 0 {
                    wgpu::BufferBindingType::Uniform
                } else if i == 1 || i == 8 || i == 9 {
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
            label: Some("food-spawn-bgl"),
            entries: &entries,
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("food-spawn-pl"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("food-spawn-pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("food_spawn"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("food-spawn-params"),
            contents: bytemuck::bytes_of(&FoodSpawnParamsGpu::default()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let f = std::mem::size_of::<f32>() as u64;
        let u4 = std::mem::size_of::<[u32; 4]>() as u64;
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
        let k = capacity as u64;
        let xoshiro_buf = mk("food-spawn-xoshiro", k * u4, stor_dst);
        let world_map_buf = mk("food-spawn-world-map", world_map_size * f, stor_dst);
        // Obstacle mask may be empty when --maze is not used; allocate at
        // least 4 bytes so the binding is valid even when unused.
        let mask_size = obstacle_mask_size.max(1) * 4;
        let obstacle_buf = mk("food-spawn-obstacle", mask_size, stor_dst);
        let regrowth_buf = mk("food-spawn-regrowth", regrowth_size.max(1) * f, stor_dst);
        let candidates_buf = mk("food-spawn-candidates", k * 3 * f, stor_dst_src);
        let valid_mask_buf = mk("food-spawn-valid-mask", k * 4, stor_dst_src);
        let candidates_rb = mk("food-spawn-candidates-rb", k * 3 * f, read);
        let valid_mask_rb = mk("food-spawn-valid-mask-rb", k * 4, read);
        let nc = cell_capacity as u64;
        let cell_positions_buf = mk("food-spawn-cell-positions", nc * 3 * f, stor_dst);
        let cell_max_axes_buf = mk("food-spawn-cell-max-axes", nc * f, stor_dst);

        Ok(Self {
            device,
            queue,
            pipeline,
            bind_group_layout,
            capacity,
            params_buf,
            xoshiro_buf,
            world_map_buf,
            obstacle_buf,
            regrowth_buf,
            regrowth_capacity: regrowth_size as usize,
            candidates_buf,
            valid_mask_buf,
            candidates_rb,
            valid_mask_rb,
            cell_capacity,
            cell_positions_buf,
            cell_max_axes_buf,
            pos_packed: Vec::new(),
            pending_attempts: None,
            bg: BindGroupCache::new(),
        })
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Upload `K × vec4<u32>` xoshiro seeds. Caller derives these from a
    /// CPU RNG so the per-attempt streams stay deterministic with the seed.
    pub fn seed_attempts(&self, seeds: &[[u32; 4]]) {
        assert!(seeds.len() <= self.capacity, "food-spawn seed overflow");
        self.queue
            .write_buffer(&self.xoshiro_buf, 0, bytemuck::cast_slice(seeds));
    }

    /// Upload the static world-map richness field. Called once per init
    /// (and again on `WorldMap` rebuild — none today). Layout is flat
    /// `field[zi * nx * ny + yi * nx + xi]`, matching `WorldMap.field`.
    pub fn upload_world_map(&self, field: &[f32]) {
        self.queue
            .write_buffer(&self.world_map_buf, 0, bytemuck::cast_slice(field));
    }

    /// Upload an obstacle mask (`1u` = blocked). Skipped when maze is off —
    /// the buffer still exists (1 u32 placeholder) and `obstacle_active`
    /// param flag gates the shader-side sample.
    pub fn upload_obstacle(&self, mask: &[u32]) {
        if mask.is_empty() {
            return;
        }
        self.queue
            .write_buffer(&self.obstacle_buf, 0, bytemuck::cast_slice(mask));
    }

    /// Upload the `ResourceField` values (row-major `y * nx + x`). Only read
    /// by the shader when `regrowth_enabled == 1`.
    pub fn upload_regrowth(&self, field: &[f32]) {
        assert!(
            field.len() <= self.regrowth_capacity,
            "food-spawn regrowth field overflow"
        );
        if field.is_empty() {
            return;
        }
        self.queue
            .write_buffer(&self.regrowth_buf, 0, bytemuck::cast_slice(field));
    }

    #[allow(clippy::too_many_arguments)]
    pub fn compute(
        &mut self,
        num_attempts: usize,
        cell_positions: &[[f32; 3]],
        cell_max_axes: &[f32],
        cell_hash: &SpatialHashGpu,
        params: FoodSpawnParamsGpu,
    ) -> FoodSpawnResult {
        let n_cells = cell_positions.len();
        if !self.prepare(num_attempts, n_cells, cell_max_axes, params) {
            return FoodSpawnResult::default();
        }
        self.pos_packed.clear();
        self.pos_packed.reserve(n_cells * 3);
        for p in cell_positions {
            self.pos_packed.extend_from_slice(p);
        }
        if n_cells > 0 {
            self.queue.write_buffer(
                &self.cell_positions_buf,
                0,
                bytemuck::cast_slice(&self.pos_packed),
            );
        }

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("food-spawn-encoder"),
            });
        self.record(&mut encoder, num_attempts, cell_hash);
        self.queue.submit(Some(encoder.finish()));
        self.await_result()
    }

    /// Fused-tick variant of `compute`: cell positions are copied on-device
    /// from `cells_gpu` and the pass + readback copies are recorded into the
    /// caller's encoder without submitting. `seed_attempts` is still a
    /// separate call made beforehand. Pair with `await_result` after the
    /// caller's submit; zero attempts records nothing.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_from_cells(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        cells_gpu: &CellsGpu,
        num_attempts: usize,
        n_cells: usize,
        cell_max_axes: &[f32],
        cell_hash: &SpatialHashGpu,
        params: FoodSpawnParamsGpu,
    ) {
        if !self.prepare(num_attempts, n_cells, cell_max_axes, params) {
            return;
        }
        if n_cells > 0 {
            encoder.copy_buffer_to_buffer(
                cells_gpu.position_buffer(),
                0,
                &self.cell_positions_buf,
                0,
                (n_cells as u64) * 3 * 4,
            );
        }
        self.record(encoder, num_attempts, cell_hash);
    }

    /// Validates, writes params and uploads the per-cell max axes. Returns
    /// `false` when there is nothing to dispatch.
    fn prepare(
        &mut self,
        num_attempts: usize,
        n_cells: usize,
        cell_max_axes: &[f32],
        params: FoodSpawnParamsGpu,
    ) -> bool {
        assert!(
            num_attempts <= self.capacity,
            "food-spawn dispatch overflow"
        );
        assert_eq!(cell_max_axes.len(), n_cells, "max_axes length mismatch");
        self.pending_attempts = None;
        if num_attempts == 0 {
            return false;
        }
        assert!(n_cells <= self.cell_capacity, "food-spawn cell overflow");

        let mut params = params;
        params.num_attempts = num_attempts as u32;
        params.num_cells = n_cells as u32;
        self.queue
            .write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&params));
        if n_cells > 0 {
            self.queue.write_buffer(
                &self.cell_max_axes_buf,
                0,
                bytemuck::cast_slice(cell_max_axes),
            );
        }
        true
    }

    /// Records the pass and the readback copies for `num_attempts` attempts.
    fn record(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        num_attempts: usize,
        cell_hash: &SpatialHashGpu,
    ) {
        // candidates / valid_mask are fully overwritten by every thread, so
        // they need no clearing between dispatches.
        let bind_group = self.bg.get(
            &self.device,
            &self.bind_group_layout,
            "food-spawn-bg",
            &[
                &self.params_buf,
                &self.xoshiro_buf,
                &self.world_map_buf,
                &self.obstacle_buf,
                &self.cell_positions_buf,
                &self.cell_max_axes_buf,
                cell_hash.offsets_buffer(),
                cell_hash.sorted_buffer(),
                &self.candidates_buf,
                &self.valid_mask_buf,
                &self.regrowth_buf,
            ],
        );
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("food-spawn-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, bind_group, &[]);
            let workgroups = (num_attempts as u32).div_ceil(64);
            pass.dispatch_workgroups(workgroups, 1, 1);
        }
        let pos_bytes = (num_attempts as u64) * 3 * 4;
        let mask_bytes = (num_attempts as u64) * 4;
        encoder.copy_buffer_to_buffer(&self.candidates_buf, 0, &self.candidates_rb, 0, pos_bytes);
        encoder.copy_buffer_to_buffer(&self.valid_mask_buf, 0, &self.valid_mask_rb, 0, mask_bytes);
        self.pending_attempts = Some(num_attempts);
    }

    /// Map and read the candidates of the last recorded dispatch (blocks
    /// until the GPU finished it). Empty when nothing was recorded.
    pub fn await_result(&mut self) -> FoodSpawnResult {
        let Some(num_attempts) = self.pending_attempts.take() else {
            return FoodSpawnResult::default();
        };
        let pos_bytes = (num_attempts as u64) * 3 * 4;
        let mask_bytes = (num_attempts as u64) * 4;
        let pos_slice = self.candidates_rb.slice(0..pos_bytes);
        let mask_slice = self.valid_mask_rb.slice(0..mask_bytes);
        pos_slice.map_async(wgpu::MapMode::Read, |_| {});
        mask_slice.map_async(wgpu::MapMode::Read, |_| {});
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        let pos_data = pos_slice.get_mapped_range().unwrap();
        let mask_data = mask_slice.get_mapped_range().unwrap();
        let pf: &[f32] = bytemuck::cast_slice(&pos_data);
        let mf: &[u32] = bytemuck::cast_slice(&mask_data);
        let candidates: Vec<[f32; 3]> = (0..num_attempts)
            .map(|i| [pf[i * 3], pf[i * 3 + 1], pf[i * 3 + 2]])
            .collect();
        let mask: Vec<u32> = mf.to_vec();
        drop(pos_data);
        drop(mask_data);
        self.candidates_rb.unmap();
        self.valid_mask_rb.unmap();
        FoodSpawnResult {
            candidate_positions: candidates,
            valid_mask: mask,
        }
    }
}
