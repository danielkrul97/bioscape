use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use super::*;

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, Pod, Zeroable)]
struct ScaleParams {
    num_cells: u32,
    cap: f32,
    decay: f32,
    gs_strength: f32,
    floor: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

/// Sprint 138 homeostatic synaptic scaling pass. Runs every
/// `SCALING_PERIOD_TICKS` against `CellsGpu::brain_weights_buf` — row-wise
/// L2 norm cap on `w1` and `w2`. Single shader, single binding to the
/// shared brain weights buffer plus a uniform params block.
pub struct SynapticScaleGpu {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    pipeline: wgpu::ComputePipeline,
    pipeline_gs: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    params_buf: wgpu::Buffer,
    bg: BindGroupCache,
}

impl SynapticScaleGpu {
    pub fn with_context(ctx: &GpuContext) -> Result<Self, String> {
        Self::with_device_inner(Arc::clone(&ctx.device), Arc::clone(&ctx.queue))
    }

    pub fn new() -> Result<Self, String> {
        let ctx = GpuContext::new()?;
        Self::with_device_inner(ctx.device, ctx.queue)
    }

    fn with_device_inner(
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
    ) -> Result<Self, String> {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("synaptic_scale"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("../../shaders/synaptic_scale.wgsl").into(),
            ),
        });
        let entries = [
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ];
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("synaptic-scale-bgl"),
            entries: &entries,
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("synaptic-scale-pl"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("synaptic-scale-pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("synaptic_scale"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let pipeline_gs = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("synaptic-scale-gs-pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("gram_schmidt"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("synaptic-scale-params"),
            contents: bytemuck::bytes_of(&ScaleParams::default()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        Ok(Self {
            device,
            queue,
            pipeline,
            pipeline_gs,
            bind_group_layout,
            params_buf,
            bg: BindGroupCache::new(),
        })
    }

    pub fn dispatch(
        &mut self,
        cells_gpu: &CellsGpu,
        n: usize,
        cap: f32,
        decay: f32,
        gs_strength: f32,
        floor: f32,
        hidden_n: &wgpu::Buffer,
    ) {
        if n == 0 {
            return;
        }
        let params = ScaleParams {
            num_cells: n as u32,
            cap,
            decay,
            gs_strength,
            floor,
            ..ScaleParams::default()
        };
        self.queue
            .write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&params));
        let bind_group = self.bg.get(
            &self.device,
            &self.bind_group_layout,
            "synaptic-scale-bg",
            &[&self.params_buf, cells_gpu.brain_weights_buffer(), hidden_n],
        );
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("synaptic-scale-encoder"),
            });
        if gs_strength > 0.0 {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("synaptic-scale-gs-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline_gs);
            pass.set_bind_group(0, bind_group, &[]);
            pass.dispatch_workgroups(((n as u32) + 63) / 64, 1, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("synaptic-scale-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, bind_group, &[]);
            // 1 workgroup = 1 cell (weight block staged in workgroup memory).
            pass.dispatch_workgroups(n as u32, 1, 1);
        }
        self.queue.submit(Some(encoder.finish()));
    }
}
