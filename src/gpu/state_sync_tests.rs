//! Slot-reset and checkpoint-sync paths of the persistent GPU state.

use super::*;
use crate::test_helpers::base_cell;
use crate::{BRAIN_HIDDEN, BRAIN_OUTPUTS, IZH_V_REST, WORLD_HALF};

fn try_ctx() -> Option<GpuContext> {
    match GpuContext::new() {
        Ok(c) => Some(c),
        Err(e) => {
            eprintln!("skip: no GPU adapter ({e})");
            None
        }
    }
}

fn read_f32(ctx: &GpuContext, buf: &wgpu::Buffer, offset_floats: usize, count: usize) -> Vec<f32> {
    let bytes = (count * 4) as u64;
    let rb = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("test-rb"),
        size: bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    enc.copy_buffer_to_buffer(buf, (offset_floats * 4) as u64, &rb, 0, bytes);
    ctx.queue.submit(Some(enc.finish()));
    rb.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    ctx.device
        .poll(wgpu::PollType::wait_indefinitely())
        .unwrap();
    let out = bytemuck::cast_slice::<u8, f32>(&rb.slice(..).get_mapped_range().unwrap()).to_vec();
    rb.unmap();
    out
}

#[test]
fn child_slot_reset_restores_membrane_recovery_and_extra_buffers() {
    let Some(ctx) = try_ctx() else { return };
    let cap = 4;
    let cells = CellsGpu::with_context(&ctx, cap);
    let excitability = ExcitabilityGpu::with_context(&ctx, cap).unwrap();
    let per_slot = (BRAIN_HIDDEN * 4) as u64;
    // Garbage in slots 1 and 2: the reset must touch slot 2 only.
    let garbage = vec![7.5_f32; BRAIN_HIDDEN * 2];
    let off = per_slot;
    ctx.queue
        .write_buffer(cells.membrane_buffer(), off, bytemuck::cast_slice(&garbage));
    ctx.queue
        .write_buffer(cells.recovery_buffer(), off, bytemuck::cast_slice(&garbage));
    ctx.queue.write_buffer(
        excitability.activity_buffer(),
        off,
        bytemuck::cast_slice(&garbage),
    );

    let child = base_cell();
    cells.upload_child_slots(2, &[child], &[(excitability.activity_buffer(), per_slot)]);

    let membrane = read_f32(&ctx, cells.membrane_buffer(), 0, cap * BRAIN_HIDDEN);
    let recovery = read_f32(&ctx, cells.recovery_buffer(), 0, cap * BRAIN_HIDDEN);
    let activity = read_f32(&ctx, excitability.activity_buffer(), 0, cap * BRAIN_HIDDEN);
    for h in 0..BRAIN_HIDDEN {
        let s1 = BRAIN_HIDDEN + h;
        let s2 = 2 * BRAIN_HIDDEN + h;
        assert_eq!(membrane[s1], 7.5, "slot 1 membrane must be untouched");
        assert_eq!(recovery[s1], 7.5, "slot 1 recovery must be untouched");
        assert_eq!(activity[s1], 7.5, "slot 1 activity must be untouched");
        assert_eq!(membrane[s2], IZH_V_REST, "newborn membrane must rest");
        assert_eq!(recovery[s2], 0.0, "newborn recovery must be zero");
        assert_eq!(activity[s2], 0.0, "newborn activity EMA must be zero");
    }
}

#[test]
fn upload_recurrent_state_roundtrips_hidden_and_outputs() {
    let Some(ctx) = try_ctx() else { return };
    let cells = CellsGpu::with_context(&ctx, 3);
    let mut src: Vec<crate::Cell> = (0..3).map(|_| base_cell()).collect();
    for (i, c) in src.iter_mut().enumerate() {
        for h in 0..BRAIN_HIDDEN {
            c.last_hidden[h] = (i * 100 + h) as f32;
        }
        for o in 0..BRAIN_OUTPUTS {
            c.last_outputs[o] = -((i * 100 + o) as f32);
        }
    }
    cells.upload_recurrent_state(src.iter());
    let (hidden, outputs) = cells.download_hidden_outputs(3);
    for i in 0..3 {
        assert_eq!(hidden[i], src[i].last_hidden);
        assert_eq!(outputs[i], src[i].last_outputs);
    }
}

#[test]
fn field_upload_grid_roundtrips_and_download_blocking_drains_kick() {
    let Some(ctx) = try_ctx() else { return };
    let res = [8usize, 4, 2];
    let mut field = FieldGpu::with_context(&ctx, res, WORLD_HALF, 4).unwrap();
    let n = res[0] * res[1] * res[2];
    let pattern: Vec<f32> = (0..n).map(|i| i as f32 * 0.25 - 3.0).collect();
    field.upload_grid(&pattern);
    assert_eq!(field.download(), pattern);

    // A pending async readback must not wedge or double-map the buffer.
    field.download_kick();
    assert_eq!(field.download_blocking(), pattern);
    field.download_kick();
    field.download_kick();
    assert_eq!(field.download_blocking(), pattern);
    assert_eq!(field.download_blocking(), pattern);
}
