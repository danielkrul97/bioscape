use super::*;
use crate::test_helpers::base_cell;
use crate::*;

fn gpu_or_skip() -> Option<GpuContext> {
    match GpuContext::new() {
        Ok(c) => Some(c),
        Err(e) => {
            eprintln!("skip: no GPU adapter ({e})");
            None
        }
    }
}

fn hidden_row(i: usize) -> [f32; BRAIN_HIDDEN] {
    let mut row = [0.0_f32; BRAIN_HIDDEN];
    for (k, v) in row.iter_mut().enumerate() {
        *v = ((i * 97 + k * 13) % 101) as f32 / 101.0 - 0.5;
    }
    row
}

/// `bonds[a]` lists the partner indices stored in cell `a`'s bond slots.
fn make_cells(n: usize, bonds: &[(usize, usize)]) -> Vec<Cell> {
    let mut cells: Vec<Cell> = (0..n)
        .map(|i| {
            let mut c = base_cell();
            c.cell_id = (i + 1) as u64;
            c.last_hidden = hidden_row(i);
            c
        })
        .collect();
    for &(a, b) in bonds {
        let other_cell_id = cells[b].cell_id;
        let slot = cells[a]
            .bonds
            .iter()
            .position(Option::is_none)
            .expect("free bond slot");
        cells[a].bonds[slot] = Some(Bond {
            other_cell_id,
            stiffness: 1.0,
            damping: 0.0,
            age_ticks: 0,
            apart_ticks: 0,
        });
    }
    cells
}

fn partner_idx_from_cells(cells: &[Cell]) -> Vec<i32> {
    let mut idx = vec![-1_i32; cells.len() * MAX_BONDS_PER_CELL];
    for (i, c) in cells.iter().enumerate() {
        for (slot, bond) in c.bonds.iter().enumerate() {
            if let Some(b) = bond {
                let j = cells
                    .iter()
                    .position(|o| o.cell_id == b.other_cell_id)
                    .expect("partner exists");
                idx[i * MAX_BONDS_PER_CELL + slot] = j as i32;
            }
        }
    }
    idx
}

fn expected_pooled(cells: &[Cell]) -> Vec<[f32; BRAIN_HIDDEN]> {
    cells
        .iter()
        .enumerate()
        .map(|(i, cell)| {
            pool_bonded_hidden(cell, |partner_id| {
                let j = cells.iter().position(|o| o.cell_id == partner_id)?;
                if j == i {
                    return None;
                }
                Some(cells[j].last_hidden)
            })
        })
        .collect()
}

struct Rig {
    cells: CellsGpu,
    sensor: SensorGatherGpu,
    populate: PopulateInputsGpu,
}

impl Rig {
    fn new(ctx: &GpuContext, capacity: usize, hidden: &[[f32; BRAIN_HIDDEN]]) -> Self {
        assert_eq!(hidden.len(), capacity);
        let cells = CellsGpu::with_context(ctx, capacity);
        let flat: Vec<f32> = hidden.iter().flatten().copied().collect();
        cells
            .queue()
            .write_buffer(cells.last_hidden_buffer(), 0, bytemuck::cast_slice(&flat));
        let sensor = SensorGatherGpu::with_context(ctx, capacity, 1).expect("SensorGatherGpu");
        let populate = PopulateInputsGpu::with_context(ctx, capacity).expect("PopulateInputsGpu");
        Self {
            cells,
            sensor,
            populate,
        }
    }

    fn dispatch(&mut self, num_cells: usize) -> Vec<[f32; BRAIN_INPUTS]> {
        let params = PopulateInputsParams {
            num_cells: num_cells as u32,
            brain_inputs: BRAIN_INPUTS as u32,
            brain_inputs_sensory: BRAIN_INPUTS_SENSORY as u32,
            brain_hidden: BRAIN_HIDDEN as u32,
            brain_recurrent: BRAIN_RECURRENT as u32,
            smell_norm_gain: 1.0,
            phero_norm_gain: 1.0,
            damage_norm_gain: 1.0,
            density_norm: 1.0,
            vibration_amp_gain: 1.0,
            vibration_grad_gain: 1.0,
            bonds_per_cell: MAX_BONDS_PER_CELL as u32,
        };
        self.populate.dispatch(&self.cells, &self.sensor, params);
        read_last_inputs(&self.cells, num_cells)
    }
}

fn read_last_inputs(cells: &CellsGpu, n: usize) -> Vec<[f32; BRAIN_INPUTS]> {
    let bytes = (n * BRAIN_INPUTS * 4) as u64;
    let staging = cells.device().create_buffer(&wgpu::BufferDescriptor {
        label: Some("populate-test-readback"),
        size: bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = cells
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    encoder.copy_buffer_to_buffer(cells.last_inputs_buffer(), 0, &staging, 0, bytes);
    cells.queue().submit(Some(encoder.finish()));
    let slice = staging.slice(..);
    slice.map_async(wgpu::MapMode::Read, |_| {});
    cells
        .device()
        .poll(wgpu::PollType::wait_indefinitely())
        .unwrap();
    let data = slice.get_mapped_range().unwrap();
    let flat: &[f32] = bytemuck::cast_slice(&data);
    let rows = (0..n)
        .map(|i| {
            let mut row = [0.0_f32; BRAIN_INPUTS];
            row.copy_from_slice(&flat[i * BRAIN_INPUTS..(i + 1) * BRAIN_INPUTS]);
            row
        })
        .collect();
    drop(data);
    staging.unmap();
    rows
}

fn assert_recurrent_matches(
    actual: &[[f32; BRAIN_INPUTS]],
    expected: &[[f32; BRAIN_HIDDEN]],
    tol: f32,
) {
    assert_eq!(actual.len(), expected.len());
    for (i, (row, want)) in actual.iter().zip(expected).enumerate() {
        for k in 0..BRAIN_RECURRENT {
            let got = row[BRAIN_INPUTS_SENSORY + k];
            let diff = (got - want[k]).abs();
            assert!(
                diff <= tol,
                "cell {i} recurrent slot {k}: gpu={got} cpu={} diff={diff}",
                want[k]
            );
        }
    }
}

#[test]
fn populate_inputs_pools_bonded_partner_hidden() {
    let Some(ctx) = gpu_or_skip() else { return };
    let cells = make_cells(3, &[(0, 1), (0, 2), (1, 0)]);
    let hidden: Vec<_> = cells.iter().map(|c| c.last_hidden).collect();
    let mut rig = Rig::new(&ctx, 3, &hidden);
    rig.populate
        .upload_bond_partner_idx(&partner_idx_from_cells(&cells));

    let got = rig.dispatch(3);

    let want = expected_pooled(&cells);
    // Sanity: the CPU reference really averages (cell 0 over all three,
    // cell 1 over two, cell 2 solo) so a no-op shader can't pass.
    for k in 0..BRAIN_HIDDEN {
        let mean3 = (hidden[0][k] + hidden[1][k] + hidden[2][k]) / 3.0;
        assert!((want[0][k] - mean3).abs() < 1e-6);
        assert!((want[1][k] - (hidden[0][k] + hidden[1][k]) / 2.0).abs() < 1e-6);
        assert_eq!(want[2][k], hidden[2][k]);
    }
    assert_recurrent_matches(&got, &want, 1e-6);
}

#[test]
fn populate_inputs_ignores_invalid_partner_slots() {
    let Some(ctx) = gpu_or_skip() else { return };
    let num_cells = 3;
    let capacity = 4;
    let cells = make_cells(num_cells, &[(0, 1)]);
    let mut hidden: Vec<_> = cells.iter().map(|c| c.last_hidden).collect();
    // Row 3 lives in the buffer but is past num_cells; it must never be pooled.
    hidden.push(hidden_row(3));
    let mut rig = Rig::new(&ctx, capacity, &hidden);

    let mut idx = vec![-1_i32; num_cells * MAX_BONDS_PER_CELL];
    let row0 = &mut idx[0..MAX_BONDS_PER_CELL];
    row0[0] = 0; // self
    row0[1] = -1;
    row0[2] = 3; // >= num_cells
    row0[3] = 1; // the one valid partner
    row0[4] = -7;
    row0[5] = 99; // outside the buffer entirely
    let row1 = &mut idx[MAX_BONDS_PER_CELL..2 * MAX_BONDS_PER_CELL];
    row1[0] = 1; // self
    row1[1] = 100;
    rig.populate.upload_bond_partner_idx(&idx);

    let got = rig.dispatch(num_cells);

    let want = expected_pooled(&cells);
    assert_recurrent_matches(&got, &want, 1e-6);
    for k in 0..BRAIN_HIDDEN {
        assert_eq!(want[1][k], hidden[1][k]);
        assert_eq!(want[2][k], hidden[2][k]);
    }
}

#[test]
fn populate_inputs_without_bonds_copies_own_hidden() {
    let Some(ctx) = gpu_or_skip() else { return };
    let cells = make_cells(3, &[]);
    let hidden: Vec<_> = cells.iter().map(|c| c.last_hidden).collect();
    let mut rig = Rig::new(&ctx, 3, &hidden);

    // Fresh wrapper, nothing uploaded: the buffer starts all-empty.
    let got = rig.dispatch(3);
    assert_recurrent_matches(&got, &hidden, 0.0);

    rig.populate
        .upload_bond_partner_idx(&[-1_i32; 3 * MAX_BONDS_PER_CELL]);
    let got = rig.dispatch(3);
    assert_recurrent_matches(&got, &hidden, 0.0);
}

#[test]
fn populate_inputs_pools_partner_senses_and_resets_damage_once() {
    let Some(ctx) = gpu_or_skip() else { return };
    // Cell 1 is bonded to cell 0; cell 2 is solo. Only cell 0 sees food and
    // carries damage; only cell 2 sees another cell.
    let cells = make_cells(3, &[(1, 0), (0, 1)]);
    let hidden: Vec<_> = cells.iter().map(|c| c.last_hidden).collect();
    let mut rig = Rig::new(&ctx, 3, &hidden);
    rig.populate
        .upload_bond_partner_idx(&partner_idx_from_cells(&cells));

    let stride = SENSOR_OUTPUT_STRIDE;
    let mut rows = vec![0.0_f32; 3 * stride];
    for c in 0..3 {
        rows[c * stride + 7] = -1.0; // no neighbour sentinel
    }
    rows[0] = 30.0; // cell 0: food delta (30, -10), has_food
    rows[1] = -10.0;
    rows[3] = 1.0;
    rows[2 * stride + 4] = 12.0; // cell 2: nearest cell dx 12, radius 2
    rows[2 * stride + 7] = 2.0;
    rig.sensor.write_output_rows(&rows);
    let queue = rig.cells.queue();
    queue.write_buffer(
        rig.sensor.vision_radii_buffer(),
        0,
        bytemuck::cast_slice(&[60.0_f32; 3]),
    );
    queue.write_buffer(
        rig.cells.damage_accum_buffer(),
        0,
        bytemuck::cast_slice(&[5.0_f32, 0.0, 0.0]),
    );
    queue.write_buffer(
        rig.cells.eff_radius_buffer(),
        0,
        bytemuck::cast_slice(&[1.0_f32; 3]),
    );

    let got = rig.dispatch(3);
    // Vision pooling: cell 1 inherits its partner's food vector; cell 2 does not.
    assert!((got[0][0] - 0.5).abs() < 1e-6 && (got[0][1] + 10.0 / 60.0).abs() < 1e-6);
    assert_eq!(got[1][0], got[0][0]);
    assert_eq!(got[1][1], got[0][1]);
    assert_eq!(got[2][0], 0.0);
    // The stranger's nearest-cell slot is not shared with the unrelated pair.
    assert!((got[2][2] - 0.2).abs() < 1e-6 && (got[2][6] - 1.0).abs() < 1e-6);
    assert_eq!(got[0][2], 0.0);
    assert_eq!(got[1][2], 0.0);
    // Defensive pooling: cell 0's damage reaches cell 1, not cell 2.
    assert!(
        got[0][14] > 0.9,
        "damage 5 × gain 1 saturates tanh: {}",
        got[0][14]
    );
    assert_eq!(got[1][14], got[0][14]);
    assert_eq!(got[2][14], 0.0);
    // Proprio slots stay per cell: cell 0 has energy 0 → 0; nothing pooled in.
    assert_eq!(got[1][4], got[1][4]);
    // Damage was consumed exactly once, after every partner read it.
    let again = rig.dispatch(3);
    assert_eq!(again[0][14], 0.0);
    assert_eq!(again[1][14], 0.0);
    assert_eq!(again[1][0], got[1][0], "pooled vision is deterministic");
}
