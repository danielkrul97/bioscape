// Sprint 61: GPU populate_brain_inputs. Merges sensor output buffer (Sprint 60
// SensorGatherGpu, stride 31) + cell metadata (energy, velocity, heading,
// pitch, damage_accum, max_speed, eff_radius, last_hidden) into the brain
// inputs buffer.
//
// Mirrors lib::populate_brain_inputs semantics 1:1 (slot order, sensor field
// mapping, normalization). Workgroup 64.
//
// 2026-10 (pack perception): the sensory row is computed by `sensory_row`
// for the cell itself AND for each bonded partner, then max-magnitude pooled
// over the Sprint 97 slot categories (mirror of CPU `pool_bonded_sensors`,
// which the GPU-full path never applied before). Damage consumption moved
// to the `clear_damage` entry point, dispatched after this pass, so partner
// rows can read `damage_accums[j]` without racing thread j's reset.
//
// Sprint 126: BRAIN_INPUTS_SENSORY 21→27 (slots 21–26 = ch1/ch2 pheromone
// gradient xyz). V7: vibration slots 29..32. Wave 6: whiskers 33..38.
// S213+: coop call slot 39. BRAIN_INPUTS_SENSORY = 40.

struct Params {
    num_cells: u32,
    brain_inputs: u32,           // 85
    brain_inputs_sensory: u32,   // 40
    brain_hidden: u32,           // 45
    brain_recurrent: u32,        // 45 (== brain_hidden)
    smell_norm_gain: f32,
    phero_norm_gain: f32,
    damage_norm_gain: f32,
    density_norm: f32,
    vibration_amp_gain: f32,     // tanh gain on slot 32 (amplitude)
    vibration_grad_gain: f32,    // tanh gain on slots 29..31 (gradient — needs ~100× more than amp)
    bonds_per_cell: u32,         // row stride of bond_partner_idx (MAX_BONDS_PER_CELL)
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> sensor_output: array<f32>;          // stride 31
@group(0) @binding(2) var<storage, read> velocities: array<f32>;             // n × 3
@group(0) @binding(3) var<storage, read> energies: array<f32>;
@group(0) @binding(4) var<storage, read> headings: array<f32>;
@group(0) @binding(5) var<storage, read> pitches: array<f32>;
@group(0) @binding(6) var<storage, read_write> damage_accums: array<f32>;
@group(0) @binding(7) var<storage, read> max_speeds: array<f32>;
@group(0) @binding(8) var<storage, read> eff_radii: array<f32>;
@group(0) @binding(9) var<storage, read> vision_radii: array<f32>;
@group(0) @binding(10) var<storage, read> last_hidden: array<f32>;           // n × hidden
@group(0) @binding(11) var<storage, read_write> last_inputs: array<f32>;     // n × inputs
@group(0) @binding(12) var<storage, read> bonded_inbox: array<f32>;          // n × N_BOND_MSG_CHANNELS
// Sprint 187: per-cell reproduce threshold (was a uniform Params field).
@group(0) @binding(13) var<storage, read> reproduce_at_energies: array<f32>; // n
// S213+ social call-response: per-cell perceived unanswered-handshake signal.
@group(0) @binding(14) var<storage, read> coop_call: array<f32>;             // n
// Resolved bond partner indices, n × bonds_per_cell, -1 = empty slot.
@group(0) @binding(15) var<storage, read> bond_partner_idx: array<i32>;

const SENSOR_STRIDE: u32 = 31u;
const SENSORY: u32 = 40u;

fn forward_vector(yaw: f32, pitch: f32) -> vec3<f32> {
    let cy = cos(yaw);
    let sy = sin(yaw);
    let cp = cos(pitch);
    let sp = sin(pitch);
    return vec3<f32>(cy * cp, sy * cp, sp);
}

// Padé(3,2) tanh — mirror of CPU `tanh_fast_scalar` and the same helper
// in `brain_forward.wgsl`. CPU `populate_brain_inputs` uses the same
// approximation on every sensor input, so this keeps GPU/CPU parity.
fn tanh_fast(x: f32) -> f32 {
    let cx = clamp(x, -3.0, 3.0);
    let x2 = cx * cx;
    return cx * (27.0 + x2) / (27.0 + 9.0 * x2);
}

// Slots pooled across bonded partners — mirror of CPU `sensor_slot_category`
// (Some(_) = pooled): vision 0,1,2,3,6,13,15,16 · chemistry 7,8,11,12,17,19 ·
// defensive 14,20 · mechano 29..32 + whiskers 33..38. Proprio (4,5,9,10,18),
// ch1/ch2 pheromone (21..26), inbox (27,28) and coop call (39) stay per cell.
fn pooled_slot(s: u32) -> bool {
    switch (s) {
        case 0u, 1u, 2u, 3u, 6u, 13u, 15u, 16u,
             7u, 8u, 11u, 12u, 17u, 19u,
             14u, 20u,
             29u, 30u, 31u, 32u, 33u, 34u, 35u, 36u, 37u, 38u: {
            return true;
        }
        default: {
            return false;
        }
    }
}

// Own (unpooled) sensory row of cell `c`: the per-slot formulas of
// `lib::populate_brain_inputs`. Slots 27, 28 (inbox) and 39 (coop call) are
// per-cell channels written by the caller after pooling; they stay 0 here.
fn sensory_row(c: u32, out: ptr<function, array<f32, 40>>) {
    let sensor_off = c * SENSOR_STRIDE;

    // Sensor row.
    let food_dx = sensor_output[sensor_off];
    let food_dy = sensor_output[sensor_off + 1u];
    let food_dz = sensor_output[sensor_off + 2u];
    let has_food = sensor_output[sensor_off + 3u] > 0.5;
    let cell_dx = sensor_output[sensor_off + 4u];
    let cell_dy = sensor_output[sensor_off + 5u];
    let cell_dz = sensor_output[sensor_off + 6u];
    let cell_radius = sensor_output[sensor_off + 7u]; // -1 sentinel if no neighbor
    let smell_x = sensor_output[sensor_off + 8u];
    let smell_y = sensor_output[sensor_off + 9u];
    let smell_z = sensor_output[sensor_off + 10u];
    let phero_x = sensor_output[sensor_off + 11u];
    let phero_y = sensor_output[sensor_off + 12u];
    let phero_z = sensor_output[sensor_off + 13u];
    let neighbor_count = f32(bitcast<u32>(sensor_output[sensor_off + 14u]));
    // V7: vibration grad + amp, written by sensor_gather.wgsl at offsets 15..19.
    let vib_grad_x = sensor_output[sensor_off + 15u];
    let vib_grad_y = sensor_output[sensor_off + 16u];
    let vib_grad_z = sensor_output[sensor_off + 17u];
    let vib_amp    = sensor_output[sensor_off + 18u];

    // Cell metadata.
    let vx = velocities[c * 3u];
    let vy = velocities[c * 3u + 1u];
    let energy = energies[c];
    let heading = headings[c];
    let pitch = pitches[c];
    let damage = damage_accums[c];
    let max_speed = max(max_speeds[c], 1e-3);
    let my_radius = max(eff_radii[c], 0.01);
    let vision_r = max(vision_radii[c], 1.0);

    let speed_xy = sqrt(vx * vx + vy * vy);
    let speed_norm = clamp(speed_xy / max_speed, 0.0, 1.0);
    let energy_norm = clamp(energy / max(reproduce_at_energies[c], 1e-3), 0.0, 1.5);
    let inv_vision = 1.0 / vision_r;

    // Food (slots 0, 1, 15) — zero when no food in vision.
    let food_scale = select(0.0, inv_vision, has_food);
    (*out)[0u]  = food_dx * food_scale;
    (*out)[1u]  = food_dy * food_scale;
    (*out)[15u] = food_dz * food_scale;

    // Nearest cell (slots 2, 3, 6, 16) — zero when no neighbor in vision.
    let cell_present = cell_radius >= 0.0;
    let cell_scale = select(0.0, inv_vision, cell_present);
    (*out)[2u]  = cell_dx * cell_scale;
    (*out)[3u]  = cell_dy * cell_scale;
    (*out)[6u]  = select(0.0, (cell_radius - my_radius) / my_radius, cell_present);
    (*out)[16u] = cell_dz * cell_scale;

    // Always-written sensory inputs.
    (*out)[4u]  = energy_norm;
    (*out)[5u]  = speed_norm;
    (*out)[7u]  = tanh_fast(smell_x * params.smell_norm_gain);
    (*out)[8u]  = tanh_fast(smell_y * params.smell_norm_gain);
    (*out)[17u] = tanh_fast(smell_z * params.smell_norm_gain);
    let fwd = forward_vector(heading, pitch);
    (*out)[9u]  = fwd.x;
    (*out)[10u] = fwd.y;
    (*out)[18u] = fwd.z;
    (*out)[11u] = tanh_fast(phero_x * params.phero_norm_gain);
    (*out)[12u] = tanh_fast(phero_y * params.phero_norm_gain);
    (*out)[19u] = tanh_fast(phero_z * params.phero_norm_gain);
    (*out)[13u] = tanh_fast(neighbor_count / params.density_norm);
    (*out)[14u] = tanh_fast(damage * params.damage_norm_gain);

    // Slot 20 is a legacy reserved gap.
    (*out)[20u] = 0.0;
    // Wave L: ch1/ch2 pheromone gradients from sensor_gather slots 25..30.
    // Most runs leave multi-channel pheromone unused (only ch0 is populated)
    // → the whole 3-float chunk is zero and `tanh_fast(0) = 0`, so we can skip
    // 6 `tanh_fast` calls when the chunk is all-zero.
    let p25 = sensor_output[sensor_off + 25u];
    let p26 = sensor_output[sensor_off + 26u];
    let p27 = sensor_output[sensor_off + 27u];
    if (p25 != 0.0 || p26 != 0.0 || p27 != 0.0) {
        (*out)[21u] = tanh_fast(p25 * params.phero_norm_gain);
        (*out)[22u] = tanh_fast(p26 * params.phero_norm_gain);
        (*out)[23u] = tanh_fast(p27 * params.phero_norm_gain);
    } else {
        (*out)[21u] = 0.0;
        (*out)[22u] = 0.0;
        (*out)[23u] = 0.0;
    }
    let p28 = sensor_output[sensor_off + 28u];
    let p29 = sensor_output[sensor_off + 29u];
    let p30 = sensor_output[sensor_off + 30u];
    if (p28 != 0.0 || p29 != 0.0 || p30 != 0.0) {
        (*out)[24u] = tanh_fast(p28 * params.phero_norm_gain);
        (*out)[25u] = tanh_fast(p29 * params.phero_norm_gain);
        (*out)[26u] = tanh_fast(p30 * params.phero_norm_gain);
    } else {
        (*out)[24u] = 0.0;
        (*out)[25u] = 0.0;
        (*out)[26u] = 0.0;
    }
    // Per-cell channels (inbox 27, 28; coop call 39): written by the caller.
    (*out)[27u] = 0.0;
    (*out)[28u] = 0.0;

    // V7: vibration slots 29..32 (grad_xyz + amp).
    (*out)[29u] = tanh_fast(vib_grad_x * params.vibration_grad_gain);
    (*out)[30u] = tanh_fast(vib_grad_y * params.vibration_grad_gain);
    (*out)[31u] = tanh_fast(vib_grad_z * params.vibration_grad_gain);
    (*out)[32u] = tanh_fast(vib_amp    * params.vibration_amp_gain);

    // Wave 6: whisker raycast slots 33..38 from sensor_gather offsets 19..25,
    // mapped [0, 1] → [-1, 1] so "clear" reads as +1 and "wall touching" as -1.
    (*out)[33u] = sensor_output[sensor_off + 19u] * 2.0 - 1.0;
    (*out)[34u] = sensor_output[sensor_off + 20u] * 2.0 - 1.0;
    (*out)[35u] = sensor_output[sensor_off + 21u] * 2.0 - 1.0;
    (*out)[36u] = sensor_output[sensor_off + 22u] * 2.0 - 1.0;
    (*out)[37u] = sensor_output[sensor_off + 23u] * 2.0 - 1.0;
    (*out)[38u] = sensor_output[sensor_off + 24u] * 2.0 - 1.0;
    (*out)[39u] = 0.0;
}

@compute @workgroup_size(64)
fn populate_inputs(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.num_cells) {
        return;
    }
    let inputs_off = i * params.brain_inputs;
    let hidden_off = i * params.brain_hidden;

    var row: array<f32, 40>;
    sensory_row(i, &row);

    // Sprint 97 partner pooling: for every pooled slot keep the max-magnitude
    // value over self + bonded partners (sign preserved, so a partner's
    // stronger food/prey vector wins). Partner rows are rebuilt from their
    // own sensor data, never from already-pooled inputs — identical to CPU
    // `pool_bonded_sensors`. Fixed slot order keeps the result deterministic.
    let slot_base = i * params.bonds_per_cell;
    for (var s: u32 = 0u; s < params.bonds_per_cell; s = s + 1u) {
        let j = bond_partner_idx[slot_base + s];
        if (j < 0) {
            continue;
        }
        let ju = u32(j);
        if (ju == i || ju >= params.num_cells) {
            continue;
        }
        var prow: array<f32, 40>;
        sensory_row(ju, &prow);
        for (var k: u32 = 0u; k < SENSORY; k = k + 1u) {
            if (pooled_slot(k) && abs(prow[k]) > abs(row[k])) {
                row[k] = prow[k];
            }
        }
    }
    for (var k: u32 = 0u; k < SENSORY; k = k + 1u) {
        last_inputs[inputs_off + k] = row[k];
    }
    // Per-cell channels, never pooled: bond-message inbox (CPU pre-tick mean
    // of partners' message outputs) and the coop call.
    let inbox_off = i * 2u;
    last_inputs[inputs_off + 27u] = bonded_inbox[inbox_off];
    last_inputs[inputs_off + 28u] = bonded_inbox[inbox_off + 1u];
    last_inputs[inputs_off + 39u] = coop_call[i];

    // Recurrent state: mean of own last_hidden and every resolved bond
    // partner's last_hidden (mirrors CPU `pool_bonded_hidden`). Own row is
    // copied first; partners are accumulated in place in fixed slot order so
    // the result is deterministic. Partner rows are read-only here —
    // brain_forward rewrites last_hidden only after this pass.
    //
    // Manual 4-wide unroll: gives naga a clean window of 4 adjacent loads +
    // 4 adjacent stores so it can emit 128-bit memory ops where the hardware
    // supports them.
    let recurrent = min(params.brain_recurrent, params.brain_hidden);
    let chunks = recurrent / 4u;
    let out_base = inputs_off + params.brain_inputs_sensory;
    for (var c: u32 = 0u; c < chunks; c = c + 1u) {
        let k = c * 4u;
        let h0 = last_hidden[hidden_off + k];
        let h1 = last_hidden[hidden_off + k + 1u];
        let h2 = last_hidden[hidden_off + k + 2u];
        let h3 = last_hidden[hidden_off + k + 3u];
        last_inputs[out_base + k]      = h0;
        last_inputs[out_base + k + 1u] = h1;
        last_inputs[out_base + k + 2u] = h2;
        last_inputs[out_base + k + 3u] = h3;
    }
    for (var k: u32 = chunks * 4u; k < recurrent; k = k + 1u) {
        last_inputs[out_base + k] = last_hidden[hidden_off + k];
    }

    var count: u32 = 1u;
    for (var s: u32 = 0u; s < params.bonds_per_cell; s = s + 1u) {
        let j = bond_partner_idx[slot_base + s];
        if (j < 0) {
            continue;
        }
        let ju = u32(j);
        if (ju == i || ju >= params.num_cells) {
            continue;
        }
        let partner_off = ju * params.brain_hidden;
        for (var k: u32 = 0u; k < recurrent; k = k + 1u) {
            last_inputs[out_base + k] = last_inputs[out_base + k] + last_hidden[partner_off + k];
        }
        count = count + 1u;
    }
    if (count > 1u) {
        let inv = 1.0 / f32(count);
        for (var k: u32 = 0u; k < recurrent; k = k + 1u) {
            last_inputs[out_base + k] = last_inputs[out_base + k] * inv;
        }
    }
}

// Sprint 30 damage consumption: reset after every thread of `populate_inputs`
// has read its own and its partners' `damage_accums` (separate pass, so the
// partner read never races the owner's reset).
@compute @workgroup_size(64)
fn clear_damage(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.num_cells) {
        return;
    }
    damage_accums[i] = 0.0;
}
