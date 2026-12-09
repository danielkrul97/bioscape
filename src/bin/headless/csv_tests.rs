use super::*;

use bioscape::test_helpers::base_cell;
use bioscape::{
    EventCalendar, ShockEvent, ShockKind, BRAIN_HIDDEN, BRAIN_INPUTS, MATING_RADIUS, WORLD_MAP_SEED,
};
use rand::rngs::StdRng;
use rand::SeedableRng;
use std::io::Cursor;
use std::path::PathBuf;

fn unique_temp_dir(label: &str) -> PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let pid = std::process::id();
    let dir = std::env::temp_dir().join(format!("bioscape_csv_test_{}_{}_{}", label, pid, nanos));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn fresh_world(seed: u64) -> World {
    let mut rng = StdRng::seed_from_u64(seed);
    World::new(
        &mut rng,
        WORLD_MAP_SEED,
        MATING_RADIUS,
        20,
        100,
        EventCalendar::default(),
    )
}

#[test]
fn write_stats_writes_a_line_with_generation_prefix() {
    let world = fresh_world(7);
    let mut buf: Vec<u8> = Vec::new();
    {
        let mut cursor = Cursor::new(&mut buf);
        write_stats(&mut cursor, &world, 60.0).expect("write_stats");
    }
    let output = String::from_utf8(buf).expect("utf8");
    assert!(output.ends_with('\n'));
    let first_field = output.split(',').next().expect("at least one column");
    assert_eq!(first_field.parse::<u64>().unwrap(), world.clock.generation);
}

#[test]
fn write_stats_writes_zero_padded_row_for_empty_population() {
    let mut world = fresh_world(7);
    world.cells.clear();
    let mut buf: Vec<u8> = Vec::new();
    {
        let mut cursor = Cursor::new(&mut buf);
        write_stats(&mut cursor, &world, 0.0).expect("write_stats empty");
    }
    let output = String::from_utf8(buf).unwrap();
    assert!(output.starts_with(&format!("{},0,0,0,0,0,", world.clock.generation)));
}

#[test]
fn shock_summary_zero_with_no_events() {
    let world = fresh_world(11);
    let (count, hazard) = shock_summary(&world);
    assert_eq!(count, 0);
    assert_eq!(hazard, 0.0);
}

#[test]
fn shock_summary_ignores_inactive_events() {
    let mut world = fresh_world(11);
    world.events.events.push(ShockEvent {
        kind: ShockKind::HazardPulse,
        start_gen: 100,
        duration_gen: 5,
        ramp_gens: 0,
        intensity: 1.0,
        center_xy: None,
        radius: None,
    });
    world.clock.generation = 0;
    let (count, hazard) = shock_summary(&world);
    assert_eq!(count, 0);
    assert_eq!(hazard, 0.0);
}

#[test]
fn shock_summary_counts_active_hazard_pulse_with_intensity() {
    let mut world = fresh_world(11);
    world.events.events.push(ShockEvent {
        kind: ShockKind::HazardPulse,
        start_gen: 0,
        duration_gen: 10,
        ramp_gens: 0,
        intensity: 0.5,
        center_xy: None,
        radius: None,
    });
    world.clock.generation = 5;
    let (count, hazard) = shock_summary(&world);
    assert!(count >= 1);
    assert!(hazard > 0.0);
}

#[test]
fn shock_summary_climate_shift_has_zero_hazard_max() {
    let mut world = fresh_world(11);
    world.events.events.push(ShockEvent {
        kind: ShockKind::ClimateShift,
        start_gen: 0,
        duration_gen: 10,
        ramp_gens: 0,
        intensity: 1.0,
        center_xy: None,
        radius: None,
    });
    world.clock.generation = 5;
    let (count, hazard) = shock_summary(&world);
    assert_eq!(count, 1);
    assert_eq!(hazard, 0.0);
}

#[test]
fn attack_entropy_empty_population_is_zero() {
    let cells: Vec<bioscape::Cell> = Vec::new();
    assert_eq!(attack_entropy(&cells), 0.0);
}

#[test]
fn attack_entropy_single_cell_is_zero() {
    let cell = base_cell();
    let entropy = attack_entropy(std::slice::from_ref(&cell));
    assert_eq!(entropy, 0.0);
}

#[test]
fn attack_entropy_uniform_eight_bins_reaches_max_entropy() {
    let mut cells = Vec::new();
    let bin_centers = [
        -0.875_f32, -0.625, -0.375, -0.125, 0.125, 0.375, 0.625, 0.875,
    ];
    for &v in &bin_centers {
        let mut c = base_cell();
        c.last_outputs[6] = v;
        cells.push(c);
    }
    let entropy = attack_entropy(&cells);
    assert!((entropy - 3.0).abs() < 1e-9);
}

#[test]
fn attack_entropy_all_same_value_is_zero() {
    let mut cells = Vec::new();
    for _ in 0..32 {
        let mut c = base_cell();
        c.last_outputs[6] = 0.5;
        cells.push(c);
    }
    let entropy = attack_entropy(&cells);
    assert_eq!(entropy, 0.0);
}

#[test]
fn attack_entropy_clamps_out_of_range_values() {
    let mut cells = Vec::new();
    for _ in 0..8 {
        let mut c = base_cell();
        c.last_outputs[6] = 5.0;
        cells.push(c);
    }
    let entropy = attack_entropy(&cells);
    assert_eq!(entropy, 0.0);
}

#[test]
fn w1_frobenius_std_empty_is_zero() {
    let cells: Vec<bioscape::Cell> = Vec::new();
    assert_eq!(w1_frobenius_std(&cells), 0.0);
}

#[test]
fn w1_frobenius_std_identical_brains_is_zero() {
    let cells = vec![base_cell(), base_cell(), base_cell()];
    assert_eq!(w1_frobenius_std(&cells), 0.0);
}

#[test]
fn w1_frobenius_std_diverse_brains_is_positive() {
    let mut cells = Vec::new();
    for k in 0..4 {
        let mut c = base_cell();
        c.genome.brain.w1[0][0] = k as f32;
        cells.push(c);
    }
    let std = w1_frobenius_std(&cells);
    assert!(std > 0.0);
}

#[test]
fn w1_frobenius_std_scales_correctly_for_known_values() {
    let mut a = base_cell();
    let mut b = base_cell();
    for r in 0..BRAIN_HIDDEN {
        for c in 0..BRAIN_INPUTS {
            a.genome.brain.w1[r][c] = 0.0;
            b.genome.brain.w1[r][c] = 0.0;
        }
    }
    a.genome.brain.w1[0][0] = 1.0;
    b.genome.brain.w1[0][0] = 3.0;
    let cells = vec![a, b];
    let std = w1_frobenius_std(&cells);
    assert!((std - 1.0).abs() < 1e-9);
}

#[test]
fn normalized_shannon_uniform_is_one() {
    let hist = [3_u64; 8];
    assert!((normalized_shannon(&hist) - 1.0).abs() < 1e-9);
}

#[test]
fn normalized_shannon_single_bin_is_zero() {
    let hist = [0_u64, 5, 0, 0];
    assert_eq!(normalized_shannon(&hist), 0.0);
}

#[test]
fn normalized_shannon_empty_is_zero() {
    let hist = [0_u64; 8];
    assert_eq!(normalized_shannon(&hist), 0.0);
}

#[test]
fn behavioral_entropy_empty_is_zero() {
    let cells: Vec<bioscape::Cell> = Vec::new();
    assert_eq!(behavioral_entropy(&cells), 0.0);
}

#[test]
fn behavioral_entropy_monoculture_is_zero() {
    let mut cells = Vec::new();
    for _ in 0..32 {
        let mut c = base_cell();
        c.genome.carnivore_score = 0.5;
        c.genome.vision_fov = 1.0;
        cells.push(c);
    }
    assert_eq!(behavioral_entropy(&cells), 0.0);
}

#[test]
fn behavioral_entropy_spread_is_positive() {
    let mut cells = Vec::new();
    for k in 0..4 {
        let mut c = base_cell();
        c.genome.carnivore_score = (k as f32 + 0.5) / 4.0;
        cells.push(c);
    }
    assert!(behavioral_entropy(&cells) > 0.0);
}

#[test]
fn empty_and_populated_rows_have_same_column_count() {
    let world = fresh_world(7);
    let mut full = Vec::new();
    write_stats(&mut Cursor::new(&mut full), &world, 0.0).unwrap();
    let mut empty_world = fresh_world(7);
    empty_world.cells.clear();
    let mut empty = Vec::new();
    write_stats(&mut Cursor::new(&mut empty), &empty_world, 0.0).unwrap();
    let n_full = String::from_utf8(full)
        .unwrap()
        .trim_end()
        .split(',')
        .count();
    let n_empty = String::from_utf8(empty)
        .unwrap()
        .trim_end()
        .split(',')
        .count();
    assert_eq!(n_full, n_empty);
    assert_eq!(n_full, CSV_HEADER.split(',').count());
}

#[test]
fn write_events_sidecar_emits_csv_with_one_row_per_event() {
    let dir = unique_temp_dir("sidecar");
    let out_path = dir.join("run_seed7.csv");
    let mut events = EventCalendar::default();
    events.events.push(ShockEvent {
        kind: ShockKind::HazardPulse,
        start_gen: 5,
        duration_gen: 3,
        ramp_gens: 1,
        intensity: 0.42,
        center_xy: Some([10.0, 20.0]),
        radius: Some(50.0),
    });
    events.events.push(ShockEvent {
        kind: ShockKind::ClimateShift,
        start_gen: 12,
        duration_gen: 5,
        ramp_gens: 1,
        intensity: 0.7,
        center_xy: None,
        radius: None,
    });
    events.events.push(ShockEvent {
        kind: ShockKind::FoodCrash,
        start_gen: 20,
        duration_gen: 4,
        ramp_gens: 1,
        intensity: 0.9,
        center_xy: None,
        radius: None,
    });
    write_events_sidecar(&out_path, 7, &events).expect("write sidecar");

    let sidecar = dir.join("events_seed7.csv");
    let content = std::fs::read_to_string(&sidecar).expect("read sidecar");
    let lines: Vec<&str> = content.lines().collect();
    assert_eq!(lines.len(), 4);
    assert_eq!(
        lines[0],
        "start_gen,duration_gen,kind,intensity,center_x,center_y,radius",
    );
    assert!(lines[1].starts_with("5,3,hazard_pulse,"));
    assert!(lines[2].starts_with("12,5,climate_shift,"));
    assert!(lines[3].starts_with("20,4,food_crash,"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn write_events_sidecar_handles_empty_calendar_with_only_header() {
    let dir = unique_temp_dir("empty");
    let out_path = dir.join("run_seed42.csv");
    let events = EventCalendar::default();
    write_events_sidecar(&out_path, 42, &events).expect("write empty sidecar");
    let sidecar = dir.join("events_seed42.csv");
    let content = std::fs::read_to_string(&sidecar).expect("read");
    let lines: Vec<&str> = content.lines().collect();
    assert_eq!(lines.len(), 1);
    assert_eq!(
        lines[0],
        "start_gen,duration_gen,kind,intensity,center_x,center_y,radius",
    );
    let _ = std::fs::remove_dir_all(&dir);
}

fn bond_to(other: u64) -> Option<bioscape::Bond> {
    Some(bioscape::Bond {
        other_cell_id: other,
        stiffness: bioscape::BOND_STIFFNESS,
        damping: bioscape::BOND_DAMPING,
        age_ticks: 0,
        apart_ticks: 0,
    })
}

/// Three cells at 120° around the origin with tangential velocity ω × r.
fn rotating_triangle_velocities(omega: f32, radius: f32) -> Vec<[f32; 3]> {
    (0..3)
        .map(|k| {
            let a = k as f32 * std::f32::consts::TAU / 3.0;
            let speed = omega * radius;
            [-a.sin() * speed, a.cos() * speed, 0.0]
        })
        .collect()
}

#[test]
fn mobility_ratio_is_zero_for_a_cluster_spinning_in_place() {
    let v = rotating_triangle_velocities(2.0, 5.0);
    let m = mobility_from_clusters(&v, &[0, 0, 0]);
    assert!((m.speed_cell_avg - 10.0).abs() < 1e-4, "{m:?}");
    assert!(m.speed_centroid_avg < 1e-4, "{m:?}");
    assert!(m.cluster3_mobility_ratio < 1e-4, "{m:?}");
}

#[test]
fn mobility_ratio_is_one_for_a_translating_cluster() {
    let v = vec![[3.0, 4.0, 0.0]; 3];
    let m = mobility_from_clusters(&v, &[2, 2, 2]);
    assert!((m.speed_cell_avg - 5.0).abs() < 1e-9);
    assert!((m.speed_centroid_avg - 5.0).abs() < 1e-9);
    assert!((m.cluster3_mobility_ratio - 1.0).abs() < 1e-9);
}

#[test]
fn mobility_spin_plus_drift_ratio_is_drift_over_member_speed() {
    let v: Vec<[f32; 3]> = rotating_triangle_velocities(1.0, 3.0)
        .into_iter()
        .map(|s| [s[0] + 1.0, s[1], s[2]])
        .collect();
    let member_speed: f64 = v
        .iter()
        .map(|u| ((u[0] * u[0] + u[1] * u[1] + u[2] * u[2]) as f64).sqrt())
        .sum::<f64>()
        / 3.0;
    let m = mobility_from_clusters(&v, &[0, 0, 0]);
    assert!(
        (m.cluster3_mobility_ratio - 1.0 / member_speed).abs() < 1e-5,
        "{m:?}"
    );
    assert!(m.cluster3_mobility_ratio > 0.0 && m.cluster3_mobility_ratio < 1.0);
}

#[test]
fn mobility_counts_singletons_in_centroid_avg_but_not_in_ratio() {
    // Cells 0-2: spinning triangle; 3 and 4: free singletons moving at 2 and 4.
    let mut v = rotating_triangle_velocities(1.0, 1.0);
    v.push([2.0, 0.0, 0.0]);
    v.push([0.0, 0.0, 4.0]);
    let m = mobility_from_clusters(&v, &[0, 0, 0, 3, 4]);
    assert!((m.speed_cell_avg - (3.0 + 2.0 + 4.0) / 5.0).abs() < 1e-5);
    assert!((m.speed_centroid_avg - (2.0 + 4.0) / 5.0).abs() < 1e-5);
    assert!(m.cluster3_mobility_ratio < 1e-5);
    // Pairs are below the cluster-of-3 cut, so no ratio at all.
    let pair = mobility_from_clusters(&[[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], &[0, 0]);
    assert_eq!(pair.cluster3_mobility_ratio, 0.0);
    assert_eq!(mobility_from_clusters(&[], &[]), Mobility::default());
}

#[test]
fn bond_cluster_roots_group_bonded_cells_for_mobility() {
    let v = rotating_triangle_velocities(1.0, 2.0);
    let mut cells: Vec<Cell> = (0..4)
        .map(|i| {
            let mut c = base_cell();
            c.cell_id = 10 + i as u64;
            c.velocity = if i < 3 { v[i] } else { [0.0, 6.0, 0.0] };
            c
        })
        .collect();
    // Chain 10–11–12 (each bond stored on one side only), 13 alone.
    cells[0].bonds[0] = bond_to(11);
    cells[2].bonds[0] = bond_to(11);
    let roots = bond_cluster_roots(&cells);
    assert_eq!(roots[0], roots[1]);
    assert_eq!(roots[1], roots[2]);
    assert_ne!(roots[3], roots[0]);
    assert_eq!(largest_bond_cluster(&roots), 3);
    let velocities: Vec<[f32; 3]> = cells.iter().map(|c| c.velocity).collect();
    let m = mobility_from_clusters(&velocities, &roots);
    assert!(m.cluster3_mobility_ratio < 1e-5, "{m:?}");
    assert!((m.speed_centroid_avg - 6.0 / 4.0).abs() < 1e-5, "{m:?}");
}

#[test]
fn regrowth_columns_report_the_resource_field() {
    let mut world = fresh_world(7);
    world.resource.deplete([0.0, 0.0, 0.0], 0.9);
    for empty in [false, true] {
        if empty {
            world.cells.clear();
        }
        let mut buf = Vec::new();
        write_stats(&mut Cursor::new(&mut buf), &world, 0.0).unwrap();
        let row = String::from_utf8(buf).unwrap();
        let cols: Vec<&str> = row.trim_end().split(',').collect();
        let header: Vec<&str> = CSV_HEADER.split(',').collect();
        let col = |name: &str| -> f64 {
            let i = header.iter().position(|h| *h == name).expect(name);
            cols[i].parse().unwrap()
        };
        let n = world.resource.as_slice().len() as f64;
        assert!((col("regrowth_min") - 0.1).abs() < 1e-3);
        assert!((col("regrowth_depleted_frac") - 1.0 / n).abs() < 1e-4);
        assert!((col("regrowth_avg") - (1.0 - 0.9 / n)).abs() < 1e-4);
    }
}

/// `n` cells on a ring of `radius` in the xy plane, centred at `center`, with
/// rigid tangential velocity ω × r plus `drift`.
fn ring(n: usize, radius: f32, omega: f32, center: [f32; 3], drift: [f32; 3]) -> (Vec<[f32; 3]>, Vec<[f32; 3]>) {
    (0..n)
        .map(|k| {
            let a = k as f32 * std::f32::consts::TAU / n as f32;
            let pos = [center[0] + a.cos() * radius, center[1] + a.sin() * radius, center[2]];
            let speed = omega * radius;
            let vel = [-a.sin() * speed + drift[0], a.cos() * speed + drift[1], drift[2]];
            (pos, vel)
        })
        .unzip()
}

#[test]
fn mill_stats_flag_a_rigidly_spinning_big_cluster() {
    let (p, v) = ring(8, 5.0, 2.0, [0.0, 0.0, 0.0], [0.0; 3]);
    let m = mill_from_clusters(&p, &v, &[3; 8], [0.0; 3]);
    assert_eq!(m.big_cluster_count, 1);
    assert!((m.big_cells_frac - 1.0).abs() < 1e-9);
    assert!((m.big_rot_coh - 1.0).abs() < 1e-4, "{m:?}");
    assert!(m.big_trans_coh < 1e-4, "{m:?}");
    assert!((m.largest_rot_coh - 1.0).abs() < 1e-4);
    assert!((m.mill_cells_frac - 1.0).abs() < 1e-9, "{m:?}");
}

#[test]
fn mill_stats_see_a_translating_big_cluster_as_no_mill() {
    let (p, v) = ring(10, 5.0, 0.0, [0.0, 0.0, 0.0], [3.0, 4.0, 0.0]);
    let m = mill_from_clusters(&p, &v, &[0; 10], [0.0; 3]);
    assert_eq!(m.big_cluster_count, 1);
    assert!(m.big_rot_coh < 1e-9, "{m:?}");
    assert!((m.big_trans_coh - 1.0).abs() < 1e-9, "{m:?}");
    assert_eq!(m.mill_cells_frac, 0.0);
}

#[test]
fn mill_stats_unwrap_a_cluster_straddling_the_toroidal_seam() {
    let half = 100.0_f32;
    // Ring centred on the +x seam: half of it is stored at x ≈ -half.
    let (mut p, v) = ring(12, 6.0, 1.0, [half, 0.0, 0.0], [0.0; 3]);
    for q in &mut p {
        if q[0] >= half {
            q[0] -= 2.0 * half;
        }
    }
    let wrapped = mill_from_clusters(&p, &v, &[0; 12], [half, half, 0.0]);
    assert!((wrapped.big_rot_coh - 1.0).abs() < 1e-4, "{wrapped:?}");
    let torn = mill_from_clusters(&p, &v, &[0; 12], [0.0; 3]);
    assert!(torn.big_rot_coh < 0.9, "seam must matter: {torn:?}");
}

#[test]
fn mill_stats_ignore_small_clusters_and_weight_big_ones_by_size() {
    // Cluster A: 7-cell spinning ring (below the cut). Cluster B: 8-cell mill.
    // Cluster C: 16-cell translating ring.
    let (pa, va) = ring(7, 3.0, 1.0, [0.0, 0.0, 0.0], [0.0; 3]);
    let (pb, vb) = ring(8, 3.0, 1.0, [50.0, 0.0, 0.0], [0.0; 3]);
    let (pc, vc) = ring(16, 3.0, 0.0, [0.0, 50.0, 0.0], [1.0, 0.0, 0.0]);
    let p: Vec<_> = pa.iter().chain(&pb).chain(&pc).copied().collect();
    let v: Vec<_> = va.iter().chain(&vb).chain(&vc).copied().collect();
    let mut labels = vec![0usize; 7];
    labels.extend(std::iter::repeat(7).take(8));
    labels.extend(std::iter::repeat(15).take(16));
    let m = mill_from_clusters(&p, &v, &labels, [0.0; 3]);
    assert_eq!(m.big_cluster_count, 2);
    assert!((m.big_cells_frac - 24.0 / 31.0).abs() < 1e-9);
    assert!((m.big_rot_coh - 8.0 / 24.0).abs() < 1e-4, "{m:?}");
    assert!((m.big_trans_coh - 16.0 / 24.0).abs() < 1e-4, "{m:?}");
    assert!(m.largest_rot_coh < 1e-9 && (m.largest_trans_coh - 1.0).abs() < 1e-9);
    assert!((m.mill_cells_frac - 8.0 / 31.0).abs() < 1e-9, "{m:?}");
    assert_eq!(mill_from_clusters(&[], &[], &[], [0.0; 3]), MillStats::default());
}

#[test]
fn mill_stats_largest_tie_breaks_by_lowest_cluster_label() {
    // Two equal-size big clusters: label 7 spins rigidly, label 2 translates.
    let (ps, vs) = ring(8, 5.0, 2.0, [0.0, 0.0, 0.0], [0.0; 3]);
    let (pt, vt) = ring(8, 5.0, 0.0, [200.0, 0.0, 0.0], [3.0, 0.0, 0.0]);
    let p: Vec<[f32; 3]> = ps.iter().chain(&pt).copied().collect();
    let v: Vec<[f32; 3]> = vs.iter().chain(&vt).copied().collect();
    let mut labels = vec![7usize; 8];
    labels.extend([2usize; 8]);
    let m = mill_from_clusters(&p, &v, &labels, [0.0; 3]);
    assert_eq!(m.big_cluster_count, 2);
    // Label order, not insertion or hash order, decides the tie: 2 wins.
    assert!(m.largest_trans_coh > 0.99, "{}", m.largest_trans_coh);
    assert!(m.largest_rot_coh < 0.01, "{}", m.largest_rot_coh);
}
