use super::config::{
    CAMERA_OFFSET_DISTANCE, CAMERA_PITCH_INITIAL, CAMERA_PITCH_MAX, CAMERA_PITCH_MIN,
    CAMERA_SCALE_INITIAL, CAMERA_SCALE_MAX, CAMERA_SCALE_MIN,
};
use super::resources::WorldExtent;
use super::visual::pigment::PIGMENTS;
use super::visual::tag::*;
use super::world_map::{food_multiplier, hazard_drain};
use super::*;
use bioscape::{
    HAZARD_AMP, HAZARD_DRAIN_PER_SEC, HAZARD_FLOOR, WORLD_MAP_FOOD_AMP, WORLD_MAP_FOOD_FLOOR,
};
use std::time::Duration;

const FLT_EPS: f32 = 1e-5;

fn approx_eq(a: f32, b: f32, eps: f32) -> bool {
    (a - b).abs() <= eps
}

#[test]
fn cell_rotation_identity_at_origin() {
    let q = cell_rotation(0.0, 0.0);
    let v = q * Vec3::X;
    assert!(approx_eq(v.x, 1.0, FLT_EPS));
    assert!(approx_eq(v.y, 0.0, FLT_EPS));
    assert!(approx_eq(v.z, 0.0, FLT_EPS));
}

#[test]
fn cell_rotation_yaw_only_rotates_in_xy_plane() {
    let q = cell_rotation(std::f32::consts::FRAC_PI_2, 0.0);
    let v = q * Vec3::X;
    assert!(approx_eq(v.x, 0.0, 1e-5));
    assert!(approx_eq(v.y, 1.0, 1e-5));
    assert!(approx_eq(v.z, 0.0, 1e-5));
}

#[test]
fn cell_rotation_pitch_lifts_z() {
    let q = cell_rotation(0.0, std::f32::consts::FRAC_PI_2);
    let v = q * Vec3::X;
    assert!(approx_eq(v.x, 0.0, 1e-5));
    assert!(approx_eq(v.y, 0.0, 1e-5));
    assert!(approx_eq(v.z, 1.0, 1e-5));
}

#[test]
fn cell_rotation_matches_forward_vector() {
    let cases = [(0.0_f32, 0.0_f32), (0.5, 0.3), (-1.2, 0.8), (3.1, -0.4)];
    for (yaw, pitch) in cases {
        let q = cell_rotation(yaw, pitch);
        let v = q * Vec3::X;
        let fwd = bioscape::forward_vector(yaw, pitch);
        assert!(approx_eq(v.x, fwd[0], 1e-4), "yaw={yaw} pitch={pitch}");
        assert!(approx_eq(v.y, fwd[1], 1e-4));
        assert!(approx_eq(v.z, fwd[2], 1e-4));
    }
}

#[test]
fn food_multiplier_at_noise_zero_is_floor() {
    assert!(approx_eq(
        food_multiplier(0.0),
        WORLD_MAP_FOOD_FLOOR,
        FLT_EPS
    ));
}

#[test]
fn food_multiplier_at_noise_one_is_floor_plus_amp() {
    assert!(approx_eq(
        food_multiplier(1.0),
        WORLD_MAP_FOOD_FLOOR + WORLD_MAP_FOOD_AMP,
        FLT_EPS,
    ));
}

#[test]
fn food_multiplier_is_linear() {
    let lo = food_multiplier(0.25);
    let hi = food_multiplier(0.75);
    let mid = food_multiplier(0.5);
    assert!(approx_eq((lo + hi) * 0.5, mid, FLT_EPS));
}

#[test]
fn hazard_drain_zero_at_floor_zero_noise() {
    assert!(approx_eq(
        hazard_drain(0.0),
        HAZARD_DRAIN_PER_SEC * HAZARD_FLOOR,
        FLT_EPS
    ));
}

#[test]
fn hazard_drain_max_at_noise_one() {
    let expected = HAZARD_DRAIN_PER_SEC * (HAZARD_FLOOR + HAZARD_AMP);
    assert!(approx_eq(hazard_drain(1.0), expected, FLT_EPS));
}

#[test]
fn hazard_drain_is_monotonic_in_noise() {
    let samples = [-0.5_f32, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5];
    let mut prev = f32::NEG_INFINITY;
    for s in samples {
        let v = hazard_drain(s);
        assert!(v >= prev);
        prev = v;
    }
}

#[test]
fn world_extent_as_array_round_trips() {
    let e = WorldExtent {
        half_x: 1.0,
        half_y: 2.0,
        half_z: 3.0,
    };
    assert_eq!(e.as_array(), [1.0_f32, 2.0, 3.0]);
}

#[test]
fn food_density_factor_default_is_one() {
    let f: FoodDensityFactor = FoodDensityFactor::default();
    assert!(approx_eq(f.0, 1.0, FLT_EPS));
}

#[test]
fn orbit_camera_default_uses_initial_constants() {
    let cam = OrbitCamera::default();
    assert!(approx_eq(cam.pitch, CAMERA_PITCH_INITIAL, FLT_EPS));
    assert!(approx_eq(cam.scale, CAMERA_SCALE_INITIAL, FLT_EPS));
    assert_eq!(cam.target, Vec3::ZERO);
    assert!(approx_eq(cam.yaw, 0.0, FLT_EPS));
}

#[test]
fn cell_slot_map_allocate_returns_dense_slots() {
    let mut map = CellSlotMap::default();
    let e0 = Entity::from_raw_u32(1).unwrap();
    let e1 = Entity::from_raw_u32(2).unwrap();
    let e2 = Entity::from_raw_u32(3).unwrap();
    assert_eq!(map.allocate(e0), 0);
    assert_eq!(map.allocate(e1), 1);
    assert_eq!(map.allocate(e2), 2);
    assert_eq!(map.len(), 3);
    assert_eq!(map.slot_of(e1), Some(1));
}

#[test]
fn cell_slot_map_release_last_returns_no_move() {
    let mut map = CellSlotMap::default();
    let e0 = Entity::from_raw_u32(1).unwrap();
    let e1 = Entity::from_raw_u32(2).unwrap();
    map.allocate(e0);
    map.allocate(e1);
    let result = map.release(e1);
    assert_eq!(result, Some((1, None)));
    assert_eq!(map.len(), 1);
    assert_eq!(map.slot_of(e1), None);
    assert_eq!(map.slot_of(e0), Some(0));
}

#[test]
fn cell_slot_map_release_middle_swaps_last_into_freed_slot() {
    let mut map = CellSlotMap::default();
    let e0 = Entity::from_raw_u32(1).unwrap();
    let e1 = Entity::from_raw_u32(2).unwrap();
    let e2 = Entity::from_raw_u32(3).unwrap();
    map.allocate(e0);
    map.allocate(e1);
    map.allocate(e2);
    let result = map.release(e0);
    assert_eq!(result, Some((0, Some(e2))));
    assert_eq!(map.len(), 2);
    assert_eq!(map.slot_of(e0), None);
    assert_eq!(map.slot_of(e2), Some(0));
    assert_eq!(map.slot_of(e1), Some(1));
}

#[test]
fn cell_slot_map_release_unknown_entity_is_none() {
    let mut map = CellSlotMap::default();
    let e0 = Entity::from_raw_u32(1).unwrap();
    let unknown = Entity::from_raw_u32(99).unwrap();
    map.allocate(e0);
    assert_eq!(map.release(unknown), None);
    assert_eq!(map.len(), 1);
}

#[test]
fn tick_counter_default_is_zero() {
    let counter: TickCounter = TickCounter::default();
    assert_eq!(counter.ticks_this_frame, 0);
    assert_eq!(counter.sim_ms_this_frame, 0.0);
    assert!(counter.tick_start.is_none());
}

#[test]
fn setup_time_cap_caps_max_delta_at_50ms() {
    use bevy::app::App;
    use bevy::prelude::*;
    use bevy::time::TimePlugin;

    let mut app = App::new();
    app.add_plugins(TimePlugin);
    app.add_systems(Startup, setup_time_cap);
    app.update();

    let virt = app.world().resource::<Time<Virtual>>();
    assert_eq!(virt.max_delta(), Duration::from_millis(50));
}

#[test]
fn tick_start_records_instant_and_tick_end_increments_counter() {
    use bevy::app::App;
    use bevy::prelude::*;

    let mut app = App::new();
    app.init_resource::<TickCounter>();
    app.init_resource::<Time<Fixed>>();
    app.init_resource::<Time<Virtual>>();
    app.add_systems(Startup, (tick_start, tick_end).chain());
    app.update();

    let counter = app.world().resource::<TickCounter>();
    assert_eq!(counter.ticks_this_frame, 1);
    assert!(counter.tick_start.is_none());
    assert!(counter.sim_ms_this_frame >= 0.0);
}

fn overstep_after_tick_end(sim_ms_before: f64, speed: f32) -> Duration {
    use bevy::app::App;
    use bevy::prelude::*;

    let mut app = App::new();
    app.insert_resource(TickCounter {
        sim_ms_this_frame: sim_ms_before,
        ..Default::default()
    });
    let mut fixed = Time::<Fixed>::default();
    fixed.accumulate_overstep(Duration::from_millis(100));
    app.insert_resource(fixed);
    let mut virtual_time = Time::<Virtual>::default();
    virtual_time.set_relative_speed(speed);
    app.insert_resource(virtual_time);
    app.add_systems(Startup, tick_end);
    app.update();
    app.world().resource::<Time<Fixed>>().overstep()
}

#[test]
fn tick_end_discards_overstep_once_frame_budget_is_spent() {
    use super::config::SIM_BUDGET_MS_PER_FRAME;
    assert_eq!(
        overstep_after_tick_end(SIM_BUDGET_MS_PER_FRAME, 1.0),
        Duration::ZERO
    );
}

#[test]
fn tick_end_keeps_overstep_within_frame_budget_when_sped_up() {
    assert_eq!(
        overstep_after_tick_end(0.0, 2.0),
        Duration::from_millis(100)
    );
}

/// Ticks each frame runs when the frames take `frame_ms`.
fn ticks_per_frame(speed: f32, frame_ms: &[f64]) -> Vec<u32> {
    use bevy::app::App;
    use bevy::prelude::*;
    use bevy::time::{TimePlugin, TimeUpdateStrategy};

    let mut app = App::new();
    app.add_plugins(TimePlugin);
    app.insert_resource(Time::<Fixed>::from_hz(FIXED_TIMESTEP_HZ as f64));
    app.init_resource::<TickCounter>();
    app.add_systems(FixedUpdate, tick_end);
    app.world_mut()
        .resource_mut::<Time<Virtual>>()
        .set_relative_speed(speed);
    frame_ms
        .iter()
        .map(|ms| {
            app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f64(
                ms / 1000.0,
            )));
            app.update();
            let mut counter = app.world_mut().resource_mut::<TickCounter>();
            std::mem::take(&mut counter.ticks_this_frame)
        })
        .collect()
}

#[test]
fn normal_speed_runs_one_tick_per_frame_through_jitter_and_hiccups() {
    let period = 1000.0 / FIXED_TIMESTEP_HZ as f64;
    let mut frames = Vec::new();
    for i in 0..600 {
        frames.push(match i % 10 {
            0 => period + 4.0,
            1 => period - 4.0,
            _ => period,
        });
    }
    frames[200] = 47.0;
    let ticks = ticks_per_frame(1.0, &frames);
    assert!(ticks.iter().all(|&t| t <= 1), "{ticks:?}");
    let skipped = ticks[201..].iter().filter(|&&t| t == 0).count();
    assert_eq!(skipped, 0, "the hiccup must not echo: {ticks:?}");
}

#[test]
fn sped_up_sim_still_runs_several_ticks_per_frame() {
    let period = 1000.0 / FIXED_TIMESTEP_HZ as f64;
    let ticks = ticks_per_frame(4.0, &[period; 60]);
    assert!(ticks.iter().sum::<u32>() >= 4 * 58, "{ticks:?}");
}

#[test]
fn average_fps_counts_frames_not_the_last_frame() {
    use bevy::diagnostic::{
        Diagnostic, DiagnosticMeasurement, DiagnosticsStore, FrameTimeDiagnosticsPlugin,
    };
    let mut store = DiagnosticsStore::default();
    assert_eq!(super::diagnostics::average_fps(&store), 0.0);
    let mut frame_time = Diagnostic::new(FrameTimeDiagnosticsPlugin::FRAME_TIME);
    for value in [30.0, 10.0, 30.0, 10.0] {
        frame_time.add_measurement(DiagnosticMeasurement {
            time: std::time::Instant::now(),
            value,
        });
    }
    store.add(frame_time);
    assert!((super::diagnostics::average_fps(&store) - 50.0).abs() < 1e-9);
}

#[test]
fn advance_clock_writes_generation_ended_message() {
    use bevy::app::App;
    use bevy::prelude::*;

    let mut app = App::new();
    let mut clock = SimClock::new(2, 1000);
    clock.tick = 1;
    app.insert_resource(Clock(clock));
    app.add_message::<GenerationEnded>();
    app.add_message::<EpochEnded>();
    app.add_systems(Update, advance_clock);
    app.update();

    let resource_clock = app.world().resource::<Clock>();
    assert_eq!(resource_clock.0.tick, 2);
    assert_eq!(resource_clock.0.generation, 1);
    let msgs = app.world().resource::<Messages<GenerationEnded>>();
    assert_eq!(msgs.len(), 1);
}

const BIO_SHADER_SRC: &str = include_str!("../../assets/shaders/bio_material.wesl");

fn shader_const(name: &str) -> Option<String> {
    BIO_SHADER_SRC.lines().find_map(|line| {
        let line = line.trim();
        let rest = line.strip_prefix(&format!("const {name}:"))?;
        let value = rest.split('=').nth(1)?.trim().trim_end_matches(';').trim();
        Some(value.to_string())
    })
}

#[test]
fn shader_cell_radius_matches_sim_constant() {
    let value: f32 = shader_const("CELL_RADIUS")
        .expect("CELL_RADIUS const in shader")
        .parse()
        .expect("numeric CELL_RADIUS");
    assert!(approx_eq(value, bioscape::CELL_RADIUS, FLT_EPS));
}

#[test]
fn shader_reads_theme_from_material_emissive() {
    assert!(BIO_SHADER_SRC.contains("pbr_input.material.emissive.r"));
}

#[test]
fn god_menu_offers_both_themes_with_unique_labels() {
    let actions = super::godmode::GodAction::all();
    let themes: Vec<_> = actions.iter().filter_map(|a| a.theme()).collect();
    assert_eq!(themes, vec![VisualTheme::Dark, VisualTheme::Light]);
    let mut labels: Vec<&str> = actions.iter().map(|a| a.label()).collect();
    labels.sort_unstable();
    labels.dedup();
    assert_eq!(labels.len(), actions.len());
}

#[test]
fn shader_world_half_matches_sim_constant() {
    let x: f32 = shader_const("WORLD_HALF_X").unwrap().parse().unwrap();
    let y: f32 = shader_const("WORLD_HALF_Y").unwrap().parse().unwrap();
    assert!(approx_eq(x, bioscape::WORLD_HALF[0], FLT_EPS));
    assert!(approx_eq(y, bioscape::WORLD_HALF[1], FLT_EPS));
}

#[test]
fn shader_tag_layout_matches_rust_packing() {
    // Each field's shift as the shader reads it must agree with `VisualTag`.
    let probes = [
        (
            "energy",
            "unpack6(tag, 8u)",
            VisualTag {
                energy: 1.0,
                ..VisualTag::new(0)
            },
            63u32 << 8,
        ),
        (
            "shell",
            "unpack6(tag, 14u)",
            VisualTag {
                shell: 1.0,
                ..VisualTag::new(0)
            },
            63u32 << 14,
        ),
        (
            "state",
            "unpack4(tag, 20u)",
            VisualTag {
                state: 1.0,
                ..VisualTag::new(0)
            },
            15u32 << 20,
        ),
        (
            "age",
            "unpack4(tag, 24u)",
            VisualTag {
                age: 1.0,
                ..VisualTag::new(0)
            },
            15u32 << 24,
        ),
        (
            "dying",
            "unpack4(tag, 28u)",
            VisualTag {
                dying: 1.0,
                ..VisualTag::new(0)
            },
            15u32 << 28,
        ),
    ];
    for (name, shader_expr, tag, expected) in probes {
        assert!(
            BIO_SHADER_SRC.contains(shader_expr),
            "shader reads {name} via `{shader_expr}`"
        );
        assert_eq!(tag.pack(), expected, "rust packing of {name}");
    }
    assert!(
        BIO_SHADER_SRC.contains("(tag >> 4u) & 15u"),
        "pigment shift"
    );
    for (kind_name, kind) in [
        ("KIND_MEMBRANE", KIND_MEMBRANE),
        ("KIND_NUCLEUS", KIND_NUCLEUS),
        ("KIND_STIGMA", KIND_STIGMA),
        ("KIND_BRISTLE", KIND_BRISTLE),
        ("KIND_BRIDGE", KIND_BRIDGE),
        ("KIND_FOOD_PLANT", KIND_FOOD_PLANT),
        ("KIND_FOOD_CARRION", KIND_FOOD_CARRION),
        ("KIND_FLOOR", KIND_FLOOR),
        ("KIND_VACUOLE", KIND_VACUOLE),
        ("KIND_FLAGELLUM", KIND_FLAGELLUM),
        ("KIND_BURST", KIND_BURST),
    ] {
        let value: u32 = shader_const(kind_name)
            .unwrap_or_else(|| panic!("{kind_name} in shader"))
            .trim_end_matches('u')
            .parse()
            .unwrap();
        assert_eq!(value, kind, "{kind_name}");
    }
}

#[test]
fn shader_pigment_tables_match_rust_palette() {
    for (i, p) in PIGMENTS.iter().enumerate() {
        for hex in [p.base, p.nucleus, p.rim, p.glow] {
            let r = ((hex >> 16) & 0xFF) as f32 / 255.0;
            let g = ((hex >> 8) & 0xFF) as f32 / 255.0;
            let b = (hex & 0xFF) as f32 / 255.0;
            let needle = format!("vec3<f32>({:.4}, {:.4}, {:.4})", r, g, b);
            let needle = needle.replace(".0000", ".0").replace("1.0000", "1.0");
            assert!(
                BIO_SHADER_SRC.contains(&needle),
                "pigment {} ({}) color {hex:06x} missing from shader as {needle}",
                i,
                p.name
            );
        }
    }
}

#[test]
fn orbit_camera_distance_scales_with_zoom() {
    let mut cam = OrbitCamera::default();
    cam.target = Vec3::new(10.0, 20.0, 0.0);
    for &scale in &[
        CAMERA_SCALE_MIN,
        0.7,
        CAMERA_SCALE_INITIAL,
        CAMERA_SCALE_MAX,
    ] {
        cam.scale = scale;
        for &yaw in &[-2.0_f32, 0.0, 1.5] {
            for &pitch in &[CAMERA_PITCH_MIN, CAMERA_PITCH_INITIAL, CAMERA_PITCH_MAX] {
                cam.yaw = yaw;
                cam.pitch = pitch;
                let d = (cam.transform().translation - cam.target).length();
                assert!(
                    (d - CAMERA_OFFSET_DISTANCE * scale).abs() < 0.5,
                    "scale={scale} yaw={yaw} pitch={pitch} d={d}"
                );
            }
        }
    }
}

#[test]
fn cell_view_fractions_are_unit_range() {
    use bioscape::{Cell, WORLD_HALF};
    use rand::SeedableRng;
    let mut rng = rand::rngs::StdRng::seed_from_u64(11);
    for i in 0..50 {
        let mut cell = Cell::random(&mut rng, WORLD_HALF, i, 0, i);
        cell.energy = (i as f32) * 10.0;
        cell.age = (i as u64) * 1000;
        let v = CellView::from(&cell);
        for f in [
            v.energy_frac,
            v.age_frac,
            v.vision_frac,
            v.carnivore,
            v.shell,
        ] {
            assert!((0.0..=1.0).contains(&f), "{f}");
        }
    }
}
