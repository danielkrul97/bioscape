use bevy::diagnostic::{FrameTimeDiagnosticsPlugin, LogDiagnosticsPlugin};
use bevy::prelude::*;
use bioscape::{SimClock, FIXED_TIMESTEP_HZ, GENERATIONS_PER_EPOCH, TICKS_PER_GENERATION};
use std::path::PathBuf;

#[cfg(feature = "audio")]
mod audio;
mod camera;
mod components;
mod config;
mod diagnostics;
mod gizmos;
mod godmode;
mod input;
mod inspector;
mod material;
mod mcp;
mod resources;
mod screencast;
mod setup;
mod sim_config;
mod stats;
mod systems;
mod visual;
mod world_map;

use camera::*;
use components::*;
use gizmos::*;
use godmode::*;
use input::*;
use material::*;
use resources::*;
use screencast::*;
use setup::*;
use stats::*;
use systems::*;
use visual::*;

use diagnostics::{advance_clock, report_frame_diagnostics, sim_view_stale, tick_end, tick_start};

pub fn run() {
    // Sprint 87: bevy_diagnostic plugins jen na CLI flag `--diag`. Default
    // run je tichý (žádný LogDiagnostics spam, žádný frame-time tracking
    // overhead). `add_measurement` v existujících systémech zůstává unconditional
    // — pokud diag není registrovaný, je no-op.
    let want_diag = std::env::args().any(|a| a == "--diag");
    // Profiling levers (env-gated, default off): NO_VSYNC uncaps the Fifo
    // present cap so frame_time reflects real work instead of the 60 Hz vblank
    // wait; NO_GIZMOS unschedules the per-cell debug-line systems so an A/B run
    // attributes their cost.
    let no_vsync = std::env::var("BIOSCAPE_NO_VSYNC").is_ok();
    let no_gizmos = std::env::var("BIOSCAPE_NO_GIZMOS").is_ok();
    // NO_FOOD starts with food hidden (never spawned until `F` shows it), so
    // an A/B run can attribute its render cost.
    let no_food = std::env::var("BIOSCAPE_NO_FOOD").is_ok();
    // Sprint 97 follow-up: in-process screencast (Bevy `Screenshot` API).
    // CLI: `--screencast=<dir>[,fps,duration_secs]` — fps default 1, duration
    // default 300s (= 5 min). PNG sequence; assemble s ffmpeg ven.
    // Důvod: ffmpeg x11grab + xfce4-screenshooter vrátily black frame přes
    // NVIDIA proprietary driver compositor — Bevy in-process capture čte
    // přímo z own swap-chain a nezávisí na external grabber.
    let screencast_cfg = std::env::args()
        .find_map(|a| a.strip_prefix("--screencast=").map(String::from))
        .map(|spec| {
            let parts: Vec<&str> = spec.split(',').collect();
            ScreencastConfig {
                dir: PathBuf::from(parts[0]),
                interval_secs: parts.get(1).and_then(|s| s.parse().ok()).unwrap_or(1.0_f32),
                duration_secs: parts
                    .get(2)
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(300.0_f32),
                started_at: None,
                last_capture: 0.0,
                frame_idx: 0,
            }
        });

    // MCP control plane for agents (Claude Code): on by default on
    // 127.0.0.1:7433; `--mcp-port=N` / `BIOSCAPE_MCP_PORT` move it,
    // `--no-mcp` / `BIOSCAPE_MCP=off` disable it.
    let mcp_disabled = std::env::args().any(|a| a == "--no-mcp")
        || matches!(
            std::env::var("BIOSCAPE_MCP").ok().as_deref(),
            Some("0") | Some("off") | Some("false")
        );
    let mcp_port = (!mcp_disabled).then(|| {
        std::env::args()
            .find_map(|a| a.strip_prefix("--mcp-port=").and_then(|s| s.parse().ok()))
            .unwrap_or_else(bioscape::mcp::port_from_env)
    });

    let mut app = App::new();
    app.add_plugins(DefaultPlugins.set(WindowPlugin {
        primary_window: Some(Window {
            title: "Bioscape".into(),
            present_mode: if no_vsync {
                bevy::window::PresentMode::AutoNoVsync
            } else {
                bevy::window::PresentMode::Fifo
            },
            ..default()
        }),
        ..default()
    }));
    // Sprint 91: registrace ExtendedMaterial<StandardMaterial, BioMaterialExt>
    // pipeline. Bez toho by Bevy nevěděl, jak rendrovat naše custom material
    // (asset by se loadnul ale shader by se nezkompiloval).
    app.add_plugins(MaterialPlugin::<BioMaterial>::default());

    // Sprint 187: Cell inspector — picking + gizmo outline + egui dialog
    // + JSON export. Pulls in `EguiPlugin` automatically.
    app.add_plugins(inspector::InspectorPlugin);
    app.add_plugins(mcp::McpPlugin { port: mcp_port });

    #[cfg(feature = "audio")]
    app.add_plugins(audio::BioscapeAudioPlugin);

    // FrameTimeDiagnosticsPlugin runs unconditionally so the stats overlay
    // can show FPS — its overhead is just a few timestamps per frame. The
    // verbose log spam and custom per-system diagnostics stay behind `--diag`.
    app.add_plugins(FrameTimeDiagnosticsPlugin::default());
    if want_diag {
        app.add_plugins(LogDiagnosticsPlugin::default());
        diagnostics::register_diagnostics(&mut app);
    }

    // Sprint 184: EventCalendar generation moved into `setup` so it can
    // pick up `SimConfig::seed` (loaded from `bioscape.json`). Pre-S184
    // this used the literal `WORLD_MAP_SEED`, which made the shock
    // schedule diverge from the headless run for any non-default seed.

    app.init_resource::<gizmos::ShowVibration>()
        .init_resource::<ShowWhiskers>()
        .init_resource::<TickCounter>()
        // Darkfield background; must match the DistanceFog color in `setup`
        // so fogged cells dissolve into it without an edge.
        .insert_resource(ClearColor(Color::srgb(0.02, 0.031, 0.059)))
        .init_resource::<VisualTheme>()
        .init_resource::<BridgePool>()
        .init_resource::<FoodPool>()
        .init_resource::<LysisPool>()
        .init_resource::<OrbitCamera>()
        .insert_resource(Time::<Fixed>::from_hz(FIXED_TIMESTEP_HZ as f64))
        .insert_resource(Clock(SimClock::new(
            TICKS_PER_GENERATION,
            GENERATIONS_PER_EPOCH,
        )))
        .init_resource::<CellEntityLookups>()
        .init_resource::<CellEntityPool>()
        .init_resource::<FoodDensityFactor>()
        .init_resource::<NextCellId>()
        .init_resource::<ContactProgress>()
        .init_resource::<CoopFoodResource>()
        .init_resource::<GodMode>()
        .init_resource::<UiRequests>()
        .init_resource::<CameraFollow>()
        .init_resource::<GenHistory>()
        .add_message::<GenerationEnded>()
        .add_message::<EpochEnded>()
        .add_systems(
            Startup,
            (setup_time_cap, setup, setup_stats_overlay).chain(),
        )
        // Sprint 178: minimal FixedUpdate chain — shared `sim_tick` is now
        // canonical. Legacy renderer tick systems (~25 functions across
        // `brains.rs`, `brains_gpu.rs`, `collisions.rs`, `fields.rs`,
        // `food.rs`, `lifecycle.rs`, `physics.rs`) jsou unscheduled here;
        // jejich code zatím zůstává v tree pro reference, ale Bevy je
        // nikdy nevolá. Dead-code warnings se objeví v cargo build —
        // S181 cleanup je smaže.
        //
        // Schedule:
        //   tick_start  → frame-timing diagnostic open
        //   advance_clock  → renderer's SimClock resource (used by some UI)
        //   sim_tick  → world.tick(&mut rng), all S133-S172 plasticity
        //   tick_end  → frame-timing diagnostic close
        .add_systems(
            FixedUpdate,
            (tick_start, advance_clock, sim_tick, tick_end).chain(),
        )
        // The visual mirror of `world.cells` runs once per frame (not once
        // per tick: with 2-3 catch-up ticks per frame only the last copy was
        // ever drawn) and only when the sim state it mirrors changed.
        .add_systems(
            Update,
            (
                sync_simworld_to_cellentity,
                sync_transforms,
                sync_spikes,
                sync_organelles,
                sync_bridges,
            )
                .chain()
                .run_if(sim_view_stale),
        )
        // Ambient motion runs every frame regardless of sim progress.
        .add_systems(Update, (animate_lysis, apply_theme))
        .add_systems(
            Update,
            (
                speed_input,
                god_mode_button_hover,
                camera_orbit_input,
                camera_zoom_input,
                camera_pan_input,
                update_orbit_camera_transform,
                toggle_vibration_overlay,
                toggle_maze_world,
                log_clock_events,
                toggle_stats_overlay,
                toggle_world_map_overlay,
                update_stats_overlay,
                gizmos::sync_vibration_shadow,
                report_frame_diagnostics,
                screencast_capture,
            ),
        )
        .add_systems(Update, (toggle_whiskers, toggle_food))
        .insert_resource(ShowFood(!no_food))
        // God-mode pipeline runs before camera input so RMB orbit suppression
        // takes effect on the same tick as the press. Order inside the chain:
        // handle button hits first, then run the RMB state machine, then close
        // on outside-clicks. Separate `add_systems` call avoids nested-tuple
        // trait resolution issues with `.chain()`.
        .add_systems(
            Update,
            (
                god_mode_handle_action,
                god_mode_input,
                close_menu_on_outside_click,
            )
                .chain()
                .before(camera_orbit_input),
        )
        .add_systems(Update, restart_simulation);
    app.add_systems(
        Update,
        sync_food
            .after(sync_simworld_to_cellentity)
            .run_if(sim_view_stale.or_else(resource_changed::<ShowFood>)),
    );
    if !no_gizmos {
        app.add_systems(
            Update,
            (
                draw_vibration_gizmos,
                draw_hazard_pulse_gizmos,
                draw_whiskers,
            )
                .after(sync_simworld_to_cellentity),
        );
    }
    if let Some(cfg) = screencast_cfg {
        let _ = std::fs::create_dir_all(&cfg.dir);
        eprintln!(
            "screencast: dir={:?} interval={}s duration={}s",
            cfg.dir, cfg.interval_secs, cfg.duration_secs
        );
        app.insert_resource(cfg);
    }
    app.run();
}

#[cfg(test)]
mod tests;
