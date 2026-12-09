use bevy::ecs::system::SystemParam;
use bevy::prelude::*;
use bioscape::{MazeDifficulty, ObstacleField, WORLD_HALF, WORLD_MAP_SEED};

use super::components::{CellEntity, MazeWallEntity, SpikeEntity, StatsRoot, WorldMapOverlay};
use super::gizmos::ShowVibration;
use super::godmode::{GodMenuRoot, GodMode, GodModeState};
use super::material::BioMaterials;
use super::resources::{
    CellEntityLookups, CellEntityPool, CellMesh, CellSlotMap, Clock, ContactProgress,
    CoopFoodResource, EventCalendarResource, FoodDensityFactor, GenHistory, NextCellId,
    RestartRequest, SimRng, SimWorld, TickCounter, UiRequests, VisualMeshes,
};
use super::setup::{build_world, WorldSource};
use super::sim_config::SimConfig;
use super::visual::{spawn_cell_visual, CellVisualAssets};

pub(super) fn speed_input(keys: Res<ButtonInput<KeyCode>>, mut time: ResMut<Time<Virtual>>) {
    if keys.just_pressed(KeyCode::Space) {
        if time.is_paused() {
            time.unpause();
            info!("sim: unpaused");
        } else {
            time.pause();
            info!("sim: paused");
        }
    }

    let preset = if keys.just_pressed(KeyCode::Digit1) {
        Some(1.0)
    } else if keys.just_pressed(KeyCode::Digit2) {
        Some(10.0)
    } else if keys.just_pressed(KeyCode::Digit3) {
        Some(100.0)
    } else if keys.just_pressed(KeyCode::Digit4) {
        Some(1000.0)
    } else {
        None
    };

    let delta = if keys.just_pressed(KeyCode::ArrowUp) {
        1.0
    } else if keys.just_pressed(KeyCode::ArrowDown) {
        -1.0
    } else {
        0.0
    };

    // Asymetrický step: nad 1× ±1 (1, 2, 3, …, 1000), pod 1× půlení/zdvojení
    // (1, 0.5, 0.25, …, 0.0625). Floor 1/16 dává ~4 ticks/s (z 60 Hz fixed
    // timestepu) — užitečné pro pozorování single-tick eventů (Hebbian update,
    // bond resolution, predation hit) bez fully-paused stop.
    let new_speed = match (preset, delta) {
        (Some(p), _) => Some(p),
        (None, d) if d != 0.0 => {
            let s = time.relative_speed();
            let next = if d > 0.0 {
                if s >= 1.0 {
                    s + 1.0
                } else {
                    s * 2.0
                }
            } else if s > 1.0 {
                s - 1.0
            } else {
                s * 0.5
            };
            Some(next.clamp(0.0625, 1000.0))
        }
        _ => None,
    };

    if let Some(speed) = new_speed {
        time.set_relative_speed(speed);
        if time.is_paused() {
            time.unpause();
        }
        info!("sim: {}× speed", speed);
    }
}

pub(super) fn toggle_stats_overlay(
    keys: Res<ButtonInput<KeyCode>>,
    mut nodes: Query<&mut Node, With<StatsRoot>>,
) {
    if !keys.just_pressed(KeyCode::KeyH) {
        return;
    }
    let Ok(mut node) = nodes.single_mut() else {
        return;
    };
    node.display = match node.display {
        Display::None => Display::Flex,
        _ => Display::None,
    };
}

pub(super) fn toggle_vibration_overlay(
    keys: Res<ButtonInput<KeyCode>>,
    mut show: ResMut<ShowVibration>,
) {
    if !keys.just_pressed(KeyCode::KeyV) {
        return;
    }
    show.0 = !show.0;
    info!("vibration overlay: {}", if show.0 { "on" } else { "off" });
}

pub(super) fn toggle_world_map_overlay(
    keys: Res<ButtonInput<KeyCode>>,
    mut overlays: Query<&mut Visibility, With<WorldMapOverlay>>,
) {
    if !keys.just_pressed(KeyCode::KeyM) {
        return;
    }
    for mut vis in &mut overlays {
        *vis = match *vis {
            Visibility::Hidden => Visibility::Visible,
            _ => Visibility::Hidden,
        };
    }
}

/// One wall-voxel mesh per occupied voxel of `field`.
pub(super) fn spawn_maze_walls(
    field: &ObstacleField,
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
) {
    let cs = field.voxel_size();
    let half_z = WORLD_HALF[2];
    let wall_mesh = meshes.add(Cuboid::new(cs[0], cs[1], 2.0 * half_z).mesh());
    let wall_material = materials.add(StandardMaterial {
        base_color: Color::srgb(0.20, 0.18, 0.16),
        perceptual_roughness: 0.85,
        metallic: 0.05,
        ..default()
    });
    let res_x = field.resolution[0];
    let res_y = field.resolution[1];
    for vy in 0..res_y {
        for vx in 0..res_x {
            if !field.occupied()[vy * res_x + vx] {
                continue;
            }
            let cx = -WORLD_HALF[0] + (vx as f32 + 0.5) * cs[0];
            let cy = -WORLD_HALF[1] + (vy as f32 + 0.5) * cs[1];
            commands.spawn((
                MazeWallEntity,
                Mesh3d(wall_mesh.clone()),
                MeshMaterial3d(wall_material.clone()),
                Transform::from_xyz(cx, cy, 0.0),
            ));
        }
    }
}

/// `KeyL` toggles the maze on the shared `World` (its `obstacles` are the
/// source of truth), an MCP `set_maze` request sets it explicitly: on →
/// `rebuild_maze` (the key uses medium difficulty and a walking seed so each
/// toggle gets a fresh layout) plus one wall-voxel mesh per occupied voxel;
/// off → `clear_maze` and despawn the walls. The GPU step / sensor / field
/// shaders pick the change up from the world's own uploads.
pub(super) fn toggle_maze_world(
    keys: Res<ButtonInput<KeyCode>>,
    mut requests: ResMut<UiRequests>,
    mut sim_world: ResMut<SimWorld>,
    mut sim_rng: ResMut<SimRng>,
    walls: Query<Entity, With<MazeWallEntity>>,
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    let (target, seed, from_request) = if keys.just_pressed(KeyCode::KeyL) {
        let next = if sim_world.0.obstacles.is_some() {
            None
        } else {
            Some(MazeDifficulty::Medium)
        };
        (next, None, false)
    } else if let Some(req) = requests.maze.take() {
        (req.difficulty, req.seed, true)
    } else {
        return;
    };
    // A fused tick may be in flight; drain it so the rebuild lands on a
    // consistent world.
    sim_world.0.finish_pending_tick(&mut sim_rng.0);
    for entity in &walls {
        commands.entity(entity).despawn();
    }
    match target {
        None => {
            info!("maze: off");
            sim_world.0.clear_maze();
        }
        Some(difficulty) => {
            sim_world
                .0
                .rebuild_maze(difficulty, seed.unwrap_or(WORLD_MAP_SEED));
            if let Some(field) = sim_world.0.obstacles.as_ref() {
                info!(
                    "maze: on ({}, {}×{} voxels, goal at [{:.0}, {:.0}])",
                    difficulty.label(),
                    field.resolution[0],
                    field.resolution[1],
                    field.goal_position[0],
                    field.goal_position[1]
                );
                spawn_maze_walls(field, &mut commands, &mut meshes, &mut materials);
            }
        }
    }
    if from_request {
        requests.maze_done += 1;
    }
}

#[derive(SystemParam)]
pub(super) struct RestartAssets<'w> {
    pub(super) cell_mesh: Res<'w, CellMesh>,
    pub(super) visual_meshes: Res<'w, VisualMeshes>,
    pub(super) materials: Res<'w, BioMaterials>,
    pub(super) meshes: ResMut<'w, Assets<Mesh>>,
    pub(super) std_materials: ResMut<'w, Assets<StandardMaterial>>,
}

#[derive(SystemParam)]
pub(super) struct RestartRegistries<'w> {
    pub(super) slot_map: ResMut<'w, CellSlotMap>,
    pub(super) pool: ResMut<'w, CellEntityPool>,
    pub(super) next_id: ResMut<'w, NextCellId>,
}

#[derive(SystemParam)]
pub(super) struct RestartSimResources<'w> {
    pub(super) clock: ResMut<'w, Clock>,
    pub(super) tick_counter: ResMut<'w, TickCounter>,
    pub(super) food_density: ResMut<'w, FoodDensityFactor>,
    pub(super) contact_progress: ResMut<'w, ContactProgress>,
    pub(super) coop_food: ResMut<'w, CoopFoodResource>,
    pub(super) lookups: ResMut<'w, CellEntityLookups>,
    pub(super) god: ResMut<'w, GodMode>,
    pub(super) sim_world: ResMut<'w, SimWorld>,
    pub(super) sim_rng: ResMut<'w, SimRng>,
    pub(super) event_calendar: ResMut<'w, EventCalendarResource>,
    pub(super) sim_config: Res<'w, SimConfig>,
    pub(super) requests: ResMut<'w, UiRequests>,
    pub(super) history: ResMut<'w, GenHistory>,
}

#[derive(SystemParam)]
pub(super) struct RestartEntities<'w, 's> {
    pub(super) cells: Query<'w, 's, Entity, With<CellEntity>>,
    pub(super) spikes: Query<'w, 's, Entity, With<SpikeEntity>>,
    pub(super) menus: Query<'w, 's, Entity, With<GodMenuRoot>>,
    pub(super) walls: Query<'w, 's, Entity, With<MazeWallEntity>>,
}

/// `KeyR` (or an MCP restart / load request) restarts the simulation in
/// place: despawn all entities, rebuild the shared `SimWorld` from
/// `SimConfig` (matching the original startup) or a checkpoint, and respawn
/// visual entities sized to the freshly-initialised world. Camera and time
/// speed are preserved; the maze follows the config / checkpoint.
pub(super) fn restart_simulation(
    keys: Res<ButtonInput<KeyCode>>,
    mut commands: Commands,
    entities: RestartEntities,
    mut assets: RestartAssets,
    mut registries: RestartRegistries,
    mut sim_res: RestartSimResources,
) {
    let request = sim_res.requests.restart.take();
    if !keys.just_pressed(KeyCode::KeyR) && request.is_none() {
        return;
    }
    let from_request = request.is_some();
    let source = match request {
        Some(RestartRequest::Checkpoint(path)) => WorldSource::Checkpoint(path),
        Some(RestartRequest::Fresh) | None => WorldSource::Fresh,
    };
    // Build first so a failed load leaves the running world untouched.
    let built = match build_world(&sim_res.sim_config, &source) {
        Ok(built) => built,
        Err(e) => {
            error!("sim: restart failed ({e})");
            if from_request {
                sim_res.requests.last_restart_error = Some(e);
                sim_res.requests.restart_done += 1;
            }
            return;
        }
    };

    for entity in &entities.cells {
        commands.entity(entity).despawn();
    }
    for entity in &entities.spikes {
        commands.entity(entity).despawn();
    }
    for entity in &entities.menus {
        commands.entity(entity).despawn();
    }
    for entity in &entities.walls {
        commands.entity(entity).despawn();
    }

    sim_res.clock.0 = built.world.clock;
    *sim_res.tick_counter = TickCounter::default();
    sim_res.food_density.0 = 1.0;
    sim_res.contact_progress.0.clear();
    sim_res.coop_food.0.clear();
    sim_res.lookups.id_to_entity.clear();
    sim_res.lookups.id_to_position.clear();
    sim_res.lookups.entity_to_idx.clear();
    sim_res.lookups.positions_by_idx.clear();
    sim_res.god.state = GodModeState::Idle;
    sim_res.history.clear();
    registries.slot_map.slot_to_entity.clear();
    registries.slot_map.entity_to_slot.clear();
    // R-press despawns all CellEntity (including hidden+pooled ones), so any
    // Entity refs left in `free_cells` are now stale (generation bumped).
    // The next `sync_simworld_to_cellentity` Grow phase would `pop()` a stale
    // ref and panic on `insert<CellEntity>`. Clear the pool alongside the
    // slot_map so the post-restart world starts with a fresh entity pool.
    registries.pool.free_cells.clear();

    registries.next_id.0 = built.world.next_cell_id;

    let visual_assets = CellVisualAssets {
        cell_mesh: &assets.cell_mesh.0,
        meshes: &assets.visual_meshes,
        materials: &assets.materials,
    };
    for cell in &built.world.cells {
        let entity = spawn_cell_visual(&mut commands, &visual_assets, cell);
        registries.slot_map.allocate(entity);
    }
    if let Some(field) = built.world.obstacles.as_ref() {
        spawn_maze_walls(
            field,
            &mut commands,
            &mut assets.meshes,
            &mut assets.std_materials,
        );
    }

    let new_cell_count = built.world.cells.len();
    let new_food_count = built.world.foods.len();
    let generation = built.world.clock.generation;
    sim_res.sim_world.0 = built.world;
    sim_res.sim_rng.0 = built.rng;
    sim_res.event_calendar.0 = built.calendar;
    if from_request {
        sim_res.requests.last_restart_error = None;
        sim_res.requests.restart_done += 1;
    }

    info!(
        "sim: restarted (seed={}, sim cells={}, sim food={}, gen={})",
        sim_res.sim_config.seed, new_cell_count, new_food_count, generation
    );
}
