use bevy::prelude::*;
use bioscape::sim::summary::gen_record;
use bioscape::{EventCalendar, MazeDifficulty, SimClock, INITIAL_CELLS};
use rustc_hash::FxHashMap;
use std::collections::VecDeque;
use std::path::PathBuf;
use std::time::Instant;

use super::config::{CAMERA_OFFSET_DISTANCE, CAMERA_PITCH_INITIAL, CAMERA_SCALE_INITIAL};

#[derive(Resource, Default)]
pub(super) struct TickCounter {
    pub(super) ticks_this_frame: u32,
    pub(super) sim_ms_this_frame: f64,
    pub(super) tick_start: Option<Instant>,
}

/// Sprint 174: newtype wrapping shared `bioscape::sim::World`. Initialised
/// at startup alongside renderer's existing `GpuFullPipeline`. Sprint 176
/// adds the per-frame `sim_tick` system + `sync_simworld_to_cellentity`
/// position copy; legacy renderer tick systems continue running in
/// parallel until S177 removes them.
#[derive(Resource)]
pub(super) struct SimWorld(pub(super) bioscape::sim::World);

/// Sprint 176: deterministic RNG for the renderer's `sim_tick`. Mirrors
/// headless `StdRng::seed_from_u64(seed)` so the same seed reproduces
/// the same trajectory across both binaries. Seeded with `WORLD_MAP_SEED`
/// at startup — overridable via CLI in a future sprint.
#[derive(Resource)]
pub(super) struct SimRng(pub(super) rand::rngs::StdRng);

#[derive(Resource, Debug, Clone, Copy)]
pub(super) struct WorldExtent {
    pub(super) half_x: f32,
    pub(super) half_y: f32,
    pub(super) half_z: f32,
}

impl WorldExtent {
    pub(super) fn as_array(self) -> [f32; 3] {
        [self.half_x, self.half_y, self.half_z]
    }
}

#[derive(Resource, Debug)]
pub(super) struct Clock(pub(super) SimClock);

#[derive(Resource, Debug, Clone, Copy)]
pub(super) struct FoodDensityFactor(pub(super) f32);

impl Default for FoodDensityFactor {
    fn default() -> Self {
        Self(1.0)
    }
}

/// Persistent cell_id ↔ Entity ↔ position lookup. Build raz/tick v
/// `rebuild_cell_entity_lookups` před brain_act fází; consume v
/// resolve_cell_collisions, cell_eats_food, draw_bond_gizmos, pool_bonded_*.
/// Pre-fix: 6+ systémů buildovalo vlastní `FxHashMap` per tick.
#[derive(Resource, Default)]
pub(super) struct CellEntityLookups {
    pub(super) id_to_entity: FxHashMap<u64, Entity>,
    pub(super) id_to_position: FxHashMap<u64, [f32; 3]>,
    pub(super) entity_to_idx: FxHashMap<Entity, usize>,
    /// Vec indexed by `entity_to_idx[Entity]` — drží position pro O(1) lookup
    /// v collision phase 2.
    pub(super) positions_by_idx: Vec<[f32; 3]>,
}

impl CellEntityLookups {
    #[allow(dead_code)]
    pub(super) fn rebuild<'a>(&mut self, iter: impl Iterator<Item = (Entity, u64, [f32; 3])>) {
        self.id_to_entity.clear();
        self.id_to_position.clear();
        self.entity_to_idx.clear();
        self.positions_by_idx.clear();
        for (entity, cell_id, pos) in iter {
            let idx = self.positions_by_idx.len();
            self.positions_by_idx.push(pos);
            self.id_to_entity.insert(cell_id, entity);
            self.id_to_position.insert(cell_id, pos);
            self.entity_to_idx.insert(entity, idx);
        }
    }
}

/// Sprint 66: monotonic counter pro Cell.cell_id přidělování. Initial pop
/// uses ids 0..INITIAL_CELLS, takže start = INITIAL_CELLS. Children z
/// reproduce čerpají odsud.
#[derive(Resource)]
pub(super) struct NextCellId(pub(super) u64);

impl Default for NextCellId {
    fn default() -> Self {
        Self(INITIAL_CELLS as u64)
    }
}

/// Sprint 66: per-pair contact tick tracker. Klíč je `(min_id, max_id)`
/// stable Cell.cell_id páru. Resource žije celý běh — generation reset
/// nemažeme (kontakt může běžet napříč generační hranicí).
#[derive(Resource, Default)]
pub(super) struct ContactProgress(pub(super) FxHashMap<(u64, u64), u32>);

/// Sprint 109: deterministicky vygenerovaný kalendář environmentálních shocků
/// pro celý běh rendereru. Default empty (no-op). Sprint 110+ integruje efekty
/// per shock kind. Init z env varu `BIOSCAPE_SHOCKS_MEAN_GENS` (parse u32);
/// ignoruje ho při unset / `0`.
#[derive(Resource, Default)]
pub(super) struct EventCalendarResource(pub(super) EventCalendar);

/// Sprint 52: maps Bevy `Entity` ↔ slot index v `CellsGpu` SoA bufferech.
/// Sloty jsou dense (0..n, žádné holes) přes swap_remove pattern při death.
#[derive(Resource, Default)]
pub(super) struct CellSlotMap {
    pub(super) slot_to_entity: Vec<Entity>,
    pub(super) entity_to_slot: FxHashMap<Entity, usize>,
}

/// S195 entity pool — recycles hidden cell entities + their spike children
/// instead of despawning them on shrink. Sidesteps Bevy issue
/// [#22065](https://github.com/bevyengine/bevy/issues/22065): every
/// `Entity::despawn()` against an `ExtendedMaterial` user leaks an entry in
/// `specialized_material_pipeline_cache`, and the cache grows forever — over
/// long runs the render pass takes longer and longer to specialize.
///
/// On shrink we toggle `Visibility::Hidden` and stash the entity here. On
/// grow we pop one and re-insert `CellEntity` + `MeshMaterial3d` + `Transform`
/// + `Visibility::Visible`. Spike children stay alive across recycles —
/// their `owner: Entity` still points to the same `Entity` id even after the
/// underlying cell data changed, and `sync_spikes` reads fresh data from the
/// `CellEntity` component each frame anyway.
///
/// Memory bound: pool size ≤ max_population (~1500 entities) so worst-case
/// ECS footprint is ~9k entities (1500 cells × (1 + SPIKE_SLOTS=5 children))
/// = ~few MB — bounded, not a leak.
#[derive(Resource, Default)]
pub(super) struct CellEntityPool {
    pub(super) free_cells: Vec<Entity>,
}

#[allow(dead_code)]
impl CellSlotMap {
    pub(super) fn allocate(&mut self, entity: Entity) -> usize {
        let slot = self.slot_to_entity.len();
        self.slot_to_entity.push(entity);
        self.entity_to_slot.insert(entity, slot);
        slot
    }

    /// Release slot pro entity. Vrací `Some((freed_slot, moved_entity))`
    /// pokud entity byla zaregistrovaná. `moved_entity` je Some pokud
    /// freed_slot byl zaplněn cell ze zadního slotu (swap_remove pattern).
    pub(super) fn release(&mut self, entity: Entity) -> Option<(usize, Option<Entity>)> {
        let slot = self.entity_to_slot.remove(&entity)?;
        let last = self.slot_to_entity.len() - 1;
        let moved = if slot != last {
            let moved_entity = self.slot_to_entity[last];
            self.slot_to_entity[slot] = moved_entity;
            self.entity_to_slot.insert(moved_entity, slot);
            Some(moved_entity)
        } else {
            None
        };
        self.slot_to_entity.pop();
        Some((slot, moved))
    }

    pub(super) fn slot_of(&self, entity: Entity) -> Option<usize> {
        self.entity_to_slot.get(&entity).copied()
    }

    pub(super) fn len(&self) -> usize {
        self.slot_to_entity.len()
    }
}

#[derive(Resource)]
pub(super) struct CellMesh(pub(super) Handle<Mesh>);

/// Shared unit meshes for the non-cell visuals; instances scale them.
#[derive(Resource, Clone)]
pub(crate) struct VisualMeshes {
    pub(super) bristle: Handle<Mesh>,
    pub(super) flagellum: Handle<Mesh>,
    pub(super) burst: Handle<Mesh>,
    pub(super) bridge: Handle<Mesh>,
    pub(super) food: Handle<Mesh>,
}

/// Orbit camera state. The camera circles `target` in spherical coordinates
/// (yaw = rotation around world Z, pitch = elevation above the xy plane:
/// 0 = horizon, π/2 = top-down) at distance `CAMERA_OFFSET_DISTANCE × scale`.
#[derive(Resource, Debug, Clone, Copy)]
pub(super) struct OrbitCamera {
    pub(super) target: Vec3,
    pub(super) yaw: f32,
    pub(super) pitch: f32,
    /// Zoom factor on the camera distance. Smaller = closer.
    pub(super) scale: f32,
}

impl Default for OrbitCamera {
    fn default() -> Self {
        Self {
            target: Vec3::ZERO,
            yaw: 0.0,
            pitch: CAMERA_PITCH_INITIAL,
            scale: CAMERA_SCALE_INITIAL,
        }
    }
}

impl OrbitCamera {
    /// `BIOSCAPE_CAMERA=<scale>[,<yaw>,<pitch>[,<x>,<y>]]` overrides the
    /// initial view (screenshot runs on Xvfb can't scroll or drag).
    pub(super) fn from_env_or_default() -> Self {
        let mut cam = Self::default();
        if let Ok(spec) = std::env::var("BIOSCAPE_CAMERA") {
            let parts: Vec<f32> = spec
                .split(',')
                .filter_map(|p| p.trim().parse().ok())
                .collect();
            if let Some(&scale) = parts.first() {
                cam.scale = scale.clamp(
                    super::config::CAMERA_SCALE_MIN,
                    super::config::CAMERA_SCALE_MAX,
                );
            }
            if parts.len() >= 3 {
                cam.yaw = parts[1];
                cam.pitch = parts[2].clamp(
                    super::config::CAMERA_PITCH_MIN,
                    super::config::CAMERA_PITCH_MAX,
                );
            }
            if parts.len() >= 5 {
                cam.target = Vec3::new(parts[3], parts[4], 0.0);
            }
        }
        cam
    }

    pub(super) fn distance(&self) -> f32 {
        CAMERA_OFFSET_DISTANCE * self.scale
    }

    pub(super) fn transform(&self) -> Transform {
        let cos_p = self.pitch.cos();
        let offset = Vec3::new(
            -self.yaw.sin() * cos_p,
            -self.yaw.cos() * cos_p,
            self.pitch.sin(),
        ) * self.distance();
        let pos = self.target + offset;
        Transform::from_translation(pos).looking_at(self.target, Vec3::Z)
    }
}

/// Sprint 128: cooperative food packets. Vec uloženo přímo v Resource (žádná
/// per-node Entity — coop food má jen pozici a stav, žádné rendering aspekty
/// v této verzi).
#[derive(Resource, Default)]
pub(super) struct CoopFoodResource(pub(super) Vec<bioscape::CoopFood>);

#[derive(Resource, Clone)]
pub(super) struct ScreencastConfig {
    pub(super) dir: PathBuf,
    pub(super) interval_secs: f32,
    pub(super) duration_secs: f32,
    pub(super) started_at: Option<f32>,
    pub(super) last_capture: f32,
    pub(super) frame_idx: u32,
}

/// Sim rebuilds that only the systems owning the ECS side effects (entity
/// despawn, wall meshes) may perform. The MCP dispatcher queues them here;
/// `restart_simulation` / `toggle_maze_world` consume them and bump the
/// `*_done` counters so a deferred reply can tell when its ticket finished.
#[derive(Resource, Default)]
pub(super) struct UiRequests {
    pub(super) restart: Option<RestartRequest>,
    pub(super) restart_issued: u64,
    pub(super) restart_done: u64,
    pub(super) last_restart_error: Option<String>,
    pub(super) maze: Option<MazeRequest>,
    pub(super) maze_issued: u64,
    pub(super) maze_done: u64,
}

impl UiRequests {
    pub(super) fn request_restart(&mut self, request: RestartRequest) -> u64 {
        self.restart = Some(request);
        self.restart_issued += 1;
        self.restart_issued
    }

    pub(super) fn request_maze(&mut self, request: MazeRequest) -> u64 {
        self.maze = Some(request);
        self.maze_issued += 1;
        self.maze_issued
    }
}

#[derive(Debug, Clone)]
pub(super) enum RestartRequest {
    Fresh,
    Checkpoint(PathBuf),
}

#[derive(Debug, Clone, Copy)]
pub(super) struct MazeRequest {
    pub(super) difficulty: Option<MazeDifficulty>,
    pub(super) seed: Option<u64>,
}

/// Cell the orbit camera tracks every frame (`look_at_cell … follow`).
#[derive(Resource, Default)]
pub(super) struct CameraFollow(pub(super) Option<u64>);

/// One compact record per finished generation, so an agent can read a trend
/// without polling the sim every generation.
#[derive(Resource)]
pub(super) struct GenHistory {
    rows: VecDeque<serde_json::Value>,
    capacity: usize,
}

impl Default for GenHistory {
    fn default() -> Self {
        Self::with_capacity(2000)
    }
}

impl GenHistory {
    pub(super) fn with_capacity(capacity: usize) -> Self {
        Self {
            rows: VecDeque::with_capacity(capacity.min(256)),
            capacity,
        }
    }

    pub(super) fn record(&mut self, world: &bioscape::sim::World, generation: u64) {
        if self.rows.len() == self.capacity {
            self.rows.pop_front();
        }
        self.rows.push_back(gen_record(world, generation));
    }

    pub(super) fn len(&self) -> usize {
        self.rows.len()
    }

    pub(super) fn clear(&mut self) {
        self.rows.clear();
    }

    /// The most recent `last` rows, thinned to every `every`-th (the newest
    /// row is always kept), oldest first.
    pub(super) fn tail(&self, last: usize, every: usize) -> Vec<serde_json::Value> {
        let every = every.max(1);
        let start = self.rows.len().saturating_sub(last);
        let newest = self.rows.len().saturating_sub(1);
        self.rows
            .iter()
            .enumerate()
            .skip(start)
            .filter(|(i, _)| (newest - i) % every == 0)
            .map(|(_, row)| row.clone())
            .collect()
    }
}
