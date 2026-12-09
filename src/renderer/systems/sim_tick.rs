//! Sprint 176: shared-driver tick system. Runs `world.tick(&mut rng)`
//! once per Bevy FixedUpdate. Sprint 177 adds `sync_simworld_to_cellentity`
//! to overwrite legacy `CellEntity` state with SimWorld cells, so the
//! visual pipeline (sync_transforms, gizmos, materials) now reflects
//! SimWorld dynamics. Legacy tick systems continue to run in parallel
//! but their writes are immediately clobbered.

use bevy::prelude::*;
use rustc_hash::FxHashSet;

use super::super::components::{CellEntity, CellView, Pooled};
use super::super::material::BioMaterials;
use super::super::resources::{
    CellEntityPool, CellMesh, CellSlotMap, GenHistory, SimRng, SimWorld, VisualMeshes,
};
use super::super::visual::lysis::{spawn_lysis_ghost, LysisPool};
use super::super::visual::{recycle_cell_visual, spawn_cell_visual, CellVisualAssets};

pub(crate) fn sim_tick(
    mut sim_world: ResMut<SimWorld>,
    mut sim_rng: ResMut<SimRng>,
    mut history: ResMut<GenHistory>,
) {
    let rng = &mut sim_rng.0;
    // Split-phase fused tick: finish the chain submitted last FixedUpdate,
    // then submit this tick's chain and return, so the GPU computes it while
    // Bevy extracts and renders the frame. The visual mirror always shows the
    // last finished tick either way.
    let gen_ended = if sim_world.0.fused_tick_enabled() {
        let finished = sim_world.0.finish_pending_tick(rng);
        sim_world.0.tick_begin(rng);
        finished
    } else {
        sim_world.0.tick(rng)
    };
    // The CPU vibration shadow is refreshed lazily by `update_stats_overlay`
    // (its only consumer) — a per-tick GPU grid readback here meant a full
    // `Wait` barrier spent feeding a throttled debug HUD.

    // Parity with headless `main.rs` post-tick cleanup: at the boundary
    // of a finished generation, reset the per-gen counters that the
    // stats overlay surfaces. Without this they accumulate indefinitely
    // and `bonds_formed_gen`, `predation_events_gen`, `ph_burst_score`,
    // … keep climbing instead of reflecting per-gen activity.
    if let Some(generation) = gen_ended {
        finish_generation(&mut sim_world.0, &mut history, generation);
    }
}

/// Generation-boundary bookkeeping shared with the MCP `step` tool: record
/// the finished generation's flows before zeroing them.
pub(crate) fn finish_generation(
    world: &mut bioscape::sim::World,
    history: &mut GenHistory,
    generation: u64,
) {
    history.record(world, generation);
    world.reset_generation_counters();
}

/// Lifecycle-aware sync with entity pooling (S185/S195) and lysis ghosts.
///
/// Order per synced frame:
/// 1. Bury: any `CellEntity` whose `cell_id` is no longer in `world.cells`
///    leaves a lysis ghost at its last pose (ids vanish from any slot
///    because death is a `swap_remove`).
/// 2. Shrink: trailing entities are hidden + pooled, never despawned
///    (Bevy #22065: despawning `ExtendedMaterial` users leaks pipeline
///    cache entries).
/// 3. Grow: recycle pooled entities first, spawn fresh ones (membrane +
///    organelle children + bristles) only when the pool is empty.
/// 4. Copy a `CellView` of every slot into its entity.
pub(crate) fn sync_simworld_to_cellentity(
    sim_world: Res<SimWorld>,
    mut slot_map: ResMut<CellSlotMap>,
    mut pool: ResMut<CellEntityPool>,
    mut lysis_pool: ResMut<LysisPool>,
    cell_mesh: Res<CellMesh>,
    visual_meshes: Res<VisualMeshes>,
    materials: Res<BioMaterials>,
    mut commands: Commands,
    mut cells: Query<&mut CellEntity>,
    mut alive_ids: Local<FxHashSet<u64>>,
    mut dead_views: Local<Vec<CellView>>,
) {
    let world_cells = &sim_world.0.cells;
    let current_len = slot_map.slot_to_entity.len();
    let target_len = world_cells.len();

    alive_ids.clear();
    alive_ids.extend(world_cells.iter().map(|c| c.cell_id));
    dead_views.clear();
    for slot in 0..current_len {
        let entity = slot_map.slot_to_entity[slot];
        if let Ok(cell_entity) = cells.get(entity) {
            if !alive_ids.contains(&cell_entity.0.cell_id) {
                dead_views.push(cell_entity.0);
            }
        }
    }
    for view in dead_views.iter() {
        spawn_lysis_ghost(&mut commands, &mut lysis_pool, &cell_mesh, &visual_meshes, &materials, view);
    }

    if current_len > target_len {
        for slot in (target_len..current_len).rev() {
            let entity = slot_map.slot_to_entity[slot];
            commands
                .entity(entity)
                .insert(Visibility::Hidden)
                .insert(Pooled);
            slot_map.entity_to_slot.remove(&entity);
            pool.free_cells.push(entity);
        }
        slot_map.slot_to_entity.truncate(target_len);
    } else if current_len < target_len {
        let assets = CellVisualAssets {
            cell_mesh: &cell_mesh.0,
            meshes: &visual_meshes,
            materials: &materials,
        };
        for slot in current_len..target_len {
            let cell = &world_cells[slot];
            let entity = if let Some(recycled) = pool.free_cells.pop() {
                recycle_cell_visual(&mut commands, recycled, cell);
                recycled
            } else {
                spawn_cell_visual(&mut commands, &assets, cell)
            };
            slot_map.allocate(entity);
        }
    }

    let synced = slot_map.slot_to_entity.len().min(target_len);
    for slot in 0..synced {
        let entity = slot_map.slot_to_entity[slot];
        if let Ok(mut cell_entity) = cells.get_mut(entity) {
            cell_entity.0 = CellView::from(&world_cells[slot]);
        }
    }
}
