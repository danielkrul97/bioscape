use bevy::prelude::*;
use bioscape::{Cell, Phenotype, MAX_BONDS_PER_CELL, WHISKER_COUNT};

/// The handful of `Cell` fields the renderer draws (~320 B). Mirroring the
/// whole 46 KB `Cell` (two brain matrices + their traces + the CPPN) into
/// every entity copied ~69 MB per sync at the population cap.
#[derive(Clone, Copy)]
pub(super) struct CellView {
    pub(super) position: [f32; 3],
    pub(super) heading: f32,
    pub(super) pitch: f32,
    pub(super) cell_id: u64,
    pub(super) adhesion_type: u8,
    pub(super) cell_state: f32,
    pub(super) phenotype: Phenotype,
    pub(super) bond_partners: [Option<u64>; MAX_BONDS_PER_CELL],
    pub(super) last_whisker_distances: [f32; WHISKER_COUNT],
}

impl From<&Cell> for CellView {
    fn from(c: &Cell) -> Self {
        Self {
            position: c.position,
            heading: c.heading,
            pitch: c.pitch,
            cell_id: c.cell_id,
            adhesion_type: c.genome.adhesion_type,
            cell_state: c.cell_state,
            phenotype: c.phenotype,
            bond_partners: c.bonds.map(|b| b.map(|b| b.other_cell_id)),
            last_whisker_distances: c.last_whisker_distances,
        }
    }
}

#[derive(Component)]
pub(super) struct CellEntity(pub(super) CellView);

#[derive(Component)]
pub(super) struct Dying {
    pub(super) ticks_left: u32,
}

/// Marker for entities that have been swap-removed from the alive population
/// and parked in `CellEntityPool::free_cells` awaiting recycle. The
/// `CellEntity` payload retains the dead cell's last data (bonds, cell_id,
/// position) so gizmos / transforms must filter this marker out to avoid
/// drawing ghost bonds / whiskers / rings from old positions. Removed when
/// the entity is recycled in the Grow branch of `sync_simworld_to_cellentity`.
#[derive(Component)]
pub(super) struct Pooled;

/// Decorative spike rendered as a top-level entity tracking its owner cell.
/// Avoids ChildOf scale composition with the parent ellipsoid. `slot` selects
/// which Phenotype.spikes[k] drives the transform.
#[derive(Component)]
pub(super) struct SpikeEntity {
    pub(super) owner: Entity,
    pub(super) slot: u8,
}

#[derive(Component)]
pub(super) struct StatsRoot;

#[derive(Component)]
pub(super) struct StatsText;

#[derive(Component)]
pub(super) struct WorldMapOverlay;

/// Marker for one wall-voxel mesh in the maze. The toggle handler scans for
/// every entity carrying this and despawns it when the maze is turned off,
/// then respawns the set when re-enabled.
#[derive(Component)]
pub(super) struct MazeWallEntity;

#[derive(Message, Debug, Clone, Copy)]
pub(super) struct GenerationEnded {
    pub(super) generation: u64,
}

#[derive(Message, Debug, Clone, Copy)]
pub(super) struct EpochEnded {
    pub(super) epoch: u64,
}

/// Sprint 69: snapshot row pro bond gizmo rendering.
#[derive(Clone, Copy)]
pub(super) struct BondSnapshot {
    pub(super) cell_id: u64,
    pub(super) start: Vec3,
    pub(super) color: Color,
    pub(super) partners: [Option<u64>; bioscape::MAX_BONDS_PER_CELL],
}
