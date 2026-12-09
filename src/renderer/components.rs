use bevy::prelude::*;
use bioscape::{Cell, Phenotype, MAX_BONDS_PER_CELL, MAX_SPEED, TICKS_PER_GENERATION, WHISKER_COUNT};

/// Cells older than this many generations render with full granule density.
const AGE_SATURATION_GENERATIONS: f32 = 3.0;
/// `vision_radius` range mapped onto the stigma size (genome init 20..80).
const VISION_FRAC_MIN: f32 = 20.0;
const VISION_FRAC_SPAN: f32 = 60.0;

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
    /// energy / reproduce_at_energy, clamped: 1.0 = about to divide.
    pub(super) energy_frac: f32,
    pub(super) age_frac: f32,
    pub(super) vision_frac: f32,
    pub(super) carnivore: f32,
    pub(super) shell: f32,
    /// |velocity| / MAX_SPEED: drives the flagellum beat.
    pub(super) speed_frac: f32,
}

impl From<&Cell> for CellView {
    fn from(c: &Cell) -> Self {
        let reproduce_at = c.genome.reproduce_at_energy.max(1.0);
        let age_saturation = AGE_SATURATION_GENERATIONS * TICKS_PER_GENERATION as f32;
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
            energy_frac: unit(c.energy / reproduce_at),
            age_frac: unit(c.age as f32 / age_saturation),
            vision_frac: unit((c.genome.vision_radius - VISION_FRAC_MIN) / VISION_FRAC_SPAN),
            carnivore: unit(c.genome.carnivore_score),
            shell: unit(c.phenotype.shell_thickness),
            speed_frac: unit(Vec3::from_array(c.velocity).length() / MAX_SPEED),
        }
    }
}

fn unit(v: f32) -> f32 {
    if v.is_finite() {
        v.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

#[derive(Component)]
pub(super) struct CellEntity(pub(super) CellView);

/// Marker for entities that have been swap-removed from the alive population
/// and parked in `CellEntityPool::free_cells` awaiting recycle. The
/// `CellEntity` payload retains the dead cell's last data (bonds, cell_id,
/// position) so gizmos / transforms must filter this marker out to avoid
/// drawing ghost bonds / whiskers / rings from old positions. Removed when
/// the entity is recycled in the Grow branch of `sync_simworld_to_cellentity`.
#[derive(Component)]
pub(super) struct Pooled;

/// Bristle rendered as a top-level entity tracking its owner cell.
/// Avoids ChildOf scale composition with the parent ellipsoid. `slot` selects
/// which Phenotype.spikes[k] drives the transform.
#[derive(Component)]
pub(super) struct SpikeEntity {
    pub(super) owner: Entity,
    pub(super) slot: u8,
}

/// Child entities of a membrane: both live in the parent's scaled frame and
/// are counter-scaled by `visual::spawn` so they stay round.
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Organelle {
    Nucleus,
    Stigma,
    Vacuole,
    Flagellum,
}

#[derive(Component, Clone, Copy)]
pub(super) struct CellOrganelles {
    pub(super) nucleus: Entity,
    pub(super) stigma: Entity,
    pub(super) vacuole: Entity,
    pub(super) flagellum: Entity,
}

#[derive(Component)]
pub(super) struct BridgeEntity;

#[derive(Component)]
pub(super) struct FoodEntity;

/// Membrane left behind by a dead cell; `visual::lysis` drives it.
#[derive(Component, Clone, Copy)]
pub(super) struct LysisGhost {
    pub(super) progress: f32,
    pub(super) base_scale: Vec3,
    /// Child fragment cloud thrown off as the membrane tears.
    pub(super) burst: Entity,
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
