//! Death as lysis instead of a linear shrink: when a cell id disappears from
//! the sim, a pooled ghost membrane is left at its last pose, swells, flares
//! at the rim and tears apart over `LYSIS_SECS` (the shader does the tearing
//! from the tag's `dying` field) while a child cloud of fragments flies off.

use bevy::mesh::MeshTag;
use bevy::prelude::*;

use super::super::components::{CellView, LysisGhost};
use super::super::material::BioMaterials;
use super::super::resources::{CellMesh, VisualMeshes};
use super::spawn::cell_transform;
use super::tag::{seed_frac, VisualTag, KIND_BURST, KIND_MEMBRANE};

pub(crate) const LYSIS_SECS: f32 = 0.5;
/// Scale gain at the end of the burst.
pub(crate) const LYSIS_SWELL: f32 = 0.25;
/// First tag value so the shader starts tearing on the very first frame;
/// one quantization step of the 4-bit `dying` field.
const LYSIS_START: f32 = 1.0 / 15.0;

#[derive(Resource, Default)]
pub(crate) struct LysisPool {
    /// (ghost, its burst child)
    pub(crate) free: Vec<(Entity, Entity)>,
}

pub(crate) fn ghost_tag(view: &CellView, progress: f32) -> MeshTag {
    VisualTag {
        kind: KIND_MEMBRANE,
        pigment: view.adhesion_type,
        energy: view.energy_frac,
        shell: view.shell,
        state: seed_frac(view.cell_id),
        age: view.age_frac,
        dying: progress.max(LYSIS_START),
    }
    .mesh_tag()
}

pub(crate) fn burst_tag(view: &CellView, progress: f32) -> MeshTag {
    VisualTag {
        pigment: view.adhesion_type,
        age: seed_frac(view.cell_id),
        dying: progress.max(LYSIS_START),
        ..VisualTag::new(KIND_BURST)
    }
    .mesh_tag()
}

pub(crate) fn ghost_scale(base: Vec3, progress: f32) -> Vec3 {
    base * (1.0 + LYSIS_SWELL * progress.clamp(0.0, 1.0))
}

pub(crate) fn spawn_lysis_ghost(
    commands: &mut Commands,
    pool: &mut LysisPool,
    cell_mesh: &CellMesh,
    meshes: &VisualMeshes,
    materials: &BioMaterials,
    view: &CellView,
) {
    let transform = cell_transform(view);
    let tag = ghost_tag(view, 0.0);
    let burst_tag = burst_tag(view, 0.0);
    if let Some((entity, burst)) = pool.free.pop() {
        commands.entity(burst).insert(burst_tag);
        commands.entity(entity).insert((
            LysisGhost {
                progress: 0.0,
                base_scale: transform.scale,
                burst,
            },
            transform,
            tag,
            Visibility::Visible,
        ));
    } else {
        let burst = commands
            .spawn((
                Mesh3d(meshes.burst.clone()),
                MeshMaterial3d(materials.blend.clone()),
                Transform::default(),
                burst_tag,
            ))
            .id();
        commands
            .spawn((
                LysisGhost {
                    progress: 0.0,
                    base_scale: transform.scale,
                    burst,
                },
                Mesh3d(cell_mesh.0.clone()),
                MeshMaterial3d(materials.blend.clone()),
                transform,
                tag,
            ))
            .add_child(burst);
    }
}

pub(crate) fn animate_lysis(
    time: Res<Time<Virtual>>,
    mut pool: ResMut<LysisPool>,
    mut ghosts: Query<(
        Entity,
        &mut LysisGhost,
        &mut Transform,
        &mut MeshTag,
        &mut Visibility,
    )>,
    mut bursts: Query<&mut MeshTag, Without<LysisGhost>>,
) {
    let dt = time.delta_secs();
    for (entity, mut ghost, mut transform, mut tag, mut visibility) in &mut ghosts {
        if *visibility == Visibility::Hidden {
            continue;
        }
        ghost.progress += dt / LYSIS_SECS;
        if ghost.progress >= 1.0 {
            *visibility = Visibility::Hidden;
            pool.free.push((entity, ghost.burst));
            continue;
        }
        transform.scale = ghost_scale(ghost.base_scale, ghost.progress);
        tag.set_if_neq(with_dying(tag.value, ghost.progress));
        if let Ok(mut burst_tag) = bursts.get_mut(ghost.burst) {
            let next = with_dying(burst_tag.value, ghost.progress);
            burst_tag.set_if_neq(next);
        }
    }
}

fn with_dying(tag: u32, progress: f32) -> MeshTag {
    let mut unpacked = VisualTag::unpack(tag);
    unpacked.dying = progress;
    unpacked.mesh_tag()
}

#[cfg(test)]
mod tests {
    use super::*;
    use bioscape::{Cell, WORLD_HALF};
    use rand::SeedableRng;

    fn view(id: u64) -> CellView {
        let mut rng = rand::rngs::StdRng::seed_from_u64(id);
        let cell = Cell::random(&mut rng, WORLD_HALF, id, 0, id);
        CellView::from(&cell)
    }

    #[test]
    fn ghost_swells_and_tears_over_progress() {
        let base = Vec3::new(2.0, 1.0, 1.0);
        assert_eq!(ghost_scale(base, 0.0), base);
        assert!((ghost_scale(base, 1.0) - base * 1.25).length() < 1e-6);
        let v = view(5);
        let start = VisualTag::unpack(ghost_tag(&v, 0.0).value).dying;
        let late = VisualTag::unpack(ghost_tag(&v, 0.9).value).dying;
        assert!(start > 0.0 && late > start);
        assert_eq!(
            VisualTag::unpack(ghost_tag(&v, 0.5).value).kind,
            KIND_MEMBRANE
        );
    }
}
