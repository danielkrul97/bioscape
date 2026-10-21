//! One place that knows how a cell is built visually: membrane entity with
//! nucleus + stigma children and `SPIKE_SLOTS` bristle entities. Used by
//! startup, the per-frame grow path and the restart key.

use bevy::mesh::MeshTag;
use bevy::prelude::*;
use bioscape::{Cell, Phenotype, SPIKE_SLOTS};

use super::super::components::{
    CellEntity, CellOrganelles, CellView, Organelle, Pooled, SpikeEntity,
};
use super::super::material::{cell_rotation, cell_scale, BioMaterials};
use super::tag::{VisualTag, KIND_MEMBRANE, KIND_NUCLEUS, KIND_STIGMA};

/// Nucleus semi-axis as a fraction of the smallest body axis.
const NUCLEUS_RADIUS_FRAC: f32 = 0.42;
/// Nucleus center offset in body-radius units (behind center, slightly up).
const NUCLEUS_OFFSET: Vec3 = Vec3::new(-0.22, 0.08, 0.04);
const NUCLEUS_SHAPE: Vec3 = Vec3::new(1.1, 1.0, 0.95);
/// Eyespot sits at the anterior tip, slightly above the midline.
const STIGMA_OFFSET: Vec3 = Vec3::new(0.86, 0.0, 0.12);
const STIGMA_RADIUS_MIN: f32 = 0.06;
const STIGMA_RADIUS_GAIN: f32 = 0.12;
/// Below this fraction the eyespot is too small to read; hide it.
const STIGMA_MIN_VISIBLE: f32 = 0.05;

#[derive(Clone, Copy)]
pub(crate) struct CellVisualAssets<'a> {
    pub(crate) cell_mesh: &'a Handle<Mesh>,
    pub(crate) bristle_mesh: &'a Handle<Mesh>,
    pub(crate) materials: &'a BioMaterials,
}

pub(crate) fn cell_transform(view: &CellView) -> Transform {
    Transform::from_xyz(view.position[0], view.position[1], view.position[2])
        .with_rotation(cell_rotation(view.heading, view.pitch))
        .with_scale(cell_scale(&view.phenotype))
}

pub(crate) fn membrane_tag(view: &CellView) -> MeshTag {
    VisualTag {
        kind: KIND_MEMBRANE,
        pigment: view.adhesion_type,
        energy: view.energy_frac,
        shell: view.shell,
        state: view.cell_state,
        age: view.age_frac,
        dying: 0.0,
    }
    .mesh_tag()
}

pub(crate) fn nucleus_tag(view: &CellView) -> MeshTag {
    VisualTag {
        kind: KIND_NUCLEUS,
        pigment: view.adhesion_type,
        energy: view.energy_frac,
        state: view.cell_state,
        ..VisualTag::new(KIND_NUCLEUS)
    }
    .mesh_tag()
}

pub(crate) fn stigma_tag(view: &CellView) -> MeshTag {
    VisualTag {
        kind: KIND_STIGMA,
        pigment: view.adhesion_type,
        energy: view.energy_frac,
        ..VisualTag::new(KIND_STIGMA)
    }
    .mesh_tag()
}

/// Child transforms live inside the parent's non-uniformly scaled frame, so
/// they counter-scale by the body axes to stay round and keep their offsets
/// at fixed body-radius fractions. The parent mesh radius is the unit cell
/// radius, hence offsets are in mesh units (radius = `CELL_RADIUS`).
pub(crate) fn nucleus_transform(phenotype: &Phenotype) -> Transform {
    let axes = cell_scale(phenotype).max(Vec3::splat(1e-3));
    let min_axis = axes.min_element();
    let radius = NUCLEUS_RADIUS_FRAC * min_axis;
    Transform::from_translation(NUCLEUS_OFFSET * bioscape::CELL_RADIUS)
        .with_scale(NUCLEUS_SHAPE * radius / axes)
}

pub(crate) fn stigma_transform(phenotype: &Phenotype, vision_frac: f32) -> Transform {
    let axes = cell_scale(phenotype).max(Vec3::splat(1e-3));
    let min_axis = axes.min_element();
    let radius = (STIGMA_RADIUS_MIN + STIGMA_RADIUS_GAIN * vision_frac) * min_axis;
    Transform::from_translation(STIGMA_OFFSET * bioscape::CELL_RADIUS)
        .with_scale(Vec3::splat(radius) / axes)
}

pub(crate) fn stigma_visible(vision_frac: f32) -> bool {
    vision_frac > STIGMA_MIN_VISIBLE
}

pub(crate) fn spawn_cell_visual(
    commands: &mut Commands,
    assets: &CellVisualAssets,
    cell: &Cell,
) -> Entity {
    let view = CellView::from(cell);
    let entity = commands
        .spawn((
            CellEntity(view),
            Mesh3d(assets.cell_mesh.clone()),
            MeshMaterial3d(assets.materials.blend.clone()),
            cell_transform(&view),
            membrane_tag(&view),
        ))
        .id();
    let nucleus = commands
        .spawn((
            Organelle::Nucleus,
            Mesh3d(assets.cell_mesh.clone()),
            MeshMaterial3d(assets.materials.opaque.clone()),
            nucleus_transform(&view.phenotype),
            nucleus_tag(&view),
            ChildOf(entity),
        ))
        .id();
    let stigma = commands
        .spawn((
            Organelle::Stigma,
            Mesh3d(assets.cell_mesh.clone()),
            MeshMaterial3d(assets.materials.opaque.clone()),
            stigma_transform(&view.phenotype, view.vision_frac),
            stigma_tag(&view),
            if stigma_visible(view.vision_frac) {
                Visibility::Inherited
            } else {
                Visibility::Hidden
            },
            ChildOf(entity),
        ))
        .id();
    commands
        .entity(entity)
        .insert(CellOrganelles { nucleus, stigma });
    for slot in 0..SPIKE_SLOTS as u8 {
        commands.spawn((
            SpikeEntity {
                owner: entity,
                slot,
            },
            Mesh3d(assets.bristle_mesh.clone()),
            MeshMaterial3d(assets.materials.blend.clone()),
            Transform::default(),
            MeshTag::default(),
            Visibility::Hidden,
        ));
    }
    entity
}

/// Re-tenant a pooled membrane entity. Children and bristles stay attached;
/// the sync systems refresh their transforms and tags next frame.
pub(crate) fn recycle_cell_visual(commands: &mut Commands, entity: Entity, cell: &Cell) {
    let view = CellView::from(cell);
    commands
        .entity(entity)
        .insert((
            CellEntity(view),
            cell_transform(&view),
            membrane_tag(&view),
            Visibility::Visible,
        ))
        .remove::<Pooled>();
}

#[cfg(test)]
mod tests {
    use super::*;

    fn phenotype(l: f32, w: f32, h: f32) -> Phenotype {
        Phenotype {
            body_length: l,
            body_width: w,
            body_height: h,
            spikes: [bioscape::Spike::ZERO; SPIKE_SLOTS],
            spike_count: 0,
            shell_thickness: 0.0,
        }
    }

    #[test]
    fn nucleus_stays_round_in_world_space() {
        let p = phenotype(2.0, 0.5, 0.8);
        let t = nucleus_transform(&p);
        let world_axes = t.scale * cell_scale(&p);
        let expected = NUCLEUS_SHAPE * NUCLEUS_RADIUS_FRAC * 0.5;
        assert!((world_axes - expected).length() < 1e-5, "{world_axes:?}");
    }

    #[test]
    fn nucleus_offset_is_fixed_fraction_of_body() {
        let p = phenotype(2.0, 0.5, 0.8);
        let t = nucleus_transform(&p);
        let world_offset = t.translation * cell_scale(&p);
        let expected = NUCLEUS_OFFSET * bioscape::CELL_RADIUS * cell_scale(&p);
        assert!((world_offset - expected).length() < 1e-5);
        assert!(world_offset.x < 0.0, "nucleus sits behind the center");
    }

    #[test]
    fn stigma_grows_with_vision_and_sits_at_the_front() {
        let p = phenotype(1.0, 1.0, 1.0);
        let small = stigma_transform(&p, 0.0).scale.x;
        let large = stigma_transform(&p, 1.0).scale.x;
        assert!(large > small * 2.0);
        assert!(stigma_transform(&p, 0.5).translation.x > 0.8 * bioscape::CELL_RADIUS);
        assert!(!stigma_visible(0.0));
        assert!(stigma_visible(0.5));
    }
}
