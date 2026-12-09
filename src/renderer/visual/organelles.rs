use bevy::mesh::MeshTag;
use bevy::prelude::*;

use super::super::components::{CellEntity, CellOrganelles, Organelle, Pooled};
use super::spawn::{
    flagellum_tag, flagellum_transform, nucleus_tag, nucleus_transform, stigma_tag,
    stigma_transform, stigma_visible, vacuole_tag, vacuole_transform,
};

/// Keep the organelle children in step with their cell: counter-scaled
/// transforms follow body dims, tags follow energy / state / vision / speed.
pub(crate) fn sync_organelles(
    cells: Query<(&CellEntity, &CellOrganelles), Without<Pooled>>,
    mut parts: Query<(&mut Transform, &mut MeshTag, &mut Visibility), With<Organelle>>,
) {
    for (cell, organelles) in &cells {
        let view = &cell.0;
        if let Ok((mut transform, mut tag, _)) = parts.get_mut(organelles.nucleus) {
            transform.set_if_neq(nucleus_transform(&view.phenotype));
            tag.set_if_neq(nucleus_tag(view));
        }
        if let Ok((mut transform, mut tag, mut visibility)) = parts.get_mut(organelles.stigma) {
            transform.set_if_neq(stigma_transform(&view.phenotype, view.vision_frac));
            tag.set_if_neq(stigma_tag(view));
            visibility.set_if_neq(if stigma_visible(view.vision_frac) {
                Visibility::Inherited
            } else {
                Visibility::Hidden
            });
        }
        if let Ok((mut transform, mut tag, _)) = parts.get_mut(organelles.vacuole) {
            transform.set_if_neq(vacuole_transform(&view.phenotype));
            tag.set_if_neq(vacuole_tag(view));
        }
        if let Ok((mut transform, mut tag, _)) = parts.get_mut(organelles.flagellum) {
            transform.set_if_neq(flagellum_transform(&view.phenotype));
            tag.set_if_neq(flagellum_tag(view));
        }
    }
}
