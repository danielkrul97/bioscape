use bevy::diagnostic::Diagnostics;
use bevy::mesh::MeshTag;
use bevy::prelude::*;
use std::time::Instant;

use super::super::components::{CellEntity, Pooled};
use super::super::config::DIAG_SYNC_TRANSFORMS;
use super::super::visual::spawn::{cell_transform, membrane_tag};

/// Pose + per-instance shader tag for every live membrane, in parallel.
pub(crate) fn sync_transforms(
    mut cells: Query<(&CellEntity, &mut Transform, &mut MeshTag), Without<Pooled>>,
    mut diag: Diagnostics,
) {
    let t = Instant::now();
    cells
        .par_iter_mut()
        .for_each(|(cell, mut transform, mut tag)| {
            let target = cell_transform(&cell.0);
            transform.translation = target.translation;
            transform.rotation = target.rotation;
            if (transform.scale - target.scale).abs().max_element() > 1e-3 {
                transform.scale = target.scale;
            }
            tag.set_if_neq(membrane_tag(&cell.0));
        });
    diag.add_measurement(&DIAG_SYNC_TRANSFORMS, || t.elapsed().as_secs_f64() * 1000.0);
}
