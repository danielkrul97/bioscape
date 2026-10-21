use bevy::mesh::MeshTag;
use bevy::prelude::*;
use bioscape::{spike_direction, CELL_RADIUS, MIN_SPIKE_LENGTH};

use super::super::components::{CellEntity, Pooled, SpikeEntity};
use super::super::material::cell_rotation;
use super::super::visual::tag::{VisualTag, KIND_BRISTLE};

/// Bristle base radius as a fraction of the smallest body axis (mockup:
/// mesh base 0.075 × thickness scale 1.1 × body minimum axis).
const BRISTLE_RADIUS_FRAC: f32 = 0.0825;
/// Root sits just under the membrane so the seam is hidden.
const BRISTLE_SURFACE_INSET: f32 = 0.97;
/// Visibility floor — spikes below this length stay hidden to declutter.
const SPIKE_VISIBLE_MIN: f32 = MIN_SPIKE_LENGTH + 0.05;

/// Distance from the ellipsoid center to its surface along a body-frame unit
/// direction, in units of the unit mesh radius.
pub(crate) fn ellipsoid_surface_distance(local_dir: Vec3, axes: Vec3) -> f32 {
    let q = local_dir / axes.max(Vec3::splat(1e-6));
    let d2 = q.length_squared();
    if d2 <= 0.0 {
        axes.min_element()
    } else {
        1.0 / d2.sqrt()
    }
}

/// Per-frame sync of bristle transforms from owner cells. Hidden when the
/// owner is missing or pooled, the slot is inactive, or the spike is too
/// short to read. Length stays physics-true (`spike.length × CELL_RADIUS`);
/// complexity only bends the bristle (vertex shader) and carnivore_score
/// stiffens and darkens it (tag).
pub(crate) fn sync_spikes(
    mut spikes: Query<(&SpikeEntity, &mut Transform, &mut MeshTag, &mut Visibility)>,
    cells: Query<(&CellEntity, &Visibility), (Without<SpikeEntity>, Without<Pooled>)>,
) {
    for (spike, mut transform, mut tag, mut vis) in &mut spikes {
        let Ok((cell, owner_vis)) = cells.get(spike.owner) else {
            vis.set_if_neq(Visibility::Hidden);
            continue;
        };
        if matches!(owner_vis, Visibility::Hidden) {
            vis.set_if_neq(Visibility::Hidden);
            continue;
        }
        let cell = &cell.0;
        let slot_idx = spike.slot as usize;
        if slot_idx >= cell.phenotype.spike_count as usize {
            vis.set_if_neq(Visibility::Hidden);
            continue;
        }
        let s = cell.phenotype.spikes[slot_idx];
        if s.length < SPIKE_VISIBLE_MIN {
            vis.set_if_neq(Visibility::Hidden);
            continue;
        }
        let dir = spike_direction(cell.heading, cell.pitch, &s);
        let dir = Vec3::from_array(dir).normalize_or_zero();
        let rotation = cell_rotation(cell.heading, cell.pitch);
        let axes = Vec3::new(
            cell.phenotype.body_length,
            cell.phenotype.body_width,
            cell.phenotype.body_height,
        );
        let surface = ellipsoid_surface_distance(rotation.inverse() * dir, axes) * CELL_RADIUS;
        let root = Vec3::from_array(cell.position) + dir * surface * BRISTLE_SURFACE_INSET;
        let radius = BRISTLE_RADIUS_FRAC * axes.min_element() * CELL_RADIUS;
        let length = s.length * CELL_RADIUS;
        transform.translation = root;
        transform.rotation = Quat::from_rotation_arc(Vec3::Y, dir);
        transform.scale = Vec3::new(radius, length, radius);
        tag.set_if_neq(
            VisualTag {
                pigment: cell.adhesion_type,
                shell: cell.carnivore,
                state: s.complexity,
                ..VisualTag::new(KIND_BRISTLE)
            }
            .mesh_tag(),
        );
        vis.set_if_neq(Visibility::Visible);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn surface_distance_matches_axes() {
        let axes = Vec3::new(2.0, 1.0, 0.5);
        assert!((ellipsoid_surface_distance(Vec3::X, axes) - 2.0).abs() < 1e-6);
        assert!((ellipsoid_surface_distance(Vec3::Y, axes) - 1.0).abs() < 1e-6);
        assert!((ellipsoid_surface_distance(Vec3::Z, axes) - 0.5).abs() < 1e-6);
        let diag = Vec3::new(1.0, 1.0, 0.0).normalize();
        let d = ellipsoid_surface_distance(diag, axes);
        assert!(d > 1.0 && d < 2.0);
    }

    #[test]
    fn surface_distance_is_one_on_the_unit_sphere() {
        let axes = Vec3::ONE;
        for dir in [
            Vec3::X,
            Vec3::NEG_Y,
            Vec3::new(0.3, -0.4, 0.866).normalize(),
        ] {
            assert!((ellipsoid_surface_distance(dir, axes) - 1.0).abs() < 1e-5);
        }
    }
}
