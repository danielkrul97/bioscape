use bevy::mesh::MeshTag;
use bevy::prelude::*;
use bioscape::{CELL_RADIUS, MIN_SPIKE_LENGTH};

use super::super::components::{CellEntity, Pooled, SpikeEntity};
use super::super::visual::tag::{seed_frac, VisualTag, KIND_BRISTLE};

/// Bristle base radius as a fraction of the smallest body axis; predators
/// grow stout chitin spines.
const BRISTLE_RADIUS_FRAC: f32 = 0.064;
const BRISTLE_RADIUS_CARNIVORE: f32 = 0.06;
/// Root sits just under the membrane so the seam is hidden.
const BRISTLE_SURFACE_INSET: f32 = 0.97;
/// Visibility floor — spikes below this length stay hidden to declutter.
const SPIKE_VISIBLE_MIN: f32 = MIN_SPIKE_LENGTH + 0.05;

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
        // The tip sits exactly where the physical rod ends; only the root
        // sinks slightly into the body so the bristle doesn't float.
        let (root, tip) = bioscape::Footprint::new(cell.heading, cell.pitch, &cell.phenotype).spike_rod(&s);
        let center = Vec3::from_array(cell.position);
        let (root, tip) = (center + Vec3::from_array(root) * BRISTLE_SURFACE_INSET, center + Vec3::from_array(tip));
        let dir = (tip - root).normalize_or_zero();
        let min_axis = cell.phenotype.body_length.min(cell.phenotype.body_width).min(cell.phenotype.body_height);
        let radius = (BRISTLE_RADIUS_FRAC + BRISTLE_RADIUS_CARNIVORE * cell.carnivore) * min_axis * CELL_RADIUS;
        let length = (tip - root).length();
        transform.translation = root;
        transform.rotation = Quat::from_rotation_arc(Vec3::Y, dir);
        transform.scale = Vec3::new(radius, length, radius);
        tag.set_if_neq(
            VisualTag {
                pigment: cell.adhesion_type,
                shell: cell.carnivore,
                state: s.complexity,
                age: seed_frac(cell.cell_id.wrapping_add(spike.slot as u64)),
                ..VisualTag::new(KIND_BRISTLE)
            }
            .mesh_tag(),
        );
        vis.set_if_neq(Visibility::Visible);
    }
}
