//! Bond bridges: a short translucent cylinder between bonded cells, drawn
//! with the membrane material in the pair's pigment, instead of gizmo lines.
//! Entities are pooled; the count only grows to the peak bond count.

use bevy::mesh::MeshTag;
use bevy::prelude::*;
use bioscape::{CELL_RADIUS, WORLD_HALF};
use rustc_hash::FxHashMap;

use super::super::components::{BridgeEntity, CellEntity, Pooled};
use super::super::material::BioMaterials;
use super::super::resources::VisualMeshes;
use super::tag::{VisualTag, KIND_BRIDGE};

/// Bridge radius as a fraction of the smaller partner's smallest axis.
const BRIDGE_RADIUS_FRAC: f32 = 0.34;
/// How far the bridge reaches into each body past its surface, so the neck
/// never shows a seam where the membranes wobble.
const BRIDGE_EMBED: f32 = 0.35;
/// Shortest neck drawn even when the two bodies overlap.
const BRIDGE_MIN_LENGTH: f32 = 0.5;

#[derive(Resource, Default)]
pub(crate) struct BridgePool {
    pub(crate) entities: Vec<Entity>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct BridgeSegment {
    pub(crate) start: Vec3,
    pub(crate) end: Vec3,
    pub(crate) radius: f32,
    pub(crate) pigment: u8,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct BondEnd {
    pub(crate) position: Vec3,
    pub(crate) min_axis: f32,
    pub(crate) pigment: u8,
    pub(crate) phenotype: bioscape::Phenotype,
    pub(crate) heading: f32,
}

/// Segments for every bond pair, each once (`lower id < higher id`), skipping
/// pairs whose straight line would cross the toroidal seam.
pub(crate) fn bridge_segments(
    cells: &FxHashMap<u64, (BondEnd, [Option<u64>; bioscape::MAX_BONDS_PER_CELL])>,
    half: [f32; 3],
    out: &mut Vec<BridgeSegment>,
) {
    out.clear();
    for (id, (a, partners)) in cells.iter() {
        for partner in partners.iter().flatten() {
            if *id >= *partner {
                continue;
            }
            let Some((b, _)) = cells.get(partner) else {
                continue;
            };
            let d = (a.position - b.position).abs();
            if d.x > half[0] || d.y > half[1] {
                continue;
            }
            let delta = b.position - a.position;
            let dist = delta.length();
            if dist <= 1e-3 {
                continue;
            }
            let n = delta / dist;
            // Trim to the gap between the two ellipsoid surfaces (plus a small
            // embed) so the neck does not run through the bodies.
            let reach_a = a.phenotype.support(n.to_array(), a.heading) * CELL_RADIUS;
            let reach_b = b.phenotype.support((-n).to_array(), b.heading) * CELL_RADIUS;
            let radius = BRIDGE_RADIUS_FRAC * a.min_axis.min(b.min_axis) * CELL_RADIUS;
            let embed = BRIDGE_EMBED * radius;
            let mut start_t = (reach_a - embed).max(0.0);
            let mut end_t = (dist - reach_b + embed).min(dist);
            if end_t - start_t < BRIDGE_MIN_LENGTH * radius {
                let mid = (reach_a + (dist - reach_b)) * 0.5;
                let half_len = BRIDGE_MIN_LENGTH * radius * 0.5;
                start_t = (mid - half_len).clamp(0.0, dist);
                end_t = (mid + half_len).clamp(0.0, dist);
            }
            out.push(BridgeSegment {
                start: a.position + n * start_t,
                end: a.position + n * end_t,
                radius,
                pigment: a.pigment,
            });
        }
    }
}

pub(crate) fn bridge_transform(seg: &BridgeSegment) -> Transform {
    let delta = seg.end - seg.start;
    let len = delta.length().max(1e-3);
    Transform::from_translation((seg.start + seg.end) * 0.5)
        .with_rotation(Quat::from_rotation_arc(Vec3::Y, delta / len))
        .with_scale(Vec3::new(seg.radius, len, seg.radius))
}

pub(crate) fn sync_bridges(
    cells: Query<&CellEntity, Without<Pooled>>,
    mut pool: ResMut<BridgePool>,
    meshes: Res<VisualMeshes>,
    materials: Res<BioMaterials>,
    mut bridges: Query<(&mut Transform, &mut MeshTag, &mut Visibility), With<BridgeEntity>>,
    mut commands: Commands,
    mut lookup: Local<FxHashMap<u64, (BondEnd, [Option<u64>; bioscape::MAX_BONDS_PER_CELL])>>,
    mut segments: Local<Vec<BridgeSegment>>,
) {
    lookup.clear();
    for cell in &cells {
        let v = &cell.0;
        let axes = Vec3::new(
            v.phenotype.body_length,
            v.phenotype.body_width,
            v.phenotype.body_height,
        );
        lookup.insert(
            v.cell_id,
            (
                BondEnd {
                    position: Vec3::from_array(v.position),
                    min_axis: axes.min_element(),
                    pigment: v.adhesion_type,
                    phenotype: v.phenotype,
                    heading: v.heading,
                },
                v.bond_partners,
            ),
        );
    }
    bridge_segments(&lookup, WORLD_HALF, &mut segments);

    for (i, seg) in segments.iter().enumerate() {
        let tag = VisualTag {
            pigment: seg.pigment,
            ..VisualTag::new(KIND_BRIDGE)
        }
        .mesh_tag();
        let transform = bridge_transform(seg);
        if let Some(&entity) = pool.entities.get(i) {
            if let Ok((mut t, mut mesh_tag, mut vis)) = bridges.get_mut(entity) {
                t.set_if_neq(transform);
                mesh_tag.set_if_neq(tag);
                vis.set_if_neq(Visibility::Visible);
            }
        } else {
            let entity = commands
                .spawn((
                    BridgeEntity,
                    Mesh3d(meshes.bridge.clone()),
                    MeshMaterial3d(materials.blend.clone()),
                    transform,
                    tag,
                ))
                .id();
            pool.entities.push(entity);
        }
    }
    for &entity in pool.entities.iter().skip(segments.len()) {
        if let Ok((_, _, mut vis)) = bridges.get_mut(entity) {
            vis.set_if_neq(Visibility::Hidden);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn end(x: f32, y: f32, pigment: u8) -> BondEnd {
        BondEnd {
            position: Vec3::new(x, y, 0.0),
            min_axis: 1.0,
            pigment,
            phenotype: bioscape::Phenotype {
                body_length: 1.0,
                body_width: 1.0,
                body_height: 1.0,
                spikes: [bioscape::Spike::ZERO; bioscape::SPIKE_SLOTS],
                spike_count: 0,
                shell_thickness: 0.0,
            },
            heading: 0.0,
        }
    }

    fn partners(ids: &[u64]) -> [Option<u64>; bioscape::MAX_BONDS_PER_CELL] {
        let mut out = [None; bioscape::MAX_BONDS_PER_CELL];
        for (i, id) in ids.iter().enumerate() {
            out[i] = Some(*id);
        }
        out
    }

    #[test]
    fn each_pair_yields_one_segment() {
        let mut cells = FxHashMap::default();
        cells.insert(1, (end(0.0, 0.0, 3), partners(&[2])));
        cells.insert(2, (end(10.0, 0.0, 3), partners(&[1])));
        let mut out = Vec::new();
        bridge_segments(&cells, [960.0, 540.0, 100.0], &mut out);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].pigment, 3);
        assert!((out[0].radius - BRIDGE_RADIUS_FRAC * CELL_RADIUS).abs() < 1e-6);
        // Unit bodies (radius CELL_RADIUS = 5) 10 apart touch; the neck spans
        // just the embed on either side of the contact point.
        let len = (out[0].end - out[0].start).length();
        assert!(len > 0.0 && len < 2.0 * CELL_RADIUS, "neck length {len}");
        let mid = (out[0].start + out[0].end) * 0.5;
        assert!(
            (mid.x - 5.0).abs() < 1e-3,
            "neck centered at contact: {mid:?}"
        );
    }

    #[test]
    fn far_apart_pair_bridges_the_gap_only() {
        let mut cells = FxHashMap::default();
        cells.insert(1, (end(0.0, 0.0, 0), partners(&[2])));
        cells.insert(2, (end(30.0, 0.0, 0), partners(&[1])));
        let mut out = Vec::new();
        bridge_segments(&cells, [960.0, 540.0, 100.0], &mut out);
        assert_eq!(out.len(), 1);
        let embed = BRIDGE_EMBED * out[0].radius;
        assert!((out[0].start.x - (CELL_RADIUS - embed)).abs() < 1e-3);
        assert!((out[0].end.x - (30.0 - CELL_RADIUS + embed)).abs() < 1e-3);
    }

    #[test]
    fn seam_crossing_pairs_are_skipped() {
        let mut cells = FxHashMap::default();
        cells.insert(1, (end(-950.0, 0.0, 0), partners(&[2])));
        cells.insert(2, (end(950.0, 0.0, 0), partners(&[1])));
        let mut out = Vec::new();
        bridge_segments(&cells, [960.0, 540.0, 100.0], &mut out);
        assert!(out.is_empty());
    }

    #[test]
    fn missing_partner_is_ignored() {
        let mut cells = FxHashMap::default();
        cells.insert(1, (end(0.0, 0.0, 0), partners(&[7])));
        let mut out = Vec::new();
        bridge_segments(&cells, [960.0, 540.0, 100.0], &mut out);
        assert!(out.is_empty());
    }

    #[test]
    fn bridge_transform_spans_the_segment() {
        let seg = BridgeSegment {
            start: Vec3::new(0.0, 0.0, 0.0),
            end: Vec3::new(0.0, 0.0, 8.0),
            radius: 1.5,
            pigment: 0,
        };
        let t = bridge_transform(&seg);
        assert!((t.translation - Vec3::new(0.0, 0.0, 4.0)).length() < 1e-5);
        assert!((t.scale - Vec3::new(1.5, 8.0, 1.5)).length() < 1e-5);
        let axis = t.rotation * Vec3::Y;
        assert!((axis - Vec3::Z).length() < 1e-5);
    }
}
