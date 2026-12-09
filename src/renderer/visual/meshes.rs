//! Procedural meshes for the darkfield cell look. All in unit space; the
//! sync systems scale them per instance.

use bevy::asset::RenderAssetUsages;
use bevy::mesh::{Indices, Mesh, PrimitiveTopology};

/// Tapered bristle: base ring (radius 1) at `y = 0`, tip (radius
/// `BRISTLE_TIP_RADIUS`) at `y = 1`, open at both ends. Many height
/// segments so the vertex shader can bend it smoothly.
pub(crate) const BRISTLE_TIP_RADIUS: f32 = 0.16;
pub(crate) const BRISTLE_RADIAL_SEGMENTS: u32 = 7;
pub(crate) const BRISTLE_HEIGHT_SEGMENTS: u32 = 12;

pub(crate) fn bristle_mesh() -> Mesh {
    tapered_tube(
        1.0,
        BRISTLE_TIP_RADIUS,
        BRISTLE_RADIAL_SEGMENTS,
        BRISTLE_HEIGHT_SEGMENTS,
    )
}

/// Open tube along +Y from `y = 0` (radius `r0`) to `y = 1` (radius `r1`).
/// Flagellum: unit length along +Y, base radius as a fraction of length.
/// Dense along its length because the vertex shader bends it into a wave.
pub(crate) const FLAGELLUM_BASE_RADIUS: f32 = 0.085;
const FLAGELLUM_TIP_FRAC: f32 = 0.15;
const FLAGELLUM_RADIAL_SEGMENTS: u32 = 10;
const FLAGELLUM_HEIGHT_SEGMENTS: u32 = 40;

pub(crate) fn flagellum_mesh() -> Mesh {
    tapered_tube(
        FLAGELLUM_BASE_RADIUS,
        FLAGELLUM_BASE_RADIUS * FLAGELLUM_TIP_FRAC,
        FLAGELLUM_RADIAL_SEGMENTS,
        FLAGELLUM_HEIGHT_SEGMENTS,
    )
}

pub(crate) const BURST_FRAGMENTS: u32 = 48;
/// Fragment half-size in cell-mesh units.
const BURST_FRAGMENT_SIZE: f32 = 0.35;

/// Lysis fragments as tiny octahedra spread over the cell sphere (radius
/// `radius`). The vertex shader flies them outward, so each vertex carries
/// its fragment's home as position, its corner direction as normal and
/// (speed, size) as uv.
pub(crate) fn burst_mesh(radius: f32) -> Mesh {
    const CORNERS: [[f32; 3]; 6] = [
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ];
    const FACES: [[u32; 3]; 8] = [
        [0, 2, 4],
        [2, 1, 4],
        [1, 3, 4],
        [3, 0, 4],
        [2, 0, 5],
        [1, 2, 5],
        [3, 1, 5],
        [0, 3, 5],
    ];
    let n = BURST_FRAGMENTS;
    let mut positions = Vec::with_capacity((n * 6) as usize);
    let mut normals = Vec::with_capacity(positions.capacity());
    let mut uvs = Vec::with_capacity(positions.capacity());
    let mut indices = Vec::with_capacity((n * 24) as usize);
    let golden = std::f32::consts::PI * (3.0 - 5f32.sqrt());
    for k in 0..n {
        // Fibonacci sphere: even spread without a random source.
        let z = 1.0 - 2.0 * (k as f32 + 0.5) / n as f32;
        let r = (1.0 - z * z).sqrt();
        let (s, c) = (golden * k as f32).sin_cos();
        let home = [c * r * radius, s * r * radius, z * radius];
        let jitter = ((k as f32 * 12.9898).sin() * 43_758.547).fract().abs();
        let speed = 0.4 + 0.6 * jitter;
        let size = BURST_FRAGMENT_SIZE * (0.5 + 0.5 * (1.0 - jitter));
        let base = k * 6;
        for corner in CORNERS {
            positions.push(home);
            normals.push(corner);
            uvs.push([speed, size]);
        }
        for face in FACES {
            indices.extend(face.iter().map(|i| base + i));
        }
    }
    Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    )
    .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, positions)
    .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, normals)
    .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, uvs)
    .with_inserted_indices(Indices::U32(indices))
}

pub(crate) fn tapered_tube(r0: f32, r1: f32, radial: u32, height: u32) -> Mesh {
    let radial = radial.max(3);
    let height = height.max(1);
    let ring = radial + 1;
    let mut positions = Vec::with_capacity((ring * (height + 1)) as usize);
    let mut normals = Vec::with_capacity(positions.capacity());
    let mut uvs = Vec::with_capacity(positions.capacity());
    // Side normal of a cone with linear radius r(y): (cos θ, r0 - r1, sin θ).
    let slope = r0 - r1;
    for j in 0..=height {
        let y = j as f32 / height as f32;
        let r = r0 + (r1 - r0) * y;
        for i in 0..ring {
            let theta = i as f32 / radial as f32 * std::f32::consts::TAU;
            let (s, c) = theta.sin_cos();
            positions.push([c * r, y, s * r]);
            let n = normalize([c, slope, s]);
            normals.push(n);
            uvs.push([i as f32 / radial as f32, y]);
        }
    }
    let mut indices = Vec::with_capacity((radial * height * 6) as usize);
    for j in 0..height {
        for i in 0..radial {
            let a = j * ring + i;
            let b = a + 1;
            let c = a + ring;
            let d = c + 1;
            // Counter-clockwise seen from outside (+X at θ=0, +Z at θ=π/2).
            indices.extend_from_slice(&[a, c, b, b, c, d]);
        }
    }
    Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    )
    .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, positions)
    .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, normals)
    .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, uvs)
    .with_inserted_indices(Indices::U32(indices))
}

fn normalize(v: [f32; 3]) -> [f32; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len > 0.0 {
        [v[0] / len, v[1] / len, v[2] / len]
    } else {
        [0.0, 1.0, 0.0]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::mesh::VertexAttributeValues;

    fn positions(mesh: &Mesh) -> Vec<[f32; 3]> {
        match mesh.attribute(Mesh::ATTRIBUTE_POSITION) {
            Some(VertexAttributeValues::Float32x3(v)) => v.clone(),
            _ => panic!("positions missing"),
        }
    }

    fn normals(mesh: &Mesh) -> Vec<[f32; 3]> {
        match mesh.attribute(Mesh::ATTRIBUTE_NORMAL) {
            Some(VertexAttributeValues::Float32x3(v)) => v.clone(),
            _ => panic!("normals missing"),
        }
    }

    #[test]
    fn bristle_spans_unit_height_and_tapers() {
        let mesh = bristle_mesh();
        let pos = positions(&mesh);
        let ring = (BRISTLE_RADIAL_SEGMENTS + 1) as usize;
        assert_eq!(pos.len(), ring * (BRISTLE_HEIGHT_SEGMENTS as usize + 1));
        let min_y = pos.iter().map(|p| p[1]).fold(f32::MAX, f32::min);
        let max_y = pos.iter().map(|p| p[1]).fold(f32::MIN, f32::max);
        assert!((min_y - 0.0).abs() < 1e-6 && (max_y - 1.0).abs() < 1e-6);
        let base_r = (pos[0][0] * pos[0][0] + pos[0][2] * pos[0][2]).sqrt();
        let tip = pos[pos.len() - ring];
        let tip_r = (tip[0] * tip[0] + tip[2] * tip[2]).sqrt();
        assert!((base_r - 1.0).abs() < 1e-5);
        assert!((tip_r - BRISTLE_TIP_RADIUS).abs() < 1e-5);
    }

    #[test]
    fn bristle_normals_are_unit_and_point_outward() {
        let mesh = bristle_mesh();
        let pos = positions(&mesh);
        let nrm = normals(&mesh);
        assert_eq!(pos.len(), nrm.len());
        for (p, n) in pos.iter().zip(nrm.iter()) {
            let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            assert!((len - 1.0).abs() < 1e-5);
            let radial = p[0] * n[0] + p[2] * n[2];
            assert!(radial >= 0.0, "normal points inward at {p:?}");
        }
    }

    #[test]
    fn bristle_indices_form_closed_quads() {
        let mesh = bristle_mesh();
        let Some(Indices::U32(idx)) = mesh.indices() else {
            panic!("u32 indices expected");
        };
        assert_eq!(
            idx.len(),
            (BRISTLE_RADIAL_SEGMENTS * BRISTLE_HEIGHT_SEGMENTS * 6) as usize
        );
        let vertex_count = positions(&mesh).len() as u32;
        assert!(idx.iter().all(|&i| i < vertex_count));
    }

    #[test]
    fn flagellum_is_thin_unit_length_and_dense() {
        let mesh = flagellum_mesh();
        let pos = positions(&mesh);
        let max_y = pos.iter().map(|p| p[1]).fold(f32::MIN, f32::max);
        assert!((max_y - 1.0).abs() < 1e-6);
        let base_r = (pos[0][0] * pos[0][0] + pos[0][2] * pos[0][2]).sqrt();
        assert!((base_r - FLAGELLUM_BASE_RADIUS).abs() < 1e-6);
        assert!(FLAGELLUM_HEIGHT_SEGMENTS >= 24, "wave needs length segments");
    }

    #[test]
    fn burst_fragments_sit_on_the_sphere_with_unit_corners() {
        let radius = 5.0;
        let mesh = burst_mesh(radius);
        let pos = positions(&mesh);
        let nrm = normals(&mesh);
        assert_eq!(pos.len(), (BURST_FRAGMENTS * 6) as usize);
        for (p, n) in pos.iter().zip(nrm.iter()) {
            let r = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
            assert!((r - radius).abs() < 1e-4, "home off the sphere: {r}");
            let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            assert!((len - 1.0).abs() < 1e-6);
        }
        let Some(VertexAttributeValues::Float32x2(uv)) = mesh.attribute(Mesh::ATTRIBUTE_UV_0) else {
            panic!("uvs missing");
        };
        assert!(uv.iter().all(|[speed, size]| *speed >= 0.4 && *speed <= 1.0 && *size > 0.0));
        let Some(Indices::U32(idx)) = mesh.indices() else {
            panic!("u32 indices expected");
        };
        assert!(idx.iter().all(|&i| (i as usize) < pos.len()));
    }
}
