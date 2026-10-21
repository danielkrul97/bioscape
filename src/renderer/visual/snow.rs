//! Marine snow: sparse drifting specks through the whole volume. They give
//! the camera depth and cell motion a reference without carrying sim data.

use bevy::prelude::*;
use bioscape::WORLD_HALF;
use rand::Rng;

use super::super::components::SnowEntity;
use super::super::material::BioMaterials;
use super::super::resources::VisualMeshes;
use super::tag::{VisualTag, KIND_SNOW};

pub(crate) const SNOW_COUNT: usize = 400;
const SNOW_RADIUS: f32 = 0.8;
/// Lateral drift in world units per second; sinking speed range.
const DRIFT_XY: f32 = 1.5;
const SINK_MIN: f32 = 0.8;
const SINK_MAX: f32 = 2.5;
/// Particles live a bit above the ceiling so some always float in from the top.
const CEILING_MARGIN: f32 = 30.0;

pub(crate) fn snow_drift(rng: &mut impl Rng) -> Vec3 {
    Vec3::new(
        rng.random_range(-DRIFT_XY..DRIFT_XY),
        rng.random_range(-DRIFT_XY..DRIFT_XY),
        -rng.random_range(SINK_MIN..SINK_MAX),
    )
}

pub(crate) fn spawn_snow(
    commands: &mut Commands,
    meshes: &VisualMeshes,
    materials: &BioMaterials,
    rng: &mut impl Rng,
) {
    let tag = VisualTag::new(KIND_SNOW).mesh_tag();
    for _ in 0..SNOW_COUNT {
        let pos = Vec3::new(
            rng.random_range(-WORLD_HALF[0]..WORLD_HALF[0]),
            rng.random_range(-WORLD_HALF[1]..WORLD_HALF[1]),
            rng.random_range(-WORLD_HALF[2]..WORLD_HALF[2] + CEILING_MARGIN),
        );
        commands.spawn((
            SnowEntity {
                drift: snow_drift(rng),
            },
            Mesh3d(meshes.snow.clone()),
            MeshMaterial3d(materials.blend.clone()),
            Transform::from_translation(pos).with_scale(Vec3::splat(SNOW_RADIUS)),
            tag.clone(),
        ));
    }
}

/// Wrap a coordinate into `[-half, half + margin)`.
pub(crate) fn wrap_axis(v: f32, half: f32, margin: f32) -> f32 {
    let span = 2.0 * half + margin;
    let mut x = v + half;
    x = x.rem_euclid(span);
    x - half
}

pub(crate) fn drift_snow(time: Res<Time<Virtual>>, mut snow: Query<(&mut Transform, &SnowEntity)>) {
    let dt = time.delta_secs();
    if dt <= 0.0 {
        return;
    }
    for (mut transform, particle) in &mut snow {
        let p = transform.translation + particle.drift * dt;
        transform.translation = Vec3::new(
            wrap_axis(p.x, WORLD_HALF[0], 0.0),
            wrap_axis(p.y, WORLD_HALF[1], 0.0),
            wrap_axis(p.z, WORLD_HALF[2], CEILING_MARGIN),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wrap_axis_keeps_values_inside_the_span() {
        for v in [-1000.0, -960.0, -959.9, 0.0, 959.9, 960.0, 1500.0] {
            let w = wrap_axis(v, 960.0, 0.0);
            assert!((-960.0..960.0).contains(&w), "{v} -> {w}");
        }
        assert!((wrap_axis(-100.5, 100.0, 30.0) - 129.5).abs() < 1e-3);
    }

    #[test]
    fn snow_always_sinks() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(3);
        for _ in 0..100 {
            let d = snow_drift(&mut rng);
            assert!(d.z < 0.0);
            assert!(d.x.abs() <= DRIFT_XY && d.y.abs() <= DRIFT_XY);
        }
    }

    use rand::SeedableRng;
}
