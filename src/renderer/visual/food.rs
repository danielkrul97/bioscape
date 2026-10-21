//! Food was simulated but never drawn. Plant food renders as small flat
//! discs (diatom-like), carrion as greyish flakes; both fade with staleness.
//! Entities are pooled and re-pointed at `world.foods` every synced frame.

use bevy::mesh::MeshTag;
use bevy::prelude::*;
use bioscape::{Food, FoodKind, CELL_RADIUS};

use super::super::components::FoodEntity;
use super::super::material::BioMaterials;
use super::super::resources::{SimWorld, VisualMeshes};
use super::tag::{VisualTag, KIND_FOOD_CARRION, KIND_FOOD_PLANT};

/// Disc semi-axes in cell radii (mockup: 0.17 × 0.17 × 0.045).
const PLANT_SHAPE: Vec3 = Vec3::new(0.17, 0.17, 0.045);
const CARRION_SHAPE: Vec3 = Vec3::new(0.13, 0.09, 0.06);
const SIZE_JITTER: f32 = 0.5;
const TILT_MAX: f32 = 0.5;

#[derive(Resource, Default)]
pub(crate) struct FoodPool {
    pub(crate) entities: Vec<Entity>,
}

/// Stable per-food noise from its xy position (food only ever sinks along
/// z), so size and tilt don't change when `foods` gets compacted by
/// `swap_remove` or while a flake drifts down.
pub(crate) fn food_hash(position: [f32; 3]) -> [f32; 4] {
    let mut h: u32 = 0x9E37_79B9;
    for v in [position[0], position[1]] {
        h ^= v.to_bits();
        h = h.wrapping_mul(0x85EB_CA6B);
        h ^= h >> 13;
        h = h.wrapping_mul(0xC2B2_AE35);
        h ^= h >> 16;
    }
    let mut out = [0.0; 4];
    for slot in out.iter_mut() {
        h = h.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *slot = (h >> 8) as f32 / (1u32 << 24) as f32;
    }
    out
}

pub(crate) fn food_transform(food: &Food) -> Transform {
    let [size, tilt_x, tilt_y, spin] = food_hash(food.position);
    let shape = match food.kind {
        FoodKind::Plant => PLANT_SHAPE,
        FoodKind::Carrion => CARRION_SHAPE,
    };
    let scale = shape * CELL_RADIUS * (1.0 - SIZE_JITTER * 0.5 + SIZE_JITTER * size);
    let rotation = Quat::from_euler(
        EulerRot::XYZ,
        (tilt_x * 2.0 - 1.0) * TILT_MAX,
        (tilt_y * 2.0 - 1.0) * TILT_MAX,
        spin * std::f32::consts::TAU,
    );
    Transform::from_translation(Vec3::from_array(food.position))
        .with_rotation(rotation)
        .with_scale(scale)
}

pub(crate) fn food_tag(food: &Food) -> MeshTag {
    let kind = match food.kind {
        FoodKind::Plant => KIND_FOOD_PLANT,
        FoodKind::Carrion => KIND_FOOD_CARRION,
    };
    VisualTag {
        energy: food.value_factor(),
        ..VisualTag::new(kind)
    }
    .mesh_tag()
}

pub(crate) fn sync_food(
    sim_world: Res<SimWorld>,
    mut pool: ResMut<FoodPool>,
    meshes: Res<VisualMeshes>,
    materials: Res<BioMaterials>,
    mut entities: Query<(&mut Transform, &mut MeshTag, &mut Visibility), With<FoodEntity>>,
    mut commands: Commands,
) {
    let foods = &sim_world.0.foods;
    for (i, food) in foods.iter().enumerate() {
        let transform = food_transform(food);
        let tag = food_tag(food);
        if let Some(&entity) = pool.entities.get(i) {
            if let Ok((mut t, mut mesh_tag, mut vis)) = entities.get_mut(entity) {
                t.set_if_neq(transform);
                mesh_tag.set_if_neq(tag);
                vis.set_if_neq(Visibility::Visible);
            }
        } else {
            let entity = commands
                .spawn((
                    FoodEntity,
                    Mesh3d(meshes.food.clone()),
                    MeshMaterial3d(materials.blend.clone()),
                    transform,
                    tag,
                ))
                .id();
            pool.entities.push(entity);
        }
    }
    for &entity in pool.entities.iter().skip(foods.len()) {
        if let Ok((_, _, mut vis)) = entities.get_mut(entity) {
            vis.set_if_neq(Visibility::Hidden);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::tag::VisualTag as Tag;
    use super::*;

    #[test]
    fn food_hash_is_deterministic_and_in_unit_range() {
        let a = food_hash([1.0, 2.0, 3.0]);
        let b = food_hash([1.0, 2.0, 3.0]);
        assert_eq!(a, b);
        assert!(a.iter().all(|v| (0.0..1.0).contains(v)));
        assert_ne!(a, food_hash([1.5, 2.0, 3.0]));
        assert_eq!(
            a,
            food_hash([1.0, 2.0, -40.0]),
            "sinking must not reshuffle"
        );
    }

    fn food(kind: FoodKind, age_ticks: u32) -> Food {
        Food {
            position: [10.0, 20.0, 0.0],
            age_ticks,
            kind,
        }
    }

    #[test]
    fn plant_is_a_flat_disc_and_carrion_a_flake() {
        let plant = food(FoodKind::Plant, 0);
        let t = food_transform(&plant);
        assert!(t.scale.z < t.scale.x * 0.4);
        assert!((t.scale.x - t.scale.y).abs() < 1e-6);
        let carrion = food(FoodKind::Carrion, 0);
        let c = food_transform(&carrion);
        assert!(c.scale.x != c.scale.y);
        assert_eq!(
            Tag::unpack(food_tag(&carrion).value).kind,
            KIND_FOOD_CARRION
        );
        assert_eq!(Tag::unpack(food_tag(&plant).value).kind, KIND_FOOD_PLANT);
    }

    #[test]
    fn freshness_decays_into_the_tag() {
        let fresh = food(FoodKind::Plant, 0);
        let stale = food(FoodKind::Plant, u32::MAX / 4);
        let f = Tag::unpack(food_tag(&fresh).value).energy;
        let s = Tag::unpack(food_tag(&stale).value).energy;
        assert!(f > s);
        assert!((f - 1.0).abs() < 1e-3);
    }
}
