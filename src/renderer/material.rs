use bevy::asset::Handle;
use bevy::image::Image;
use bevy::material::AlphaMode;
use bevy::pbr::{ExtendedMaterial, MaterialExtension};
use bevy::prelude::*;
use bevy::render::render_resource::{AsBindGroup, Face};
use bevy::shader::ShaderRef;
use bioscape::Phenotype;

use super::config::BIO_SHADER_PATH;
use super::visual::theme::{theme_emissive, VisualTheme};

/// Empty extension: every per-instance input reaches the shader through
/// `MeshTag`, so no custom uniforms (which would also hit the Bevy
/// ExtendedMaterial binding-100 layout issue seen in Sprint 91).
#[derive(Asset, AsBindGroup, Reflect, Debug, Clone, Default)]
pub struct BioMaterialExt {}

impl MaterialExtension for BioMaterialExt {
    fn vertex_shader() -> ShaderRef {
        BIO_SHADER_PATH.into()
    }
    fn fragment_shader() -> ShaderRef {
        BIO_SHADER_PATH.into()
    }
}

pub(super) type BioMaterial = ExtendedMaterial<StandardMaterial, BioMaterialExt>;

/// The three material variants the sim scene needs. The shader decides the
/// look from the tag; these only differ in blend state and the floor texture.
/// They stay "lit" only because Bevy skips the emissive channel (our theme
/// flag) for unlit materials; the shader never calls the PBR lighting.
#[derive(Resource, Clone)]
pub(super) struct BioMaterials {
    /// Membranes, bristles, bridges, food, snow, lysis ghosts.
    pub(super) blend: Handle<BioMaterial>,
    /// Nucleus and stigma.
    pub(super) opaque: Handle<BioMaterial>,
    /// Sediment plane; `base_color_texture` carries the richness map.
    pub(super) floor: Handle<BioMaterial>,
}

pub(super) fn create_bio_materials(
    assets: &mut Assets<BioMaterial>,
    richness: Handle<Image>,
    theme: VisualTheme,
) -> BioMaterials {
    let emissive = theme_emissive(theme.shader_flag());
    let blend = assets.add(BioMaterial {
        base: StandardMaterial {
            base_color: Color::WHITE,
            emissive,
            alpha_mode: AlphaMode::Blend,
            double_sided: true,
            cull_mode: None,
            unlit: false,
            ..default()
        },
        extension: BioMaterialExt {},
    });
    let opaque = assets.add(BioMaterial {
        base: StandardMaterial {
            base_color: Color::WHITE,
            emissive,
            alpha_mode: AlphaMode::Opaque,
            cull_mode: Some(Face::Back),
            unlit: false,
            ..default()
        },
        extension: BioMaterialExt {},
    });
    let floor = assets.add(BioMaterial {
        base: StandardMaterial {
            base_color: Color::WHITE,
            emissive,
            base_color_texture: Some(richness),
            alpha_mode: AlphaMode::Opaque,
            cull_mode: None,
            unlit: false,
            ..default()
        },
        extension: BioMaterialExt {},
    });
    BioMaterials {
        blend,
        opaque,
        floor,
    }
}

/// Quat from yaw + pitch so the body's local +X points along the sim's
/// forward vector (see `bioscape::forward_vector`).
pub(super) fn cell_rotation(yaw: f32, pitch: f32) -> Quat {
    Quat::from_rotation_z(yaw) * Quat::from_rotation_y(-pitch)
}

/// Ellipsoid semi-axes (length × width × height) applied to the unit cell
/// sphere; local +X is the forward axis after `cell_rotation`.
pub(super) fn cell_scale(phenotype: &Phenotype) -> Vec3 {
    Vec3::new(
        phenotype.body_length,
        phenotype.body_width,
        phenotype.body_height,
    )
}
