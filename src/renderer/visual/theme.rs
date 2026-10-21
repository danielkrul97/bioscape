//! Dark (darkfield) vs. light (brightfield) look. The shader reads the
//! theme from the shared materials' `emissive.r` (0 = dark, 1 = light), so a
//! switch only rewrites three material assets, the clear color, the fog
//! and the bloom strength.

use bevy::pbr::DistanceFog;
use bevy::post_process::bloom::Bloom;
use bevy::prelude::*;
use bevy::render::view::Tonemapping;

use super::super::material::{BioMaterial, BioMaterials};

#[derive(Resource, Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum VisualTheme {
    #[default]
    Dark,
    Light,
}

impl VisualTheme {
    pub(crate) fn parse(text: &str) -> Option<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "dark" | "darkfield" => Some(Self::Dark),
            "light" | "brightfield" => Some(Self::Light),
            _ => None,
        }
    }

    /// `BIOSCAPE_THEME` beats the config file, which beats the default.
    pub(crate) fn resolve(config_value: Option<&str>, env_value: Option<&str>) -> Self {
        env_value
            .and_then(Self::parse)
            .or_else(|| config_value.and_then(Self::parse))
            .unwrap_or_default()
    }

    pub(crate) fn from_config_and_env(config_value: Option<&str>) -> Self {
        let env_value = std::env::var("BIOSCAPE_THEME").ok();
        Self::resolve(config_value, env_value.as_deref())
    }

    pub(crate) fn shader_flag(self) -> f32 {
        match self {
            Self::Dark => 0.0,
            Self::Light => 1.0,
        }
    }

    /// Clear and fog color; the shader's floor and food tones assume it.
    pub(crate) fn background(self) -> Color {
        match self {
            Self::Dark => Color::srgb(0.02, 0.031, 0.059),
            Self::Light => Color::srgb(0.945, 0.953, 0.961),
        }
    }

    /// The filmic curve suits the darkfield glow; brightfield wants its
    /// paper white to stay white, which TonyMcMapface would grey out.
    pub(crate) fn tonemapping(self) -> Tonemapping {
        match self {
            Self::Dark => Tonemapping::TonyMcMapface,
            Self::Light => Tonemapping::None,
        }
    }

    pub(crate) fn bloom_intensity(self) -> f32 {
        match self {
            Self::Dark => 0.08,
            Self::Light => 0.02,
        }
    }

    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Dark => "dark",
            Self::Light => "light",
        }
    }
}

/// Pushes the current theme into every place that encodes it. Runs on the
/// first frame (resource inserted) and whenever the theme changes.
/// The theme flag rides in the otherwise unused emissive channel.
pub(crate) fn theme_emissive(flag: f32) -> LinearRgba {
    LinearRgba::new(flag, 0.0, 0.0, 0.0)
}

pub(crate) fn apply_theme(
    theme: Res<VisualTheme>,
    materials: Res<BioMaterials>,
    mut assets: ResMut<Assets<BioMaterial>>,
    mut clear: ResMut<ClearColor>,
    camera: Single<(&mut DistanceFog, &mut Bloom, &mut Tonemapping), With<Camera3d>>,
) {
    if !theme.is_changed() {
        return;
    }
    let flag = theme.shader_flag();
    let mut touched = 0;
    for handle in [&materials.blend, &materials.opaque, &materials.floor] {
        if let Some(mut material) = assets.get_mut(handle) {
            material.base.emissive = theme_emissive(flag);
            touched += 1;
        }
    }
    debug!("theme: {} materials updated", touched);
    clear.0 = theme.background();
    let (mut fog, mut bloom, mut tonemapping) = camera.into_inner();
    fog.color = theme.background();
    bloom.intensity = theme.bloom_intensity();
    tonemapping.set_if_neq(theme.tonemapping());
    info!("theme: {}", theme.label());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_accepts_both_names_case_insensitively() {
        assert_eq!(VisualTheme::parse("Light"), Some(VisualTheme::Light));
        assert_eq!(
            VisualTheme::parse(" brightfield "),
            Some(VisualTheme::Light)
        );
        assert_eq!(VisualTheme::parse("DARK"), Some(VisualTheme::Dark));
        assert_eq!(VisualTheme::parse("darkfield"), Some(VisualTheme::Dark));
        assert_eq!(VisualTheme::parse("neon"), None);
    }

    #[test]
    fn env_overrides_config_and_default_is_dark() {
        assert_eq!(VisualTheme::resolve(None, None), VisualTheme::Dark);
        assert_eq!(
            VisualTheme::resolve(Some("light"), None),
            VisualTheme::Light
        );
        assert_eq!(
            VisualTheme::resolve(Some("light"), Some("dark")),
            VisualTheme::Dark
        );
        assert_eq!(
            VisualTheme::resolve(Some("garbage"), Some("garbage")),
            VisualTheme::Dark
        );
    }

    #[test]
    fn themes_differ_where_the_shader_and_camera_read_them() {
        assert_ne!(
            VisualTheme::Dark.shader_flag(),
            VisualTheme::Light.shader_flag()
        );
        let dark = VisualTheme::Dark.background().to_srgba();
        let light = VisualTheme::Light.background().to_srgba();
        assert!(dark.red < 0.1 && light.red > 0.9);
        assert!(VisualTheme::Light.bloom_intensity() < VisualTheme::Dark.bloom_intensity());
        assert_ne!(
            VisualTheme::Light.tonemapping(),
            VisualTheme::Dark.tonemapping()
        );
    }
}
