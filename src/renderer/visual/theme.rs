//! Dark (darkfield) vs. light (brightfield) look. The shader reads the
//! theme from the shared materials' `emissive.r` (0 = dark, 1 = light), so a
//! switch only rewrites three material assets, the clear color, the fog
//! and the camera's lens look (tonemapping, bloom, vignette, aberration).

use bevy::pbr::DistanceFog;
use bevy::post_process::bloom::{Bloom, BloomCompositeMode, BloomPrefilter};
use bevy::post_process::effect_stack::{ChromaticAberration, Vignette};
use bevy::prelude::*;
use bevy::render::view::{ColorGrading, ColorGradingGlobal, Tonemapping};

/// three.js ACESFilmic multiplies by exposure / 0.6 before the same fit as
/// Bevy's AcesFitted; the design reference used exposure 0.9: log2(1.5).
const DARK_EXPOSURE_EV: f32 = 0.585;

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

    /// ACES gives the darkfield glow its contrast and hot highlights;
    /// brightfield wants its paper white to stay white.
    pub(crate) fn tonemapping(self) -> Tonemapping {
        match self {
            Self::Dark => Tonemapping::AcesFitted,
            Self::Light => Tonemapping::None,
        }
    }

    pub(crate) fn bloom_intensity(self) -> f32 {
        match self {
            Self::Dark => 0.22,
            Self::Light => 0.02,
        }
    }

    /// Only highlights bloom, so the dark water around the cells stays clean.
    pub(crate) fn bloom(self) -> Bloom {
        Bloom {
            intensity: self.bloom_intensity(),
            prefilter: BloomPrefilter {
                threshold: 0.6,
                threshold_softness: 0.5,
            },
            composite_mode: BloomCompositeMode::Additive,
            ..Bloom::NATURAL
        }
    }

    pub(crate) fn color_grading(self) -> ColorGrading {
        let exposure = match self {
            Self::Dark => DARK_EXPOSURE_EV,
            Self::Light => 0.0,
        };
        ColorGrading {
            global: ColorGradingGlobal {
                exposure,
                ..default()
            },
            ..default()
        }
    }

    /// Microscope-lens falloff and color fringing; zero intensity turns the
    /// pass off entirely.
    pub(crate) fn vignette(self) -> Vignette {
        Vignette {
            intensity: match self {
                Self::Dark => 0.55,
                Self::Light => 0.0,
            },
            radius: 0.8,
            smoothness: 2.0,
            ..default()
        }
    }

    pub(crate) fn chromatic_aberration(self) -> ChromaticAberration {
        ChromaticAberration {
            intensity: match self {
                Self::Dark => 0.006,
                Self::Light => 0.0,
            },
            ..default()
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
    camera: Single<
        (
            &mut DistanceFog,
            &mut Bloom,
            &mut Tonemapping,
            &mut ColorGrading,
            &mut Vignette,
            &mut ChromaticAberration,
        ),
        With<Camera3d>,
    >,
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
    let (mut fog, mut bloom, mut tonemapping, mut grading, mut vignette, mut aberration) =
        camera.into_inner();
    fog.color = theme.background();
    *bloom = theme.bloom();
    tonemapping.set_if_neq(theme.tonemapping());
    *grading = theme.color_grading();
    *vignette = theme.vignette();
    *aberration = theme.chromatic_aberration();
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
        assert_eq!(VisualTheme::Light.vignette().intensity, 0.0);
        assert_eq!(VisualTheme::Light.chromatic_aberration().intensity, 0.0);
        assert!(VisualTheme::Dark.vignette().intensity > 0.0);
    }
}
