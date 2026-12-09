//! Eight pigment families keyed by `adhesion_type`, replacing the eight
//! full-saturation HSL hues. The shader owns the colors (see the
//! `PIGMENT_*` tables in `bio_material.wesl`); this table is the Rust-side
//! mirror for UI, tests and future overlays, and must stay in sync.

use bevy::prelude::Color;

#[derive(Debug, Clone, Copy)]
pub(crate) struct Pigment {
    pub name: &'static str,
    /// Membrane body color (sRGB hex as in the design mockup).
    pub base: u32,
    /// Nucleus color.
    pub nucleus: u32,
    /// Fresnel rim scatter color.
    pub rim: u32,
    /// Bioluminescence driven by energy (darkfield only).
    pub glow: u32,
}

pub(crate) const PIGMENTS: [Pigment; 8] = [
    Pigment {
        name: "hyalin",
        base: 0xa8dcff,
        nucleus: 0x4a86b8,
        rim: 0xeaf8ff,
        glow: 0x7fd0ff,
    },
    Pigment {
        name: "chlorofyl",
        base: 0x7ed957,
        nucleus: 0x2e6e24,
        rim: 0xe4ffd2,
        glow: 0xa6ff6e,
    },
    Pigment {
        name: "karotenoid",
        base: 0xffb83d,
        nucleus: 0x9c5c12,
        rim: 0xfff1c9,
        glow: 0xffb030,
    },
    Pigment {
        name: "fykoerytrin",
        base: 0xff74ac,
        nucleus: 0x8e2756,
        rim: 0xffe1ef,
        glow: 0xff5fa2,
    },
    Pigment {
        name: "melanin",
        base: 0xb08462,
        nucleus: 0x3d2b1f,
        rim: 0xf3e0cc,
        glow: 0xe39a5f,
    },
    Pigment {
        name: "hemocyanin",
        base: 0x45d6e8,
        nucleus: 0x145b74,
        rim: 0xd9fcff,
        glow: 0x2ef0ff,
    },
    Pigment {
        name: "antokyan",
        base: 0xa184ff,
        nucleus: 0x47329e,
        rim: 0xefe6ff,
        glow: 0xa98aff,
    },
    Pigment {
        name: "cytochrom",
        base: 0xff7e55,
        nucleus: 0x7d2616,
        rim: 0xffe3d7,
        glow: 0xff6236,
    },
];

pub(crate) fn pigment_for(adhesion_type: u8) -> &'static Pigment {
    &PIGMENTS[(adhesion_type as usize) % PIGMENTS.len()]
}

pub(crate) fn hex_to_color(hex: u32) -> Color {
    Color::srgb_u8((hex >> 16) as u8, (hex >> 8) as u8, hex as u8)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eight_distinct_families() {
        let mut bases: Vec<u32> = PIGMENTS.iter().map(|p| p.base).collect();
        bases.sort_unstable();
        bases.dedup();
        assert_eq!(bases.len(), 8);
        let mut names: Vec<&str> = PIGMENTS.iter().map(|p| p.name).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), 8);
    }

    #[test]
    fn adhesion_type_wraps_modulo_eight() {
        for ty in 0u8..8 {
            assert_eq!(pigment_for(ty).base, pigment_for(ty + 8).base);
            assert_eq!(pigment_for(ty).base, pigment_for(ty + 16).base);
        }
    }

    #[test]
    fn rim_is_lighter_than_body_and_nucleus_darker() {
        fn luma(hex: u32) -> f32 {
            let r = ((hex >> 16) & 0xFF) as f32;
            let g = ((hex >> 8) & 0xFF) as f32;
            let b = (hex & 0xFF) as f32;
            0.2126 * r + 0.7152 * g + 0.0722 * b
        }
        for p in PIGMENTS.iter() {
            assert!(luma(p.rim) > luma(p.base), "{}", p.name);
            assert!(luma(p.nucleus) < luma(p.base), "{}", p.name);
        }
    }

    #[test]
    fn hex_to_color_decodes_channels() {
        let c = hex_to_color(0x6da55a).to_srgba();
        assert!((c.red - 0x6d as f32 / 255.0).abs() < 1e-6);
        assert!((c.green - 0xa5 as f32 / 255.0).abs() < 1e-6);
        assert!((c.blue - 0x5a as f32 / 255.0).abs() < 1e-6);
    }
}
