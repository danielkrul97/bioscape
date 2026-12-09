//! Per-instance visual state packed into Bevy's `MeshTag` (one `u32` per
//! mesh instance, read in `bio_material.wesl` as `mesh[i].tag`). Packing
//! everything the shader needs here keeps every membrane / organelle /
//! food instance on one shared material, so Bevy batches them.
//!
//! Layout (LSB first): kind 4 b | pigment 4 b | energy 6 b | shell 6 b |
//! state 4 b | age 4 b | dying 4 b. The shader mirrors these shifts.
//!
//! Noise patterns need a per-instance seed that does not move with the
//! instance, and there are no spare bits: a membrane carries it in `state`,
//! every other kind in `age` (the nibble that kind does not use).

use bevy::mesh::MeshTag;

pub(crate) const KIND_MEMBRANE: u32 = 0;
pub(crate) const KIND_NUCLEUS: u32 = 1;
pub(crate) const KIND_STIGMA: u32 = 2;
pub(crate) const KIND_BRISTLE: u32 = 3;
pub(crate) const KIND_BRIDGE: u32 = 4;
pub(crate) const KIND_FOOD_PLANT: u32 = 5;
pub(crate) const KIND_FOOD_CARRION: u32 = 6;
pub(crate) const KIND_FLOOR: u32 = 8;
pub(crate) const KIND_VACUOLE: u32 = 9;
pub(crate) const KIND_FLAGELLUM: u32 = 10;
pub(crate) const KIND_BURST: u32 = 11;

const PIGMENT_SHIFT: u32 = 4;
const ENERGY_SHIFT: u32 = 8;
const SHELL_SHIFT: u32 = 14;
const STATE_SHIFT: u32 = 20;
const AGE_SHIFT: u32 = 24;
const DYING_SHIFT: u32 = 28;

/// Unpacked form of one tag. All fractions are clamped to `0..=1` on pack.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct VisualTag {
    pub kind: u32,
    pub pigment: u8,
    /// Membrane / organelles: energy glow. Food: freshness.
    pub energy: f32,
    /// Membrane: shell_thickness. Bristle: carnivore_score. Flagellum:
    /// speed. Plant food: 1 = pennate diatom, 0 = centric.
    pub shell: f32,
    /// Membrane: seed. Nucleus: cell_state. Bristle: spike complexity.
    /// Plant food: centric spoke count.
    pub state: f32,
    /// Membrane: age. Every other kind: seed.
    pub age: f32,
    /// Lysis progress (membrane ghost and its burst).
    pub dying: f32,
}

impl VisualTag {
    pub(crate) const fn new(kind: u32) -> Self {
        Self {
            kind,
            pigment: 0,
            energy: 0.0,
            shell: 0.0,
            state: 0.0,
            age: 0.0,
            dying: 0.0,
        }
    }

    pub(crate) fn pack(&self) -> u32 {
        let kind = self.kind & 0xF;
        let pigment = (self.pigment as u32 % 8) << PIGMENT_SHIFT;
        let energy = quantize(self.energy, 63) << ENERGY_SHIFT;
        let shell = quantize(self.shell, 63) << SHELL_SHIFT;
        let state = quantize(self.state, 15) << STATE_SHIFT;
        let age = quantize(self.age, 15) << AGE_SHIFT;
        let dying = quantize(self.dying, 15) << DYING_SHIFT;
        kind | pigment | energy | shell | state | age | dying
    }

    pub(crate) fn unpack(tag: u32) -> Self {
        Self {
            kind: tag & 0xF,
            pigment: ((tag >> PIGMENT_SHIFT) & 0xF) as u8,
            energy: ((tag >> ENERGY_SHIFT) & 63) as f32 / 63.0,
            shell: ((tag >> SHELL_SHIFT) & 63) as f32 / 63.0,
            state: ((tag >> STATE_SHIFT) & 15) as f32 / 15.0,
            age: ((tag >> AGE_SHIFT) & 15) as f32 / 15.0,
            dying: ((tag >> DYING_SHIFT) & 15) as f32 / 15.0,
        }
    }

    pub(crate) fn mesh_tag(&self) -> MeshTag {
        MeshTag::new(self.pack())
    }
}

/// Stable 4-bit seed for an id, as the fraction the tag stores.
pub(crate) fn seed_frac(id: u64) -> f32 {
    (id.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 60) as f32 / 15.0
}

fn quantize(value: f32, max: u32) -> u32 {
    let v = if value.is_finite() {
        value.clamp(0.0, 1.0)
    } else {
        0.0
    };
    (v * max as f32).round() as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_unpack_round_trips_within_quantization() {
        let tag = VisualTag {
            kind: KIND_BRISTLE,
            pigment: 6,
            energy: 0.37,
            shell: 0.81,
            state: 0.2,
            age: 0.6,
            dying: 0.93,
        };
        let back = VisualTag::unpack(tag.pack());
        assert_eq!(back.kind, KIND_BRISTLE);
        assert_eq!(back.pigment, 6);
        assert!((back.energy - 0.37).abs() <= 0.5 / 63.0 + 1e-6);
        assert!((back.shell - 0.81).abs() <= 0.5 / 63.0 + 1e-6);
        assert!((back.state - 0.2).abs() <= 0.5 / 15.0 + 1e-6);
        assert!((back.age - 0.6).abs() <= 0.5 / 15.0 + 1e-6);
        assert!((back.dying - 0.93).abs() <= 0.5 / 15.0 + 1e-6);
    }

    #[test]
    fn fields_do_not_overlap() {
        let only_dying = VisualTag {
            dying: 1.0,
            ..VisualTag::new(KIND_MEMBRANE)
        }
        .pack();
        assert_eq!(only_dying, 15 << DYING_SHIFT);
        let only_energy = VisualTag {
            energy: 1.0,
            ..VisualTag::new(KIND_MEMBRANE)
        }
        .pack();
        assert_eq!(only_energy, 63 << ENERGY_SHIFT);
        let full = VisualTag {
            kind: 15,
            pigment: 7,
            energy: 1.0,
            shell: 1.0,
            state: 1.0,
            age: 1.0,
            dying: 1.0,
        }
        .pack();
        // Pigment uses 3 of its 4 bits (8 families), so bit 7 stays clear.
        assert_eq!(full, u32::MAX ^ (1 << 7));
    }

    #[test]
    fn out_of_range_values_clamp() {
        let tag = VisualTag {
            kind: KIND_FOOD_PLANT,
            pigment: 13,
            energy: 7.0,
            shell: -3.0,
            state: f32::NAN,
            age: 1.5,
            dying: -0.1,
        };
        let back = VisualTag::unpack(tag.pack());
        assert_eq!(back.pigment, 5);
        assert_eq!(back.energy, 1.0);
        assert_eq!(back.shell, 0.0);
        assert_eq!(back.state, 0.0);
        assert_eq!(back.age, 1.0);
        assert_eq!(back.dying, 0.0);
    }

    #[test]
    fn seed_is_stable_and_spreads_over_the_nibble() {
        assert_eq!(seed_frac(42), seed_frac(42));
        let mut seen = [false; 16];
        for id in 0..256u64 {
            let s = seed_frac(id);
            assert!((0.0..=1.0).contains(&s));
            seen[(s * 15.0).round() as usize] = true;
        }
        assert!(seen.iter().all(|&b| b), "{seen:?}");
    }
}
