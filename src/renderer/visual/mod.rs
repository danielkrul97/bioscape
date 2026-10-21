//! Darkfield cell look: everything that turns sim state into what the
//! membrane shader draws. `tag` is the per-instance contract with
//! `assets/shaders/bio_material.wesl`; the other modules build and sync the
//! entities that carry those tags.

pub(crate) mod bridges;
pub(crate) mod food;
pub(crate) mod lysis;
pub(crate) mod meshes;
pub(crate) mod organelles;
// Rust mirror of the shader palette; only tests and future UI read it.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) mod pigment;
pub(crate) mod snow;
pub(crate) mod spawn;
pub(crate) mod tag;
pub(crate) mod theme;

pub(crate) use bridges::{sync_bridges, BridgePool};
pub(crate) use food::{sync_food, FoodPool};
pub(crate) use lysis::{animate_lysis, LysisPool};
pub(crate) use organelles::sync_organelles;
pub(crate) use snow::{drift_snow, spawn_snow};
pub(crate) use spawn::{recycle_cell_visual, spawn_cell_visual, CellVisualAssets};
pub(crate) use theme::{apply_theme, VisualTheme};
