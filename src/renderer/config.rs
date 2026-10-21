use bevy::diagnostic::DiagnosticPath;

pub(super) const DIAG_CELL_COUNT: DiagnosticPath = DiagnosticPath::const_new("sim/cell_count");
pub(super) const DIAG_FOOD_COUNT: DiagnosticPath = DiagnosticPath::const_new("sim/food_count");
pub(super) const DIAG_BRAIN_ACT: DiagnosticPath = DiagnosticPath::const_new("sim/brain_act_ms");
pub(super) const DIAG_BRAIN_GPU_RT: DiagnosticPath =
    DiagnosticPath::const_new("sim/brain_gpu_rt_ms");
pub(super) const DIAG_BROWNIAN: DiagnosticPath = DiagnosticPath::const_new("sim/brownian_ms");
pub(super) const DIAG_BROWNIAN_GPU_RT: DiagnosticPath =
    DiagnosticPath::const_new("sim/brownian_gpu_rt_ms");
pub(super) const DIAG_COLLISIONS: DiagnosticPath = DiagnosticPath::const_new("sim/collisions_ms");
pub(super) const DIAG_PREDATION: DiagnosticPath = DiagnosticPath::const_new("sim/predation_ms");
pub(super) const DIAG_EAT_FOOD: DiagnosticPath = DiagnosticPath::const_new("sim/eat_food_ms");
pub(super) const DIAG_SMELL: DiagnosticPath = DiagnosticPath::const_new("sim/smell_field_ms");
pub(super) const DIAG_PHEROMONE: DiagnosticPath =
    DiagnosticPath::const_new("sim/pheromone_field_ms");
pub(super) const DIAG_VIBRATION: DiagnosticPath =
    DiagnosticPath::const_new("sim/vibration_field_ms");
pub(super) const DIAG_GRID_REBUILD: DiagnosticPath =
    DiagnosticPath::const_new("sim/grid_rebuild_ms");
pub(super) const DIAG_SYNC_TRANSFORMS: DiagnosticPath =
    DiagnosticPath::const_new("sim/sync_transforms_ms");
pub(super) const DIAG_TICKS_PER_FRAME: DiagnosticPath =
    DiagnosticPath::const_new("sim/ticks_per_frame");
pub(super) const DIAG_RENDER_OVERHEAD: DiagnosticPath =
    DiagnosticPath::const_new("sim/render_overhead_ms");

// Renderer-only knobs. Sim parameters live in `bioscape` (lib.rs).
/// Wall-clock budget for sim ticks within one frame. Once spent, the rest of
/// the fixed-timestep overstep is discarded, so a slow tick never stacks
/// several catch-up ticks (3 at 1× speed, thousands at the 1000× preset)
/// into one frame. The sim then runs below real time but the window keeps
/// redrawing at ≥ ~20 FPS.
pub(super) const SIM_BUDGET_MS_PER_FRAME: f64 = 40.0;
// Used by the (removed) CPU CellGrid/FoodGrid resources. Both grids moved to
// GPU spatial hashes; the constant stays for any external tool that still
// expects it but is otherwise dead.
#[allow(dead_code)]
pub(super) const GRID_CELL_SIZE: f32 = 100.0;
pub(super) const CAMERA_ZOOM_STEP: f32 = 0.1;
// Orbit Camera3d with a narrow PERSPECTIVE projection. "Zoom" scales the
// camera distance, so the feel stays the "scale" zoom of the old orthographic
// camera while perspective adds a depth cue the darkfield look needs.
/// Camera→target distance at zoom scale 1.0. With the 26° FOV the visible
/// height at the initial scale 1.2 is ~1330 world units, i.e. the whole
/// 1080-unit world plus margin, matching the old ortho framing.
pub(super) const CAMERA_OFFSET_DISTANCE: f32 = 2400.0;
pub(super) const CAMERA_FOV_RADIANS: f32 = 26.0_f32 * std::f32::consts::PI / 180.0;
pub(super) const CAMERA_NEAR: f32 = 1.0;
/// Far plane covers the deepest zoom-out plus the full world depth.
pub(super) const CAMERA_FAR: f32 = CAMERA_OFFSET_DISTANCE * CAMERA_SCALE_MAX * 2.5;
/// Fog starts a bit behind the orbit target and swallows cells well past it,
/// tracking the camera distance so zoom never fogs the whole scene.
pub(super) const FOG_START_BEHIND_TARGET: f32 = 150.0;
pub(super) const FOG_END_BEHIND_TARGET: f32 = 1400.0;
pub(super) const CAMERA_PITCH_INITIAL: f32 = 0.95; // ~55° from xy plane
/// Zoom factor: camera distance = CAMERA_OFFSET_DISTANCE × scale. Initial
/// 1.2 gives a small margin around the world bounds; smaller = closer.
pub(super) const CAMERA_SCALE_INITIAL: f32 = 1.2;
pub(super) const CAMERA_SCALE_MIN: f32 = 0.05; // deep zoom in: one cell fills ~1/5 of the view
pub(super) const CAMERA_SCALE_MAX: f32 = 2.0; // zoom-out limit — world edge stays in view
/// Pitch clamp tight near ±π/2 — `looking_at` with up vector +Z degenerates
/// when looking straight down. 0.05 rad ≈ 2.9° margin.
pub(super) const CAMERA_PITCH_MIN: f32 = 0.05;
pub(super) const CAMERA_PITCH_MAX: f32 = std::f32::consts::FRAC_PI_2 - 0.05;
/// Mouse drag → orbit angle delta. Tuned for a 1080p screen — full screen
/// drag = ~π rotation.
pub(super) const ORBIT_SENSITIVITY: f32 = 0.005;

/// Shader asset path for `BioMaterialExt` (vertex + fragment). Loaded via
/// AssetServer at startup, hot-reloaded in dev mode.
pub(super) const BIO_SHADER_PATH: &str = "shaders/bio_material.wesl";
