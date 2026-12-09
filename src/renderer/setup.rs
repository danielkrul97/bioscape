use bevy::camera::Hdr;
use bevy::image::Image;
use bevy::pbr::DistanceFog;
use bevy::prelude::*;
use bioscape::{
    Cell, EventCalendar, ShockScheduleConfig, WorldMap, CELL_RADIUS, INITIAL_CELLS, WORLD_HALF,
    WORLD_MAP_BASE_RES, WORLD_MAP_BASE_RES_Z, WORLD_MAP_RES, WORLD_MAP_RES_Z, WORLD_MAP_SEED,
};
use rand::rngs::StdRng;
use rand::SeedableRng;
use std::time::Duration;

use super::camera::fog_falloff_for_distance;
use super::components::{StatsRoot, StatsText, WorldMapOverlay};
use super::config::{CAMERA_FAR, CAMERA_FOV_RADIANS, CAMERA_NEAR};
use super::material::{create_bio_materials, BioMaterial};
use super::resources::{
    CellMesh, CellSlotMap, EventCalendarResource, OrbitCamera, SimRng, SimWorld, VisualMeshes,
    WorldExtent,
};
use bioscape::sim::World;
use std::path::{Path, PathBuf};
use super::sim_config::{SimConfig, CONFIG_FILENAME};
use super::visual::meshes::{bristle_mesh, burst_mesh, flagellum_mesh};
use super::visual::tag::{VisualTag, KIND_FLOOR};
use super::visual::theme::VisualTheme;
use super::visual::{spawn_cell_visual, CellVisualAssets};
use super::world_map::world_map_image;

/// Floor plane size as a multiple of the world extent.
const FLOOR_WORLD_MULTIPLE: f32 = 3.0;

/// Stretch UVs around (0.5, 0.5) so the texture's unit square still covers
/// exactly the world when the plane itself is `factor` times larger.
fn scale_uvs_about_center(mesh: &mut Mesh, factor: f32) {
    use bevy::mesh::VertexAttributeValues;
    if let Some(VertexAttributeValues::Float32x2(uvs)) = mesh.attribute_mut(Mesh::ATTRIBUTE_UV_0) {
        for uv in uvs.iter_mut() {
            uv[0] = (uv[0] - 0.5) * factor + 0.5;
            uv[1] = (uv[1] - 0.5) * factor + 0.5;
        }
    }
}

pub(super) fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut bio_materials: ResMut<Assets<BioMaterial>>,
    mut images: ResMut<Assets<Image>>,
    mut window: Single<&mut Window>,
) {
    window.set_maximized(true);
    let half = WORLD_HALF;
    let extent = WorldExtent {
        half_x: half[0],
        half_y: half[1],
        half_z: half[2],
    };
    commands.insert_resource(extent);

    // Sprint 183 (post-S182 cleanup): load renderer overrides from
    // `bioscape.json` in CWD. Missing/unparseable file → library
    // defaults (identical to pre-S183 hardcoded behavior).
    let config = SimConfig::load_or_default(std::path::Path::new(CONFIG_FILENAME));

    let built = match build_world(&config, &WorldSource::Fresh) {
        Ok(built) => built,
        Err(e) => panic!("sim-world: {e}; GPU mandatory"),
    };
    info!(
        "sim-world: shared sim driver initialised ({} initial cells, seed={})",
        built.world.cells.len(),
        config.seed
    );
    commands.insert_resource(SimWorld(built.world));
    commands.insert_resource(SimRng(built.rng));
    let event_calendar = built.calendar;

    // Camera3d with a narrow perspective projection: zoom scales the orbit
    // distance (see `OrbitCamera`), so it keeps the "scale" feel of the old
    // orthographic camera while perspective adds the depth cue the darkfield
    // look relies on. `IsDefaultUiCamera` tells bevy_ui_render to use it.
    //
    // HDR + distance fog; the theme owns the lens look (tonemapping, bloom,
    // exposure, vignette, aberration). Fog color must match `ClearColor`.
    let initial_orbit = OrbitCamera::from_env_or_default();
    // The resource drives the transform every frame, so it must carry the
    // same initial view as the camera entity.
    commands.insert_resource(initial_orbit);
    // `apply_theme` re-applies this on the first frame; the literals below
    // only keep the camera consistent until then.
    let theme = VisualTheme::from_config_and_env(config.theme.as_deref());
    commands.insert_resource(theme);
    commands.spawn((
        Camera3d::default(),
        Hdr,
        theme.tonemapping(),
        theme.bloom(),
        theme.color_grading(),
        theme.vignette(),
        theme.chromatic_aberration(),
        DistanceFog {
            color: theme.background(),
            falloff: fog_falloff_for_distance(initial_orbit.distance()),
            ..default()
        },
        IsDefaultUiCamera,
        Projection::Perspective(PerspectiveProjection {
            fov: CAMERA_FOV_RADIANS,
            near: CAMERA_NEAR,
            far: CAMERA_FAR,
            ..default()
        }),
        initial_orbit.transform(),
    ));

    // Ambient + DirectionalLight pro 3D scénu. Sprint 88: tinted bluish ambient
    // (underwater feel) + DirectionalLight jako "sluneční" key light pronikající
    // od povrchu šikmo. Sprint 88.1: bumped up brightness — pre-fix illuminance
    // 6000 + ambient 600 produkovaly blackout scene. HDR + bloom kombinaci nutno
    // krmit dostatkem světla aby base scene byla viditelná, ne jen emissive
    // bloom highlights.
    // Sprint 88.2: ambient méně blue (0.6 → 0.85) — silně modré ambient
    // multiplikuje s cell hue a desaturuje warm colors (red/orange/yellow
    // adhesion types). Subtler tint zachová cell color identity.
    commands.spawn(AmbientLight {
        color: Color::srgb(0.85, 0.92, 1.0),
        brightness: 1500.0,
        ..default()
    });
    commands.spawn((
        DirectionalLight {
            color: Color::srgb(0.95, 0.97, 1.0),
            illuminance: 10000.0,
            shadow_maps_enabled: false,
            ..default()
        },
        Transform::from_rotation(Quat::from_euler(
            EulerRot::XYZ,
            -std::f32::consts::FRAC_PI_4,
            std::f32::consts::FRAC_PI_6,
            0.0,
        )),
    ));

    // Sprint 53: WorldMap + SmellField/Pheromone plně 3D volumetric.
    let world_map = WorldMap::new(
        [WORLD_MAP_RES, WORLD_MAP_RES, WORLD_MAP_RES_Z],
        [WORLD_MAP_BASE_RES, WORLD_MAP_BASE_RES, WORLD_MAP_BASE_RES_Z],
        half,
        WORLD_MAP_SEED,
    );

    // Sediment floor at z = -half_z - 5 (below every cell). The richness map
    // feeds the shader as `base_color_texture`; the shader tints it and adds
    // slow caustics.
    let overlay_image_handle = images.add(world_map_image(&world_map));
    let bio = create_bio_materials(&mut bio_materials, overlay_image_handle, theme);
    // Three worlds wide so the plane's own rim stays hidden behind the fog;
    // the shader fades richness past the world edge. The texture must still
    // map 1:1 onto the world, hence the UV scale on the plane.
    let mut floor_mesh = Plane3d::default()
        .mesh()
        .size(
            2.0 * half[0] * FLOOR_WORLD_MULTIPLE,
            2.0 * half[1] * FLOOR_WORLD_MULTIPLE,
        )
        .build();
    scale_uvs_about_center(&mut floor_mesh, FLOOR_WORLD_MULTIPLE);
    let overlay_mesh = meshes.add(floor_mesh);
    commands.spawn((
        Mesh3d(overlay_mesh),
        MeshMaterial3d(bio.floor.clone()),
        VisualTag::new(KIND_FLOOR).mesh_tag(),
        Transform::from_xyz(0.0, 0.0, -half[2] - 5.0)
            // Plane3d lies in xz by default; rotate into xy so the normal is +z.
            .with_rotation(Quat::from_rotation_x(std::f32::consts::FRAC_PI_2)),
        // The caustic sediment is the scene's backdrop; M hides it.
        Visibility::Visible,
        WorldMapOverlay,
    ));

    // Cell mesh = unit sphere of radius CELL_RADIUS; per-cell scale makes the
    // ellipsoid (length × width × height). The same mesh, counter-scaled, is
    // the nucleus and the stigma.
    let cell_mesh_handle = meshes.add(Sphere::new(CELL_RADIUS).mesh().ico(3).unwrap());
    let visual_meshes = VisualMeshes {
        bristle: meshes.add(bristle_mesh()),
        flagellum: meshes.add(flagellum_mesh()),
        burst: meshes.add(burst_mesh(CELL_RADIUS)),
        // Height segments let the vertex shader pinch the neck.
        bridge: meshes.add(Cylinder::new(1.0, 1.0).mesh().resolution(14).segments(8)),
        food: meshes.add(Sphere::new(1.0).mesh().ico(2).unwrap()),
    };
    let mut rng = rand::rng();
    let mut slot_map = CellSlotMap::default();
    let assets = CellVisualAssets {
        cell_mesh: &cell_mesh_handle,
        meshes: &visual_meshes,
        materials: &bio,
    };
    for i in 0..INITIAL_CELLS {
        // cell_id == lineage_id for the initial population (1:1 mapping).
        let cell = Cell::random(&mut rng, half, i as u64, 0, i as u64);
        let entity = spawn_cell_visual(&mut commands, &assets, &cell);
        slot_map.allocate(entity);
    }

    commands.insert_resource(slot_map);
    commands.insert_resource(CellMesh(cell_mesh_handle));
    commands.insert_resource(visual_meshes);
    commands.insert_resource(bio);

    commands.insert_resource(EventCalendarResource(event_calendar));
    commands.insert_resource(config);
}

pub(super) enum WorldSource {
    Fresh,
    Checkpoint(PathBuf),
}

pub(super) struct BuiltWorld {
    pub(super) world: World,
    pub(super) rng: StdRng,
    pub(super) calendar: EventCalendar,
}

/// The runtime overrides `bioscape.json` can carry; applied to fresh and
/// checkpoint-loaded worlds alike since none of them is serialized.
pub(super) fn apply_config_overrides(world: &mut World, config: &SimConfig) {
    if let Some(x) = config.elite_reinject_fraction {
        world.elite_reinject_fraction = x.clamp(0.0, 1.0);
    }
    if let Some(x) = config.brain_cost_per_util {
        world.brain_cost_per_util = x.max(0.0);
    }
    if let Some(x) = config.basal_drain {
        world.basal_drain_per_sec = x.max(0.0);
    }
    if let Some(x) = config.lifespan_median_gens {
        world.lifespan_median_gens = x.max(0.0);
    }
    if let Some(x) = config.lesion_fraction {
        world.lesion_fraction = x.clamp(0.0, 1.0);
    }
    if let Some(x) = config.birth_body_cost {
        world.birth_body_cost = x.max(0.0);
    }
    if let Some(x) = config.food_factor_mult {
        world.food_factor_mult = x.max(0.0);
    }
    if let Some(on) = config.regrowth {
        world.regrowth_enabled = on;
    }
    if let Some(x) = config.regrowth_rate {
        world.regrowth_rate_per_sec = x.max(0.0);
    }
    if let Some(x) = config.regrowth_depletion {
        world.regrowth_depletion_per_food = x.max(0.0);
    }
    if let Some(x) = config.food_patch_drift {
        world.food_patch_drift = x;
    }
    if let Some(x) = config.food_patch_contrast {
        world.food_patch_contrast = x.clamp(0.0, 1.0);
    }
    if let Some(x) = config.food_sink_rate {
        world.food_sink_rate = x.max(0.0);
    }
    if let Some(x) = config.bond_align {
        world.set_bond_align_gain(x);
    }
    if let Some(x) = config.bond_align_sigma {
        world.mutation_config.sigma_align_gain = x.max(0.0);
    }
    if let Some(x) = config.pack_flank_bonus {
        world.pack_flank_bonus = x.max(0.0);
    }
    match config.size_gate.as_deref() {
        Some("tissue") | None => {}
        Some("cell") => world.size_gate_mode = 1,
        Some("symmetric") => world.size_gate_mode = 2,
        Some(other) => warn!("sim config: unknown size_gate {other:?}, keeping default"),
    }
    if let Some(x) = config.defense_floor {
        world.defense_floor = x.clamp(0.0, 1.0);
    }
    if let Some(x) = config.spike_cost_per_sec {
        world.spike_cost_per_sec = x.max(0.0);
    }
    if let Some(x) = config.spike_defense_gain {
        world.spike_defense_gain = x.max(0.0);
    }
    if let Some(on) = config.birth_needs_space {
        world.birth_needs_space = on;
    }
    if let Some(x) = config.birth_space_fraction {
        world.birth_space_fraction = x.max(0.0);
    }
}

/// Build the shared `World` the renderer drives: shock calendar from
/// `config.seed`, founders (or a checkpoint), config overrides and the
/// mandatory GPU pipeline. Used at startup and by every in-place restart.
pub(super) fn build_world(config: &SimConfig, source: &WorldSource) -> Result<BuiltWorld, String> {
    let shocks_mean_gens: u32 = std::env::var("BIOSCAPE_SHOCKS_MEAN_GENS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let shock_cfg = if shocks_mean_gens > 0 {
        ShockScheduleConfig {
            mean_gens_between: shocks_mean_gens,
            ..Default::default()
        }
    } else {
        ShockScheduleConfig::default()
    };
    let calendar = EventCalendar::generate(config.seed, &shock_cfg, 1_000_000);
    if shocks_mean_gens > 0 {
        info!(
            "shocks: mean_gens_between={} scheduled={} (seed={})",
            shocks_mean_gens,
            calendar.events.len(),
            config.seed,
        );
    }
    let mut rng = StdRng::seed_from_u64(config.seed);
    let mut world = match source {
        WorldSource::Fresh => World::new_with_maze(
            &mut rng,
            config.resolved_map_seed(),
            config.resolved_mating_radius(),
            config.resolved_initial_cells(),
            config.resolved_max_population(),
            calendar.clone(),
            config.resolved_maze(),
        ),
        WorldSource::Checkpoint(path) => {
            let mut world = World::load_checkpoint(Path::new(path))
                .map_err(|e| format!("checkpoint {} failed to load: {e}", path.display()))?;
            world.events = calendar.clone();
            // The checkpoint restores its own maze; the config only overrides
            // it when it asks for a different layout (headless parity).
            if let Some(diff) = config.resolved_maze() {
                if world.obstacles.as_ref().map(|o| o.difficulty) != Some(diff) {
                    let base_seed = world.maze_base_seed;
                    world.rebuild_maze(diff, base_seed);
                }
            }
            world
        }
    };
    apply_config_overrides(&mut world, config);
    info!(
        "sim-world: elite_reinject_fraction={:.3} brain_cost_per_util={:.3} basal_drain={:.3} regrowth={} regrowth_rate={:.4} regrowth_depletion={:.4} food_patch_drift={:.3} food_patch_contrast={:.2} food_sink_rate={:.2} bond_align={:.2} bond_align_sigma={:.3} pack_flank_bonus={:.2} size_gate_mode={} defense_floor={:.2} birth_needs_space={} birth_space_fraction={:.2}",
        world.elite_reinject_fraction,
        world.brain_cost_per_util,
        world.basal_drain_per_sec,
        world.regrowth_enabled,
        world.regrowth_rate_per_sec,
        world.regrowth_depletion_per_food,
        world.food_patch_drift,
        world.food_patch_contrast,
        world.food_sink_rate,
        world.bond_align_gain,
        world.mutation_config.sigma_align_gain,
        world.pack_flank_bonus,
        world.size_gate_mode,
        world.defense_floor,
        world.birth_needs_space,
        world.birth_space_fraction
    );
    // Sprint 183: pre-seed Izhikevich fraction (mirror headless
    // `--initial-izhikevich-frac` from S159). Founders only.
    let izh_frac = config.initial_izhikevich_frac.clamp(0.0, 1.0);
    if izh_frac > 0.0 && matches!(source, WorldSource::Fresh) {
        let target = (izh_frac * world.cells.len() as f32).round() as usize;
        for cell in world.cells.iter_mut().take(target) {
            cell.genome.neuron_model = bioscape::NeuronModel::Izhikevich;
        }
        info!(
            "sim-world: pre-seeded {} of {} cells as Izhikevich (frac={:.2})",
            target,
            world.cells.len(),
            izh_frac
        );
    }
    world
        .init_gpu_full()
        .map_err(|e| format!("init_gpu_full failed ({e})"))?;
    Ok(BuiltWorld {
        world,
        rng,
        calendar,
    })
}

/// Cap virtual-time delta na 50 ms — bounds how much sim time can accumulate
/// per frame (3 ticks at 60 Hz). The per-frame wall budget in `tick_end`
/// (`SIM_BUDGET_MS_PER_FRAME`) is the primary guard; this keeps the overstep
/// itself small so a resumed window doesn't fast-forward.
///
/// Musí běžet jako Startup systém přes ResMut, ne přes `insert_resource` v
/// `App` builderu — `DefaultPlugins.build()` přepíše Time<Virtual> až po
/// našem `insert_resource`, takže ten by se ztratil.
pub(super) fn setup_time_cap(mut virtual_time: ResMut<Time<Virtual>>) {
    virtual_time.set_max_delta(Duration::from_millis(50));
    info!(
        "Time<Virtual>::max_delta capped to {:?}",
        virtual_time.max_delta()
    );
}

pub(super) fn setup_stats_overlay(mut commands: Commands) {
    commands.spawn((
        StatsRoot,
        Node {
            position_type: PositionType::Absolute,
            right: Val::Px(8.0),
            bottom: Val::Px(8.0),
            padding: UiRect::all(Val::Px(8.0)),
            flex_direction: FlexDirection::Column,
            border_radius: BorderRadius::all(Val::Px(4.0)),
            ..default()
        },
        BackgroundColor(Color::srgba(0.0, 0.0, 0.0, 0.6)),
        children![(
            StatsText,
            Text::new(""),
            TextColor(Color::srgb(0.9, 0.9, 0.9)),
            TextFont {
                font_size: FontSize::Px(13.0),
                ..default()
            },
        )],
    ));
}

