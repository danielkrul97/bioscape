use bevy::camera::Hdr;
use bevy::image::Image;
use bevy::pbr::DistanceFog;
use bevy::post_process::bloom::Bloom;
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
use super::material::BioMaterials;
use super::material::{create_bio_materials, BioMaterial};
use super::resources::{
    CellMesh, CellSlotMap, EventCalendarResource, OrbitCamera, SimRng, SimWorld, VisualMeshes,
    WorldExtent,
};
use super::sim_config::{SimConfig, CONFIG_FILENAME};
use super::visual::meshes::bristle_mesh;
use super::visual::tag::{VisualTag, KIND_FLOOR};
use super::visual::theme::VisualTheme;
use super::visual::{spawn_cell_visual, spawn_snow, CellVisualAssets};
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

    // Sprint 184: build the event calendar from `config.seed` (not the
    // literal `WORLD_MAP_SEED` as pre-S184) and feed it into the shared
    // `World`. Without this the renderer's sim ran with an empty calendar
    // — shocks never fired regardless of `BIOSCAPE_SHOCKS_MEAN_GENS`.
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
    let event_calendar = EventCalendar::generate(config.seed, &shock_cfg, 1_000_000);
    if shocks_mean_gens > 0 {
        info!(
            "shocks: mean_gens_between={} scheduled={} (seed={})",
            shocks_mean_gens,
            event_calendar.events.len(),
            config.seed,
        );
    }

    // Sprint 175-176-183: instantiate shared `bioscape::sim::World` from
    // resolved config. GPU init runs alongside Bevy's RenderPlugin (2 wgpu
    // instances; consolidation in 184+).
    {
        let mut sim_rng = StdRng::seed_from_u64(config.seed);
        let mut world = bioscape::sim::World::new_with_maze(
            &mut sim_rng,
            config.resolved_map_seed(),
            config.resolved_mating_radius(),
            config.resolved_initial_cells(),
            config.resolved_max_population(),
            event_calendar.clone(),
            config.resolved_maze(),
        );
        // Sprint 183: pre-seed Izhikevich fraction (mirror headless
        // `--initial-izhikevich-frac` from S159).
        let izh_frac = config.initial_izhikevich_frac.clamp(0.0, 1.0);
        if izh_frac > 0.0 {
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
        match world.init_gpu_full() {
            Ok(()) => {
                info!(
                    "sim-world: shared sim driver initialised ({} initial cells, seed={})",
                    world.cells.len(),
                    config.seed
                );
            }
            Err(e) => {
                panic!("sim-world: init_gpu_full failed ({e}); GPU mandatory");
            }
        }
        commands.insert_resource(SimWorld(world));
        commands.insert_resource(SimRng(sim_rng));
    }

    // Camera3d with a narrow perspective projection: zoom scales the orbit
    // distance (see `OrbitCamera`), so it keeps the "scale" feel of the old
    // orthographic camera while perspective adds the depth cue the darkfield
    // look relies on. `IsDefaultUiCamera` tells bevy_ui_render to use it.
    //
    // HDR + mild Bloom + TonyMcMapface + distance fog. The pigment palette is
    // no longer fully saturated, so the filmic tonemapper's highlight
    // desaturation is welcome (Reinhard was kept before only to preserve
    // saturated primaries). Fog color must match `ClearColor`.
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
        Bloom {
            intensity: theme.bloom_intensity(),
            ..Bloom::NATURAL
        },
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
        WorldMapOverlay,
    ));

    // Cell mesh = unit sphere of radius CELL_RADIUS; per-cell scale makes the
    // ellipsoid (length × width × height). The same mesh, counter-scaled, is
    // the nucleus and the stigma.
    let cell_mesh_handle = meshes.add(Sphere::new(CELL_RADIUS).mesh().ico(3).unwrap());
    let visual_meshes = VisualMeshes {
        bristle: meshes.add(bristle_mesh()),
        bridge: meshes.add(Cylinder::new(1.0, 1.0).mesh().resolution(14)),
        food: meshes.add(Sphere::new(1.0).mesh().ico(2).unwrap()),
        snow: meshes.add(Sphere::new(1.0).mesh().ico(1).unwrap()),
    };
    let mut rng = rand::rng();
    let mut slot_map = CellSlotMap::default();
    let assets = CellVisualAssets {
        cell_mesh: &cell_mesh_handle,
        bristle_mesh: &visual_meshes.bristle,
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

/// Marine snow lives outside `setup` so `BIOSCAPE_NO_SNOW` can leave it out.
pub(super) fn spawn_snow_field(
    mut commands: Commands,
    meshes: Res<VisualMeshes>,
    materials: Res<BioMaterials>,
) {
    let mut rng = rand::rng();
    spawn_snow(&mut commands, &meshes, &materials, &mut rng);
}
