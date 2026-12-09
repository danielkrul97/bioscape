//! Camera, selection and overlay tools, plus the follow-camera system.

use bevy::prelude::*;
use bioscape::sim::summary::round;
use bioscape::WORLD_HALF;
use serde_json::{json, Value};

use super::super::config::{
    CAMERA_FOV_DEGREES, CAMERA_PITCH_MAX, CAMERA_PITCH_MIN, CAMERA_SCALE_MAX, CAMERA_SCALE_MIN,
};
use super::super::resources::{CameraFollow, OrbitCamera, SimWorld};
use super::super::visual::theme::VisualTheme;
use super::super::visual::ShowFood;
use super::args::{bool_or, f32_opt, str_opt, u64_opt};
use super::tools::{Ctx, Outcome, ViewAccess};

#[cfg(test)]
pub(super) const NAMES: &[&str] = &[
    "get_camera",
    "set_camera",
    "look_at_cell",
    "select_cell",
    "set_view",
];

pub(super) fn handle(name: &str, args: &Value, ctx: &mut Ctx) -> Option<Outcome> {
    Some(match name {
        "get_camera" => Ok(camera_value(ctx.view)).into(),
        "set_camera" => set_camera(args, ctx).into(),
        "look_at_cell" => look_at_cell(args, ctx).into(),
        "select_cell" => select_cell(args, ctx).into(),
        "set_view" => set_view(args, ctx).into(),
        _ => return None,
    })
}

fn camera_value(view: &ViewAccess) -> Value {
    let (orbit, follow) = (&view.orbit, &view.follow);
    let fov_deg = view.lens.iter().find_map(|lens| match lens {
        Projection::Perspective(p) => Some(round(p.fov.to_degrees() as f64)),
        _ => None,
    });
    json!({
        "target": [round(orbit.target.x as f64), round(orbit.target.y as f64), round(orbit.target.z as f64)],
        "yaw": round(orbit.yaw as f64),
        "pitch": round(orbit.pitch as f64),
        "scale": round(orbit.scale as f64),
        "distance": round(orbit.distance() as f64),
        "fov_deg": fov_deg,
        "follow": follow.0,
        "limits": {"scale": [CAMERA_SCALE_MIN, CAMERA_SCALE_MAX], "pitch": [CAMERA_PITCH_MIN, CAMERA_PITCH_MAX]},
    })
}

fn set_camera(args: &Value, ctx: &mut Ctx) -> Result<Value, String> {
    let orbit = &mut ctx.view.orbit;
    if let Some(scale) = f32_opt(args, "scale")? {
        orbit.scale = scale.clamp(CAMERA_SCALE_MIN, CAMERA_SCALE_MAX);
    }
    if let Some(yaw) = f32_opt(args, "yaw")? {
        orbit.yaw = yaw.rem_euclid(std::f32::consts::TAU);
    }
    if let Some(pitch) = f32_opt(args, "pitch")? {
        orbit.pitch = pitch.clamp(CAMERA_PITCH_MIN, CAMERA_PITCH_MAX);
    }
    if let Some(x) = f32_opt(args, "x")? {
        orbit.target.x = x;
    }
    if let Some(y) = f32_opt(args, "y")? {
        orbit.target.y = y;
    }
    if let Some(z) = f32_opt(args, "z")? {
        orbit.target.z = z.clamp(-WORLD_HALF[2], WORLD_HALF[2]);
    }
    if let Some(fov) = f32_opt(args, "fov_deg")? {
        let fov = fov.clamp(*CAMERA_FOV_DEGREES.start(), *CAMERA_FOV_DEGREES.end());
        for mut lens in ctx.view.lens.iter_mut() {
            if let Projection::Perspective(p) = &mut *lens {
                p.fov = fov.to_radians();
            }
        }
    }
    if ["x", "y", "z"].iter().any(|k| args.get(k).is_some()) {
        // Manual targeting ends any follow.
        ctx.view.follow.0 = None;
    }
    Ok(camera_value(ctx.view))
}

fn look_at_cell(args: &Value, ctx: &mut Ctx) -> Result<Value, String> {
    let Some(id) = u64_opt(args, "cell_id")? else {
        ctx.view.follow.0 = None;
        return Ok(camera_value(ctx.view));
    };
    let world = &ctx.sim.world.0;
    let idx = world
        .find_cell_idx_by_id(id)
        .ok_or_else(|| format!("cell {id} is not alive"))?;
    let p = world.cells[idx].position;
    let orbit = &mut ctx.view.orbit;
    orbit.target = Vec3::new(p[0], p[1], p[2]);
    if let Some(scale) = f32_opt(args, "scale")? {
        orbit.scale = scale.clamp(CAMERA_SCALE_MIN, CAMERA_SCALE_MAX);
    }
    ctx.view.follow.0 = bool_or(args, "follow", false)?.then_some(id);
    Ok(camera_value(ctx.view))
}

fn select_cell(args: &Value, ctx: &mut Ctx) -> Result<Value, String> {
    let Some(id) = u64_opt(args, "cell_id")? else {
        ctx.view.selected.clear();
        return Ok(json!({"selected": null}));
    };
    let world = &mut ctx.sim.world.0;
    let idx = world
        .find_cell_idx_by_id(id)
        .ok_or_else(|| format!("cell {id} is not alive"))?;
    world.sync_cell_brain_from_gpu(idx);
    let selected = &mut ctx.view.selected;
    selected.cell_id = Some(id);
    selected.snapshot = Some(world.cells[idx]);
    selected.deceased = false;
    Ok(json!({"selected": id, "note": "inspector window opened for the user"}))
}

fn set_view(args: &Value, ctx: &mut Ctx) -> Result<Value, String> {
    if let Some(theme) = str_opt(args, "theme")? {
        let parsed = VisualTheme::parse(theme)
            .ok_or_else(|| format!("`theme` must be dark|light, got {theme:?}"))?;
        ctx.view.theme.set_if_neq(parsed);
    }
    if let Some(on) = args.get("stats_overlay").filter(|v| !v.is_null()) {
        let on = on.as_bool().ok_or("`stats_overlay` must be a boolean")?;
        for mut node in ctx.view.stats_root.iter_mut() {
            node.display = if on { Display::Flex } else { Display::None };
        }
    }
    if let Some(on) = args.get("vibration_overlay").filter(|v| !v.is_null()) {
        ctx.view.vibration.0 = on
            .as_bool()
            .ok_or("`vibration_overlay` must be a boolean")?;
    }
    if let Some(on) = args.get("whiskers").filter(|v| !v.is_null()) {
        ctx.view.whiskers.0 = on.as_bool().ok_or("`whiskers` must be a boolean")?;
    }
    if let Some(on) = args.get("food").filter(|v| !v.is_null()) {
        let on = on.as_bool().ok_or("`food` must be a boolean")?;
        ctx.view.food.set_if_neq(ShowFood(on));
    }
    if let Some(on) = args.get("world_map").filter(|v| !v.is_null()) {
        let on = on.as_bool().ok_or("`world_map` must be a boolean")?;
        for mut vis in ctx.view.map_overlay.iter_mut() {
            *vis = if on {
                Visibility::Visible
            } else {
                Visibility::Hidden
            };
        }
    }
    let stats_on = ctx
        .view
        .stats_root
        .iter()
        .next()
        .map(|n| !matches!(n.display, Display::None));
    let map_on = ctx
        .view
        .map_overlay
        .iter()
        .next()
        .map(|v| *v != Visibility::Hidden);
    Ok(json!({
        "theme": ctx.view.theme.label(),
        "stats_overlay": stats_on,
        "vibration_overlay": ctx.view.vibration.0,
        "whiskers": ctx.view.whiskers.0,
        "food": ctx.view.food.0,
        "world_map": map_on,
    }))
}

/// Keeps the orbit target on the followed cell; stops when it dies.
pub(super) fn camera_follow(
    mut follow: ResMut<CameraFollow>,
    sim_world: Res<SimWorld>,
    mut orbit: ResMut<OrbitCamera>,
) {
    let Some(id) = follow.0 else {
        return;
    };
    match sim_world.0.find_cell_idx_by_id(id) {
        Some(idx) => {
            let p = sim_world.0.cells[idx].position;
            orbit.target = Vec3::new(p[0], p[1], p[2]);
        }
        None => follow.0 = None,
    }
}
