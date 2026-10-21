use bevy::input::mouse::{MouseMotion, MouseScrollUnit, MouseWheel};
use bevy::pbr::{DistanceFog, FogFalloff};
use bevy::prelude::*;

use super::config::*;
use super::godmode::GodMode;
use super::resources::OrbitCamera;

/// Mouse drag rotates the camera around `target` (orbit) OR pans `target`:
/// left = orbit, middle = pan. Horizontal orbit delta → yaw, vertical →
/// pitch. Pan is "cursor pulls world" (drag right ⇒ target left).
pub(super) fn camera_orbit_input(
    buttons: Res<ButtonInput<MouseButton>>,
    mut motion: MessageReader<MouseMotion>,
    mut orbit: ResMut<OrbitCamera>,
    god: Res<GodMode>,
) {
    // Right button is an orbit alias for Blender/CAD-style users; left stays
    // primary. God-mode click detect / open menu suppresses RMB-as-orbit so a
    // click doesn't steal camera rotation.
    let suppress_rmb = god.orbit_suppressed();
    let orbit_active = buttons.pressed(MouseButton::Left)
        || (!suppress_rmb && buttons.pressed(MouseButton::Right));
    let pan_active = buttons.pressed(MouseButton::Middle);
    if !orbit_active && !pan_active {
        // Drop accumulated motion when not actively dragging — otherwise the
        // deltas pile up and the camera jumps on the next press.
        motion.clear();
        return;
    }
    let mut delta = Vec2::ZERO;
    for ev in motion.read() {
        delta += ev.delta;
    }
    if delta == Vec2::ZERO {
        return;
    }
    if orbit_active {
        orbit.yaw = (orbit.yaw + delta.x * ORBIT_SENSITIVITY).rem_euclid(std::f32::consts::TAU);
        orbit.pitch =
            (orbit.pitch + delta.y * ORBIT_SENSITIVITY).clamp(CAMERA_PITCH_MIN, CAMERA_PITCH_MAX);
    } else if pan_active {
        // Pan target against the drag direction in the xy plane of the camera
        // frame. Screen y grows downward, so invert (y- = forward+).
        let cos_y = orbit.yaw.cos();
        let sin_y = orbit.yaw.sin();
        let forward_xy = Vec2::new(sin_y, cos_y);
        let right_xy = Vec2::new(cos_y, -sin_y);
        // Pan speed ∝ zoom scale so drag distance matches the visible world.
        let speed = orbit.scale;
        let world_xy = -right_xy * delta.x * speed + forward_xy * delta.y * speed;
        orbit.target.x += world_xy.x;
        orbit.target.y += world_xy.y;
    }
}

/// Mouse wheel zoom adjusts the distance scale. Scroll up = zoom in. The
/// clamp keeps the world edge reachable and the near plane out of the cells.
pub(super) fn camera_zoom_input(
    mut wheel: MessageReader<MouseWheel>,
    mut orbit: ResMut<OrbitCamera>,
) {
    let mut scroll = 0.0_f32;
    for ev in wheel.read() {
        scroll += match ev.unit {
            MouseScrollUnit::Line => ev.y,
            MouseScrollUnit::Pixel => ev.y / 50.0,
        };
    }
    if scroll == 0.0 {
        return;
    }
    let factor = (-scroll * CAMERA_ZOOM_STEP).exp();
    orbit.scale = (orbit.scale * factor).clamp(CAMERA_SCALE_MIN, CAMERA_SCALE_MAX);
}

/// WASD / arrows pan `OrbitCamera.target` in the xy plane of the camera
/// frame (W = into the scene, A = left). Speed ∝ zoom scale so the feel is
/// consistent across zoom levels.
pub(super) fn camera_pan_input(
    keys: Res<ButtonInput<KeyCode>>,
    time: Res<Time>,
    mut orbit: ResMut<OrbitCamera>,
) {
    let mut delta = Vec2::ZERO;
    if keys.pressed(KeyCode::ArrowLeft) || keys.pressed(KeyCode::KeyA) {
        delta.x -= 1.0;
    }
    if keys.pressed(KeyCode::ArrowRight) || keys.pressed(KeyCode::KeyD) {
        delta.x += 1.0;
    }
    if keys.pressed(KeyCode::KeyS) {
        delta.y -= 1.0;
    }
    if keys.pressed(KeyCode::KeyW) {
        delta.y += 1.0;
    }
    if delta == Vec2::ZERO {
        return;
    }
    // 800 world units/s at scale 1.0 ≈ 3 s to cross the screen width.
    let speed = orbit.scale * 800.0 * time.delta_secs();
    let cos_y = orbit.yaw.cos();
    let sin_y = orbit.yaw.sin();
    let forward_xy = Vec2::new(sin_y, cos_y);
    let right_xy = Vec2::new(cos_y, -sin_y);
    let world_xy = forward_xy * delta.y + right_xy * delta.x;
    orbit.target.x += world_xy.x * speed;
    orbit.target.y += world_xy.y * speed;
}

/// Linear fog band behind the orbit target for the current zoom distance.
pub(super) fn fog_falloff_for_distance(distance: f32) -> FogFalloff {
    FogFalloff::Linear {
        start: distance + FOG_START_BEHIND_TARGET,
        end: distance + FOG_END_BEHIND_TARGET,
    }
}

/// Applies OrbitCamera state to the Camera3d transform and keeps the fog
/// band tied to the camera distance. Runs every frame after the input
/// systems, so input changes show up in the same frame.
pub(super) fn update_orbit_camera_transform(
    orbit: Res<OrbitCamera>,
    camera: Single<(&mut Transform, &mut DistanceFog), With<Camera3d>>,
) {
    let (mut transform, mut fog) = camera.into_inner();
    *transform = orbit.transform();
    fog.falloff = fog_falloff_for_distance(orbit.distance());
}
