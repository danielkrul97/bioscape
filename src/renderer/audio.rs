//! The simulation plays its own dark ambient soundtrack (see `synth`).
//!
//! The camera is the listener: births and deaths in frame sound from their
//! side of the picture, the vibration field under the focus point is heard as
//! water noise, and the population as a whole sets the drone's chord, fullness
//! and tension. A cpal output thread renders it.
//!
//! Audio is renderer-only; the headless binary never builds this module.

mod synth;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use bevy::prelude::*;
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use rustc_hash::FxHashMap;

use bioscape::{VIBRATION_GRID_RES_Z, WORLD_HALF};

use super::config::CAMERA_FOV_RADIANS;
use super::diagnostics::sim_view_stale;
use super::resources::{OrbitCamera, SimWorld};
use synth::{Rig, Sieve, Synth};

/// `gradient_at` sampling step. Matches the existing brain-sensor stencil
/// (`crate::sensors`) so audio hears what the cells hear.
const GRAD_EPSILON: f32 = 1.0;

/// Brain inputs feed `tanh(amp * 10)` / `tanh(grad * 1000)`. We reuse those
/// gains so audible loudness tracks the same "what the cell would feel" curve.
const AMP_GAIN: f32 = 10.0;
const GRAD_GAIN: f32 = 1000.0;

const SMOOTH_TAU_SEC: f32 = 0.08;

const DEFAULT_VOLUME: f32 = 4.0;

const BIRTHS_PER_SEC_MAX: f32 = 1.8;
const DEATHS_PER_SEC_MAX: f32 = 0.9;

/// Heights of the visible slice of the world that count as a close-up and as a full view.
const CLOSE_UP_HEIGHT: f32 = 110.0;
const FULL_VIEW_HEIGHT: f32 = 640.0;

#[derive(Resource)]
pub(super) struct VibrationAudio {
    pub(super) enabled: Arc<AtomicBool>,
    pub(super) ui_volume: Arc<atomic_float::AtomicF32>,
    smoothed_amp: f32,
    smoothed_grad_mag: f32,
    smoothed_pan: f32,
}

/// Present only while an output stream is open.
#[derive(Resource)]
struct Instrument(Synth);

impl Default for VibrationAudio {
    fn default() -> Self {
        Self {
            enabled: Arc::new(AtomicBool::new(true)),
            ui_volume: Arc::new(atomic_float::AtomicF32::new(DEFAULT_VOLUME)),
            smoothed_amp: 0.0,
            smoothed_grad_mag: 0.0,
            smoothed_pan: 0.0,
        }
    }
}

/// `cpal::Stream` is `!Send` on some backends; keep it as a NonSend resource
/// so it lives on the main thread alongside winit.
#[allow(dead_code)]
struct AudioStream(cpal::Stream);

pub(super) struct BioscapeAudioPlugin;

impl Plugin for BioscapeAudioPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<VibrationAudio>()
            .add_systems(Startup, init_audio_stream)
            .add_systems(
                Update,
                (
                    (sample_vibration_at_camera, play_life.run_if(sim_view_stale))
                        .run_if(resource_exists::<Instrument>),
                    toggle_audio_input,
                ),
            );
    }
}

fn init_audio_stream(world: &mut World) {
    match build_stream(world.resource::<VibrationAudio>()) {
        Ok((stream, synth, info)) => {
            if let Err(e) = stream.play() {
                warn!("audio: stream.play() failed: {e}");
                return;
            }
            world.insert_non_send(AudioStream(stream));
            world.insert_resource(Instrument(synth));
            info!(
                "audio: stream up — device={:?} sample_rate={} channels={} format={:?}",
                info.device_name, info.sample_rate, info.channels, info.format
            );
        }
        Err(e) => warn!("audio: init failed ({e}); GUI will run silent"),
    }
}

struct StreamInfo {
    device_name: String,
    sample_rate: u32,
    channels: u16,
    format: cpal::SampleFormat,
}

fn build_stream(audio: &VibrationAudio) -> Result<(cpal::Stream, Synth, StreamInfo), String> {
    let host = cpal::default_host();
    let device = host
        .default_output_device()
        .ok_or_else(|| "no default output device".to_string())?;
    let device_name = device
        .description()
        .map(|d| d.name().to_string())
        .unwrap_or_else(|_| "<unnamed>".into());
    let supported = device
        .default_output_config()
        .map_err(|e| format!("default_output_config: {e}"))?;
    let sample_rate_u32 = supported.sample_rate();
    let channels_u16 = supported.channels();
    let sample_rate = sample_rate_u32 as f64;
    let channels = channels_u16 as usize;
    let sample_format = supported.sample_format();
    let stream_config: cpal::StreamConfig = supported.into();
    let stream_info = StreamInfo {
        device_name,
        sample_rate: sample_rate_u32,
        channels: channels_u16,
        format: sample_format,
    };

    let enabled = audio.enabled.clone();
    let ui_volume = audio.ui_volume.clone();
    let (synth, mut rig): (Synth, Rig) = synth::build(sample_rate);

    let err_fn = |err| eprintln!("audio stream error: {err}");

    let mut render = move |buf: &mut [f32]| {
        let on = enabled.load(Ordering::Relaxed);
        let vol = ui_volume.load(Ordering::Relaxed) / DEFAULT_VOLUME;
        for frame in buf.chunks_mut(channels) {
            let [l, r] = rig.frame();
            // tanh soft clip after volume so users can crank ui_volume >> 1
            // without the output blowing past full-scale into hard clipping.
            let (l, r) = if on {
                ((l * vol).tanh(), (r * vol).tanh())
            } else {
                (0.0, 0.0)
            };
            if channels == 1 {
                frame[0] = 0.5 * (l + r);
            } else {
                frame[0] = l;
                frame[1] = r;
                for s in &mut frame[2..] {
                    *s = 0.0;
                }
            }
        }
    };

    match sample_format {
        cpal::SampleFormat::F32 => device
            .build_output_stream(
                stream_config,
                move |data: &mut [f32], _| render(data),
                err_fn,
                None,
            )
            .map(|s| (s, synth, stream_info))
            .map_err(|e| format!("build_output_stream(f32): {e}")),
        other => Err(format!("unsupported sample format: {other:?}")),
    }
}

fn sample_vibration_at_camera(
    mut audio: ResMut<VibrationAudio>,
    instrument: Res<Instrument>,
    sim_world: Res<SimWorld>,
    time: Res<Time>,
    orbit: Res<OrbitCamera>,
    camera: Query<&Transform, With<Camera3d>>,
) {
    let Ok(cam_xf) = camera.single() else {
        return;
    };
    // Read the CPU shadow of the GPU vibration field (refreshed at ~10 Hz by
    // `gizmos::sync_vibration_shadow`).
    // Listen under the orbit focus, at the depth where it is loudest: the eye
    // is far outside the grid's thin z-slab, and cells crowd into a few layers.
    let field = &sim_world.0.vibration;
    let layer = 2.0 * WORLD_HALF[2] / VIBRATION_GRID_RES_Z as f32;
    let pos = (0..VIBRATION_GRID_RES_Z)
        .map(|i| [orbit.target.x, orbit.target.y, (i as f32 + 0.5) * layer - WORLD_HALF[2]])
        .max_by(|a, b| field.sample(*a).total_cmp(&field.sample(*b)))
        .unwrap_or([orbit.target.x, orbit.target.y, 0.0]);

    let amp_raw = field.sample(pos).max(0.0);
    let grad = field.gradient_at(pos, GRAD_EPSILON);
    let grad_vec = Vec3::new(grad[0], grad[1], grad[2]);
    let grad_mag = grad_vec.length();

    // Project gradient onto the camera's right vector so "louder on the left"
    // maps to stereo left regardless of camera yaw.
    let cam_right = cam_xf.right();
    let pan_axis = grad_vec.dot(*cam_right);

    let dt = time.delta_secs().max(1e-4);
    let alpha = 1.0 - (-dt / SMOOTH_TAU_SEC).exp();
    audio.smoothed_amp += alpha * (amp_raw - audio.smoothed_amp);
    audio.smoothed_grad_mag += alpha * (grad_mag - audio.smoothed_grad_mag);
    audio.smoothed_pan += alpha * (pan_axis - audio.smoothed_pan);

    instrument.0.set_vibration(
        (audio.smoothed_amp * AMP_GAIN).tanh(),
        (audio.smoothed_grad_mag * GRAD_GAIN).tanh(),
        (audio.smoothed_pan * GRAD_GAIN).clamp(-1.0, 1.0),
    );
}

struct Listener {
    known: FxHashMap<u64, (Vec3, u8)>,
    births: Sieve,
    deaths: Sieve,
    generation: u64,
    heard_at: f32,
}

impl Default for Listener {
    fn default() -> Self {
        Self {
            known: FxHashMap::default(),
            births: Sieve::new(BIRTHS_PER_SEC_MAX),
            deaths: Sieve::new(DEATHS_PER_SEC_MAX),
            generation: 0,
            heard_at: 0.0,
        }
    }
}

fn play_life(
    mut instrument: ResMut<Instrument>,
    sim_world: Res<SimWorld>,
    time: Res<Time>,
    orbit: Res<OrbitCamera>,
    camera: Query<(&Camera, &GlobalTransform, &Projection), With<Camera3d>>,
    mut listener: Local<Listener>,
) {
    let Ok((camera, eye, projection)) = camera.single() else {
        return;
    };
    let synth = &mut instrument.0;
    let Listener { known, births, deaths, generation, heard_at } = &mut *listener;
    let dt = time.elapsed_secs() - *heard_at;
    *heard_at = time.elapsed_secs();

    let world = &sim_world.0;
    let mean_energy = world.cells.iter().map(|c| c.energy).sum::<f32>() / world.cells.len().max(1) as f32;
    let fov = match projection {
        Projection::Perspective(p) => p.fov,
        _ => CAMERA_FOV_RADIANS,
    };
    let view_height = 2.0 * orbit.distance() * (fov / 2.0).tan();
    let closeness = (FULL_VIEW_HEIGHT - view_height) / (FULL_VIEW_HEIGHT - CLOSE_UP_HEIGHT);
    synth.set_scene(world.clock.generation, world.cells.len(), mean_energy, closeness);
    if *generation != world.clock.generation {
        *generation = world.clock.generation;
        synth.heartbeat(mean_energy);
    }

    let alive: FxHashMap<u64, (Vec3, u8)> = world
        .cells
        .iter()
        .map(|c| (c.cell_id, (Vec3::from(c.position), c.genome.adhesion_type)))
        .collect();
    let survivors = known.keys().filter(|id| alive.contains_key(id)).count();
    // A restart or a loaded checkpoint swaps the population; that is no massacre.
    if survivors * 2 > known.len() {
        // (cell id, color, side of the picture, gain) of those in frame.
        let in_frame = |(id, (pos, color)): (&u64, &(Vec3, u8))| {
            let ndc = camera.world_to_ndc(eye, *pos)?;
            let gain = (orbit.distance() / eye.translation().distance(*pos)).clamp(0.4, 1.2);
            (ndc.x.abs() < 1.0 && ndc.y.abs() < 1.0 && ndc.z > 0.0).then_some((*id, *color, 0.8 * ndc.x, gain))
        };
        let born: Vec<_> = alive.iter().filter(|(id, _)| !known.contains_key(id)).filter_map(in_frame).collect();
        let died: Vec<_> = known.iter().filter(|(id, _)| !alive.contains_key(id)).filter_map(in_frame).collect();
        let share = births.share(born.len(), dt);
        for (_, color, side, gain) in born.into_iter().filter(|b| Sieve::passes(share, b.0)) {
            synth.birth(color, side, gain);
        }
        let share = deaths.share(died.len(), dt);
        for (_, color, side, gain) in died.into_iter().filter(|d| Sieve::passes(share, d.0)) {
            synth.death(color, side, gain);
        }
    }
    *known = alive;
}

fn toggle_audio_input(keys: Res<ButtonInput<KeyCode>>, audio: Res<VibrationAudio>) {
    if keys.just_pressed(KeyCode::F8) {
        let now = audio.enabled.load(Ordering::Relaxed);
        audio.enabled.store(!now, Ordering::Relaxed);
        info!("audio: enabled = {}", !now);
    }
    let bump = if keys.just_pressed(KeyCode::F9) {
        -1.0
    } else if keys.just_pressed(KeyCode::F10) {
        1.0
    } else {
        0.0
    };
    if bump != 0.0 {
        let cur = audio.ui_volume.load(Ordering::Relaxed);
        let next = (cur + bump).clamp(0.0, 20.0);
        audio.ui_volume.store(next, Ordering::Relaxed);
        info!("audio: ui_volume = {next:.2}");
    }
}

mod atomic_float {
    use std::sync::atomic::{AtomicU32, Ordering};

    pub struct AtomicF32(AtomicU32);

    impl AtomicF32 {
        pub fn new(v: f32) -> Self {
            Self(AtomicU32::new(v.to_bits()))
        }
        pub fn load(&self, order: Ordering) -> f32 {
            f32::from_bits(self.0.load(order))
        }
        pub fn store(&self, v: f32, order: Ordering) {
            self.0.store(v.to_bits(), order);
        }
    }
}
