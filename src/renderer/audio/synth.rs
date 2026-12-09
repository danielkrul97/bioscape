//! Dark ambient instrument played by the simulation: a drone, glassy birth
//! tones, falling death tones, a generation heartbeat and the vibration noise,
//! all in one hall. No Bevy types, so it can be rendered offline.

use fundsp::prelude32::*;
use fundsp::realseq::SequencerBackend;

/// D Phrygian in semitones, one degree per adhesion type: each cell color has
/// its own note, and any random overlap stays in tune.
const SCALE: [i32; 8] = [0, 1, 3, 5, 7, 8, 10, 12];
const ROOT_HZ: f32 = 73.416;

/// Upper drone voices over the D pedal, all within `SCALE`.
const CHORDS: [[i32; 3]; 6] = [[7, 12, 13], [8, 12, 15], [5, 8, 13], [7, 10, 13], [3, 10, 12], [8, 13, 19]];
const GENERATIONS_PER_CHORD: u64 = 8;

const CUTOFF_BASE_HZ: f32 = 120.0;
const CUTOFF_RANGE_HZ: f32 = 4000.0;

fn pitch(semitones: i32) -> f32 {
    ROOT_HZ * 2f32.powf(semitones as f32 / 12.0)
}

fn note(adhesion_type: u8) -> i32 {
    SCALE[adhesion_type as usize % SCALE.len()]
}

/// Control side; lives on the main thread.
pub struct Synth {
    notes: Sequencer,
    voices: [Shared; 3],
    fullness: Shared,
    tension: Shared,
    closeness: Shared,
    noise: [Shared; 3],
}

/// Audio side; `frame` is called once per sample on the output thread.
pub struct Rig {
    bed: Box<dyn AudioUnit>,
    notes: SequencerBackend,
    hall: Box<dyn AudioUnit>,
    closeness: Box<dyn AudioUnit>,
    rumble_cut: Box<dyn AudioUnit>,
}

pub fn build(sample_rate: f64) -> (Synth, Rig) {
    let mut notes = Sequencer::new(0, 2, ReplayMode::None);
    notes.set_sample_rate(sample_rate);
    let mut synth = Synth {
        voices: CHORDS[0].map(|s| shared(pitch(s))),
        fullness: shared(0.0),
        tension: shared(0.0),
        closeness: shared(0.5),
        noise: [shared(0.0), shared(CUTOFF_BASE_HZ), shared(0.0)],
        notes,
    };
    let mut rig = Rig {
        bed: Box::new((strings(&synth, 1.0) | strings(&synth, -1.0)) + (pedal(&synth) >> split::<U2>()) + water(&synth)),
        notes: synth.notes.backend(),
        hall: Box::new(reverb_stereo(30.0, 8.0, 0.55)),
        closeness: Box::new(var(&synth.closeness) >> follow(0.6)),
        rumble_cut: Box::new(highpass_hz(38.0, 0.7) | highpass_hz(38.0, 0.7)),
    };
    for unit in [&mut rig.bed, &mut rig.hall, &mut rig.closeness, &mut rig.rumble_cut] {
        unit.set_sample_rate(sample_rate);
        unit.allocate();
    }
    (synth, rig)
}

/// Incommensurate periods: the swell never settles into a rhythm.
fn breath(t: f32) -> f32 {
    0.62 + 0.24 * sin_hz(0.039, t) + 0.14 * sin_hz(0.0171, t + 20.0)
}

/// Mono on purpose: a wide bass would cancel on phone speakers.
fn pedal(s: &Synth) -> An<impl AudioNode<Inputs = U0, Outputs = U1>> {
    let cutoff = (var(&s.tension) >> follow(2.0)) * 300.0 + 240.0;
    ((saw_hz(ROOT_HZ) + 0.5 * sine_hz(ROOT_HZ) | cutoff | constant(0.9)) >> lowpass()) * lfo(breath) * 0.075
}

/// One channel of the chord; opposite `side` detuning makes it wide.
fn strings(s: &Synth, side: f32) -> An<impl AudioNode<Inputs = U0, Outputs = U1>> {
    let detune = 1.0 + 0.0022 * side;
    let string = |f: &Shared, speed: f32| {
        let swell = lfo(move |t: f32| 0.65 + 0.35 * sin_hz(speed, t + 7.0 * side));
        ((var(f) >> follow(2.5)) * detune >> (saw() & (mul(1.0031) >> saw()))) * swell
    };
    let upper = (string(&s.voices[0], 0.043) + string(&s.voices[1], 0.031) + string(&s.voices[2], 0.057))
        * (var(&s.fullness) >> follow(3.0));
    let sweep = lfo(move |t: f32| 1.0 + 0.45 * sin_hz(0.027, t + 5.0 * side));
    let cutoff = ((var(&s.tension) >> follow(2.0)) * 520.0 + 260.0) * sweep;
    let body = (upper | cutoff | constant(1.1)) >> lowpass();
    // A semitone rub high above the chord: barely there when the cells are fed.
    let whine = (sine_hz(pitch(36) * detune) + sine_hz(pitch(37) / detune) + 0.5 * sine_hz(pitch(43) * detune))
        * lfo(move |t: f32| 0.5 + 0.5 * sin_hz(0.071, t + 3.0 * side))
        * (var(&s.tension) >> follow(2.0) >> map(|x: &Frame<f32, U1>| x[0] * x[0]));
    body * lfo(breath) * 0.11 + whine * 0.012
}

fn water(s: &Synth) -> An<impl AudioNode<Inputs = U0, Outputs = U2>> {
    let [amp, cutoff, side] = &s.noise;
    let filtered = (pink() | var(cutoff) | constant(0.7)) >> lowpass();
    (filtered * var(amp) * 0.5 | var(side)) >> panner()
}

impl Synth {
    /// `closeness` is 1 in a close-up and 0 in a view of the whole world.
    pub fn set_scene(&self, generation: u64, cells: usize, mean_energy: f32, closeness: f32) {
        let chord = CHORDS[(generation / GENERATIONS_PER_CHORD) as usize % CHORDS.len()];
        for (voice, semitones) in self.voices.iter().zip(chord) {
            voice.set(pitch(semitones));
        }
        let cells = cells as f32;
        self.fullness.set(cells / (cells + 300.0));
        self.tension.set(hunger(mean_energy));
        self.closeness.set(closeness.clamp(0.0, 1.0));
    }

    /// All in the units a cell's brain gets: `amp`, `edge` 0…1, `side` -1…1.
    pub fn set_vibration(&self, amp: f32, edge: f32, side: f32) {
        self.noise[0].set(amp);
        self.noise[1].set(CUTOFF_BASE_HZ + CUTOFF_RANGE_HZ * edge);
        self.noise[2].set(side);
    }

    pub fn birth(&mut self, adhesion_type: u8, side: f32, gain: f32) {
        let f = pitch(note(adhesion_type) + 24);
        let shimmer = sine_hz(f * 2.76) * lfo(move |t: f32| 1.6 * f * exp(-3.5 * t));
        let glass = ((shimmer + f) >> sine()) * 0.7 + sine_hz(f * 1.004) * 0.4;
        let tone = glass * lfo(move |t: f32| 0.15 * gain * (t / 0.02).min(1.0) * exp(-1.3 * t));
        self.play(4.5, Box::new(tone >> pan(side.clamp(-1.0, 1.0))));
    }

    /// Sinks by an octave, so it starts and ends on a note of the scale.
    pub fn death(&mut self, adhesion_type: u8, side: f32, gain: f32) {
        let f = pitch(note(adhesion_type) + 12);
        let sinking = lfo(move |t: f32| f * 2f32.powf(-smooth3((t / 2.6).min(1.0))));
        let voice = sinking >> (saw() & (mul(1.008) >> saw()));
        let breath = pink() * 0.5;
        let closing = lfo(|t: f32| 180.0 + 1300.0 * exp(-1.4 * t));
        let tone = ((voice + breath | closing | constant(1.6)) >> lowpass())
            * lfo(move |t: f32| 0.16 * gain * (t / 0.12).min(1.0) * exp(-0.9 * t));
        self.play(4.5, Box::new(tone >> pan(side.clamp(-1.0, 1.0))));
    }

    /// Two muffled beats, heavier when the population starves.
    pub fn heartbeat(&mut self, mean_energy: f32) {
        let level = 0.22 + 0.26 * hunger(mean_energy);
        for (delay, gain) in [(0.0, level), (0.42, 0.6 * level)] {
            let drum = lfo(|t: f32| 46.0 + 60.0 * exp(-14.0 * t)) >> sine();
            // The knock is all a phone speaker can play of it.
            let knock = (pink() >> lowpass_hz(650.0, 0.8)) * lfo(|t: f32| 2.2 * exp(-16.0 * t));
            let hit = (drum + knock) * lfo(move |t: f32| gain * (t / 0.008).min(1.0) * exp(-4.5 * t));
            self.notes.push_relative(delay, delay + 1.5, Fade::Smooth, 0.004, 0.4, Box::new(hit >> pan(0.0)));
        }
    }

    fn play(&mut self, seconds: f64, tone: Box<dyn AudioUnit>) {
        self.notes.push_relative(0.0, seconds, Fade::Smooth, 0.004, 1.0, tone);
    }
}

fn hunger(mean_energy: f32) -> f32 {
    ((80.0 - mean_energy) / 60.0).clamp(0.0, 1.0)
}

impl Rig {
    pub fn frame(&mut self) -> [f32; 2] {
        let (mut bed, mut notes, mut near, mut hall) = ([0.0; 2], [0.0; 2], [0.0; 1], [0.0; 2]);
        self.bed.tick(&[], &mut bed);
        self.notes.tick(&[], &mut notes);
        self.closeness.tick(&[], &mut near);
        let (dry, send) = (0.35 + 0.65 * near[0], 1.1 - 0.6 * near[0]);
        self.hall.tick(&[0, 1].map(|c| 0.3 * bed[c] + send * notes[c]), &mut hall);
        let mut out = [0.0; 2];
        self.rumble_cut.tick(&[0, 1].map(|c| bed[c] + dry * notes[c] + hall[c]), &mut out);
        out
    }
}

/// Thins events out to a note rate that rises with activity but never above `max_per_sec`.
pub struct Sieve {
    max_per_sec: f32,
    per_sec: f32,
}

impl Sieve {
    const HALF_RATE: f32 = 8.0;

    pub fn new(max_per_sec: f32) -> Self {
        Self { max_per_sec, per_sec: 0.0 }
    }

    /// Share of `events`, seen over the last `dt` seconds, that should sound.
    pub fn share(&mut self, events: usize, dt: f32) -> f32 {
        let dt = dt.max(1e-3);
        self.per_sec += (events as f32 / dt - self.per_sec) * (1.0 - (-dt / 2.0).exp());
        self.max_per_sec / (self.per_sec + Self::HALF_RATE)
    }

    /// Stable pseudo-random verdict per cell.
    pub fn passes(share: f32, cell_id: u64) -> bool {
        (cell_id.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) as f32 / (1u64 << 24) as f32 <= share
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn busy_scene_stays_finite_and_below_full_scale() {
        let (mut synth, mut rig) = build(48_000.0);
        synth.set_vibration(1.0, 1.0, 0.3);
        let (mut peak, mut sum) = (0f32, 0f64);
        for i in 0..48_000 * 12 {
            if i % 16_000 == 0 {
                synth.set_scene(i as u64 / 16_000, 3500, 10.0, 1.0);
                synth.birth((i / 16_000) as u8, -0.5, 1.3);
                synth.death((i / 16_000) as u8, 0.5, 1.3);
            }
            if i % 96_000 == 0 {
                synth.heartbeat(10.0);
            }
            for x in rig.frame() {
                assert!(x.is_finite());
                peak = peak.max(x.abs());
                sum += (x * x) as f64;
            }
        }
        assert!(peak < 1.5, "peak {peak}");
        assert!(sum > 0.0);
    }

    #[test]
    fn sieve_follows_activity_and_saturates() {
        let rate = |per_sec: usize| {
            let mut sieve = Sieve::new(1.5);
            let mut heard = 0;
            for frame in 0..3000u64 {
                let events = per_sec / 30;
                let share = sieve.share(events, 1.0 / 30.0);
                heard += (0..events as u64).filter(|i| Sieve::passes(share, frame * 97 + i)).count();
            }
            heard as f32 / 100.0
        };
        let (calm, busy) = (rate(30), rate(900));
        assert!(calm > 0.8 && calm < busy, "{calm} {busy}");
        assert!(busy < 1.8, "{busy}");
    }

    #[test]
    fn chords_stay_in_scale() {
        for s in CHORDS.iter().flatten() {
            assert!(SCALE.contains(&(s % 12)), "{s}");
        }
    }
}
