// Darkfield-microscope look for every sim visual: membranes, organelles,
// bristles, flagella, bond bridges, food, lysis bursts and the
// sediment floor all share this one ExtendedMaterial. The per-instance
// `MeshTag` (see `renderer/visual/tag.rs`, same bit layout) selects the kind
// and carries the genome / state fractions, so one material batches
// everything. The design reference is `docs/design/bunky-v3.html`.
//
// Dark theme: pigment tables are sRGB and get linearized here; colors are
// emitted light (premultiplied) and converted to the straight alpha the
// Blend pipeline expects only at the very end, after fog.

import bevy_pbr::render::{
    pbr_fragment::pbr_input_from_standard_material,
    pbr_functions::{alpha_discard, main_pass_post_lighting_processing},
    forward_io::{Vertex, VertexOutput, FragmentOutput, decompress_vertex},
    mesh_bindings::mesh,
    mesh_functions,
    mesh_view_bindings::{globals, view},
    view_transformations::position_world_to_clip,
};

// Must equal `bioscape::CELL_RADIUS` (the unit cell mesh radius).
const CELL_RADIUS: f32 = 5.0;
// Must equal `bioscape::WORLD_HALF` xy; the floor fades to plain sediment
// past the world edge so the boundary dissolves into the fog.
const WORLD_HALF_X: f32 = 960.0;
const WORLD_HALF_Y: f32 = 540.0;
const FLOOR_EDGE_FADE: f32 = 120.0;

const KIND_MEMBRANE: u32 = 0u;
const KIND_NUCLEUS: u32 = 1u;
const KIND_STIGMA: u32 = 2u;
const KIND_BRISTLE: u32 = 3u;
const KIND_BRIDGE: u32 = 4u;
const KIND_FOOD_PLANT: u32 = 5u;
const KIND_FOOD_CARRION: u32 = 6u;
const KIND_FLOOR: u32 = 8u;
const KIND_VACUOLE: u32 = 9u;
const KIND_FLAGELLUM: u32 = 10u;
const KIND_BURST: u32 = 11u;

// Fixed world-space studio lights: key from upper left, cool fill, and a
// back light that makes the darkfield rim.
const KEY_DIR: vec3<f32> = vec3<f32>(-0.43554, 0.53233, 0.72590);
const FILL_DIR: vec3<f32> = vec3<f32>(0.81789, -0.23368, 0.52579);
const BACK_DIR: vec3<f32> = vec3<f32>(0.25190, -0.75569, -0.60455);

const MEMBRANE_WOBBLE: f32 = 0.03;
const BRISTLE_BEND_MIN: f32 = 1.5;
const BRISTLE_BEND_MAX: f32 = 6.0;
const BRISTLE_SWAY: f32 = 1.5;
// Flagellum wave, in units of its own length.
const FLAGELLUM_AMP_MIN: f32 = 0.05;
const FLAGELLUM_AMP_GAIN: f32 = 0.09;
const FLAGELLUM_BEAT_MIN: f32 = 5.0;
const FLAGELLUM_BEAT_GAIN: f32 = 12.0;
// Lysis burst: how far fragments fly, in cell radii.
const BURST_REACH: f32 = 1.1;

// Linear colors (dark theme).
const SELFISH: vec3<f32> = vec3<f32>(0.25, 0.55, 1.0);
const ALTRUIST: vec3<f32> = vec3<f32>(1.0, 0.58, 0.2);
const EYESPOT: vec3<f32> = vec3<f32>(1.0, 0.26, 0.07);
const CHITIN: vec3<f32> = vec3<f32>(0.30, 0.15, 0.05);
const CHITIN_EDGE: vec3<f32> = vec3<f32>(1.0, 0.62, 0.25);
const VENOM: vec3<f32> = vec3<f32>(1.0, 0.3, 0.07);
const LIPID: vec3<f32> = vec3<f32>(1.0, 0.8, 0.4);
const SILICA: vec3<f32> = vec3<f32>(0.78, 0.9, 1.0);
const CHLOROPLAST: vec3<f32> = vec3<f32>(0.75, 0.78, 0.18);
const BACTERIA: vec3<f32> = vec3<f32>(0.2, 1.0, 0.85);
const VACUOLE_COLOR: vec3<f32> = vec3<f32>(0.7, 0.9, 1.0);
// Sediment: barren to rich, caustic web, rare glints.
const FLOOR_DARK: vec3<f32> = vec3<f32>(0.0006, 0.0012, 0.003);
const FLOOR_LIGHT: vec3<f32> = vec3<f32>(0.004, 0.011, 0.024);
const FLOOR_CAUSTIC: vec3<f32> = vec3<f32>(0.004, 0.016, 0.022);
const FLOOR_SPECK: vec3<f32> = vec3<f32>(0.03, 0.04, 0.05);

// Pigment families keyed by adhesion_type, as sRGB (mirrored in
// `renderer/visual/pigment.rs`).
fn pigment_base(i: u32) -> vec3<f32> {
    var t = array<vec3<f32>, 8>(
        vec3<f32>(0.6588, 0.8627, 1.0), // hyalin
        vec3<f32>(0.4941, 0.8510, 0.3412), // chlorofyl
        vec3<f32>(1.0, 0.7216, 0.2392), // karotenoid
        vec3<f32>(1.0, 0.4549, 0.6745), // fykoerytrin
        vec3<f32>(0.6902, 0.5176, 0.3843), // melanin
        vec3<f32>(0.2706, 0.8392, 0.9098), // hemocyanin
        vec3<f32>(0.6314, 0.5176, 1.0), // antokyan
        vec3<f32>(1.0, 0.4941, 0.3333), // cytochrom
    );
    return t[i & 7u];
}

fn pigment_nucleus(i: u32) -> vec3<f32> {
    var t = array<vec3<f32>, 8>(
        vec3<f32>(0.2902, 0.5255, 0.7216),
        vec3<f32>(0.1804, 0.4314, 0.1412),
        vec3<f32>(0.6118, 0.3608, 0.0706),
        vec3<f32>(0.5569, 0.1529, 0.3373),
        vec3<f32>(0.2392, 0.1686, 0.1216),
        vec3<f32>(0.0784, 0.3569, 0.4549),
        vec3<f32>(0.2784, 0.1961, 0.6196),
        vec3<f32>(0.4902, 0.1490, 0.0863),
    );
    return t[i & 7u];
}

fn pigment_rim(i: u32) -> vec3<f32> {
    var t = array<vec3<f32>, 8>(
        vec3<f32>(0.9176, 0.9725, 1.0),
        vec3<f32>(0.8941, 1.0, 0.8235),
        vec3<f32>(1.0, 0.9451, 0.7882),
        vec3<f32>(1.0, 0.8824, 0.9373),
        vec3<f32>(0.9529, 0.8784, 0.8000),
        vec3<f32>(0.8510, 0.9882, 1.0),
        vec3<f32>(0.9373, 0.9020, 1.0),
        vec3<f32>(1.0, 0.8902, 0.8431),
    );
    return t[i & 7u];
}

// Bioluminescence: what energy makes the cell glow with.
fn pigment_glow(i: u32) -> vec3<f32> {
    var t = array<vec3<f32>, 8>(
        vec3<f32>(0.4980, 0.8157, 1.0),
        vec3<f32>(0.6510, 1.0, 0.4314),
        vec3<f32>(1.0, 0.6902, 0.1882),
        vec3<f32>(1.0, 0.3725, 0.6353),
        vec3<f32>(0.8902, 0.6039, 0.3725),
        vec3<f32>(0.1804, 0.9412, 1.0),
        vec3<f32>(0.6627, 0.5412, 1.0),
        vec3<f32>(1.0, 0.3843, 0.2118),
    );
    return t[i & 7u];
}

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    let lo = c / 12.92;
    let hi = pow((c + 0.055) / 1.055, vec3<f32>(2.4));
    return select(hi, lo, c <= vec3<f32>(0.04045));
}

fn unpack6(tag: u32, shift: u32) -> f32 {
    return f32((tag >> shift) & 63u) / 63.0;
}

fn unpack4(tag: u32, shift: u32) -> f32 {
    return f32((tag >> shift) & 15u) / 15.0;
}

// Stable per-instance phase from the tag (never from the transform: moving
// cells would otherwise reshuffle every noise pattern each frame). A membrane
// carries it in the state nibble, every other kind in the age nibble.
fn tag_seed(tag: u32) -> f32 {
    if (tag & 15u) == KIND_MEMBRANE {
        return unpack4(tag, 20u);
    }
    return unpack4(tag, 24u);
}

fn hash13(p: vec3<f32>) -> f32 {
    var p3 = fract(p * 0.1031);
    p3 += dot(p3, p3.zyx + 31.32);
    return fract((p3.x + p3.y) * p3.z);
}

fn hash33(p: vec3<f32>) -> vec3<f32> {
    var p3 = fract(p * vec3<f32>(0.1031, 0.1030, 0.0973));
    p3 += dot(p3, p3.yxz + 33.33);
    return fract((p3.xxy + p3.yxx) * p3.zyx);
}

fn vnoise(p: vec3<f32>) -> f32 {
    let i = floor(p);
    var f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    let a = mix(hash13(i), hash13(i + vec3<f32>(1.0, 0.0, 0.0)), f.x);
    let b = mix(hash13(i + vec3<f32>(0.0, 1.0, 0.0)), hash13(i + vec3<f32>(1.0, 1.0, 0.0)), f.x);
    let c = mix(hash13(i + vec3<f32>(0.0, 0.0, 1.0)), hash13(i + vec3<f32>(1.0, 0.0, 1.0)), f.x);
    let d = mix(hash13(i + vec3<f32>(0.0, 1.0, 1.0)), hash13(i + vec3<f32>(1.0, 1.0, 1.0)), f.x);
    return mix(mix(a, b, f.y), mix(c, d, f.y), f.z);
}

fn fbm(p_in: vec3<f32>) -> f32 {
    var p = p_in;
    var s = 0.0;
    var a = 0.5;
    for (var i = 0; i < 4; i++) {
        s += a * vnoise(p);
        p = p * 2.03 + vec3<f32>(1.7, 9.2, 3.1);
        a *= 0.5;
    }
    return s;
}

// 3D Voronoi (F1, F2): distance to the nearest and second-nearest feature
// point. F2 - F1 peaks on cell borders.
fn voronoi(p: vec3<f32>) -> vec2<f32> {
    let cell = floor(p);
    let local = fract(p);
    var f1: f32 = 8.0;
    var f2: f32 = 8.0;
    for (var i: i32 = -1; i <= 1; i = i + 1) {
        for (var j: i32 = -1; j <= 1; j = j + 1) {
            for (var k: i32 = -1; k <= 1; k = k + 1) {
                let offset = vec3<f32>(f32(i), f32(j), f32(k));
                let point = offset + hash33(cell + offset) - local;
                let d = dot(point, point);
                if d < f1 {
                    f2 = f1;
                    f1 = d;
                } else if d < f2 {
                    f2 = d;
                }
            }
        }
    }
    return vec2<f32>(sqrt(f1), sqrt(f2));
}

// One jittered sphere per lattice cell; the jitter stays inside the cell, so
// no neighbour search is needed (cheap enough inside a ray march).
fn dots(p: vec3<f32>, rad: f32, density: f32) -> f32 {
    let c = floor(p);
    if hash33(c).x > density {
        return 0.0;
    }
    let pt = c + 0.25 + 0.5 * hash33(c + 17.0);
    return 1.0 - smoothstep(rad * 0.35, rad, length(p - pt));
}

// Soap-film interference: the iridescent sheen of a thin membrane.
fn thin_film(cos_i: f32, nm: f32) -> vec3<f32> {
    let n = 1.38;
    let cos_t = sqrt(max(1.0 - (1.0 - cos_i * cos_i) / (n * n), 0.0));
    let phase = 6.2831853 * 2.0 * n * nm * cos_t / vec3<f32>(650.0, 532.0, 450.0);
    return 0.5 + 0.5 * cos(phase);
}

fn rot2(a: f32) -> mat2x2<f32> {
    let c = cos(a);
    let s = sin(a);
    return mat2x2<f32>(c, s, -s, c);
}

fn heartbeat(t: f32, energy: f32, seed: f32) -> f32 {
    return pow(0.5 + 0.5 * sin(t * (1.4 + 1.2 * energy) + seed * 20.0), 8.0);
}

fn specular(N: vec3<f32>, V: vec3<f32>, dir: vec3<f32>, power: f32) -> f32 {
    return pow(max(dot(N, normalize(dir + V)), 0.0), power);
}

// Contractile vacuole: fills slowly, empties fast.
fn vacuole_pulse(t: f32, seed: f32) -> f32 {
    let ph = fract(t * 0.22 + seed);
    if ph < 0.82 {
        return 0.25 + 0.75 * ph / 0.82;
    }
    return 1.0 - (ph - 0.82) / 0.18 * 0.95;
}

@vertex
fn vertex(vertex_in: Vertex) -> VertexOutput {
    let instance_index = vertex_in.instance_index;
    let v = decompress_vertex(vertex_in, instance_index);
    let tag = mesh[instance_index].tag;
    let kind = tag & 15u;
    let seed = tag_seed(tag);
    let world_from_local = mesh_functions::get_world_from_local(instance_index);
    let t = globals.time + seed * 37.0;
    var p = v.position;
    if kind == KIND_MEMBRANE {
        let u = p / CELL_RADIUS;
        var w = sin(u.x * 4.0 + t * 1.7) * sin(u.y * 3.0 - t * 1.3) * cos(u.z * 5.0 + t * 0.9);
        // Posterior ruffle travelling backwards.
        w += 0.6 * sin(atan2(u.y, u.z) * 6.0 + u.x * 3.0 - t * 3.0) * (1.0 - smoothstep(-0.95, 0.2, u.x));
        p += v.normal * w * MEMBRANE_WOBBLE * CELL_RADIUS;
    } else if kind == KIND_BRISTLE {
        let y = clamp(p.y, 0.0, 1.0);
        let carnivore = unpack6(tag, 14u);
        let complexity = unpack4(tag, 20u);
        // Serrated spines: barbs grow with spike complexity.
        let barb = complexity * 0.45 * pow(fract(y * 4.0 + 0.2), 3.0) * (1.0 - y);
        p.x *= 1.0 + barb;
        p.z *= 1.0 + barb;
        let bend = (BRISTLE_BEND_MIN + (BRISTLE_BEND_MAX - BRISTLE_BEND_MIN) * complexity) * (1.0 - 0.7 * carnivore);
        let sway = sin(t * 2.4 + y * 3.0) * BRISTLE_SWAY * (1.0 - 0.85 * carnivore);
        p.x += (bend + sway) * y * y;
    } else if kind == KIND_BRIDGE {
        // Waisted neck: thinnest halfway between the two cells.
        let pinch = 0.5 + 0.5 * pow(abs(p.y) * 2.0, 2.0);
        p.x *= pinch;
        p.z *= pinch;
    } else if kind == KIND_VACUOLE {
        p *= vacuole_pulse(globals.time, seed);
    } else if kind == KIND_FLAGELLUM {
        let s = clamp(p.y, 0.0, 1.0);
        let speed = unpack6(tag, 14u);
        let amp = FLAGELLUM_AMP_MIN + FLAGELLUM_AMP_GAIN * speed;
        let ph = s * 9.0 - globals.time * (FLAGELLUM_BEAT_MIN + FLAGELLUM_BEAT_GAIN * speed) + seed * 30.0;
        p.x += amp * s * sin(ph);
        p.z += amp * 0.35 * s * cos(ph);
    } else if kind == KIND_FOOD_CARRION {
        p *= 1.0 + (vnoise(v.position * 1.8 + seed * 10.0) - 0.5) * 0.55;
    } else if kind == KIND_BURST {
        // `position` is the fragment's home on the cell sphere, `normal` its
        // corner offset, uv.x its speed and uv.y its size.
        let progress = unpack4(tag, 28u);
        let fly = 1.0 - pow(1.0 - progress, 3.0);
@if(VERTEX_UVS_A) {
        let reach = 0.9 + v.uv.x * BURST_REACH * fly;
        let size = v.uv.y * (1.0 - 0.6 * progress);
        p = v.position * reach + v.normal * size;
}
    }

    var out: VertexOutput;
    out.world_normal = mesh_functions::mesh_normal_local_to_world(v.normal, instance_index);
    out.world_position = mesh_functions::mesh_position_local_to_world(world_from_local, vec4<f32>(p, 1.0));
    out.position = position_world_to_clip(out.world_position.xyz);
@if(VERTEX_UVS_A)
    out.uv = v.uv;
@if(VERTEX_UVS_B)
    out.uv_b = v.uv_b;
@if(VERTEX_TANGENTS)
    out.world_tangent = mesh_functions::mesh_tangent_local_to_world(world_from_local, v.tangent, instance_index);
@if(VERTEX_COLORS)
    out.color = v.color;
@if(VERTEX_OUTPUT_INSTANCE_INDEX)
    out.instance_index = instance_index;
@if(VISIBILITY_RANGE_DITHER)
    out.visibility_range_dither = mesh_functions::get_visibility_range_dither_level(instance_index, world_from_local[3]);
    return out;
}

// ---------------------------------------------------------------------------
// Darkfield (dark theme). Every function returns premultiplied light: rgb is
// what the fragment emits, alpha how much of the background it hides.

// Translucent membrane: a thin bright scattering edge, a faint soap-film
// sheen inside it, and the pigment glowing through a nearly clear body. The
// front sheet ray-marches the body: streaming granules, lipid droplets (age)
// and a glowing core (energy), with real parallax.
fn membrane_dark(
    N: vec3<f32>, V: vec3<f32>, u: vec3<f32>, cam_u: vec3<f32>,
    pigment: u32, energy: f32, shell: f32, age: f32, dying: f32,
    seed: f32, t: f32, is_front: bool,
) -> vec4<f32> {
    let base = srgb_to_linear(pigment_base(pigment));
    let rim = srgb_to_linear(pigment_rim(pigment));
    let glow_color = srgb_to_linear(pigment_glow(pigment));
    let ndv = clamp(dot(N, V), 0.0, 1.0);

    var burn = 0.0;
    if dying > 0.0 {
        // Lysis: the membrane tears along noise holes with glowing edges.
        let n = fbm(u * 2.4 + seed * 11.0);
        let th = dying * 1.25 - 0.15;
        if n < th {
            discard;
        }
        burn = 1.0 - smoothstep(th, th + 0.1, n);
    }

    let fres = pow(1.0 - ndv, 3.0);
    let glow = energy * (0.75 + 0.35 * heartbeat(t, energy, seed));
    let edge_color = mix(rim, glow_color, 0.35);
    var col: vec3<f32>;
    var a: f32;
    if is_front {
        let nm = 260.0 + 340.0 * fbm(u * 1.6 + vec3<f32>(0.0, 0.0, t * 0.08) + seed * 3.0) + 160.0 * shell;
        let film = thin_film(ndv, nm);
        let back = clamp(dot(N, BACK_DIR) * 0.5 + 0.5, 0.0, 1.0);
        let edge = pow(1.0 - ndv, 5.0);
        let sheen = pow(1.0 - ndv, 2.0) * (1.0 - edge);
        col = edge_color * edge * (1.0 + 1.4 * back);
        col += film * rim * sheen * 0.12;
        col += base * (0.008 + 0.02 * ndv);
        col += glow_color * glow * ndv * ndv * 0.025;

        let d = normalize(u - cam_u);
        let t_exit = clamp(-2.0 * dot(u, d), 0.0, 2.0);
        let dt = t_exit / 8.0;
        var acc = vec3<f32>(0.0);
        var occ = 0.0;
        let spin_a = rot2(t * 0.35 + seed * 6.0);
        let spin_b = rot2(-t * 0.22 + seed * 3.0);
        for (var i = 0; i < 8; i++) {
            let q = u + d * dt * (f32(i) + 0.5);
            let core = 1.0 - smoothstep(0.1, 1.0, length(q));
            // Two counter-rotating rigid layers: streaming that never shears.
            let qa = vec3<f32>(q.x, spin_a * q.yz);
            let qb = vec3<f32>(q.x, spin_b * q.yz);
            let g = dots(qa * 8.0 + seed * 13.0, 0.22, 0.5);
            let gf = dots(qb * 15.0 + seed * 7.0, 0.18, 0.4);
            let lip = dots(qa * 4.5 + seed * 3.0, 0.3, age * 0.7);
            acc += glow_color * (g * 0.9 + gf * 0.5) * (0.3 + glow);
            acc += LIPID * lip * 1.1;
            acc += glow_color * glow * core * 0.06;
            occ += g * 0.3 + gf * 0.15 + lip * 0.5;
        }
        col += acc * dt;
        a = 0.04 + edge * 0.85 + sheen * 0.15 + occ * dt;

        if shell > 0.0 {
            // Silica lattice like a radiolarian test.
            let vo = voronoi(u * 3.6 + seed * 5.0);
            let line = 1.0 - smoothstep(0.02, 0.07 + 0.05 * shell, vo.y - vo.x);
            let silica = mix(vec3<f32>(0.85, 0.95, 1.0), film * 1.4, 0.45);
            col += silica * line * shell * (0.25 + 1.6 * fres + 0.4 * ndv);
            a += line * shell * 0.35;
        }
        col += vec3<f32>(specular(N, V, KEY_DIR, 160.0) * 1.0 + specular(N, V, KEY_DIR, 24.0) * 0.04);
        col += vec3<f32>(0.6, 0.8, 1.0) * specular(N, V, FILL_DIR, 80.0) * 0.8;
    } else {
        let edge = pow(1.0 - ndv, 4.0);
        col = edge_color * edge * 0.35 + base * 0.008 + glow_color * glow * 0.015;
        a = 0.03 + edge * 0.3;
    }
    col += mix(rim, vec3<f32>(1.0, 0.95, 0.85), 0.5) * burn * 6.0;
    col += rim * dying * 0.8 * fres;
    a = clamp(a + burn * 0.8, 0.0, 1.0);
    return vec4<f32>(col, a);
}

// Nucleus: chromatin, a glowing nucleolus, an energy heartbeat and the
// cell_state ring (blue selfish, amber altruist) around its equator.
fn nucleus_dark(
    N: vec3<f32>, V: vec3<f32>, u: vec3<f32>,
    pigment: u32, energy: f32, state: f32, seed: f32, t: f32,
) -> vec3<f32> {
    let nuc = srgb_to_linear(pigment_nucleus(pigment));
    let rim = srgb_to_linear(pigment_rim(pigment));
    let glow_color = srgb_to_linear(pigment_glow(pigment));
    let ndv = clamp(dot(N, V), 0.0, 1.0);
    let beat = heartbeat(t, energy, seed);
    let glow = energy * (0.75 + 0.35 * beat);
    let chromatin = fbm(u * 3.2 + vec3<f32>(0.0, 0.0, t * 0.04) + seed * 5.0);
    let dk = clamp((dot(N, KEY_DIR) + 0.7) / 1.7, 0.0, 1.0);
    var col = nuc * (0.25 + 0.9 * chromatin) * (0.45 + 0.75 * dk);
    let nucleolus = 1.0 - smoothstep(0.25, 0.5, length(u - vec3<f32>(0.2, 0.25, 0.45)));
    col = mix(col, glow_color * 0.9, nucleolus * 0.6 * min(glow, 1.0));
    col += glow_color * glow * ndv * ndv * 0.55;
    col += rim * pow(1.0 - ndv, 3.0) * 0.9;
    let band = exp(-pow(u.z / 0.1, 2.0));
    col += mix(SELFISH, ALTRUIST, state) * band * (0.8 + 1.4 * beat) * (0.4 + 0.6 * energy);
    col += vec3<f32>(specular(N, V, KEY_DIR, 60.0) * 0.5);
    return col;
}

// Spines: glassy bristles on grazers, dark chitin with venom-hot tips on
// carnivores.
fn bristle_dark(N: vec3<f32>, V: vec3<f32>, y: f32, pigment: u32, carnivore: f32, t: f32) -> vec4<f32> {
    let ndv = clamp(dot(N, V), 0.0, 1.0);
    let fres = pow(1.0 - ndv, 2.0);
    let base = mix(srgb_to_linear(pigment_base(pigment)) * 0.35, CHITIN, carnivore);
    let rim = mix(srgb_to_linear(pigment_rim(pigment)), CHITIN_EDGE, carnivore);
    let dk = clamp((dot(N, KEY_DIR) + 0.6) / 1.6, 0.0, 1.0);
    var col = base * (0.3 + 0.9 * dk) + rim * fres * (1.0 + 0.2 * carnivore);
    col += vec3<f32>(specular(N, V, KEY_DIR, 90.0) * (0.5 + carnivore));
    let tip = smoothstep(0.6, 1.0, y);
    col += VENOM * tip * carnivore * (1.6 + 0.8 * sin(t * 3.0 + y * 6.0));
    let a = mix(0.18 + fres * 0.6, 0.9, carnivore);
    return vec4<f32>(col * a, a);
}

// Bond neck with pulses of shared cytoplasm running both ways.
fn bridge_dark(N: vec3<f32>, V: vec3<f32>, y: f32, pigment: u32, seed: f32, t: f32) -> vec4<f32> {
    let rim = srgb_to_linear(pigment_rim(pigment));
    let glow_color = srgb_to_linear(pigment_glow(pigment));
    let ndv = clamp(dot(N, V), 0.0, 1.0);
    let fres = pow(1.0 - ndv, 2.2);
    var pulse = pow(0.5 + 0.5 * sin(y * 16.0 - t * 5.0 + seed * 6.0), 12.0);
    pulse += pow(0.5 + 0.5 * sin(y * 11.0 + t * 3.2 + seed * 9.0), 14.0) * 0.6;
    let col = rim * fres * 0.6 + glow_color * pulse * (0.4 + 1.2 * ndv) * 1.2 + glow_color * 0.03;
    return vec4<f32>(col, 0.05 + fres * 0.45 + pulse * 0.2);
}

// Plant food as a diatom: a glass valve (centric: radial areolae, girdle and
// rosette; pennate: transverse striae and a raphe) over golden chloroplasts
// that fade with staleness.
fn diatom_dark(
    N: vec3<f32>, V: vec3<f32>, u: vec3<f32>,
    fresh: f32, pennate: bool, spokes: f32, seed: f32, t: f32,
) -> vec4<f32> {
    let ndv = clamp(dot(N, V), 0.0, 1.0);
    let fres = pow(1.0 - ndv, 2.0);
    var pattern: f32;
    if pennate {
        let stri = (1.0 - smoothstep(0.05, 0.25, abs(fract(u.x * 11.0) - 0.5))) * smoothstep(0.08, 0.16, abs(u.y));
        let raphe = (1.0 - smoothstep(0.02, 0.06, abs(u.y))) * (1.0 - smoothstep(0.85, 0.98, abs(u.x)));
        let nodules = (1.0 - smoothstep(0.08, 0.16, length(u.xy)))
            + (1.0 - smoothstep(0.05, 0.12, length(vec2<f32>(abs(u.x) - 0.86, u.y))));
        pattern = stri * 0.8 + raphe * 0.6 + nodules * 0.8;
    } else {
        let r = length(u.xy);
        let ang = atan2(u.y, u.x);
        var f = fract(vec2<f32>(ang / 6.2831853 * spokes, r * 8.0)) - 0.5;
        f.x *= max(r * 6.2831853 * 8.0 / spokes, 0.2);
        let areola = (1.0 - smoothstep(0.18, 0.36, length(f))) * smoothstep(0.16, 0.26, r);
        let girdle = smoothstep(0.82, 0.9, r) * (1.0 - smoothstep(0.94, 1.0, r));
        let rosette = 1.0 - smoothstep(0.02, 0.05, abs(r - 0.13));
        pattern = areola + girdle * 0.9 + rosette * 0.8;
    }
    let film = thin_film(ndv, 300.0 + 240.0 * vnoise(u * 3.0 + seed * 9.0 + t * 0.05));
    var col = SILICA * fres * 0.6 + film * fres * 0.6 + SILICA * pattern * (0.12 + 0.3 * fres);
    var chl = smoothstep(0.45, 0.68, fbm(u * 2.5 + seed * 7.0 + vec3<f32>(0.0, 0.0, t * 0.03)));
    chl *= 1.0 - smoothstep(0.45, 0.95, length(u.xy));
    col += CHLOROPLAST * chl * (0.1 + 0.6 * fresh) * (0.5 + 0.5 * ndv);
    col += vec3<f32>(specular(N, V, KEY_DIR, 160.0) * 0.7);
    let a = 0.08 + pattern * 0.2 + fres * 0.6 + chl * 0.35 * fresh;
    return vec4<f32>(col, clamp(a, 0.0, 1.0));
}

// Carrion: a crumbling husk with bacterial luminescence that dies out.
fn carrion_dark(N: vec3<f32>, V: vec3<f32>, u: vec3<f32>, fresh: f32, seed: f32, t: f32) -> vec4<f32> {
    let decay = 1.0 - fresh;
    let n = fbm(u * 2.2 + seed * 13.0);
    let hole = 0.3 + decay * 0.35;
    if n < hole {
        discard;
    }
    let ndv = clamp(dot(N, V), 0.0, 1.0);
    let fres = pow(1.0 - ndv, 2.0);
    let dk = clamp((dot(N, KEY_DIR) + 0.6) / 1.6, 0.0, 1.0);
    var col = vec3<f32>(0.05, 0.045, 0.04) * (0.3 + dk) + vec3<f32>(0.55, 0.62, 0.7) * fres * 0.35;
    let bacteria = dots(u * 11.0 + vec3<f32>(0.0, 0.0, t * 0.15) + seed * 4.0, 0.3, 0.35);
    col += BACTERIA * bacteria * (0.8 + 0.6 * sin(t * 2.0 + u.x * 9.0)) * fresh;
    col += vec3<f32>(0.5, 0.45, 0.4) * (1.0 - smoothstep(hole, hole + 0.08, n)) * 0.2;
    return vec4<f32>(col, 0.2 + fres * 0.4);
}

fn floor_dark(world_pos: vec3<f32>, richness_sample: f32, t: f32) -> vec3<f32> {
    // The richness image is grey 0.55..0.92 (sampled linear ≈ 0.26..0.83);
    // stretch it to 0..1.
    let richness_raw = clamp((richness_sample - 0.26) / 0.57, 0.0, 1.0);
    // Inside the world the texture is meaningful; past the edge fade to bare
    // sediment (the plane is larger than the world to hide its rim).
    let edge = max(abs(world_pos.x) - WORLD_HALF_X, abs(world_pos.y) - WORLD_HALF_Y);
    let inside = 1.0 - smoothstep(0.0, FLOOR_EDGE_FADE, edge);
    let richness = richness_raw * inside;
    var col = mix(FLOOR_DARK, FLOOR_LIGHT, 0.35 + 0.65 * richness);
    let v1 = voronoi(vec3<f32>(world_pos.xy * 0.012 + vec2<f32>(t * 0.02, -t * 0.013), t * 0.06));
    let v2 = voronoi(vec3<f32>(world_pos.xy * 0.019 - vec2<f32>(t * 0.017, t * 0.011), 3.0 + t * 0.05));
    let caustic = (1.0 - smoothstep(0.0, 0.1, v1.y - v1.x)) * 0.6 + (1.0 - smoothstep(0.0, 0.08, v2.y - v2.x)) * 0.4;
    col += FLOOR_CAUSTIC * caustic * (0.5 + 0.5 * richness) * (0.3 + 0.7 * inside);
    col += FLOOR_SPECK * dots(vec3<f32>(world_pos.xy * 0.6, 0.5), 0.3, 0.007) * inside;
    return col;
}

fn shade_dark(
    kind: u32, tag: u32, N: vec3<f32>, V: vec3<f32>, local: vec3<f32>, cam_local: vec3<f32>,
    world_pos: vec3<f32>, richness: f32, seed: f32, t: f32, is_front: bool,
) -> vec4<f32> {
    let pigment = (tag >> 4u) & 15u;
    let energy = unpack6(tag, 8u);
    let shell = unpack6(tag, 14u);
    let state = unpack4(tag, 20u);
    let age = unpack4(tag, 24u);
    let dying = unpack4(tag, 28u);
    let ndv = clamp(dot(N, V), 0.0, 1.0);
    if kind == KIND_MEMBRANE {
        return membrane_dark(
            N, V, local / CELL_RADIUS, cam_local / CELL_RADIUS,
            pigment, energy, shell, age, dying, seed, t, is_front,
        );
    } else if kind == KIND_NUCLEUS {
        return vec4<f32>(nucleus_dark(N, V, local / CELL_RADIUS, pigment, energy, state, seed, t), 1.0);
    } else if kind == KIND_STIGMA {
        let col = EYESPOT * (1.4 + 1.6 * ndv * ndv) + vec3<f32>(specular(N, V, KEY_DIR, 40.0) * 3.0);
        return vec4<f32>(col, 1.0);
    } else if kind == KIND_BRISTLE {
        return bristle_dark(N, V, local.y, pigment, shell, t);
    } else if kind == KIND_BRIDGE {
        return bridge_dark(N, V, local.y, pigment, seed, t);
    } else if kind == KIND_VACUOLE {
        let f = pow(1.0 - ndv, 2.5);
        let col = VACUOLE_COLOR * f * 1.3 + vec3<f32>(specular(N, V, KEY_DIR, 80.0) * 1.5);
        return vec4<f32>(col, 0.02 + f * 0.45);
    } else if kind == KIND_FLAGELLUM {
        let rim = srgb_to_linear(pigment_rim(pigment));
        let glow_color = srgb_to_linear(pigment_glow(pigment));
        let fres = pow(1.0 - ndv, 1.6);
        let fade = 1.0 - smoothstep(0.75, 1.0, local.y);
        let col = (rim * fres * 1.5 + glow_color * (0.12 + 0.25 * energy)) * fade;
        return vec4<f32>(col, (0.12 + fres * 0.6) * fade);
    } else if kind == KIND_BURST {
        let rim = srgb_to_linear(pigment_rim(pigment));
        let glow_color = srgb_to_linear(pigment_glow(pigment));
        let fade = pow(1.0 - dying, 1.5);
        let col = mix(rim, glow_color, 0.5 + 0.5 * ndv) * (2.0 + 1.5 * ndv) * fade;
        return vec4<f32>(col, 0.25 * fade);
    } else if kind == KIND_FOOD_PLANT {
        return diatom_dark(N, V, local, energy, shell > 0.5, 18.0 + floor(state * 14.0), seed, t);
    } else if kind == KIND_FOOD_CARRION {
        return carrion_dark(N, V, local, energy, seed, t);
    } else if kind == KIND_FLOOR {
        return vec4<f32>(floor_dark(world_pos, richness, t), 1.0);
    }
    return vec4<f32>(0.0, 0.0, 0.0, 1.0);
}

// ---------------------------------------------------------------------------
// Brightfield (light theme): pale paper background, stained translucent
// bodies with an absorption outline instead of a scattering rim. Colors are
// the sRGB tables used directly; alpha is straight.
const PAPER_DARK: vec3<f32> = vec3<f32>(0.78, 0.81, 0.84);
const PAPER_LIGHT: vec3<f32> = vec3<f32>(0.87, 0.89, 0.91);
const PAPER_CAUSTIC: vec3<f32> = vec3<f32>(0.035, 0.035, 0.025);
const INK: vec3<f32> = vec3<f32>(0.10, 0.08, 0.12);
const STIGMA_LIGHT: vec3<f32> = vec3<f32>(0.85, 0.20, 0.08);
const PLANT_LIGHT: vec3<f32> = vec3<f32>(0.55, 0.72, 0.42);
const CARRION_LIGHT: vec3<f32> = vec3<f32>(0.62, 0.60, 0.58);
const CHITIN_LIGHT: vec3<f32> = vec3<f32>(0.2275, 0.1412, 0.0863);
const RING_SELFISH: vec3<f32> = vec3<f32>(0.30, 0.50, 1.0);
const RING_ALTRUIST: vec3<f32> = vec3<f32>(1.0, 0.62, 0.28);

fn membrane_light(
    N: vec3<f32>, V: vec3<f32>, u: vec3<f32>,
    base: vec3<f32>, shell: f32, energy: f32, alpha_mul: f32,
    is_front: bool, age: f32, dying: f32, seed: f32,
) -> vec4<f32> {
    let ndv = clamp(dot(N, V), 0.0, 1.0);
    let fres = pow(1.0 - ndv, 1.8 + shell * 1.2);
    let dk = clamp((dot(N, KEY_DIR) + 0.8) / 1.8, 0.0, 1.0);
    let tint = mix(vec3<f32>(1.0), base, 0.55 + 0.25 * shell);
    var col = tint * (0.86 + 0.14 * dk);
    let v = voronoi(u * 5.0 + seed * 7.0);
    let edge = smoothstep(0.0, 0.25, v.y - v.x);
    col *= 0.96 + 0.04 * edge;
    if age > 0.0 {
        let g = voronoi(u * 9.0 + seed * 3.0).x;
        let radius = 0.10 + 0.12 * age;
        let dots_l = (1.0 - smoothstep(radius - 0.06, radius, g)) * (1.0 - fres) * (0.3 + 0.7 * age);
        col *= 1.0 - dots_l * 0.35;
    }
    // Light absorbed at grazing angles: the darkfield rim becomes an outline.
    col = mix(col, INK, fres * (0.85 + 0.15 * shell));
    col += vec3<f32>(specular(N, V, KEY_DIR, 60.0) * 0.22);
    // Well-fed cells carry a touch more stain in the body.
    col = mix(col, base, (1.0 - fres) * energy * 0.12);
    var a = 0.42 + 0.3 * shell + fres * 0.55;
    if !is_front {
        a *= 0.5;
    }
    if dying > 0.0 {
        let n = voronoi(u * 6.0 + seed * 5.0).x;
        if n < dying * 1.1 {
            discard;
        }
        col = mix(col, vec3<f32>(1.0), dying * 0.8);
        a *= 1.0 - dying;
    }
    return vec4<f32>(col, clamp(a * alpha_mul, 0.0, 1.0));
}

fn interior_light(N: vec3<f32>, V: vec3<f32>, color: vec3<f32>, glow: f32) -> vec3<f32> {
    let dk = clamp((dot(N, KEY_DIR) + 0.8) / 1.8, 0.0, 1.0);
    let ndv = clamp(dot(N, V), 0.0, 1.0);
    var col = color * (0.7 + 0.3 * dk);
    col = mix(col, vec3<f32>(1.0), glow * 0.25);
    col = mix(col, INK, pow(1.0 - ndv, 3.0) * 0.5);
    col += vec3<f32>(specular(N, V, KEY_DIR, 50.0) * 0.18);
    return col;
}

fn floor_light(world_pos: vec3<f32>, richness_sample: f32, t: f32) -> vec3<f32> {
    let richness_raw = clamp((richness_sample - 0.26) / 0.57, 0.0, 1.0);
    let edge = max(abs(world_pos.x) - WORLD_HALF_X, abs(world_pos.y) - WORLD_HALF_Y);
    let inside = 1.0 - smoothstep(0.0, FLOOR_EDGE_FADE, edge);
    let richness = richness_raw * inside;
    // Nutrient-rich sediment reads as a faint darker film on the paper.
    var col = mix(PAPER_LIGHT, PAPER_DARK, richness);
    let c1 = voronoi(vec3<f32>(world_pos.xy * 0.012 + vec2<f32>(t * 0.02, -t * 0.013), t * 0.05)).x;
    let caustic = pow(1.0 - clamp(c1, 0.0, 1.0), 5.0);
    col += PAPER_CAUSTIC * caustic * inside;
    col -= vec3<f32>(0.03) * dots(vec3<f32>(world_pos.xy * 0.6, 0.5), 0.3, 0.007) * inside;
    return col;
}

fn shade_light(
    kind: u32, tag: u32, N: vec3<f32>, V: vec3<f32>, local: vec3<f32>, world_pos: vec3<f32>,
    richness: f32, seed: f32, t: f32, is_front: bool,
) -> vec4<f32> {
    let pigment = (tag >> 4u) & 15u;
    let energy = unpack6(tag, 8u);
    let shell = unpack6(tag, 14u);
    let state = unpack4(tag, 20u);
    let age = unpack4(tag, 24u);
    let dying = unpack4(tag, 28u);
    let ndv = clamp(dot(N, V), 0.0, 1.0);
    if kind == KIND_MEMBRANE {
        return membrane_light(N, V, local / CELL_RADIUS, pigment_base(pigment), shell, energy, 1.0, is_front, age, dying, seed);
    } else if kind == KIND_NUCLEUS {
        let stain = mix(pigment_nucleus(pigment), pigment_base(pigment), 0.3 * energy);
        var col = interior_light(N, V, stain, 0.2 + 0.8 * energy);
        let band = 1.0 - smoothstep(0.03, 0.08, abs(local.z) / CELL_RADIUS);
        let ring = mix(RING_SELFISH, RING_ALTRUIST, state) * 0.7;
        col = mix(col, ring, 0.22 * band);
        return vec4<f32>(col, 1.0);
    } else if kind == KIND_STIGMA {
        return vec4<f32>(interior_light(N, V, STIGMA_LIGHT, 0.2), 1.0);
    } else if kind == KIND_BRISTLE {
        let carnivore = shell;
        let base = mix(pigment_nucleus(pigment), CHITIN_LIGHT, 0.3 + 0.7 * carnivore);
        return membrane_light(N, V, local, base, 0.6 + 0.4 * carnivore, 0.0, 1.3, is_front, 0.0, 0.0, seed);
    } else if kind == KIND_BRIDGE {
        return membrane_light(N, V, local * 0.3, pigment_base(pigment), 0.5, 0.0, 0.9, is_front, 0.0, 0.0, seed);
    } else if kind == KIND_VACUOLE {
        let f = pow(1.0 - ndv, 2.0);
        return vec4<f32>(mix(vec3<f32>(1.0), INK, f * 0.6), 0.1 + f * 0.5);
    } else if kind == KIND_FLAGELLUM {
        let fade = 1.0 - smoothstep(0.75, 1.0, local.y);
        let col = mix(pigment_base(pigment), INK, pow(1.0 - ndv, 1.5) * 0.7);
        return vec4<f32>(col, (0.35 + 0.4 * (1.0 - ndv)) * fade);
    } else if kind == KIND_BURST {
        // Only once they leave the body, or they read as pox on the ghost.
        let out = smoothstep(0.1, 0.35, dying) * (1.0 - dying);
        return vec4<f32>(mix(pigment_nucleus(pigment), INK, 0.3), 0.5 * out);
    } else if kind == KIND_FOOD_PLANT {
        let fresh = energy;
        return membrane_light(N, V, local, PLANT_LIGHT, 0.5 + 0.3 * fresh, 0.0, 0.9, is_front, 0.0, 0.0, seed);
    } else if kind == KIND_FOOD_CARRION {
        return membrane_light(N, V, local, CARRION_LIGHT, 0.8, 0.0, 1.0, is_front, 0.0, 0.0, seed);
    } else if kind == KIND_FLOOR {
        return vec4<f32>(floor_light(world_pos, richness, t), 1.0);
    }
    return vec4<f32>(1.0);
}

@fragment
fn fragment(
    vertex_output: VertexOutput,
    @builtin(front_facing) is_front: bool,
) -> FragmentOutput {
    var in = vertex_output;
    var pbr_input = pbr_input_from_standard_material(in, is_front);
    pbr_input.material.base_color = alpha_discard(
        pbr_input.material.flags,
        pbr_input.material.alpha_cutoff,
        pbr_input.material.base_color
    );

    let tag = mesh[in.instance_index].tag;
    let kind = tag & 15u;
    let seed = tag_seed(tag);
    // Theme flag travels in the material's unused emissive channel
    // (`visual::theme`): 0 = darkfield, 1 = brightfield.
    let theme = pbr_input.material.emissive.r;

    // Bevy flips the normal of back faces on double-sided materials, so N
    // always faces the viewer and `is_front` tells the near sheet apart.
    let N = pbr_input.N;
    let V = pbr_input.V;
    let local_from_world = mesh_functions::get_local_from_world(in.instance_index);
    let local = (local_from_world * in.world_position).xyz;
    let t = globals.time;
    let richness = pbr_input.material.base_color.r;
    let world_pos = in.world_position.xyz;

    var color: vec4<f32>;
    if theme > 0.5 {
        color = shade_light(kind, tag, N, V, local, world_pos, richness, seed, t, is_front);
        var out: FragmentOutput;
        out.color = main_pass_post_lighting_processing(pbr_input, color);
        return out;
    }
    let cam_local = (local_from_world * vec4<f32>(view.world_position, 1.0)).xyz;
    let lit = shade_dark(kind, tag, N, V, local, cam_local, world_pos, richness, seed, t, is_front);
    // Premultiplied -> straight for the Blend pipeline. Fog mixes straight
    // color, so (rgb/m fogged)·m stays exact premultiplied fog even when the
    // fragment is nearly transparent but bright.
    let m = max(lit.a, 1e-4);
    var out: FragmentOutput;
    out.color = main_pass_post_lighting_processing(pbr_input, vec4<f32>(lit.rgb / m, lit.a));
    return out;
}
