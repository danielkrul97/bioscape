// Darkfield-microscope look for every sim visual: membranes, organelles,
// bristles, bond bridges, food, marine snow and the sediment floor all share
// this one ExtendedMaterial. The per-instance `MeshTag` (see
// `renderer/visual/tag.rs`, same bit layout) selects the kind and carries the
// genome / state fractions, so one material batches everything.
//
// Colors are the design mockup's sRGB values used directly as working values
// (the mockup shaded them the same way), then Bevy's HDR tonemapping applies.

import bevy_pbr::render::{
    pbr_fragment::pbr_input_from_standard_material,
    pbr_functions::{alpha_discard, main_pass_post_lighting_processing},
    forward_io::{Vertex, VertexOutput, FragmentOutput, decompress_vertex},
    mesh_bindings::mesh,
    mesh_functions,
    mesh_view_bindings::globals,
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
const KIND_SNOW: u32 = 7u;
const KIND_FLOOR: u32 = 8u;

// Fixed world-space studio lights: key from upper left, cool fill, and a
// back light that makes the darkfield rim.
const KEY_DIR: vec3<f32> = vec3<f32>(-0.43554, 0.53233, 0.72590);
const FILL_DIR: vec3<f32> = vec3<f32>(0.81789, -0.23368, 0.52579);
const BACK_DIR: vec3<f32> = vec3<f32>(0.25190, -0.75569, -0.60455);

const MEMBRANE_WOBBLE: f32 = 0.03;
const BRISTLE_BEND_MIN: f32 = 1.5;
const BRISTLE_BEND_MAX: f32 = 6.0;
const BRISTLE_SWAY: f32 = 1.5;

const STIGMA_COLOR: vec3<f32> = vec3<f32>(1.0, 0.3529, 0.1647);
const PLANT_BASE: vec3<f32> = vec3<f32>(0.6235, 0.8157, 0.5412);
const PLANT_RIM: vec3<f32> = vec3<f32>(0.9137, 1.0, 0.8510);
const CARRION_BASE: vec3<f32> = vec3<f32>(0.5608, 0.5804, 0.6118);
const CARRION_RIM: vec3<f32> = vec3<f32>(0.8392, 0.8588, 0.8941);
const SNOW_COLOR: vec3<f32> = vec3<f32>(0.6235, 0.7216, 0.8392);
const CHITIN_BASE: vec3<f32> = vec3<f32>(0.2275, 0.1412, 0.0863);
const CHITIN_RIM: vec3<f32> = vec3<f32>(0.5412, 0.4157, 0.2902);
// The mockup drew the floor and background without its gamma step, so these
// are the linearized display colors (#070d19 / #0e1a2c), unlike the cell
// palette above.
const FLOOR_DARK: vec3<f32> = vec3<f32>(0.0021, 0.0040, 0.0100);
const FLOOR_LIGHT: vec3<f32> = vec3<f32>(0.0044, 0.0103, 0.0252);
const FLOOR_CAUSTIC: vec3<f32> = vec3<f32>(0.0060, 0.0120, 0.0160);
const RING_SELFISH: vec3<f32> = vec3<f32>(0.30, 0.50, 1.0);
const RING_ALTRUIST: vec3<f32> = vec3<f32>(1.0, 0.62, 0.28);

fn pigment_base(i: u32) -> vec3<f32> {
    var t = array<vec3<f32>, 8>(
        vec3<f32>(0.6627, 0.7882, 0.8627), // hyalin
        vec3<f32>(0.4275, 0.6471, 0.3529), // chlorofyl
        vec3<f32>(0.8510, 0.6353, 0.2902), // karotenoid
        vec3<f32>(0.8118, 0.4784, 0.5961), // fykoerytrin
        vec3<f32>(0.4902, 0.3922, 0.3137), // melanin
        vec3<f32>(0.3098, 0.6078, 0.7098), // hemocyanin
        vec3<f32>(0.5490, 0.4353, 0.7608), // antokyan
        vec3<f32>(0.7725, 0.4157, 0.3216), // cytochrom
    );
    return t[i & 7u];
}

fn pigment_nucleus(i: u32) -> vec3<f32> {
    var t = array<vec3<f32>, 8>(
        vec3<f32>(0.3373, 0.5020, 0.6118),
        vec3<f32>(0.1686, 0.3529, 0.1569),
        vec3<f32>(0.5255, 0.3373, 0.1020),
        vec3<f32>(0.4784, 0.1725, 0.3137),
        vec3<f32>(0.2118, 0.1569, 0.1216),
        vec3<f32>(0.1137, 0.2941, 0.3882),
        vec3<f32>(0.2627, 0.1804, 0.4706),
        vec3<f32>(0.4157, 0.1569, 0.1059),
    );
    return t[i & 7u];
}

fn pigment_rim(i: u32) -> vec3<f32> {
    var t = array<vec3<f32>, 8>(
        vec3<f32>(0.9176, 0.9686, 1.0),
        vec3<f32>(0.8510, 0.9647, 0.7882),
        vec3<f32>(1.0, 0.9176, 0.7255),
        vec3<f32>(1.0, 0.8510, 0.9137),
        vec3<f32>(0.8588, 0.8078, 0.7608),
        vec3<f32>(0.8118, 0.9412, 1.0),
        vec3<f32>(0.8980, 0.8510, 1.0),
        vec3<f32>(1.0, 0.8392, 0.7765),
    );
    return t[i & 7u];
}

fn unpack6(tag: u32, shift: u32) -> f32 {
    return f32((tag >> shift) & 63u) / 63.0;
}

fn unpack4(tag: u32, shift: u32) -> f32 {
    return f32((tag >> shift) & 15u) / 15.0;
}

fn hash31(p: vec3<f32>) -> f32 {
    let h = dot(p, vec3<f32>(127.1, 311.7, 74.7));
    return fract(sin(h) * 43758.5453);
}

fn hash33(p: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        hash31(p),
        hash31(p + vec3<f32>(1.0, 2.0, 3.0)),
        hash31(p + vec3<f32>(4.0, 5.0, 6.0)),
    );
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
                let h = hash33(cell + offset);
                let point = offset + h - local;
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

// Per-instance phase so neighbouring cells never wobble or texture in sync.
fn instance_seed(world_from_local: mat4x4<f32>) -> f32 {
    return fract(world_from_local[3].x * 0.0137 + world_from_local[3].y * 0.0291 + world_from_local[3].z * 0.0073);
}

@vertex
fn vertex(vertex_in: Vertex) -> VertexOutput {
    let instance_index = vertex_in.instance_index;
    let v = decompress_vertex(vertex_in, instance_index);
    let tag = mesh[instance_index].tag;
    let kind = tag & 15u;
    let world_from_local = mesh_functions::get_world_from_local(instance_index);
    let t = globals.time + instance_seed(world_from_local) * 37.0;
    var p = v.position;
    if kind == KIND_MEMBRANE {
        let u = p / CELL_RADIUS;
        let w = sin(u.x * 4.0 + t * 1.7) * sin(u.y * 3.0 - t * 1.3) * cos(u.z * 5.0 + t * 0.9);
        p += v.normal * w * MEMBRANE_WOBBLE * CELL_RADIUS;
    } else if kind == KIND_BRISTLE {
        let y = clamp(p.y, 0.0, 1.0);
        let complexity = unpack4(tag, 20u);
        let carnivore = unpack6(tag, 14u);
        let bend = BRISTLE_BEND_MIN + (BRISTLE_BEND_MAX - BRISTLE_BEND_MIN) * complexity;
        let sway = sin(t * 2.4 + y * 3.0) * BRISTLE_SWAY * (1.0 - 0.7 * carnivore);
        p.x += (bend + sway) * y * y;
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

// Translucent membrane: wrap-lit body, Fresnel rim lit by the back light,
// wet specular, faint Voronoi breakup, granules seen through the center.
fn membrane_shade(
    N: vec3<f32>, V: vec3<f32>, u: vec3<f32>,
    base: vec3<f32>, rim: vec3<f32>,
    shell: f32, energy: f32, alpha_mul: f32,
    is_front: bool, age: f32, dying: f32, seed: f32,
) -> vec4<f32> {
    let ndv = clamp(dot(N, V), 0.0, 1.0);
    let fres = pow(1.0 - ndv, 2.2 + shell * 1.5);
    let wrap = 0.6;
    let dk = clamp((dot(N, KEY_DIR) + wrap) / (1.0 + wrap), 0.0, 1.0);
    let df = clamp((dot(N, FILL_DIR) + wrap) / (1.0 + wrap), 0.0, 1.0);
    let db = clamp(dot(N, BACK_DIR), 0.0, 1.0);
    var col = base * (0.16 + 0.62 * dk) + base * df * vec3<f32>(0.18, 0.22, 0.28);
    let v = voronoi(u * 5.0 + seed * 7.0);
    let edge = smoothstep(0.0, 0.25, v.y - v.x);
    col *= 0.93 + 0.1 * edge;
    if age > 0.0 {
        let g = voronoi(u * 9.0 + seed * 3.0).x;
        let radius = 0.10 + 0.12 * age;
        let dots = smoothstep(radius, radius - 0.06, g) * (1.0 - fres) * (0.3 + 0.7 * age);
        col += mix(base, rim, 0.35) * dots * 0.7;
    }
    col += rim * fres * (1.1 + 0.9 * db) * (0.8 + 0.4 * shell);
    let H = normalize(KEY_DIR + V);
    let spec = pow(max(dot(N, H), 0.0), 48.0 - 30.0 * shell) * (0.35 + 0.25 * shell);
    col += vec3<f32>(spec);
    col += base * (1.0 - fres) * energy * 0.22;
    var a = 0.2 + 0.32 * shell + fres * 0.6;
    if !is_front {
        a *= 0.45;
    }
    if dying > 0.0 {
        // Lysis: the membrane tears along Voronoi holes, the rim flares.
        let n = voronoi(u * 6.0 + seed * 5.0).x;
        if n < dying * 1.1 {
            discard;
        }
        col += rim * dying * 2.0;
        a *= 1.0 - dying;
    }
    return vec4<f32>(col, clamp(a * alpha_mul, 0.0, 1.0));
}

// Opaque interior bodies (nucleus, stigma): soft wrap lighting plus glow.
fn interior_shade(N: vec3<f32>, V: vec3<f32>, color: vec3<f32>, glow: f32) -> vec3<f32> {
    let wrap = 0.7;
    let dk = clamp((dot(N, KEY_DIR) + wrap) / (1.0 + wrap), 0.0, 1.0);
    let df = clamp((dot(N, FILL_DIR) + wrap) / (1.0 + wrap), 0.0, 1.0);
    let ndv = clamp(dot(N, V), 0.0, 1.0);
    var col = color * (0.22 + 0.6 * dk + 0.18 * df);
    col += color * glow * (0.5 + 0.5 * ndv);
    let H = normalize(KEY_DIR + V);
    col += vec3<f32>(pow(max(dot(N, H), 0.0), 40.0) * 0.15);
    return col;
}

fn floor_shade(world_pos: vec3<f32>, richness_sample: f32, t: f32) -> vec3<f32> {
    // The richness image is grey 0.55..0.92 (sampled linear ≈ 0.26..0.83);
    // stretch it to 0..1.
    let richness_raw = clamp((richness_sample - 0.26) / 0.57, 0.0, 1.0);
    // Inside the world the texture is meaningful; past the edge fade to bare
    // sediment (the plane is larger than the world to hide its rim).
    let edge = max(abs(world_pos.x) - WORLD_HALF_X, abs(world_pos.y) - WORLD_HALF_Y);
    let inside = 1.0 - smoothstep(0.0, FLOOR_EDGE_FADE, edge);
    let richness = richness_raw * inside;
    var col = mix(FLOOR_DARK, FLOOR_LIGHT, richness);
    let c1 = voronoi(vec3<f32>(world_pos.xy * 0.012 + vec2<f32>(t * 0.02, -t * 0.013), t * 0.05)).x;
    let c2 = voronoi(vec3<f32>(world_pos.xy * 0.021 - vec2<f32>(t * 0.017, t * 0.011), 3.0 + t * 0.04)).x;
    let caustic = pow(1.0 - clamp(c1, 0.0, 1.0), 5.0) * 0.6 + pow(1.0 - clamp(c2, 0.0, 1.0), 6.0) * 0.4;
    col += FLOOR_CAUSTIC * caustic * (0.4 + 0.6 * richness) * inside;
    let speck = hash31(floor(world_pos * 0.5));
    col += vec3<f32>(0.0025) * step(0.985, speck) * inside;
    return col;
}

// ---------------------------------------------------------------------------
// Brightfield (light theme): pale paper background, stained translucent
// bodies with an absorption outline instead of a scattering rim.
const PAPER_DARK: vec3<f32> = vec3<f32>(0.78, 0.81, 0.84);
const PAPER_LIGHT: vec3<f32> = vec3<f32>(0.87, 0.89, 0.91);
const PAPER_CAUSTIC: vec3<f32> = vec3<f32>(0.035, 0.035, 0.025);
const INK: vec3<f32> = vec3<f32>(0.10, 0.08, 0.12);
const STIGMA_LIGHT: vec3<f32> = vec3<f32>(0.85, 0.20, 0.08);
const PLANT_LIGHT: vec3<f32> = vec3<f32>(0.55, 0.72, 0.42);
const CARRION_LIGHT: vec3<f32> = vec3<f32>(0.62, 0.60, 0.58);
const SNOW_LIGHT: vec3<f32> = vec3<f32>(0.55, 0.60, 0.66);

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
        let dots = smoothstep(radius, radius - 0.06, g) * (1.0 - fres) * (0.3 + 0.7 * age);
        col *= 1.0 - dots * 0.35;
    }
    // Light absorbed at grazing angles: the darkfield rim becomes an outline.
    col = mix(col, INK, fres * (0.85 + 0.15 * shell));
    let H = normalize(KEY_DIR + V);
    col += vec3<f32>(pow(max(dot(N, H), 0.0), 60.0) * 0.22);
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
    let H = normalize(KEY_DIR + V);
    col += vec3<f32>(pow(max(dot(N, H), 0.0), 50.0) * 0.18);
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
    let speck = hash31(floor(world_pos * 0.5));
    col -= vec3<f32>(0.02) * step(0.985, speck) * inside;
    return col;
}

fn shade_light(
    kind: u32, pigment: u32, energy: f32, shell: f32, state: f32, age: f32, dying: f32,
    N: vec3<f32>, V: vec3<f32>, local: vec3<f32>, world_pos: vec3<f32>,
    richness: f32, seed: f32, t: f32, is_front: bool,
) -> vec4<f32> {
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
        let base = mix(pigment_nucleus(pigment), CHITIN_BASE, 0.3 + 0.7 * carnivore);
        return membrane_light(N, V, local, base, 0.6 + 0.4 * carnivore, 0.0, 1.3, is_front, 0.0, 0.0, seed);
    } else if kind == KIND_BRIDGE {
        return membrane_light(N, V, local * 0.3, pigment_base(pigment), 0.5, 0.0, 0.9, is_front, 0.0, 0.0, seed);
    } else if kind == KIND_FOOD_PLANT {
        let fresh = energy;
        return membrane_light(N, V, local, PLANT_LIGHT, 0.5 + 0.3 * fresh, 0.0, 0.9, is_front, 0.0, 0.0, seed);
    } else if kind == KIND_FOOD_CARRION {
        return membrane_light(N, V, local, CARRION_LIGHT, 0.8, 0.0, 1.0, is_front, 0.0, 0.0, seed);
    } else if kind == KIND_SNOW {
        return vec4<f32>(SNOW_LIGHT, 0.12);
    } else if kind == KIND_FLOOR {
        return vec4<f32>(floor_light(world_pos, richness, t), 1.0);
    }
    return vec4<f32>(1.0);
}

fn shade_dark(
    kind: u32, pigment: u32, energy: f32, shell: f32, state: f32, age: f32, dying: f32,
    N: vec3<f32>, V: vec3<f32>, local: vec3<f32>, world_pos: vec3<f32>,
    richness: f32, seed: f32, t: f32, is_front: bool,
) -> vec4<f32> {
    if kind == KIND_MEMBRANE {
        return membrane_shade(
            N, V, local / CELL_RADIUS,
            pigment_base(pigment), pigment_rim(pigment),
            shell, energy, 1.0, is_front, age, dying, seed,
        );
    } else if kind == KIND_NUCLEUS {
        let nuc = mix(pigment_nucleus(pigment), vec3<f32>(1.0), 0.1 * energy);
        let glow = 0.3 + 0.8 * energy;
        var col = interior_shade(N, V, nuc, glow);
        // cell_state ring: blue selfish, warm altruist, as a faint equator band.
        let band = 1.0 - smoothstep(0.03, 0.08, abs(local.z) / CELL_RADIUS);
        let ring = mix(RING_SELFISH, RING_ALTRUIST, state) * (0.35 + 0.35 * glow);
        col = mix(col, ring, 0.22 * band);
        return vec4<f32>(col, 1.0);
    } else if kind == KIND_STIGMA {
        return vec4<f32>(interior_shade(N, V, STIGMA_COLOR, 0.9), 1.0);
    } else if kind == KIND_BRISTLE {
        let carnivore = shell;
        let base = mix(mix(pigment_base(pigment), pigment_nucleus(pigment), 0.5), CHITIN_BASE, carnivore);
        let rim = mix(pigment_rim(pigment), CHITIN_RIM, carnivore * 0.8);
        return membrane_shade(
            N, V, local, base, rim,
            0.55 + 0.45 * carnivore, 0.2, 1.25, is_front, 0.0, 0.0, seed,
        );
    } else if kind == KIND_BRIDGE {
        return membrane_shade(
            N, V, local * 0.3,
            pigment_base(pigment), pigment_rim(pigment),
            0.5, 0.3, 0.8, is_front, 0.0, 0.0, seed,
        );
    } else if kind == KIND_FOOD_PLANT {
        let fresh = energy;
        return membrane_shade(
            N, V, local, PLANT_BASE * (0.45 + 0.45 * fresh), PLANT_RIM * 0.85,
            0.55, 0.5 * fresh, 0.85, is_front, 0.0, 0.0, seed,
        );
    } else if kind == KIND_FOOD_CARRION {
        return membrane_shade(
            N, V, local, CARRION_BASE, CARRION_RIM,
            0.85, 0.1, 1.2, is_front, 0.0, 0.0, seed,
        );
    } else if kind == KIND_SNOW {
        let ndv = clamp(dot(N, V), 0.0, 1.0);
        return vec4<f32>(SNOW_COLOR * (0.8 + 0.4 * ndv), 0.22);
    } else if kind == KIND_FLOOR {
        return vec4<f32>(floor_shade(world_pos, richness, t), 1.0);
    }
    return vec4<f32>(0.0, 0.0, 0.0, 1.0);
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
    let pigment = (tag >> 4u) & 15u;
    let energy = unpack6(tag, 8u);
    let shell = unpack6(tag, 14u);
    let state = unpack4(tag, 20u);
    let age = unpack4(tag, 24u);
    let dying = unpack4(tag, 28u);
    // Theme flag travels in the material's unused emissive channel
    // (`visual::theme`): 0 = darkfield, 1 = brightfield.
    let theme = pbr_input.material.emissive.r;

    let N = pbr_input.N;
    let V = pbr_input.V;
    let world_from_local = mesh_functions::get_world_from_local(in.instance_index);
    let local = (mesh_functions::get_local_from_world(in.instance_index) * in.world_position).xyz;
    let seed = instance_seed(world_from_local);
    let t = globals.time;
    let richness = pbr_input.material.base_color.r;
    let world_pos = in.world_position.xyz;

    var color: vec4<f32>;
    if theme > 0.5 {
        color = shade_light(kind, pigment, energy, shell, state, age, dying, N, V, local, world_pos, richness, seed, t, is_front);
    } else {
        color = shade_dark(kind, pigment, energy, shell, state, age, dying, N, V, local, world_pos, richness, seed, t, is_front);
    }

    var out: FragmentOutput;
    out.color = main_pass_post_lighting_processing(pbr_input, color);
    return out;
}
