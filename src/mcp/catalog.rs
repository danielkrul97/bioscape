//! The tool catalog: names, descriptions and JSON schemas for everything an
//! agent can do to the running simulation. The renderer dispatches on these
//! names (`renderer::mcp::tools`); the bridge serves the list verbatim when
//! the renderer is offline. Keep the two in sync through this one list.

use serde_json::{json, Map, Value};

#[derive(Debug, Clone, PartialEq)]
pub struct ToolDef {
    pub name: &'static str,
    pub description: &'static str,
    pub input_schema: Value,
}

impl ToolDef {
    pub fn to_value(&self) -> Value {
        json!({
            "name": self.name,
            "description": self.description,
            "inputSchema": self.input_schema,
        })
    }
}

/// Guidance handed to the model with `initialize`.
pub const INSTRUCTIONS: &str =
    "Bioscape is a GPU evolution simulation (cells with CPPN-derived brains, \
genomes, bonds, predation, food fields) that the user watches live in a window. \
These tools read and steer that same running instance. Time: one generation = 600 ticks \
at 60 Hz simulated; `set_speed` multiplies real time, `pause`/`step` give tick-level control, \
`wait_for_generation` blocks until the sim advanced. Start with `get_status` and `get_params`; \
`get_stats` is the full per-generation picture, `get_history` the trend. Live parameters \
(`set_params`) take effect on the next tick; startup parameters (`set_config`) need `restart`. \
Edits to the population (`set_genes`, `set_energy`, `kill_cells`, `spawn_cells`) need a \
non-empty `filter` or `all: true`. `screenshot` returns the window as the user sees it. \
World is toroidal, x in [-960, 960], y in [-540, 540], z in [-100, 100].";

#[derive(Debug, Clone, Copy)]
enum Ty {
    Number,
    Integer,
    String,
    Boolean,
    Object,
    IntegerArray,
}

struct Param {
    name: &'static str,
    ty: Ty,
    description: &'static str,
    required: bool,
    choices: &'static [&'static str],
    schema: Option<Value>,
}

const fn p(name: &'static str, ty: Ty, description: &'static str) -> Param {
    Param {
        name,
        ty,
        description,
        required: false,
        choices: &[],
        schema: None,
    }
}

const fn req(name: &'static str, ty: Ty, description: &'static str) -> Param {
    Param {
        name,
        ty,
        description,
        required: true,
        choices: &[],
        schema: None,
    }
}

const fn choice(
    name: &'static str,
    description: &'static str,
    choices: &'static [&'static str],
    required: bool,
) -> Param {
    Param {
        name,
        ty: Ty::String,
        description,
        required,
        choices,
        schema: None,
    }
}

fn nested(name: &'static str, description: &'static str, required: bool, schema: Value) -> Param {
    Param {
        name,
        ty: Ty::Object,
        description,
        required,
        choices: &[],
        schema: Some(schema),
    }
}

fn param_schema(param: &Param) -> Value {
    if let Some(schema) = &param.schema {
        let mut schema = schema.clone();
        schema["description"] = Value::String(param.description.into());
        return schema;
    }
    let mut schema = match param.ty {
        Ty::Number => json!({"type": "number"}),
        Ty::Integer => json!({"type": "integer"}),
        Ty::String => json!({"type": "string"}),
        Ty::Boolean => json!({"type": "boolean"}),
        Ty::Object => json!({"type": "object"}),
        Ty::IntegerArray => json!({"type": "array", "items": {"type": "integer"}}),
    };
    schema["description"] = Value::String(param.description.into());
    if !param.choices.is_empty() {
        schema["enum"] = Value::Array(param.choices.iter().map(|c| json!(c)).collect());
    }
    schema
}

fn object_schema(params: &[Param]) -> Value {
    let mut properties = Map::new();
    let mut required = Vec::new();
    for param in params {
        properties.insert(param.name.to_string(), param_schema(param));
        if param.required {
            required.push(Value::String(param.name.into()));
        }
    }
    let mut schema =
        json!({"type": "object", "properties": properties, "additionalProperties": false});
    if !required.is_empty() {
        schema["required"] = Value::Array(required);
    }
    schema
}

fn tool(name: &'static str, description: &'static str, params: &[Param]) -> ToolDef {
    ToolDef {
        name,
        description,
        input_schema: object_schema(params),
    }
}

/// Cell selection shared by listing and editing tools.
pub fn filter_schema() -> Value {
    object_schema(&[
        p("cell_ids", Ty::IntegerArray, "Explicit cell ids."),
        p(
            "lineage_id",
            Ty::Integer,
            "Only cells of this founder lineage.",
        ),
        p(
            "species_id",
            Ty::Integer,
            "Only cells of this CPPN species (ids are reassigned every generation).",
        ),
        p(
            "kin_key",
            Ty::Integer,
            "Only cells sharing this kin key (clonal family).",
        ),
        p("x", Ty::Number, "Region centre x (with `y` and `radius`)."),
        p("y", Ty::Number, "Region centre y."),
        p(
            "radius",
            Ty::Number,
            "Region radius in world units (xy, toroidal).",
        ),
        p("min_energy", Ty::Number, "Keep cells with energy >= this."),
        p("max_energy", Ty::Number, "Keep cells with energy <= this."),
        p(
            "min_age",
            Ty::Integer,
            "Keep cells at least this many ticks old.",
        ),
        p(
            "max_age",
            Ty::Integer,
            "Keep cells at most this many ticks old.",
        ),
        p(
            "min_bonds",
            Ty::Integer,
            "Keep cells with at least this many bonds.",
        ),
        p(
            "max_bonds",
            Ty::Integer,
            "Keep cells with at most this many bonds.",
        ),
        p(
            "min_carnivore",
            Ty::Number,
            "Keep cells with carnivore_score >= this.",
        ),
        p(
            "max_carnivore",
            Ty::Number,
            "Keep cells with carnivore_score <= this.",
        ),
        choice(
            "neuron_model",
            "Keep cells with this neuron model.",
            &["perceptron", "izhikevich"],
            false,
        ),
        p(
            "sample",
            Ty::Integer,
            "After filtering, keep a uniformly random subset of this size.",
        ),
        p(
            "all",
            Ty::Boolean,
            "Explicitly select the whole population (required for edits without other keys).",
        ),
    ])
}

pub fn catalog() -> Vec<ToolDef> {
    let filter = filter_schema;
    vec![
        // ── observation ────────────────────────────────────────────────
        tool(
            "get_status",
            "Cheap snapshot: tick/generation/epoch, paused + speed, population, food, species and lineage counts, \
             maze, seed, population cap and GPU slot capacity, pending agent waits. Call this first.",
            &[],
        ),
        tool(
            "get_stats",
            "Full population statistics as JSON: energy, genome trait means/deviations (speed, vision, body, \
             carnivore, sexual_pref, altruism, align_gain, reproduce/birth energy…), brain size (hidden_n, CPPN \
             nodes/links), bond structure (bonded fraction, largest cluster), diversity (species, lineages, \
             behavioural entropy, speciation threshold), per-generation flows since the current generation \
             started (births, deaths, refused births, predation events and energy, bonds formed/broken, \
             crossover/reinjection), Price-equation terms of the last closed generation, resource field, \
             shocks, maze metrics. `include_brain=true` adds the mean effective rank of W1 (costs a GPU readback).",
            &[p("include_brain", Ty::Boolean, "Also compute brain_w1_rank_avg (slower). Default false.")],
        ),
        tool(
            "get_history",
            "Per-generation records kept since the window started (one compact row per finished generation: \
             cells, food, energy, births, deaths, predation, bonds, species, hidden_n, cppn nodes, largest cluster, \
             sexual_pref, carnivore…). Use it for trends instead of polling.",
            &[
                p("last", Ty::Integer, "Number of most recent generations to return (default 20, max 2000)."),
                p("every", Ty::Integer, "Keep every n-th row of that range (default 1)."),
            ],
        ),
        tool(
            "get_params",
            "All tunables with current values and descriptions: live parameters (`set_params`), mutation sigmas \
             (`set_params` with `mutation.` prefix), editable genes (`set_genes`) and startup config (`set_config`).",
            &[],
        ),
        tool(
            "list_cells",
            "Compact rows for cells matching `filter`, sorted. Row: id, position, energy, age, lineage, species, \
             bonds, key genes, hidden_n, cppn nodes.",
            &[
                nested("filter", "Selection; omit for the whole population.", false, filter()),
                choice(
                    "sort_by",
                    "Sort key (default energy).",
                    &[
                        "energy", "age", "hidden_n", "cppn_nodes", "carnivore", "speed", "vision", "bonds",
                        "x", "y", "z", "species", "lineage", "random", "sexual_pref", "align_gain",
                    ],
                    false,
                ),
                p("descending", Ty::Boolean, "Default true."),
                p("limit", Ty::Integer, "Rows to return (default 20, max 500)."),
            ],
        ),
        tool(
            "get_cell",
            "One cell in detail: physics, energy, age, lineage/species/kin, bonds, genome genes, phenotype, \
             last brain outputs. `full=true` returns the complete JSON export (whole genome incl. brain \
             weights and CPPN; large).",
            &[
                req("cell_id", Ty::Integer, "Stable cell id."),
                p("full", Ty::Boolean, "Full JSON export instead of the summary."),
            ],
        ),
        tool(
            "get_selected_cell",
            "The cell the user has selected in the inspector window (clicked), or null. Shared context between \
             the user and you.",
            &[],
        ),
        tool(
            "get_species",
            "Per-species breakdown: count, mean energy/age/hidden_n/cppn nodes/carnivore, representative cell id. \
             Species ids are recomputed every generation.",
            &[p("limit", Ty::Integer, "Largest species to return (default 20).")],
        ),
        tool(
            "get_lineages",
            "Per-founder-lineage breakdown: count, mean energy, oldest member, first generation seen.",
            &[p("limit", Ty::Integer, "Largest lineages to return (default 20).")],
        ),
        tool(
            "get_events",
            "Active environmental shocks (hazard pulse / climate shift / food crash) with envelope and centre, \
             the next scheduled ones, seasonal food density factor and maze state.",
            &[p("upcoming", Ty::Integer, "How many future scheduled shocks to list (default 10).")],
        ),
        tool(
            "screenshot",
            "Capture the simulation window exactly as the user sees it. Saves a PNG under screenshots/ and \
             returns the path plus (by default) the image inline so you can look at it.",
            &[
                p("inline", Ty::Boolean, "Return the PNG as an image block (default true)."),
                p("path", Ty::String, "Custom output path (.png); default screenshots/mcp_gen<N>_tick<T>.png."),
            ],
        ),
        // ── time control ───────────────────────────────────────────────
        tool("pause", "Pause simulated time (rendering continues).", &[]),
        tool("resume", "Resume simulated time at the current speed.", &[]),
        tool(
            "set_speed",
            "Set the simulation speed multiplier (1 = real time, 60 ticks/s). Clamped to [0.0625, 1000]; \
             the renderer caps ticks per frame so very high values run as fast as the GPU allows. Unpauses.",
            &[req("multiplier", Ty::Number, "Speed multiplier.")],
        ),
        tool(
            "step",
            "Pause (if running) and advance exactly N ticks synchronously, then return the clock. Max 600 \
             ticks (one generation) per call.",
            &[p("ticks", Ty::Integer, "Ticks to advance (default 1).")],
        ),
        tool(
            "wait_for_generation",
            "Block until the simulation reaches a generation, then return the clock and whether it was \
             reached before the timeout (a timeout is not an error — call again). Resumes a paused sim \
             unless `resume=false`.",
            &[
                p("generations", Ty::Integer, "Wait this many generations from now (default 1)."),
                p("target_generation", Ty::Integer, "Absolute generation to wait for (overrides `generations`)."),
                p("timeout_s", Ty::Number, "Max seconds to wait (default 60, max 600)."),
                p("resume", Ty::Boolean, "Unpause if paused (default true)."),
            ],
        ),
        // ── parameters ─────────────────────────────────────────────────
        tool(
            "set_params",
            "Set live simulation parameters (effective next tick; survive until restart). Keys and ranges: \
             see `get_params`. Mutation sigmas use the `mutation.` prefix (e.g. `mutation.sigma_speed`). \
             Values are clamped to their valid range; the response reports the applied values.",
            &[req("params", Ty::Object, "Map of parameter name → value (number, boolean, string or null).")],
        ),
        tool(
            "set_config",
            "Set startup configuration (seed, map_seed, initial_cells, max_population, mating_radius, maze, \
             initial_izhikevich_frac, theme and the parameter overrides listed by `get_params`). Applies at \
             the next `restart`; `persist=true` also writes bioscape.json so the next launch uses it.",
            &[
                req("config", Ty::Object, "Map of config key → value; null removes an override."),
                p("persist", Ty::Boolean, "Write bioscape.json (default false)."),
            ],
        ),
        tool(
            "restart",
            "Restart the simulation in place from the startup config (optionally with a new seed): fresh \
             founders, generation 0, same window. Camera and speed are kept. Waits for the rebuild.",
            &[
                p("seed", Ty::Integer, "New RNG seed (also stored in the config)."),
                p("config", Ty::Object, "Config overrides applied before restarting (same keys as set_config)."),
            ],
        ),
        tool(
            "set_maze",
            "Replace the world with a voxel maze of the given difficulty (walls, goal zone, no toroidal wrap) \
             or remove it. Cells keep their positions.",
            &[
                choice("difficulty", "Maze difficulty or `off`.", &["off", "easy", "medium", "hard"], true),
                p("seed", Ty::Integer, "Layout seed (default: walks from the world map seed)."),
            ],
        ),
        tool(
            "trigger_shock",
            "Schedule an environmental shock starting now: `hazard_pulse` drains energy (local sphere or \
             global), `climate_shift` offsets temperature, `food_crash` cuts food density.",
            &[
                choice("kind", "Shock kind.", &["hazard_pulse", "climate_shift", "food_crash"], true),
                p("duration_gens", Ty::Integer, "Active generations (default 10)."),
                p("ramp_gens", Ty::Integer, "Rise/fall ramp in generations (default 2)."),
                p("intensity", Ty::Number, "Envelope peak, typically 0.3–1 (default 1)."),
                p("x", Ty::Number, "Centre x for a local shock (omit both for global)."),
                p("y", Ty::Number, "Centre y for a local shock."),
                p("radius", Ty::Number, "Radius of a local shock (default 200)."),
            ],
        ),
        // ── world edits ────────────────────────────────────────────────
        tool(
            "spawn_food",
            "Drop food. With `x`,`y`: a cluster around that point; without: uniformly random positions.",
            &[
                p("x", Ty::Number, "Cluster centre x."),
                p("y", Ty::Number, "Cluster centre y."),
                p("z", Ty::Number, "Cluster centre z (default 0)."),
                p("count", Ty::Integer, "Food items (default 20, max 5000)."),
                p("radius", Ty::Number, "Cluster radius (default 30)."),
                choice("kind", "plant (default) or carrion.", &["plant", "carrion"], false),
            ],
        ),
        tool(
            "clear_food",
            "Remove a fraction of the food, everywhere or inside a region. Food regrows normally afterwards.",
            &[
                p("fraction", Ty::Number, "Fraction to remove, 0–1 (default 1)."),
                p("x", Ty::Number, "Region centre x (with `y` and `radius`)."),
                p("y", Ty::Number, "Region centre y."),
                p("radius", Ty::Number, "Region radius."),
            ],
        ),
        tool(
            "spawn_cells",
            "Add cells: random genomes, or clones of an existing cell's genome (optionally mutated with the \
             current mutation config). Each spawn founds a new lineage. Refused when the GPU slot capacity \
             (see get_status) is full.",
            &[
                p("count", Ty::Integer, "Cells to add (default 1, max 500)."),
                p("x", Ty::Number, "Centre x (omit for random positions)."),
                p("y", Ty::Number, "Centre y."),
                p("z", Ty::Number, "Centre z (default 0)."),
                p("radius", Ty::Number, "Scatter radius around the centre (default 20)."),
                p("from_cell_id", Ty::Integer, "Copy this cell's genome (brain read back from the GPU)."),
                p("mutate", Ty::Boolean, "Mutate the copied genome (default false)."),
                p("energy", Ty::Number, "Starting energy (default: the genome's birth energy ×2)."),
            ],
        ),
        tool(
            "set_energy",
            "Set or shift the energy of matching cells (feed or starve). Energy is clamped to [0, storage cap]; \
             0 kills at the next tick.",
            &[
                nested("filter", "Which cells (non-empty, or `all: true`).", true, filter()),
                p("value", Ty::Number, "Absolute energy to set."),
                p("delta", Ty::Number, "Amount to add (negative to drain)."),
            ],
        ),
        tool(
            "kill_cells",
            "Kill matching cells (energy → 0; they die and drop carrion on the next tick).",
            &[nested("filter", "Which cells (non-empty, or `all: true`).", true, filter())],
        ),
        tool(
            "set_genes",
            "Overwrite genome genes on matching cells (clamped to the gene's range; GPU-resident copies are \
             re-uploaded). Gene names and ranges: `get_params`. Heritable — offspring inherit the edit.",
            &[
                nested("filter", "Which cells (non-empty, or `all: true`).", true, filter()),
                req("genes", Ty::Object, "Map gene name → value (numbers; neuron_model takes a string)."),
            ],
        ),
        tool(
            "spawn_coop_food",
            "Place a cooperative food node that pays out only when several cells arrive together.",
            &[req("x", Ty::Number, "x"), req("y", Ty::Number, "y"), p("z", Ty::Number, "z (default 0)")],
        ),
        tool(
            "pheromone_burst",
            "Inject pheromone (channel 0, the slow mating-friendly one) around a point.",
            &[
                req("x", Ty::Number, "x"),
                req("y", Ty::Number, "y"),
                p("z", Ty::Number, "z (default 0)"),
                p("strength", Ty::Number, "Source strength per stencil cell (default 8)."),
            ],
        ),
        // ── persistence ────────────────────────────────────────────────
        tool(
            "save_checkpoint",
            "Write a binary checkpoint of the whole world (cells, brains read back from the GPU, fields, \
             clock). Default path data/checkpoints/mcp_gen<N>_tick<T>.bin.",
            &[p("path", Ty::String, "Output path.")],
        ),
        tool(
            "load_checkpoint",
            "Replace the running world with a checkpoint (same binary format/version). Waits for the rebuild.",
            &[req("path", Ty::String, "Checkpoint path.")],
        ),
        tool(
            "export_cell",
            "Write one cell's complete JSON (genome, brain weights read back from the GPU, CPPN, state) to a \
             file. Default path data/cells/cell_<id>_age<A>_lin<L>.json.",
            &[req("cell_id", Ty::Integer, "Cell id."), p("path", Ty::String, "Output path.")],
        ),
        // ── view ───────────────────────────────────────────────────────
        tool("get_camera", "Orbit camera state: target, yaw, pitch, zoom scale, follow target.", &[]),
        tool(
            "set_camera",
            "Move the orbit camera. `scale` is zoom (0.05 close … 2 whole world), yaw/pitch in radians \
             (pitch 0.05 horizon … 1.52 top-down), x/y/z the orbit target, fov_deg the lens (default 26).",
            &[
                p("scale", Ty::Number, "Zoom scale."),
                p("yaw", Ty::Number, "Yaw (rad)."),
                p("pitch", Ty::Number, "Pitch (rad)."),
                p("x", Ty::Number, "Target x."),
                p("y", Ty::Number, "Target y."),
                p("z", Ty::Number, "Target z (-100 floor … 100)."),
                p("fov_deg", Ty::Number, "Vertical field of view in degrees (10 tele … 75 wide)."),
            ],
        ),
        tool(
            "look_at_cell",
            "Point the camera at a cell (and optionally keep following it). Call with no `cell_id` to stop following.",
            &[
                p("cell_id", Ty::Integer, "Cell to look at."),
                p("scale", Ty::Number, "Zoom scale to apply (e.g. 0.15 for a close-up)."),
                p("follow", Ty::Boolean, "Keep the camera on the cell every frame (default false)."),
            ],
        ),
        tool(
            "select_cell",
            "Open the inspector window on a cell for the user (highlight ring + live brain panel). No \
             `cell_id` clears the selection.",
            &[p("cell_id", Ty::Integer, "Cell to select.")],
        ),
        tool(
            "set_view",
            "Toggle visual overlays and theme in the window.",
            &[
                choice("theme", "dark (darkfield) or light (brightfield).", &["dark", "light"], false),
                p("stats_overlay", Ty::Boolean, "Show the HUD numbers."),
                p("vibration_overlay", Ty::Boolean, "Show vibration rings."),
                p("whiskers", Ty::Boolean, "Show whisker proximity rays."),
                p("food", Ty::Boolean, "Draw food (the sim keeps it either way)."),
                p("world_map", Ty::Boolean, "Show the food-richness floor map."),
            ],
        ),
    ]
}

pub fn find_tool(name: &str) -> Option<ToolDef> {
    catalog().into_iter().find(|t| t.name == name)
}

/// The catalog as `tools/list` serves it.
pub fn catalog_values() -> Vec<Value> {
    catalog().iter().map(ToolDef::to_value).collect()
}
