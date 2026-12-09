use super::super::resources::GenHistory;
use super::super::sim_config::SimConfig;
use super::args::{center_xy, u64_opt, unknown_keys, usize_or};
use super::control::patch_config;
use super::filters::CellFilter;
use super::{control, edit, genes, observe, params, view};
use bioscape::mcp::{catalog, find_tool};
use bioscape::sim::World;
use bioscape::{
    EventCalendar, NeuronModel, MATING_RADIUS, MAX_SPEED, MIN_BIRTH_ENERGY, WORLD_MAP_SEED,
};
use rand::rngs::StdRng;
use rand::SeedableRng;
use serde_json::{json, Value};
use std::collections::HashSet;

fn world(n: usize) -> World {
    let mut rng = StdRng::seed_from_u64(3);
    World::new(
        &mut rng,
        WORLD_MAP_SEED,
        MATING_RADIUS,
        n,
        50,
        EventCalendar::default(),
    )
}

#[test]
fn every_catalog_tool_has_exactly_one_handler() {
    let handled: Vec<&str> = observe::NAMES
        .iter()
        .chain(control::NAMES)
        .chain(edit::NAMES)
        .chain(view::NAMES)
        .copied()
        .collect();
    let unique: HashSet<&str> = handled.iter().copied().collect();
    assert_eq!(unique.len(), handled.len(), "a tool name is handled twice");
    let listed: HashSet<&str> = catalog().iter().map(|t| t.name).collect();
    assert_eq!(unique, listed, "handlers and catalog drifted apart");
}

#[test]
fn filter_rejects_bad_shapes_and_detects_unbounded() {
    assert!(CellFilter::parse(Some(&json!([1]))).is_err());
    assert!(CellFilter::parse(Some(&json!({"cell_ids": [1, -2]}))).is_err());
    assert!(CellFilter::parse(Some(&json!({"x": 1.0}))).is_err());
    assert!(CellFilter::parse(Some(&json!({"neuron_model": "spiky"}))).is_err());
    let empty = CellFilter::parse(None).unwrap();
    assert!(empty.is_unbounded());
    let all = CellFilter::parse(Some(&json!({"all": true}))).unwrap();
    assert!(!all.is_unbounded());
    let narrowed = CellFilter::parse(Some(&json!({"min_energy": 10}))).unwrap();
    assert!(!narrowed.is_unbounded());
}

#[test]
fn filter_selects_by_ids_region_energy_and_sample() {
    let mut w = world(10);
    for (i, c) in w.cells.iter_mut().enumerate() {
        c.position = [i as f32 * 100.0, 0.0, 0.0];
        c.energy = i as f32 * 10.0;
        c.genome.neuron_model = if i % 2 == 0 {
            NeuronModel::Perceptron
        } else {
            NeuronModel::Izhikevich
        };
    }
    let ids = CellFilter::parse(Some(&json!({"cell_ids": [3, 7, 7, 999]}))).unwrap();
    assert_eq!(ids.select(&w), vec![3, 7]);
    let region = CellFilter::parse(Some(&json!({"x": 0.0, "y": 0.0, "radius": 150.0}))).unwrap();
    assert_eq!(region.select(&w), vec![0, 1]);
    // Toroidal: x = 900 is 120 units from x = -900 across the seam (world half 960).
    w.cells[9].position = [900.0, 0.0, 0.0];
    let seam = CellFilter::parse(Some(&json!({"x": -900.0, "y": 0.0, "radius": 150.0}))).unwrap();
    assert_eq!(seam.select(&w), vec![9]);
    let energy = CellFilter::parse(Some(&json!({"min_energy": 50, "max_energy": 70}))).unwrap();
    assert_eq!(energy.select(&w), vec![5, 6, 7]);
    let model = CellFilter::parse(Some(&json!({"neuron_model": "izhikevich"}))).unwrap();
    assert_eq!(model.select(&w), vec![1, 3, 5, 7, 9]);
    let sampled = CellFilter::parse(Some(&json!({"all": true, "sample": 4}))).unwrap();
    let picked = sampled.select(&w);
    assert_eq!(picked.len(), 4);
    assert!(
        picked.windows(2).all(|p| p[0] < p[1]),
        "sample keeps ascending order"
    );
}

#[test]
fn params_set_clamps_and_reports_applied() {
    let mut w = world(3);
    assert_eq!(
        params::set_value(&mut w, "predation_gain_mult", &json!(-5)).unwrap(),
        json!(0.0)
    );
    assert_eq!(w.predation_gain_mult, 0.0);
    assert_eq!(
        params::set_value(&mut w, "regrowth_enabled", &json!(true)).unwrap(),
        json!(true)
    );
    assert!(w.regrowth_enabled);
    assert!(params::set_value(&mut w, "regrowth_enabled", &json!(1)).is_err());
    assert_eq!(
        params::set_value(&mut w, "size_gate_mode", &json!("cell")).unwrap(),
        json!("cell")
    );
    assert_eq!(w.size_gate_mode, 1);
    assert!(params::set_value(&mut w, "size_gate_mode", &json!("huge")).is_err());
    assert_eq!(
        params::set_value(&mut w, "sexual_pref_lock", &json!(2.0)).unwrap(),
        json!(1.0)
    );
    assert!(w.cells.iter().all(|c| c.genome.sexual_pref == 1.0));
    assert_eq!(
        params::set_value(&mut w, "sexual_pref_lock", &Value::Null).unwrap(),
        Value::Null
    );
    assert_eq!(w.sexual_pref_lock, None);
    assert_eq!(
        params::set_value(&mut w, "mutation.sigma_speed", &json!(4.5)).unwrap(),
        json!(4.5)
    );
    assert_eq!(w.mutation_config.sigma_speed, 4.5);
    assert_eq!(
        params::set_value(&mut w, "max_population", &json!(0)).unwrap(),
        json!(1)
    );
    assert_eq!(
        params::set_value(&mut w, "max_population", &json!(40.0)).unwrap(),
        json!(40)
    );
    assert_eq!(w.max_population, 40);
    assert!(params::set_value(&mut w, "mutation.sigma_reward_weights", &json!([1, 2])).is_err());
    // Exactly representable in f32, so the echoed values compare equal.
    let nine = json!([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5]);
    assert_eq!(
        params::set_value(&mut w, "mutation.sigma_reward_weights", &nine).unwrap(),
        nine
    );
    assert!(params::set_value(&mut w, "no_such_param", &json!(1)).is_err());
}

#[test]
fn params_describe_covers_every_definition_with_current_values() {
    let mut w = world(2);
    w.food_factor_mult = 2.5;
    let described = params::describe(&w);
    assert_eq!(described.len(), params::definitions().len());
    let food = described
        .iter()
        .find(|d| d["name"] == "food_factor_mult")
        .unwrap();
    assert_eq!(food["value"], 2.5);
    assert_eq!(food["type"], "number");
    assert!(described
        .iter()
        .all(|d| d["description"].as_str().is_some_and(|s| !s.is_empty())));
    let names: HashSet<&str> = described
        .iter()
        .filter_map(|d| d["name"].as_str())
        .collect();
    assert_eq!(names.len(), described.len(), "parameter names are unique");
}

#[test]
fn genes_set_clamps_and_finish_keeps_birth_invariant() {
    let mut w = world(2);
    let speed = genes::find("max_speed").unwrap();
    assert_eq!(
        genes::set_gene(&mut w.cells[0].genome, &speed, &json!(1e9)).unwrap(),
        json!(MAX_SPEED)
    );
    let model = genes::find("neuron_model").unwrap();
    assert_eq!(
        genes::set_gene(&mut w.cells[0].genome, &model, &json!("Izhikevich")).unwrap(),
        json!("izhikevich")
    );
    assert_eq!(w.cells[0].genome.neuron_model, NeuronModel::Izhikevich);
    assert!(genes::set_gene(&mut w.cells[0].genome, &model, &json!("spiky")).is_err());
    let adhesion = genes::find("adhesion_type").unwrap();
    assert_eq!(
        genes::set_gene(&mut w.cells[0].genome, &adhesion, &json!(99)).unwrap(),
        json!(7)
    );
    let length = genes::find("body_length").unwrap();
    genes::set_gene(&mut w.cells[0].genome, &length, &json!(3.0)).unwrap();
    (length.phenotype.unwrap())(&mut w.cells[0]);
    assert_eq!(w.cells[0].phenotype.body_length, 3.0);
    let repro = genes::find("reproduce_at_energy").unwrap();
    let birth = genes::find("birth_energy").unwrap();
    genes::set_gene(&mut w.cells[0].genome, &repro, &json!(80.0)).unwrap();
    genes::set_gene(&mut w.cells[0].genome, &birth, &json!(150.0)).unwrap();
    genes::finish_cell_edit(&mut w, 0);
    assert_eq!(
        w.cells[0].genome.birth_energy, MIN_BIRTH_ENERGY,
        "birth ≤ (repro − margin)/2 floor"
    );
    assert!(
        genes::find("vision_fov").is_none(),
        "genes the GPU path ignores are not offered"
    );
    let described = genes::describe();
    assert_eq!(described.len(), genes::definitions().len());
}

#[test]
fn patch_config_merges_validates_and_removes_with_null() {
    let mut config = SimConfig::default();
    let merged = patch_config(
        &mut config,
        json!({"seed": 42, "max_population": 900, "maze": "easy", "size_gate": "cell"})
            .as_object()
            .unwrap(),
    )
    .unwrap();
    assert_eq!(config.seed, 42);
    assert_eq!(config.max_population, Some(900));
    assert_eq!(merged["maze"], "easy");
    patch_config(&mut config, json!({"maze": null}).as_object().unwrap()).unwrap();
    assert_eq!(config.maze, None);
    assert!(patch_config(
        &mut config,
        json!({"maze": "labyrinth"}).as_object().unwrap()
    )
    .is_err());
    assert!(patch_config(&mut config, json!({"bogus": 1}).as_object().unwrap()).is_err());
    assert!(patch_config(
        &mut config,
        json!({"initial_izhikevich_frac": 2}).as_object().unwrap()
    )
    .is_err());
    assert!(patch_config(
        &mut config,
        json!({"initial_cells": 0}).as_object().unwrap()
    )
    .is_err());
    assert_eq!(
        config.maze, None,
        "failed patches leave the config untouched"
    );
    assert_eq!(config.seed, 42);
}

#[test]
fn history_tail_thins_and_keeps_newest() {
    let w = world(2);
    let mut history = GenHistory::with_capacity(5);
    for g in 0..8 {
        history.record(&w, g);
    }
    assert_eq!(history.len(), 5, "capacity evicts the oldest");
    let all: Vec<u64> = history
        .tail(100, 1)
        .iter()
        .map(|r| r["gen"].as_u64().unwrap())
        .collect();
    assert_eq!(all, vec![3, 4, 5, 6, 7]);
    let thinned: Vec<u64> = history
        .tail(5, 2)
        .iter()
        .map(|r| r["gen"].as_u64().unwrap())
        .collect();
    assert_eq!(thinned, vec![3, 5, 7]);
    assert_eq!(history.tail(2, 1).len(), 2);
    history.clear();
    assert_eq!(history.len(), 0);
}

#[test]
fn args_accept_integral_floats_and_reject_negatives() {
    let args = json!({"a": 5.0, "b": -1, "c": 2.5, "x": 1.0, "y": 2.0});
    assert_eq!(u64_opt(&args, "a").unwrap(), Some(5));
    assert!(u64_opt(&args, "b").is_err());
    assert!(u64_opt(&args, "c").is_err());
    assert_eq!(u64_opt(&args, "missing").unwrap(), None);
    assert_eq!(usize_or(&args, "missing", 7).unwrap(), 7);
    assert_eq!(center_xy(&args).unwrap(), Some((1.0, 2.0)));
    assert!(center_xy(&json!({"x": 1.0})).is_err());
    let schema = find_tool("step").unwrap().input_schema;
    assert_eq!(
        unknown_keys(&json!({"ticks": 3, "tick": 4}), &schema),
        vec!["tick".to_string()]
    );
    assert!(unknown_keys(&json!({"ticks": 3}), &schema).is_empty());
}
