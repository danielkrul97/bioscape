use super::*;
use crate::sim::World;
use crate::{EventCalendar, ShockEvent, MATING_RADIUS, WORLD_MAP_SEED};
use rand::rngs::StdRng;
use rand::SeedableRng;

fn small_world(n: usize) -> World {
    let mut rng = StdRng::seed_from_u64(7);
    World::new(
        &mut rng,
        WORLD_MAP_SEED,
        MATING_RADIUS,
        n,
        100,
        EventCalendar::default(),
    )
}

#[test]
fn population_summary_reflects_the_world() {
    let mut world = small_world(20);
    world.births_gen = 3;
    world.predation_events_gen = 5;
    let v = population_summary(&world, false);
    assert_eq!(v["population"]["cells"], 20);
    assert_eq!(v["population"]["food"], world.foods.len());
    assert_eq!(v["population"]["gpu_slot_capacity"], Value::Null);
    let speed = v["genes"]["max_speed"]["mean"].as_f64().unwrap();
    assert!((30.0..=90.0).contains(&speed), "founder speed mean {speed}");
    assert_eq!(v["flows_this_generation"]["births"], 3);
    assert_eq!(v["flows_this_generation"]["predation_events"], 5);
    assert_eq!(v["structure"]["largest_cluster"], 1);
    assert_eq!(v["structure"]["bonded_frac"], 0.0);
    assert_eq!(v["diversity"]["lineages"], 20);
    assert!(v["diversity"]["species"].as_u64().unwrap() >= 1);
    assert!(v["brain"].get("w1_rank_avg").is_none());
    assert!(v["price_last_generation"]["hidden_n"]["total"].is_number());
    assert_eq!(v["ecology"]["maze"]["active"], false);
    let with_brain = population_summary(&world, true);
    assert!(with_brain["brain"]["w1_rank_avg"].is_number());
}

#[test]
fn population_summary_handles_an_empty_world() {
    let mut world = small_world(5);
    world.cells.clear();
    let v = population_summary(&world, true);
    assert_eq!(v["population"]["cells"], 0);
    assert_eq!(v["energy"]["mean"], 0.0);
    assert_eq!(v["energy"]["min"], 0.0, "non-finite folds are rounded to 0");
    assert_eq!(v["diversity"]["species"], 0);
    assert_eq!(v["structure"]["largest_cluster"], 0);
}

#[test]
fn gen_record_labels_the_finished_generation_and_resets_follow() {
    let mut world = small_world(10);
    world.clock.generation = 4;
    world.births_gen = 11;
    world.deaths_gen = 2;
    world.xover_count_gen = 6;
    let row = gen_record(&world, 3);
    assert_eq!(row["gen"], 3);
    assert_eq!(row["births"], 11);
    assert_eq!(row["deaths"], 2);
    assert_eq!(row["xover_count"], 6);
    assert_eq!(row["cells"], 10);
    world.reset_generation_counters();
    assert_eq!(world.births_gen, 0);
    assert_eq!(world.deaths_gen, 0);
    assert_eq!(world.xover_count_gen, 0);
    assert_eq!(gen_record(&world, 4)["births"], 0);
}

#[test]
fn cell_views_match_the_cell() {
    let world = small_world(3);
    let cell = &world.cells[1];
    let row = cell_row(cell);
    assert_eq!(row["id"], cell.cell_id);
    assert_eq!(row["lineage"], cell.lineage_id);
    assert_eq!(row["hidden_n"], cell.genome.brain.hidden_n);
    let full = cell_summary(&world, 1);
    assert_eq!(full["id"], cell.cell_id);
    assert_eq!(full["slot"], 1);
    assert_eq!(
        full["genome"]["max_speed"],
        round(cell.genome.max_speed as f64)
    );
    assert_eq!(full["bonds"], Value::Array(vec![]));
    assert_eq!(
        full["brain"]["last_outputs"].as_array().unwrap().len(),
        cell.last_outputs.len()
    );
    assert_eq!(full["genome"]["neuron_model"], "perceptron");
}

#[test]
fn breakdowns_partition_the_population() {
    let mut world = small_world(12);
    for (i, c) in world.cells.iter_mut().enumerate() {
        c.species_id = (i % 3) as u32;
    }
    let species = species_breakdown(&world, 2);
    assert_eq!(species["total_groups"], 3);
    assert_eq!(species["groups"].as_array().unwrap().len(), 2);
    assert_eq!(species["groups"][0]["count"], 4);
    assert_eq!(species["groups"][0]["lineages"], 4);
    let lineages = lineage_breakdown(&world, 100);
    assert_eq!(lineages["total_groups"], 12);
    let total: u64 = lineages["groups"]
        .as_array()
        .unwrap()
        .iter()
        .map(|g| g["count"].as_u64().unwrap())
        .sum();
    assert_eq!(total, 12);
}

#[test]
fn events_summary_splits_active_and_upcoming() {
    let mut world = small_world(2);
    world.clock.generation = 10;
    let mk = |start: u64, kind: ShockKind| ShockEvent {
        kind,
        start_gen: start,
        duration_gen: 5,
        ramp_gens: 1,
        intensity: 0.8,
        center_xy: Some([10.0, 20.0]),
        radius: Some(100.0),
    };
    world.events.events.push(mk(8, ShockKind::HazardPulse));
    world.events.events.push(mk(30, ShockKind::FoodCrash));
    world.events.events.push(mk(20, ShockKind::ClimateShift));
    world.events.events.push(mk(1, ShockKind::FoodCrash));
    let v = events_summary(&world, 1);
    let active = v["shocks"]["active"].as_array().unwrap();
    assert_eq!(active.len(), 1);
    assert_eq!(active[0]["kind"], "hazard_pulse");
    assert!(active[0]["envelope_now"].as_f64().unwrap() > 0.0);
    let upcoming = v["shocks"]["upcoming"].as_array().unwrap();
    assert_eq!(upcoming.len(), 1);
    assert_eq!(upcoming[0]["start_gen"], 20, "soonest first");
    assert_eq!(upcoming[0]["envelope_now"], 0.0);
    assert_eq!(v["shocks"]["scheduled_total"], 4);
}

#[test]
fn name_parsers_round_trip() {
    for kind in [
        ShockKind::HazardPulse,
        ShockKind::ClimateShift,
        ShockKind::FoodCrash,
    ] {
        assert_eq!(parse_shock_kind(shock_kind_name(kind)), Some(kind));
    }
    assert_eq!(parse_shock_kind("Hazard"), Some(ShockKind::HazardPulse));
    assert_eq!(parse_shock_kind("nope"), None);
    for model in [NeuronModel::Perceptron, NeuronModel::Izhikevich] {
        assert_eq!(parse_neuron_model(neuron_model_name(model)), Some(model));
    }
    assert_eq!(
        parse_neuron_model("IZHIKEVICH"),
        Some(NeuronModel::Izhikevich)
    );
    assert_eq!(parse_neuron_model("2"), None);
}

#[test]
fn round_keeps_four_decimals_and_zeroes_non_finite() {
    assert_eq!(round(1.23456789), 1.2346);
    assert_eq!(round(f64::NAN), 0.0);
    assert_eq!(round(f64::INFINITY), 0.0);
    assert_eq!(round(-2.0), -2.0);
}
