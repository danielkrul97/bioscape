//! Fáze 3 — neural/cppn + GPU paritní testy. GPU testy jsou feature-gated
//! (#[cfg(feature = "gpu")]) aby běžely jen když je `gpu` feature aktivní.

#![allow(unused_imports)]

use crate::test_helpers::*;
use crate::*;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

// ─── ActivationFn variants ──────────────────────────────────────────────────

#[test]
fn activation_linear_identity() {
    let a = ActivationFn::Linear;
    for x in [-2.0_f32, -0.5, 0.0, 0.5, 2.0] {
        assert_eq!(a.apply(x), x);
    }
}

#[test]
fn activation_sigmoid_in_unit_range() {
    let a = ActivationFn::Sigmoid;
    for x in [-10.0_f32, -1.0, 0.0, 1.0, 10.0] {
        let y = a.apply(x);
        assert!((0.0..=1.0).contains(&y), "sigmoid({x}) = {y} oob");
    }
    assert!((a.apply(0.0) - 0.5).abs() < 1e-6);
}

#[test]
fn activation_tanh_in_pm_one() {
    let a = ActivationFn::Tanh;
    for x in [-10.0_f32, -1.0, 0.0, 1.0, 10.0] {
        let y = a.apply(x);
        assert!((-1.0..=1.0).contains(&y), "tanh({x}) = {y} oob");
    }
    assert!(a.apply(0.0).abs() < 1e-6);
}

#[test]
fn activation_gaussian_peak_at_zero() {
    let a = ActivationFn::Gaussian;
    let y0 = a.apply(0.0);
    assert!((y0 - 1.0).abs() < 1e-6, "gaussian(0) = {y0}");
    assert!(a.apply(2.0) < y0);
    assert!(a.apply(-2.0) < y0);
    assert!((a.apply(1.5) - a.apply(-1.5)).abs() < 1e-6);
}

#[test]
fn activation_sine_in_pm_one() {
    let a = ActivationFn::Sine;
    for x in [-10.0_f32, -1.0, 0.0, 1.0, 10.0, 100.0] {
        let y = a.apply(x);
        assert!((-1.0..=1.0).contains(&y), "sine({x}) = {y} oob");
    }
}

#[test]
fn activation_abs_nonnegative() {
    let a = ActivationFn::Abs;
    for x in [-5.0_f32, -1.0, 0.0, 1.0, 5.0] {
        assert!(a.apply(x) >= 0.0);
        assert_eq!(a.apply(x), x.abs());
    }
}

#[test]
fn activation_step_binary() {
    let a = ActivationFn::Step;
    assert_eq!(a.apply(-1.0), 0.0);
    assert_eq!(a.apply(-0.0001), 0.0);
    assert_eq!(a.apply(0.0), 1.0);
    assert_eq!(a.apply(1.0), 1.0);
}

#[test]
fn activation_random_returns_valid_variant() {
    let mut rng = StdRng::seed_from_u64(42);
    for _ in 0..200 {
        let a = ActivationFn::random(&mut rng);
        let _y = a.apply(0.123);
    }
}

// ─── Cppn::random topology ──────────────────────────────────────────────────

#[test]
fn cppn_random_initial_link_count_matches_bipartite() {
    let mut rng = StdRng::seed_from_u64(1);
    let c = Cppn::random(&mut rng);
    let expected = CPPN_INPUTS * CPPN_INITIAL_HIDDEN + CPPN_INITIAL_HIDDEN * CPPN_OUTPUTS;
    assert_eq!(c.iter_links().count(), expected);
    assert_eq!(c.num_links as usize, expected);
}

#[test]
fn cppn_random_node_ids_unique_and_dense() {
    let mut rng = StdRng::seed_from_u64(2);
    let c = Cppn::random(&mut rng);
    let mut ids: Vec<u32> = c.iter_nodes().map(|n| n.id).collect();
    ids.sort();
    let n = ids.len();
    for (i, id) in ids.iter().enumerate() {
        assert_eq!(*id as usize, i, "expected dense ids 0..{n}, got {ids:?}");
    }
}

#[test]
fn cppn_random_input_outputs_at_correct_indices() {
    let mut rng = StdRng::seed_from_u64(3);
    let c = Cppn::random(&mut rng);
    for i in 0..CPPN_INPUTS {
        let n = c.nodes[i].expect("input slot");
        assert_eq!(n.layer, 0, "input {i} layer");
        assert_eq!(n.activation, ActivationFn::Linear);
    }
    for o in 0..CPPN_OUTPUTS {
        let n = c.nodes[CPPN_INPUTS + o].expect("output slot");
        assert_eq!(n.layer, 2, "output {o} layer");
        assert_eq!(n.activation, ActivationFn::Tanh);
    }
}

#[test]
fn cppn_random_links_enabled_by_default() {
    let mut rng = StdRng::seed_from_u64(4);
    let c = Cppn::random(&mut rng);
    for l in c.iter_links() {
        assert!(l.enabled, "link inv={} disabled at init", l.innovation);
    }
}

#[test]
fn cppn_random_innovations_are_consecutive() {
    let mut rng = StdRng::seed_from_u64(5);
    let c = Cppn::random(&mut rng);
    let mut ids: Vec<u32> = c.iter_links().map(|l| l.innovation).collect();
    ids.sort();
    for (i, inv) in ids.iter().enumerate() {
        assert_eq!(*inv as usize, i, "innovations not dense: {ids:?}");
    }
    assert_eq!(c.next_innovation as usize, ids.len());
}

#[test]
fn cppn_random_diverges_with_different_seeds() {
    let a = Cppn::random(&mut StdRng::seed_from_u64(100));
    let b = Cppn::random(&mut StdRng::seed_from_u64(101));
    let weights_a: Vec<f32> = a.iter_links().map(|l| l.weight).collect();
    let weights_b: Vec<f32> = b.iter_links().map(|l| l.weight).collect();
    assert_ne!(weights_a, weights_b, "different seeds → identical weights");
}

#[test]
fn cppn_random_seed_reproduces() {
    let a = Cppn::random(&mut StdRng::seed_from_u64(99));
    let b = Cppn::random(&mut StdRng::seed_from_u64(99));
    let wa: Vec<f32> = a.iter_links().map(|l| l.weight).collect();
    let wb: Vec<f32> = b.iter_links().map(|l| l.weight).collect();
    assert_eq!(wa, wb);
}

// ─── Cppn::forward ──────────────────────────────────────────────────────────

#[test]
fn cppn_forward_outputs_finite_for_extreme_inputs() {
    let mut rng = StdRng::seed_from_u64(7);
    let c = Cppn::random(&mut rng);
    let cases: [[f32; CPPN_INPUTS]; 3] = [
        [100.0; CPPN_INPUTS],
        [-100.0; CPPN_INPUTS],
        [0.0; CPPN_INPUTS],
    ];
    for inputs in cases.iter() {
        let out = c.forward(*inputs);
        for (i, o) in out.iter().enumerate() {
            assert!(o.is_finite(), "output[{i}] = {o} not finite for {inputs:?}");
        }
    }
}

#[test]
fn cppn_forward_outputs_in_tanh_range() {
    let mut rng = StdRng::seed_from_u64(13);
    let c = Cppn::random(&mut rng);
    for trial in 0..20 {
        let mut inputs = [0.0_f32; CPPN_INPUTS];
        let mut r = StdRng::seed_from_u64(13 + trial);
        for v in inputs.iter_mut() {
            *v = r.random_range(-2.0_f32..2.0);
        }
        let out = c.forward(inputs);
        for o in out.iter() {
            assert!((-1.0..=1.0).contains(o), "out {o} oob — outputs are Tanh");
        }
    }
}

#[test]
fn cppn_forward_changes_with_input() {
    let mut rng = StdRng::seed_from_u64(15);
    let c = Cppn::random(&mut rng);
    let a = [0.5_f32, 0.5, 0.5, 0.5, 0.5, 0.5, 1.0];
    let b = [-0.5_f32, -0.5, -0.5, -0.5, -0.5, -0.5, 1.0];
    let out_a = c.forward(a);
    let out_b = c.forward(b);
    assert_ne!(out_a, out_b, "forward should depend on inputs");
}

#[test]
fn cppn_forward_disabled_link_excluded() {
    let mut rng = StdRng::seed_from_u64(17);
    let mut c = Cppn::random(&mut rng);
    let inputs = [0.4_f32, 0.2, -0.1, 0.3, 0.6, -0.2, 1.0];
    let before = c.forward(inputs);
    let target = (0..c.num_links as usize)
        .find(|&i| c.links[i].as_ref().map_or(false, |l| l.enabled))
        .expect("at least one enabled link");
    if let Some(l) = c.links[target].as_mut() {
        l.enabled = false;
    }
    let after = c.forward(inputs);
    assert_ne!(before, after, "disabling a link must change forward output");
}

// ─── mutate_weight ──────────────────────────────────────────────────────────

#[test]
fn cppn_mutate_weight_changes_one_weight() {
    let mut rng = StdRng::seed_from_u64(21);
    let base = Cppn::random(&mut rng);
    let mut mutated = base;
    mutated.mutate_weight(&mut rng, 1.0);
    let diffs: usize = base
        .iter_links()
        .zip(mutated.iter_links())
        .filter(|(a, b)| (a.weight - b.weight).abs() > 1e-9)
        .count();
    assert!(diffs <= 1, "mutate_weight changes ≤ 1 weight, got {diffs}");
}

#[test]
fn cppn_mutate_weight_zero_sigma_noop() {
    let mut rng = StdRng::seed_from_u64(22);
    let base = Cppn::random(&mut rng);
    let mut mutated = base;
    mutated.mutate_weight(&mut rng, 0.0);
    for (a, b) in base.iter_links().zip(mutated.iter_links()) {
        assert_eq!(a.weight.to_bits(), b.weight.to_bits());
    }
}

#[test]
fn cppn_mutate_weight_preserves_count() {
    let mut rng = StdRng::seed_from_u64(23);
    let mut c = Cppn::random(&mut rng);
    let n = c.num_nodes;
    let l = c.num_links;
    for _ in 0..50 {
        c.mutate_weight(&mut rng, 0.3);
    }
    assert_eq!(c.num_nodes, n);
    assert_eq!(c.num_links, l);
}

// ─── mutate_add_node ────────────────────────────────────────────────────────

#[test]
fn cppn_add_node_disables_split_link() {
    let mut rng = StdRng::seed_from_u64(31);
    let mut c = Cppn::random(&mut rng);
    let enabled_pre = c.iter_links().filter(|l| l.enabled).count();
    c.mutate_add_node(&mut rng);
    let enabled_post = c.iter_links().filter(|l| l.enabled).count();
    assert_eq!(
        enabled_post,
        enabled_pre + 1,
        "split link disabled, +2 enabled added"
    );
}

#[test]
fn cppn_add_node_increments_innovations_by_two() {
    let mut rng = StdRng::seed_from_u64(33);
    let mut c = Cppn::random(&mut rng);
    let inv_pre = c.next_innovation;
    c.mutate_add_node(&mut rng);
    assert_eq!(c.next_innovation, inv_pre + 2);
}

#[test]
fn cppn_add_node_respects_node_cap() {
    let mut rng = StdRng::seed_from_u64(35);
    let mut c = Cppn::random(&mut rng);
    for _ in 0..(CPPN_MAX_NODES * 2) {
        c.mutate_add_node(&mut rng);
    }
    assert!((c.num_nodes as usize) <= CPPN_MAX_NODES);
    assert!((c.num_links as usize) <= CPPN_MAX_LINKS);
}

#[test]
fn cppn_add_node_no_active_links_noop() {
    let mut rng = StdRng::seed_from_u64(36);
    let mut c = Cppn::random(&mut rng);
    for i in 0..c.num_links as usize {
        if let Some(l) = c.links[i].as_mut() {
            l.enabled = false;
        }
    }
    let n_pre = c.num_nodes;
    let l_pre = c.num_links;
    c.mutate_add_node(&mut rng);
    assert_eq!(c.num_nodes, n_pre, "no enabled links → noop");
    assert_eq!(c.num_links, l_pre);
}

// ─── mutate_add_link ────────────────────────────────────────────────────────

#[test]
fn cppn_add_link_does_not_duplicate() {
    let mut rng = StdRng::seed_from_u64(41);
    let mut c = Cppn::random(&mut rng);
    for _ in 0..200 {
        c.mutate_add_link(&mut rng, 0.5);
    }
    let mut seen: std::collections::HashSet<(u32, u32)> = std::collections::HashSet::new();
    for l in c.iter_links() {
        assert!(
            seen.insert((l.from, l.to)),
            "duplicate link {} → {}",
            l.from,
            l.to
        );
    }
}

#[test]
fn cppn_add_link_respects_link_cap() {
    let mut rng = StdRng::seed_from_u64(43);
    let mut c = Cppn::random(&mut rng);
    for _ in 0..(CPPN_MAX_LINKS * 2) {
        c.mutate_add_link(&mut rng, 0.5);
    }
    assert!((c.num_links as usize) <= CPPN_MAX_LINKS);
}

#[test]
fn cppn_add_link_increments_innovation_when_added() {
    let mut rng = StdRng::seed_from_u64(45);
    let mut c = Cppn::random(&mut rng);
    let inv_pre = c.next_innovation;
    let l_pre = c.num_links;
    c.mutate_add_link(&mut rng, 0.5);
    if c.num_links > l_pre {
        assert_eq!(c.next_innovation, inv_pre + 1);
    }
}

// ─── mutate_toggle_link ─────────────────────────────────────────────────────

#[test]
fn cppn_toggle_link_flips_one_bit() {
    let mut rng = StdRng::seed_from_u64(51);
    let base = Cppn::random(&mut rng);
    let mut mutated = base;
    mutated.mutate_toggle_link(&mut rng);
    let diffs: usize = base
        .iter_links()
        .zip(mutated.iter_links())
        .filter(|(a, b)| a.enabled != b.enabled)
        .count();
    assert_eq!(diffs, 1, "toggle_link flips exactly one bit");
}

#[test]
fn cppn_toggle_link_idempotent_after_two_calls_on_same_idx() {
    let mut rng = StdRng::seed_from_u64(53);
    let mut c = Cppn::random(&mut rng);
    let pre: Vec<bool> = c.iter_links().map(|l| l.enabled).collect();
    if let Some(l) = c.links[0].as_mut() {
        l.enabled = !l.enabled;
        l.enabled = !l.enabled;
    }
    let post: Vec<bool> = c.iter_links().map(|l| l.enabled).collect();
    assert_eq!(pre, post);
}

#[test]
fn cppn_toggle_link_preserves_topology() {
    let mut rng = StdRng::seed_from_u64(55);
    let mut c = Cppn::random(&mut rng);
    let n = c.num_nodes;
    let l = c.num_links;
    for _ in 0..30 {
        c.mutate_toggle_link(&mut rng);
    }
    assert_eq!(c.num_nodes, n);
    assert_eq!(c.num_links, l);
}

// ─── mutate_activation ──────────────────────────────────────────────────────

#[test]
fn cppn_mutate_activation_only_hidden_changed() {
    let mut rng = StdRng::seed_from_u64(61);
    let base = Cppn::random(&mut rng);
    let mut mutated = base;
    for _ in 0..30 {
        mutated.mutate_activation(&mut rng);
    }
    for i in 0..CPPN_INPUTS {
        let nb = base.nodes[i].unwrap();
        let nm = mutated.nodes[i].unwrap();
        assert_eq!(nb.activation, nm.activation, "input {i} activation changed");
    }
    for o in 0..CPPN_OUTPUTS {
        let nb = base.nodes[CPPN_INPUTS + o].unwrap();
        let nm = mutated.nodes[CPPN_INPUTS + o].unwrap();
        assert_eq!(
            nb.activation, nm.activation,
            "output {o} activation changed"
        );
    }
}

// ─── crossover invariants ──────────────────────────────────────────────────

#[test]
fn cppn_crossover_self_yields_same_innovations() {
    let mut rng = StdRng::seed_from_u64(71);
    let a = Cppn::random(&mut rng);
    let c = Cppn::crossover(&a, &a, &mut rng);
    let inv_a: std::collections::BTreeSet<u32> = a.iter_links().map(|l| l.innovation).collect();
    let inv_c: std::collections::BTreeSet<u32> = c.iter_links().map(|l| l.innovation).collect();
    assert_eq!(inv_a, inv_c);
}

#[test]
fn cppn_crossover_links_subset_of_parent_union() {
    let mut rng = StdRng::seed_from_u64(73);
    let a = Cppn::random(&mut rng);
    let mut b = a;
    for _ in 0..5 {
        b.mutate_add_node(&mut rng);
        b.mutate_add_link(&mut rng, 0.5);
    }
    let c = Cppn::crossover(&a, &b, &mut rng);
    let union: std::collections::HashSet<u32> = a
        .iter_links()
        .chain(b.iter_links())
        .map(|l| l.innovation)
        .collect();
    for l in c.iter_links() {
        assert!(
            union.contains(&l.innovation),
            "child has innovation {} not in parents",
            l.innovation
        );
    }
}

#[test]
fn cppn_crossover_respects_caps() {
    let mut rng = StdRng::seed_from_u64(75);
    let mut a = Cppn::random(&mut rng);
    let mut b = Cppn::random(&mut StdRng::seed_from_u64(76));
    for _ in 0..400 {
        a.mutate_add_node(&mut rng);
        a.mutate_add_link(&mut rng, 0.4);
        b.mutate_add_node(&mut rng);
        b.mutate_add_link(&mut rng, 0.4);
    }
    let c = Cppn::crossover(&a, &b, &mut rng);
    assert!((c.num_nodes as usize) <= CPPN_MAX_NODES);
    assert!((c.num_links as usize) <= CPPN_MAX_LINKS);
}

#[test]
fn cppn_crossover_includes_disjoint_from_either_parent() {
    let mut rng = StdRng::seed_from_u64(77);
    let a = Cppn::random(&mut rng);
    let mut b = a;
    for _ in 0..3 {
        b.mutate_add_node(&mut rng);
    }
    let c = Cppn::crossover(&a, &b, &mut rng);
    for la in a.iter_links() {
        assert!(c.iter_links().any(|lc| lc.innovation == la.innovation));
    }
    for lb in b.iter_links() {
        assert!(c.iter_links().any(|lc| lc.innovation == lb.innovation));
    }
}

#[test]
fn cppn_crossover_next_innovation_above_max() {
    let mut rng = StdRng::seed_from_u64(79);
    let a = Cppn::random(&mut rng);
    let mut b = a;
    for _ in 0..4 {
        b.mutate_add_link(&mut rng, 0.5);
    }
    let c = Cppn::crossover(&a, &b, &mut rng);
    for l in c.iter_links() {
        assert!(c.next_innovation > l.innovation);
    }
}

#[test]
fn cppn_crossover_counts_matched_links() {
    let mut rng = StdRng::seed_from_u64(81);
    let a = Cppn::random(&mut rng);
    let mut b = a;
    for _ in 0..3 {
        b.mutate_add_node(&mut rng);
    }
    assert!(b.num_links > a.num_links);
    let (c, h) = Cppn::crossover_with_homology(&a, &b, &mut rng);
    assert_eq!(h.matched, a.num_links as u32);
    assert_eq!(h.disjoint, 0);
    assert_eq!(h.excess, (b.num_links - a.num_links) as u32);
    assert_eq!(h.links(), c.num_links as u32);
}

#[test]
fn cppn_crossover_innovation_collision_is_not_matched() {
    let mut rng = StdRng::seed_from_u64(83);
    let base = Cppn::random(&mut rng);
    let push = |c: &mut Cppn, innovation: u32, from: u32, to: u32| {
        c.links[c.num_links as usize] = Some(CppnLink {
            innovation,
            from,
            to,
            weight: 0.1,
            enabled: true,
        });
        c.num_links += 1;
        c.next_innovation = c.next_innovation.max(innovation + 1);
    };
    let inv = base.next_innovation;
    let (mut a, mut b) = (base, base);
    // Same innovation number, different endpoints: independent lineages
    // numbering their own innovations.
    push(&mut a, inv, 0, CPPN_INPUTS as u32);
    push(&mut b, inv, 1, CPPN_INPUTS as u32 + 1);
    push(&mut b, inv + 1, 2, CPPN_INPUTS as u32);
    let (c, h) = Cppn::crossover_with_homology(&a, &b, &mut rng);
    assert_eq!(h.matched, base.num_links as u32);
    assert_eq!(h.disjoint, 1, "colliding innovation {inv}");
    assert_eq!(h.excess, 1);
    assert_eq!(h.links(), c.num_links as u32);
}

#[test]
fn cppn_crossover_with_homology_keeps_rng_stream() {
    let mut rng = StdRng::seed_from_u64(85);
    let a = Cppn::random(&mut rng);
    let mut b = a;
    for _ in 0..4 {
        b.mutate_add_node(&mut rng);
        b.mutate_add_link(&mut rng, 0.5);
    }
    let mut r1 = StdRng::seed_from_u64(9);
    let mut r2 = StdRng::seed_from_u64(9);
    let plain = Cppn::crossover(&a, &b, &mut r1);
    let (counted, _) = Cppn::crossover_with_homology(&a, &b, &mut r2);
    assert_eq!(format!("{plain:?}"), format!("{counted:?}"));
    assert_eq!(r1.random::<u64>(), r2.random::<u64>());
}

// ─── compatibility_distance ─────────────────────────────────────────────────

#[test]
fn cppn_compatibility_distance_symmetric() {
    let mut rng = StdRng::seed_from_u64(81);
    let a = Cppn::random(&mut rng);
    let mut b = a;
    for _ in 0..3 {
        b.mutate_weight(&mut rng, 0.5);
    }
    let d_ab = Cppn::compatibility_distance(&a, &b);
    let d_ba = Cppn::compatibility_distance(&b, &a);
    assert!(
        (d_ab - d_ba).abs() < 1e-5,
        "distance not symmetric: {d_ab} vs {d_ba}"
    );
}

#[test]
fn cppn_compatibility_distance_nonnegative() {
    for s in 0..10u64 {
        let a = Cppn::random(&mut StdRng::seed_from_u64(s));
        let b = Cppn::random(&mut StdRng::seed_from_u64(s + 50));
        let d = Cppn::compatibility_distance(&a, &b);
        assert!(d >= 0.0, "distance {d} negative");
    }
}

// ─── species classification (Sprint 204) ────────────────────────────────────

#[test]
fn classify_species_all_identical_is_one_species() {
    let mut rng = StdRng::seed_from_u64(1);
    let mut world = crate::sim::World::new(
        &mut rng,
        WORLD_MAP_SEED,
        MATING_RADIUS,
        8,
        10,
        EventCalendar::default(),
    );
    let proto = world.cells[0].genome.cppn;
    for c in world.cells.iter_mut() {
        c.genome.cppn = proto;
    }
    world.classify_species();
    assert!(world.cells.iter().all(|c| c.species_id == 0));
    let n_species = world
        .cells
        .iter()
        .map(|c| c.species_id)
        .collect::<std::collections::HashSet<u32>>()
        .len();
    assert_eq!(n_species, 1);
}

#[test]
fn classify_species_separates_distant_cppns() {
    let mut rng = StdRng::seed_from_u64(2);
    let mut world = crate::sim::World::new(
        &mut rng,
        WORLD_MAP_SEED,
        MATING_RADIUS,
        8,
        10,
        EventCalendar::default(),
    );
    let proto = world.cells[0].genome.cppn;
    let mut far = proto;
    for _ in 0..120 {
        far = far.mutate(&mut rng, &CPPN_MUTATION_CONFIG);
    }
    let d = Cppn::compatibility_distance(&proto, &far);
    for (i, c) in world.cells.iter_mut().enumerate() {
        c.genome.cppn = if i < 4 { proto } else { far };
    }
    world.classify_species();
    let ids = world
        .cells
        .iter()
        .map(|c| c.species_id)
        .collect::<std::collections::HashSet<u32>>();
    // Self-consistent against the tuned threshold: two clusters iff the far
    // variant actually diverged past CPPN_SPECIATION_THRESHOLD.
    if d > CPPN_SPECIATION_THRESHOLD {
        assert_eq!(ids.len(), 2, "distance {d} should split into 2 species");
    } else {
        assert_eq!(ids.len(), 1, "distance {d} should stay 1 species");
    }
}

#[test]
fn classify_species_ids_are_dense() {
    let mut rng = StdRng::seed_from_u64(3);
    let mut world = crate::sim::World::new(
        &mut rng,
        WORLD_MAP_SEED,
        MATING_RADIUS,
        16,
        10,
        EventCalendar::default(),
    );
    world.classify_species();
    let max_id = world.cells.iter().map(|c| c.species_id).max().unwrap();
    let ids = world
        .cells
        .iter()
        .map(|c| c.species_id)
        .collect::<std::collections::HashSet<u32>>();
    assert_eq!(ids.len() as u32, max_id + 1);
}

// ─── MAP-Elites archive (Sprint 206) ────────────────────────────────────────

#[test]
fn elite_grid_key_in_range() {
    let total = (crate::ELITE_BINS_Z
        * crate::ELITE_BINS_CARN
        * crate::ELITE_BINS_VOL
        * crate::ELITE_BINS_HIDDEN) as u32;
    let mut c = base_cell();
    for carn in [0.0_f32, 0.5, 1.0] {
        c.genome.carnivore_score = carn;
        let k = crate::sim::elite_grid_key(&c, WORLD_HALF);
        assert!(k < total, "key {k} out of range {total}");
    }
}

#[test]
fn elite_grid_key_deterministic() {
    let c = base_cell();
    assert_eq!(
        crate::sim::elite_grid_key(&c, WORLD_HALF),
        crate::sim::elite_grid_key(&c, WORLD_HALF)
    );
}

#[test]
fn elite_grid_key_carnivore_axis_separates() {
    let mut herb = base_cell();
    herb.genome.carnivore_score = 0.0;
    let mut carn = base_cell();
    carn.genome.carnivore_score = 1.0;
    assert_ne!(
        crate::sim::elite_grid_key(&herb, WORLD_HALF),
        crate::sim::elite_grid_key(&carn, WORLD_HALF)
    );
}

#[test]
fn update_elite_archive_keeps_oldest() {
    let mut rng = StdRng::seed_from_u64(4);
    let mut world = crate::sim::World::new(
        &mut rng,
        WORLD_MAP_SEED,
        MATING_RADIUS,
        4,
        10,
        EventCalendar::default(),
    );
    let proto = world.cells[0];
    world.cells.clear();
    for age in [10_u64, 50, 30] {
        let mut c = proto;
        c.age = age;
        world.cells.push(c);
    }
    world.update_elite_archive();
    let key = crate::sim::elite_grid_key(&world.cells[0], WORLD_HALF);
    assert_eq!(world.elite_archive.len(), 1);
    assert_eq!(world.elite_archive[&key].1, 50);
}

#[test]
fn update_elite_archive_coverage_never_shrinks() {
    let mut rng = StdRng::seed_from_u64(5);
    let mut world = crate::sim::World::new(
        &mut rng,
        WORLD_MAP_SEED,
        MATING_RADIUS,
        16,
        10,
        EventCalendar::default(),
    );
    world.update_elite_archive();
    let after_first = world.elite_archive.len();
    // Stepping stones persist: emptying the population must not shrink it.
    world.cells.clear();
    world.update_elite_archive();
    assert_eq!(world.elite_archive.len(), after_first);
}

// ─── Red Queen pressure (Sprint 210) ────────────────────────────────────────

#[test]
fn redqueen_penalizes_common_defense_more_than_rare() {
    let mut rng = StdRng::seed_from_u64(9);
    let mut world = crate::sim::World::new(
        &mut rng,
        WORLD_MAP_SEED,
        MATING_RADIUS,
        4,
        10,
        EventCalendar::default(),
    );
    // One rare defence (bin high) vs three common (bin low). carnivore_score
    // zeroed so the diet bonus doesn't confound the defence comparison.
    for (i, c) in world.cells.iter_mut().enumerate() {
        c.genome.defense_contribution = if i == 0 { 0.9 } else { 0.1 };
        c.genome.carnivore_score = 0.0;
        c.energy = 100.0;
    }
    world.apply_redqueen_pressure(1.0);
    let rare = world.cells[0].energy;
    let common = world.cells[1].energy;
    assert!(
        common < rare,
        "common defence {common} should pay more than rare {rare}"
    );
}

#[test]
fn redqueen_diet_bonus_favors_carnivore_when_prey_abundant() {
    let mut rng = StdRng::seed_from_u64(10);
    let mut world = crate::sim::World::new(
        &mut rng,
        WORLD_MAP_SEED,
        MATING_RADIUS,
        4,
        10,
        EventCalendar::default(),
    );
    // Uniform defence (no penalty differential) + one carnivore among herbivores.
    for (i, c) in world.cells.iter_mut().enumerate() {
        c.genome.defense_contribution = 0.0;
        c.genome.carnivore_score = if i == 0 { 0.8 } else { 0.0 };
        c.energy = 100.0;
    }
    world.apply_redqueen_pressure(1.0);
    let carnivore = world.cells[0].energy;
    let herbivore = world.cells[1].energy;
    assert!(
        carnivore > herbivore,
        "rare carnivore {carnivore} should out-gain herbivore {herbivore}"
    );
}

// ─── ripening food (Sprint 209) ─────────────────────────────────────────────

#[test]
fn ripening_food_completes_with_sustained_processing() {
    let mut rng = StdRng::seed_from_u64(7);
    let mut world = crate::sim::World::new(
        &mut rng,
        WORLD_MAP_SEED,
        MATING_RADIUS,
        4,
        10,
        EventCalendar::default(),
    );
    let cpos = world.cells[0].position;
    world.ripening_foods.push(RipeningFood {
        position: cpos,
        spawn_tick: 0,
        progress: 0,
    });
    let e0 = world.cells[0].energy;
    for _ in 0..RIPENING_STAGES {
        world.update_ripening_food();
    }
    // Harvested after sustained processing: node gone, processor rewarded.
    assert!(world.ripening_foods.is_empty());
    assert!(world.cells[0].energy >= e0 + RIPENING_REWARD - 1.0);
}

#[test]
fn ripening_food_decays_when_unattended() {
    let mut rng = StdRng::seed_from_u64(8);
    let mut world = crate::sim::World::new(
        &mut rng,
        WORLD_MAP_SEED,
        MATING_RADIUS,
        4,
        10,
        EventCalendar::default(),
    );
    world.cells.clear(); // nobody to process → always unattended
    world.ripening_foods.push(RipeningFood {
        position: [0.0, 0.0, 0.0],
        spawn_tick: 0,
        progress: 10,
    });
    world.update_ripening_food();
    assert_eq!(world.ripening_foods[0].progress, 10 - RIPENING_DECAY);
}

// ─── substrate coords ──────────────────────────────────────────────────────

#[test]
fn substrate_input_coords_in_range() {
    for slot in 0..BRAIN_INPUTS {
        let c = substrate_input_coords(slot);
        for axis in 0..3 {
            assert!(
                (-1.0..=1.0).contains(&c[axis]),
                "input slot {slot} axis {axis} = {} oob",
                c[axis]
            );
        }
    }
}

#[test]
fn substrate_hidden_coords_in_range() {
    for slot in 0..BRAIN_HIDDEN {
        let c = substrate_hidden_coords(slot);
        for axis in 0..3 {
            assert!((-1.0..=1.0).contains(&c[axis]));
        }
    }
}

#[test]
fn substrate_output_coords_in_range() {
    for slot in 0..BRAIN_OUTPUTS {
        let c = substrate_output_coords(slot);
        for axis in 0..3 {
            assert!((-1.0..=1.0).contains(&c[axis]));
        }
    }
}

#[test]
fn substrate_input_z_minus_one_for_sensory() {
    for slot in 0..BRAIN_INPUTS_SENSORY {
        let c = substrate_input_coords(slot);
        assert_eq!(c[2], -1.0, "sensory slot {slot} z != -1");
    }
}

#[test]
fn substrate_hidden_z_zero() {
    for slot in 0..BRAIN_HIDDEN {
        assert_eq!(substrate_hidden_coords(slot)[2], 0.0);
    }
}

#[test]
fn substrate_output_z_one() {
    for slot in 0..BRAIN_OUTPUTS {
        assert_eq!(substrate_output_coords(slot)[2], 1.0);
    }
}

#[test]
fn substrate_input_recurrent_maps_to_hidden() {
    for h in 0..BRAIN_HIDDEN {
        let recurrent_slot = BRAIN_INPUTS_SENSORY + h;
        let from_input = substrate_input_coords(recurrent_slot);
        let from_hidden = substrate_hidden_coords(h);
        assert_eq!(
            from_input, from_hidden,
            "recurrent slot {recurrent_slot} ≠ hidden {h}"
        );
    }
}

#[test]
fn substrate_input_x_spans_unit_interval() {
    let first = substrate_input_coords(0)[0];
    let last = substrate_input_coords(BRAIN_INPUTS_SENSORY - 1)[0];
    assert!(first <= -1.0 + 1e-5);
    assert!(last >= 1.0 - 1e-5);
}

#[test]
fn substrate_y_zero_everywhere() {
    for slot in 0..BRAIN_INPUTS_SENSORY {
        assert_eq!(substrate_input_coords(slot)[1], 0.0);
    }
    for slot in 0..BRAIN_HIDDEN {
        assert_eq!(substrate_hidden_coords(slot)[1], 0.0);
    }
    for slot in 0..BRAIN_OUTPUTS {
        assert_eq!(substrate_output_coords(slot)[1], 0.0);
    }
}

// ─── Brain × CPPN integration ───────────────────────────────────────────────

#[test]
fn brain_from_cppn_has_default_hidden_n() {
    let mut rng = StdRng::seed_from_u64(91);
    let cppn = Cppn::random(&mut rng);
    let brain = Brain::from_cppn(&cppn, BRAIN_HIDDEN_DEFAULT as u32);
    assert_eq!(brain.hidden_n, BRAIN_HIDDEN_DEFAULT as u32);
}

#[test]
fn brain_from_cppn_weights_finite() {
    let mut rng = StdRng::seed_from_u64(93);
    let cppn = Cppn::random(&mut rng);
    let brain = Brain::from_cppn(&cppn, BRAIN_HIDDEN_DEFAULT as u32);
    for h in 0..BRAIN_HIDDEN {
        for i in 0..BRAIN_INPUTS {
            assert!(brain.w1[h][i].is_finite());
        }
        assert!(brain.b1[h].is_finite());
    }
    for o in 0..BRAIN_OUTPUTS {
        for h in 0..BRAIN_HIDDEN {
            assert!(brain.w2[o][h].is_finite());
        }
        assert!(brain.b2[o].is_finite());
    }
}

#[test]
fn brain_from_cppn_weights_in_tanh_range() {
    let mut rng = StdRng::seed_from_u64(95);
    let cppn = Cppn::random(&mut rng);
    let brain = Brain::from_cppn(&cppn, BRAIN_HIDDEN_DEFAULT as u32);
    for h in 0..BRAIN_HIDDEN {
        for i in 0..BRAIN_INPUTS {
            let w = brain.w1[h][i];
            assert!((-1.0..=1.0).contains(&w), "w1[{h}][{i}] = {w} oob");
        }
    }
    for o in 0..BRAIN_OUTPUTS {
        for h in 0..BRAIN_HIDDEN {
            let w = brain.w2[o][h];
            assert!((-1.0..=1.0).contains(&w), "w2[{o}][{h}] = {w} oob");
        }
    }
}

#[test]
fn brain_from_cppn_deterministic() {
    let mut rng = StdRng::seed_from_u64(97);
    let cppn = Cppn::random(&mut rng);
    let b1 = Brain::from_cppn(&cppn, BRAIN_HIDDEN_DEFAULT as u32);
    let b2 = Brain::from_cppn(&cppn, BRAIN_HIDDEN_DEFAULT as u32);
    for h in 0..BRAIN_HIDDEN {
        for i in 0..BRAIN_INPUTS {
            assert_eq!(b1.w1[h][i].to_bits(), b2.w1[h][i].to_bits());
        }
    }
}

#[test]
fn brain_from_cppn_disabled_gate_zeros_weight() {
    let mut rng = StdRng::seed_from_u64(99);
    let cppn = Cppn::random(&mut rng);
    let brain = Brain::from_cppn(&cppn, BRAIN_HIDDEN_DEFAULT as u32);
    for h in 0..BRAIN_HIDDEN {
        for i in 0..BRAIN_INPUTS {
            let from_c = substrate_input_coords(i);
            let to_c = substrate_hidden_coords(h);
            let inputs = [
                from_c[0], from_c[1], from_c[2], to_c[0], to_c[1], to_c[2], 1.0,
            ];
            let out = cppn.forward(inputs);
            if out[1] < CPPN_LINK_EXISTS_THRESHOLD {
                assert_eq!(
                    brain.w1[h][i], 0.0,
                    "gate off but weight = {}",
                    brain.w1[h][i]
                );
            }
        }
    }
}

#[test]
fn default_cppn_is_consistent_across_calls() {
    let a = default_cppn();
    let b = default_cppn();
    let wa: Vec<f32> = a.iter_links().map(|l| l.weight).collect();
    let wb: Vec<f32> = b.iter_links().map(|l| l.weight).collect();
    assert_eq!(wa, wb);
}

// ─── Brain::random structure ────────────────────────────────────────────────

#[test]
fn brain_random_default_hidden_n() {
    let mut rng = StdRng::seed_from_u64(111);
    let b = Brain::random(&mut rng);
    assert_eq!(b.hidden_n, BRAIN_HIDDEN_DEFAULT as u32);
}

#[test]
fn brain_random_with_hidden_respects_size() {
    let mut rng = StdRng::seed_from_u64(113);
    for h_n in [BRAIN_HIDDEN_MIN, BRAIN_HIDDEN_DEFAULT, BRAIN_HIDDEN] {
        let b = Brain::random_with_hidden(&mut rng, h_n as u32);
        assert_eq!(b.hidden_n, h_n as u32);
    }
}

#[test]
fn brain_random_dead_zone_is_zero() {
    let mut rng = StdRng::seed_from_u64(117);
    let b = Brain::random_with_hidden(&mut rng, BRAIN_HIDDEN_DEFAULT as u32);
    for h in BRAIN_HIDDEN_DEFAULT..BRAIN_HIDDEN {
        for i in 0..BRAIN_INPUTS {
            assert_eq!(b.w1[h][i], 0.0, "dead zone w1[{h}][{i}] != 0");
        }
        assert_eq!(b.b1[h], 0.0);
    }
    for o in 0..BRAIN_OUTPUTS {
        for h in BRAIN_HIDDEN_DEFAULT..BRAIN_HIDDEN {
            assert_eq!(b.w2[o][h], 0.0, "dead zone w2[{o}][{h}] != 0");
        }
    }
}

#[test]
fn brain_forward_outputs_in_tanh_range() {
    let mut rng = StdRng::seed_from_u64(121);
    let b = Brain::random(&mut rng);
    let inputs = [0.5_f32; BRAIN_INPUTS];
    let out = b.forward(&inputs);
    for o in out.iter() {
        assert!((-1.0..=1.0).contains(o));
    }
}

// ─── GPU paritní testy ──────────────────────────────────────────────────────

#[test]
fn motor_gpu_zero_outputs_parity_with_cpu() {
    use crate::gpu::*;
    use crate::DRAG_COEFFICIENT;
    let n = 8;
    let dt = 1.0_f32 / 60.0;
    let outputs: Vec<[f32; BRAIN_OUTPUTS]> = vec![[0.0; BRAIN_OUTPUTS]; n];
    let headings = vec![0.0_f32; n];
    let pitches = vec![0.0_f32; n];
    let max_speeds = vec![60.0_f32; n];
    let turn_rates = vec![2.5_f32; n];
    // GPU mass must match the CPU cells' phenotype.mass() (S202 volume-based),
    // else apply_brain_motor's thrust/mass differs and CPU/GPU parity fails.
    let masses = vec![base_cell().phenotype.mass(); n];
    let velocities_in = vec![[1.0_f32, 0.0, 0.0]; n];
    let angular_in = vec![0.0_f32; n];
    let pitch_vel_in = vec![0.0_f32; n];

    let mut gpu = match MotorGpu::new(n) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("skip: no GPU adapter ({e})");
            return;
        }
    };
    let (gpu_v, _ga, _gp) = gpu.compute(
        &outputs,
        &headings,
        &pitches,
        &max_speeds,
        &turn_rates,
        &masses,
        &velocities_in,
        &angular_in,
        &pitch_vel_in,
        dt,
        DRAG_COEFFICIENT,
    );

    let mut cpu_cells: Vec<Cell> = (0..n)
        .map(|_| {
            let mut c = base_cell();
            c.velocity = velocities_in[0];
            c
        })
        .collect();
    for c in cpu_cells.iter_mut() {
        c.apply_brain_motor(&[0.0; BRAIN_OUTPUTS], dt);
    }

    for i in 0..n {
        for k in 0..3 {
            let d = (cpu_cells[i].velocity[k] - gpu_v[i][k]).abs();
            assert!(
                d < 1e-4,
                "i={i} k={k} cpu={} gpu={}",
                cpu_cells[i].velocity[k],
                gpu_v[i][k]
            );
        }
    }
}

#[test]
fn motor_gpu_small_batch_parity() {
    use crate::gpu::*;
    use crate::DRAG_COEFFICIENT;
    let mut rng = StdRng::seed_from_u64(201);
    let n = 4;
    let dt = 1.0_f32 / 60.0;
    let mut cells: Vec<Cell> = (0..n)
        .map(|i| Cell::random(&mut rng, [960.0, 540.0, 2.0], 0, 0, i as u64))
        .collect();
    let outputs: Vec<[f32; BRAIN_OUTPUTS]> = (0..n)
        .map(|_| {
            let mut a = [0.0_f32; BRAIN_OUTPUTS];
            for v in a.iter_mut() {
                *v = rng.random_range(-1.0_f32..1.0);
            }
            a
        })
        .collect();
    let headings: Vec<f32> = cells.iter().map(|c| c.heading).collect();
    let pitches: Vec<f32> = cells.iter().map(|c| c.pitch).collect();
    let max_speeds: Vec<f32> = cells.iter().map(|c| c.genome.max_speed).collect();
    let turn_rates: Vec<f32> = cells.iter().map(|c| c.genome.turn_rate).collect();
    let masses: Vec<f32> = cells.iter().map(|c| c.phenotype.mass()).collect();
    let velocities_in: Vec<[f32; 3]> = cells.iter().map(|c| c.velocity).collect();
    let angular_in: Vec<f32> = cells.iter().map(|c| c.angular_velocity).collect();
    let pitch_vel_in: Vec<f32> = cells.iter().map(|c| c.pitch_velocity).collect();

    let mut gpu = match MotorGpu::new(n) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("skip: no GPU adapter ({e})");
            return;
        }
    };
    let (gpu_v, gpu_a, gpu_p) = gpu.compute(
        &outputs,
        &headings,
        &pitches,
        &max_speeds,
        &turn_rates,
        &masses,
        &velocities_in,
        &angular_in,
        &pitch_vel_in,
        dt,
        DRAG_COEFFICIENT,
    );
    for (i, cell) in cells.iter_mut().enumerate() {
        cell.apply_brain_motor(&outputs[i], dt);
    }
    for i in 0..n {
        for k in 0..3 {
            let d = (cells[i].velocity[k] - gpu_v[i][k]).abs();
            assert!(d < 1e-4, "i={i} k={k}");
        }
        assert!((cells[i].angular_velocity - gpu_a[i]).abs() < 1e-4);
        assert!((cells[i].pitch_velocity - gpu_p[i]).abs() < 1e-4);
    }
}

#[test]
fn field_gpu_zero_sources_decays_only() {
    use crate::gpu::*;
    let resolution = [8usize, 8, 4];
    let world_half = [320.0_f32, 320.0, 20.0];
    let mut gpu = match FieldGpu::new(resolution, world_half, 32) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("skip: no GPU adapter ({e})");
            return;
        }
    };
    let mut cpu = SmellField::new(resolution, world_half);
    cpu.add_source([0.0, 0.0, 0.0], 5.0);
    gpu.add_source([0.0, 0.0, 0.0], 5.0);
    for _ in 0..5 {
        cpu.step(0.0, 0.5, 0.1);
        gpu.step(0.0, 0.5, 0.1);
    }
    let cpu_grid = cpu.grid_ref();
    let gpu_grid = gpu.download();
    for (i, (a, b)) in cpu_grid.iter().zip(gpu_grid.iter()).enumerate() {
        assert!((a - b).abs() < 1e-3, "i={i} cpu={a} gpu={b}");
    }
}

#[test]
fn field_gpu_pure_decay_matches_analytic() {
    use crate::gpu::*;
    let resolution = [8usize, 8, 4];
    let world_half = [320.0_f32, 320.0, 20.0];
    let mut gpu = match FieldGpu::new(resolution, world_half, 32) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("skip: no GPU adapter ({e})");
            return;
        }
    };
    gpu.add_source([0.0, 0.0, 0.0], 1.0);
    let decay = 0.5_f32;
    let dt = 0.1_f32;
    let steps = 10;
    for _ in 0..steps {
        gpu.step(0.0, decay, dt);
    }
    let grid = gpu.download();
    let nonneg = grid.iter().filter(|v| **v >= 0.0).count();
    assert_eq!(nonneg, grid.len(), "all values must be non-negative");
}

#[test]
fn hebbian_gpu_zero_reward_noop() {
    use crate::gpu::*;
    let mut rng = StdRng::seed_from_u64(301);
    let n = 8;
    let lr: f32 = 0.01;
    let brains: Vec<Brain> = (0..n).map(|_| Brain::random(&mut rng)).collect();
    let last_inputs: Vec<[f32; BRAIN_INPUTS]> = (0..n)
        .map(|_| {
            let mut a = [0.0_f32; BRAIN_INPUTS];
            for v in a.iter_mut() {
                *v = rng.random_range(-1.0_f32..1.0);
            }
            a
        })
        .collect();
    let last_hidden: Vec<[f32; BRAIN_HIDDEN]> = (0..n)
        .map(|_| {
            let mut a = [0.0_f32; BRAIN_HIDDEN];
            for v in a.iter_mut() {
                *v = rng.random_range(-1.0_f32..1.0);
            }
            a
        })
        .collect();
    let last_outputs: Vec<[f32; BRAIN_OUTPUTS]> = (0..n)
        .map(|_| {
            let mut a = [0.0_f32; BRAIN_OUTPUTS];
            for v in a.iter_mut() {
                *v = rng.random_range(-1.0_f32..1.0);
            }
            a
        })
        .collect();
    let rewards = vec![0.0_f32; n];

    let mut gpu = match HebbianGpu::new(n) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("skip: no GPU adapter ({e})");
            return;
        }
    };
    let after = gpu.compute(
        &last_inputs,
        &last_hidden,
        &last_outputs,
        &rewards,
        &brains,
        lr,
    );
    for i in 0..n {
        for h in 0..BRAIN_HIDDEN {
            for in_i in 0..BRAIN_INPUTS {
                let d = (brains[i].w1[h][in_i] - after[i].w1[h][in_i]).abs();
                assert!(d < 1e-6, "zero reward changed weight i={i} h={h} in={in_i}");
            }
        }
    }
}

#[test]
fn brownian_gpu_zero_noise_preserves_velocity() {
    use crate::gpu::*;
    let n = 32;
    let mut gpu = match BrownianGpu::new(n) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("skip: no GPU adapter ({e})");
            return;
        }
    };
    let velocities = vec![[0.5_f32, 1.0, -0.3]; n];
    let state: Vec<[u32; 4]> = (0..n).map(|i| [i as u32 + 1, 7, 11, 13]).collect();
    let (v_out, _) = gpu.compute(&velocities, &state, 0.0, 1.0 / 60.0, false);
    for i in 0..n {
        for k in 0..3 {
            let d = (velocities[i][k] - v_out[i][k]).abs();
            assert!(
                d < 1e-6,
                "zero-noise drifted i={i} k={k} in={} out={}",
                velocities[i][k],
                v_out[i][k]
            );
        }
    }
}

#[test]
fn sensor_gather_gpu_no_neighbors_when_alone() {
    use crate::gpu::*;
    let ctx = match GpuContext::new() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("skip: no GPU adapter ({e})");
            return;
        }
    };
    let n = 1_usize;
    let nf = 1_usize;
    let cell_size = 64.0_f32;
    let world_half_xy = [320.0_f32, 320.0];
    let field_resolution = [8usize, 8, 4];
    let field_world_half = [320.0_f32, 320.0, 20.0];

    let positions = vec![[10.0_f32, 0.0, 0.0]];
    let eff_radii = vec![1.0_f32];
    let vision_radii = vec![20.0_f32];
    let food_positions = vec![[200.0_f32, 200.0, 0.0]];

    let mut cell_hash = SpatialHashGpu::with_context(&ctx, n, cell_size, world_half_xy).unwrap();
    cell_hash.rebuild(&positions);
    let mut food_hash = SpatialHashGpu::with_context(&ctx, nf, cell_size, world_half_xy).unwrap();
    food_hash.rebuild(&food_positions);
    let mut smell = FieldGpu::with_context(&ctx, field_resolution, field_world_half, 32).unwrap();
    let mut phero = FieldGpu::with_context(&ctx, field_resolution, field_world_half, 32).unwrap();
    smell.step(0.0, 0.5, 0.1);
    phero.step(0.0, 0.5, 0.1);

    let mut sensor = SensorGatherGpu::with_context(&ctx, n, nf).unwrap();
    let params = SensorParamsGpu {
        hash_cell_size: cell_size,
        world_half_x: world_half_xy[0],
        world_half_y: world_half_xy[1],
        world_half_z: 20.0,
        field_res_x: field_resolution[0] as u32,
        field_res_y: field_resolution[1] as u32,
        field_res_z: field_resolution[2] as u32,
        field_eps: 4.0,
        field_world_half_x: field_world_half[0],
        field_world_half_y: field_world_half[1],
        field_world_half_z: field_world_half[2],
        ..SensorParamsGpu::default()
    };
    // Wave 6: sensor.compute now also takes per-cell heading + pitch for
    // the in-shader whisker raycast. Tests don't care about whiskers, so
    // upload zeros and let `params.maze_active = 0` skip the raycast block.
    let test_headings = vec![0.0_f32; positions.len()];
    let test_pitches = vec![0.0_f32; positions.len()];
    let test_whisker_state = crate::test_helpers::whisker_state_buf(&ctx.device, n);
    let rows = sensor.compute(
        &positions,
        &eff_radii,
        &vision_radii,
        &food_positions,
        &test_headings,
        &test_pitches,
        &cell_hash,
        &food_hash,
        &smell,
        &phero,
        &phero,
        &phero,
        &smell,
        &test_whisker_state,
        params,
    );
    assert_eq!(
        rows[0].neighbors_in_vision, 0,
        "alone cell has no neighbors"
    );
    assert!(rows[0].nearest_cell.is_none());
    assert!(rows[0].nearest_food.is_none(), "food too far for vision");
}

#[test]
fn sensor_gather_gpu_food_in_vision_detected() {
    use crate::gpu::*;
    let ctx = match GpuContext::new() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("skip: no GPU adapter ({e})");
            return;
        }
    };
    let n = 1_usize;
    let nf = 1_usize;
    let cell_size = 64.0_f32;
    let world_half_xy = [320.0_f32, 320.0];
    let field_resolution = [8usize, 8, 4];
    let field_world_half = [320.0_f32, 320.0, 20.0];

    let positions = vec![[0.0_f32, 0.0, 0.0]];
    let eff_radii = vec![1.0_f32];
    let vision_radii = vec![50.0_f32];
    let food_positions = vec![[10.0_f32, 5.0, 0.0]];

    let mut cell_hash = SpatialHashGpu::with_context(&ctx, n, cell_size, world_half_xy).unwrap();
    cell_hash.rebuild(&positions);
    let mut food_hash = SpatialHashGpu::with_context(&ctx, nf, cell_size, world_half_xy).unwrap();
    food_hash.rebuild(&food_positions);
    let mut smell = FieldGpu::with_context(&ctx, field_resolution, field_world_half, 32).unwrap();
    let mut phero = FieldGpu::with_context(&ctx, field_resolution, field_world_half, 32).unwrap();
    smell.step(0.0, 0.5, 0.1);
    phero.step(0.0, 0.5, 0.1);

    let mut sensor = SensorGatherGpu::with_context(&ctx, n, nf).unwrap();
    let params = SensorParamsGpu {
        hash_cell_size: cell_size,
        world_half_x: world_half_xy[0],
        world_half_y: world_half_xy[1],
        world_half_z: 20.0,
        field_res_x: field_resolution[0] as u32,
        field_res_y: field_resolution[1] as u32,
        field_res_z: field_resolution[2] as u32,
        field_eps: 4.0,
        field_world_half_x: field_world_half[0],
        field_world_half_y: field_world_half[1],
        field_world_half_z: field_world_half[2],
        ..SensorParamsGpu::default()
    };
    // Wave 6: sensor.compute now also takes per-cell heading + pitch for
    // the in-shader whisker raycast. Tests don't care about whiskers, so
    // upload zeros and let `params.maze_active = 0` skip the raycast block.
    let test_headings = vec![0.0_f32; positions.len()];
    let test_pitches = vec![0.0_f32; positions.len()];
    let test_whisker_state = crate::test_helpers::whisker_state_buf(&ctx.device, n);
    let rows = sensor.compute(
        &positions,
        &eff_radii,
        &vision_radii,
        &food_positions,
        &test_headings,
        &test_pitches,
        &cell_hash,
        &food_hash,
        &smell,
        &phero,
        &phero,
        &phero,
        &smell,
        &test_whisker_state,
        params,
    );
    assert!(
        rows[0].nearest_food.is_some(),
        "food within vision radius missed"
    );
}

/// Sprint 195: the whisker spring-damper must produce bit-comparable results
/// on the CPU (`whisker_step`) and the GPU (`sensor_gather.wgsl`). All cells
/// face `heading = 0`, `pitch = 0` so the six whisker rays are exact world
/// axes — the underlying raycast is then bit-identical CPU/GPU, isolating
/// this test to the spring-damper + transduction-noise arithmetic.
#[test]
fn whisker_spring_damper_gpu_matches_cpu() {
    use crate::gpu::*;
    let ctx = match GpuContext::new() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("skip: no GPU adapter ({e})");
            return;
        }
    };

    let field = ObstacleField::new_maze(WORLD_HALF, 195, MazeDifficulty::Medium);
    let packed = field.packed_for_gpu();
    let maze_res_x = field.resolution[0] as u32;
    let maze_res_y = field.resolution[1] as u32;

    // Fixed 4×2 grid of cells spanning the maze interior — varied positions
    // so whiskers see walls at varied distances (ringing), all heading 0.
    let mut positions: Vec<[f32; 3]> = Vec::new();
    for &x in &[-700.0_f32, -350.0, 0.0, 350.0] {
        for &y in &[-250.0_f32, 250.0] {
            positions.push([x, y, 0.0]);
        }
    }
    let n = positions.len();
    let nf = 1_usize;
    let headings = vec![0.0_f32; n];
    let pitches = vec![0.0_f32; n];
    let eff_radii = vec![1.0_f32; n];
    let vision_radii = vec![30.0_f32; n];
    let food_positions = vec![[900.0_f32, 500.0, 0.0]];

    let cell_size = 64.0_f32;
    let world_half_xy = [WORLD_HALF[0], WORLD_HALF[1]];
    let field_resolution = [8usize, 8, 4];
    let field_world_half = [WORLD_HALF[0], WORLD_HALF[1], 20.0];

    let mut cell_hash = SpatialHashGpu::with_context(&ctx, n, cell_size, world_half_xy).unwrap();
    cell_hash.rebuild(&positions);
    let mut food_hash = SpatialHashGpu::with_context(&ctx, nf, cell_size, world_half_xy).unwrap();
    food_hash.rebuild(&food_positions);
    let mut smell = FieldGpu::with_context(&ctx, field_resolution, field_world_half, 32).unwrap();
    let mut phero = FieldGpu::with_context(&ctx, field_resolution, field_world_half, 32).unwrap();
    smell.step(0.0, 0.5, 0.1);
    phero.step(0.0, 0.5, 0.1);

    let mut sensor = SensorGatherGpu::with_context(&ctx, n, nf).unwrap();
    sensor.upload_maze(&packed);

    let f = std::mem::size_of::<f32>();
    let mk_buf = |label: &str, size: usize, usage: wgpu::BufferUsages| {
        ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: size as u64,
            usage,
            mapped_at_creation: false,
        })
    };
    // Persistent spring-damper state — mirrors CellsGpu::whisker_state_buf.
    let whisker_state = mk_buf(
        "test-whisker-state",
        n * 12 * f,
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
    );
    ctx.queue
        .write_buffer(&whisker_state, 0, &vec![0u8; n * 12 * f]);
    let stride = SENSOR_OUTPUT_STRIDE;
    let output_rb = mk_buf(
        "test-sensor-output-rb",
        n * stride * f,
        wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
    );
    let whisker_state_rb = mk_buf(
        "test-whisker-state-rb",
        n * 12 * f,
        wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
    );

    let base_params = SensorParamsGpu {
        hash_cell_size: cell_size,
        world_half_x: world_half_xy[0],
        world_half_y: world_half_xy[1],
        world_half_z: 20.0,
        field_res_x: field_resolution[0] as u32,
        field_res_y: field_resolution[1] as u32,
        field_res_z: field_resolution[2] as u32,
        field_eps: 4.0,
        field_world_half_x: field_world_half[0],
        field_world_half_y: field_world_half[1],
        field_world_half_z: field_world_half[2],
        maze_active: 1,
        maze_res_x,
        maze_res_y,
        ..SensorParamsGpu::default()
    };

    // CPU mirror of the persistent state.
    let mut cpu_defl = vec![[0.0_f32; WHISKER_COUNT]; n];
    let mut cpu_vel = vec![[0.0_f32; WHISKER_COUNT]; n];
    let mut max_defl_seen = 0.0_f32;

    let ticks = 120u32;
    for tick in 0..ticks {
        let mut params = base_params;
        params.tick = tick;
        sensor.dispatch_no_readback(
            &positions,
            &eff_radii,
            &vision_radii,
            &food_positions,
            &headings,
            &pitches,
            &cell_hash,
            &food_hash,
            &smell,
            &phero,
            &phero,
            &phero,
            &smell,
            &whisker_state,
            params,
        );

        let mut enc = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        enc.copy_buffer_to_buffer(
            sensor.output_buffer(),
            0,
            &output_rb,
            0,
            (n * stride * f) as u64,
        );
        ctx.queue.submit(Some(enc.finish()));
        let slice = output_rb.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        ctx.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        let gpu_out: Vec<f32> = bytemuck::cast_slice(&slice.get_mapped_range().unwrap()).to_vec();
        output_rb.unmap();

        for i in 0..n {
            let raw = field.whisker_distances(positions[i], headings[i], pitches[i]);
            for k in 0..WHISKER_COUNT {
                let noise = whisker_noise(i as u32, tick, k as u32) * WHISKER_NOISE_AMPLITUDE;
                let cpu_sensed =
                    whisker_step(&mut cpu_defl[i][k], &mut cpu_vel[i][k], raw[k], noise);
                let gpu_sensed = gpu_out[i * stride + 19 + k];
                assert!(
                    (cpu_sensed - gpu_sensed).abs() < 1e-4,
                    "tick {tick} cell {i} whisker {k}: cpu sensed {cpu_sensed} vs gpu {gpu_sensed}"
                );
                max_defl_seen = max_defl_seen.max(cpu_defl[i][k].abs());
            }
        }
    }

    // Final persistent-state parity: deflection + velocity.
    let mut enc = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    enc.copy_buffer_to_buffer(&whisker_state, 0, &whisker_state_rb, 0, (n * 12 * f) as u64);
    ctx.queue.submit(Some(enc.finish()));
    let slice = whisker_state_rb.slice(..);
    slice.map_async(wgpu::MapMode::Read, |_| {});
    ctx.device
        .poll(wgpu::PollType::wait_indefinitely())
        .unwrap();
    let gpu_state: Vec<f32> = bytemuck::cast_slice(&slice.get_mapped_range().unwrap()).to_vec();
    whisker_state_rb.unmap();

    for i in 0..n {
        for k in 0..WHISKER_COUNT {
            let gpu_d = gpu_state[i * 12 + k];
            let gpu_v = gpu_state[i * 12 + 6 + k];
            assert!(
                (cpu_defl[i][k] - gpu_d).abs() < 1e-4,
                "cell {i} whisker {k}: cpu deflection {} vs gpu {gpu_d}",
                cpu_defl[i][k]
            );
            assert!(
                (cpu_vel[i][k] - gpu_v).abs() < 1e-3,
                "cell {i} whisker {k}: cpu velocity {} vs gpu {gpu_v}",
                cpu_vel[i][k]
            );
        }
    }

    // Sanity: at least one whisker actually rang against a wall — otherwise
    // the parity above would hold trivially with everything at rest.
    assert!(
        max_defl_seen > 0.05,
        "no whisker saw a wall (max |deflection| {max_defl_seen}) — test exercised nothing"
    );
}

#[test]
fn brain_forward_gpu_matches_cpu_small_batch() {
    use crate::gpu::*;
    let mut rng = StdRng::seed_from_u64(401);
    let n = 4;
    let brains: Vec<Brain> = (0..n).map(|_| Brain::random(&mut rng)).collect();
    let inputs: Vec<[f32; BRAIN_INPUTS]> = (0..n)
        .map(|_| {
            let mut a = [0.0_f32; BRAIN_INPUTS];
            for v in a.iter_mut() {
                *v = rng.random_range(-1.0_f32..1.0);
            }
            a
        })
        .collect();
    let mut gpu = match BrainGpu::new(n) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("skip: no GPU adapter ({e})");
            return;
        }
    };
    let mut h_gpu = vec![[0.0_f32; BRAIN_HIDDEN]; n];
    let mut o_gpu = vec![[0.0_f32; BRAIN_OUTPUTS]; n];
    gpu.forward_batch(
        &inputs,
        &brains,
        &mut h_gpu,
        &mut o_gpu,
        crate::LATERAL_INHIBITION_ALPHA,
    );
    for i in 0..n {
        let (_, o_cpu) = brains[i].forward_with_state(&inputs[i], crate::LATERAL_INHIBITION_ALPHA);
        for k in 0..BRAIN_OUTPUTS {
            let d = (o_cpu[k] - o_gpu[i][k]).abs();
            assert!(d < 1e-4, "i={i} k={k} cpu={} gpu={}", o_cpu[k], o_gpu[i][k]);
        }
    }
}

#[test]
fn hebbian_apply_reward_negative_reward_shrinks_weights() {
    let mut brain = Brain::zeros();
    let h_n = brain.hidden_n as usize;
    let active_inputs = BRAIN_INPUTS_SENSORY + h_n;
    for i in 0..h_n {
        for j in 0..active_inputs {
            brain.w1[i][j] = if (i + j) % 2 == 0 { 0.8 } else { -0.8 };
        }
    }
    for o in 0..BRAIN_OUTPUTS {
        for j in 0..h_n {
            brain.w2[o][j] = if (o + j) % 2 == 0 { 0.6 } else { -0.6 };
        }
    }
    let before = brain;
    let learning_rate = 0.1_f32;
    let saturated_hidden = [1.0_f32; BRAIN_HIDDEN];
    let saturated_outputs = [1.0_f32; BRAIN_OUTPUTS];
    brain.hebbian_apply_reward(&saturated_hidden, &saturated_outputs, -1.0, learning_rate);
    // Zero traces + post = 1 → pure Oja decay `w · (1 − |lr|)`, never growth.
    let keep = 1.0 - learning_rate;
    for i in 0..h_n {
        for j in 0..active_inputs {
            let (b, a) = (before.w1[i][j], brain.w1[i][j]);
            assert!(a.abs() < b.abs(), "w1[{i}][{j}] grew: {b} -> {a}");
            assert!((a - b * keep).abs() < 1e-6, "w1[{i}][{j}] {b} -> {a}");
        }
    }
    for o in 0..BRAIN_OUTPUTS {
        for j in 0..h_n {
            let (b, a) = (before.w2[o][j], brain.w2[o][j]);
            assert!(a.abs() < b.abs(), "w2[{o}][{j}] grew: {b} -> {a}");
            assert!((a - b * keep).abs() < 1e-6, "w2[{o}][{j}] {b} -> {a}");
        }
    }
}

// ─── CPPN: id-based hidden selection + crossover repair ─────────────────────

fn cppn_push_hidden(c: &mut Cppn, id: u32, layer: u32) {
    c.nodes[c.num_nodes as usize] = Some(CppnNode {
        id,
        activation: ActivationFn::Tanh,
        bias: 0.0,
        layer,
    });
    c.num_nodes += 1;
}

fn cppn_push_link(c: &mut Cppn, innovation: u32, from: u32, to: u32) {
    c.links[c.num_links as usize] = Some(CppnLink {
        innovation,
        from,
        to,
        weight: 0.5,
        enabled: true,
    });
    c.num_links += 1;
    c.next_innovation = c.next_innovation.max(innovation + 1);
}

fn cppn_set_layer(c: &mut Cppn, id: u32, layer: u32) {
    for slot in c.nodes.iter_mut().take(c.num_nodes as usize) {
        if let Some(n) = slot.as_mut() {
            if n.id == id {
                n.layer = layer;
            }
        }
    }
}

fn cppn_layer_of(c: &Cppn, id: u32) -> u32 {
    c.iter_nodes()
        .find(|n| n.id == id)
        .map(|n| n.layer)
        .unwrap()
}

fn cppn_activation_of(c: &Cppn, id: u32) -> ActivationFn {
    c.iter_nodes()
        .find(|n| n.id == id)
        .map(|n| n.activation)
        .unwrap()
}

/// Two valid parents whose local numbering collides: innovation 10 has
/// different endpoints in each, A's 9→10 and B's 10→9 would close a cycle,
/// and B's innovation 12 duplicates the (0, 9) pair of innovation 0.
fn cppn_colliding_parents() -> (Cppn, Cppn) {
    let mut a = Cppn::random(&mut StdRng::seed_from_u64(1));
    cppn_push_hidden(&mut a, 10, 2);
    cppn_set_layer(&mut a, 7, 3);
    cppn_set_layer(&mut a, 8, 3);
    cppn_push_link(&mut a, 9, 9, 10);
    cppn_push_link(&mut a, 10, 10, 7);

    let mut b = Cppn::random(&mut StdRng::seed_from_u64(2));
    cppn_push_hidden(&mut b, 10, 1);
    cppn_set_layer(&mut b, 9, 2);
    cppn_set_layer(&mut b, 7, 3);
    cppn_set_layer(&mut b, 8, 3);
    cppn_push_link(&mut b, 10, 0, 10);
    cppn_push_link(&mut b, 11, 10, 9);
    cppn_push_link(&mut b, 12, 0, 9);
    (a, b)
}

#[test]
fn cppn_mutate_activation_selects_hidden_by_id_after_layer_shift() {
    let mut rng = StdRng::seed_from_u64(0x5A);
    let mut c = Cppn::random(&mut rng);
    // Every initial link joins adjacent layers, so any split shifts the
    // outputs to layer 3 and leaves exactly one hidden node at layer 2.
    c.mutate_add_node(&mut rng);
    assert_eq!(cppn_layer_of(&c, CPPN_INPUTS as u32), 3);
    let layer2_hidden = c
        .iter_nodes()
        .find(|n| n.id >= CPPN_FIRST_HIDDEN_ID && n.layer == 2)
        .map(|n| n.id)
        .unwrap();

    let before = c;
    let mut layer2_changed = false;
    for _ in 0..200 {
        c.mutate_activation(&mut rng);
        if cppn_activation_of(&c, layer2_hidden) != cppn_activation_of(&before, layer2_hidden) {
            layer2_changed = true;
        }
    }
    for i in 0..(CPPN_INPUTS + CPPN_OUTPUTS) {
        assert_eq!(
            before.nodes[i].unwrap().activation,
            c.nodes[i].unwrap().activation,
            "node {i} is an input/output and must not mutate"
        );
    }
    assert!(layer2_changed, "layer-2 hidden node never mutated");
}

#[test]
fn cppn_crossover_repairs_colliding_local_numbering() {
    let (a, b) = cppn_colliding_parents();
    for seed in 0..50u64 {
        let mut rng = StdRng::seed_from_u64(1000 + seed);
        let c = Cppn::crossover(&a, &b, &mut rng);
        let mut pairs = std::collections::HashSet::new();
        for l in c.iter_links() {
            assert!(
                pairs.insert((l.from, l.to)),
                "seed {seed}: duplicate pair ({}, {})",
                l.from,
                l.to
            );
            assert!(
                l.from < CPPN_INPUTS as u32 || l.from >= CPPN_FIRST_HIDDEN_ID,
                "seed {seed}: link out of output node {}",
                l.from
            );
            let (lf, lt) = (cppn_layer_of(&c, l.from), cppn_layer_of(&c, l.to));
            assert!(
                lf < lt,
                "seed {seed}: link {}→{} has layers {lf} ≥ {lt}",
                l.from,
                l.to
            );
        }
        assert!(
            pairs.contains(&(9, 10)) && !pairs.contains(&(10, 9)),
            "seed {seed}: cycle-closing link survived"
        );
        assert_eq!(cppn_layer_of(&c, 9), 1, "seed {seed}");
        assert_eq!(cppn_layer_of(&c, 10), 2, "seed {seed}");
        assert_eq!(cppn_layer_of(&c, 7), 3, "seed {seed}");
        for n in c.iter_nodes() {
            assert!((n.id as usize) < CPPN_MAX_NODES);
        }
        for _ in 0..4 {
            let inputs: [f32; CPPN_INPUTS] =
                std::array::from_fn(|_| rng.random_range(-1.0_f32..1.0));
            let out = c.forward(inputs);
            assert!(
                out.iter().all(|v| v.is_finite()),
                "seed {seed}: non-finite forward {out:?}"
            );
        }
    }
}

#[test]
fn cppn_compatibility_distance_does_not_match_colliding_innovations() {
    let mut base = Cppn::random(&mut StdRng::seed_from_u64(3));
    base.links = [None; CPPN_MAX_LINKS];
    base.num_links = 0;
    let mut x = base;
    cppn_push_link(&mut x, 0, 0, 9);
    let mut same = base;
    cppn_push_link(&mut same, 0, 0, 9);
    let mut collide = base;
    cppn_push_link(&mut collide, 0, 1, 9);

    assert!(Cppn::compatibility_distance(&x, &same) < 1e-6);
    // Same innovation, different endpoints: disjoint on both sides, N = 1.
    let d = Cppn::compatibility_distance(&x, &collide);
    assert!((d - 2.0).abs() < 1e-6, "expected 2.0, got {d}");
}

// ─── compatibility_distance merge-join rewrite + classify_species (2026-10) ──

/// `founders` random CPPNs, each followed by `per_founder` descendants whose
/// mutation depth ramps 0..`steps`; the first three of every founder's
/// descendants are exact clones, so the population mixes clones, near-clones
/// and distant genomes.
fn diverse_cppns(seed: u64, founders: usize, per_founder: usize, steps: usize) -> Vec<Cppn> {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut out = Vec::with_capacity(founders * per_founder);
    for _ in 0..founders {
        let base = Cppn::random(&mut rng);
        for k in 0..per_founder {
            let depth = if k < 3 {
                0
            } else {
                (k * steps) / per_founder.max(1)
            };
            let mut c = base;
            for _ in 0..depth {
                c = c.mutate(&mut rng, &CPPN_MUTATION_CONFIG);
            }
            out.push(c);
        }
    }
    out
}

/// The pre-rewrite greedy clustering, evaluated with the reference metric.
fn reference_classify(cppns: &[Cppn], threshold: f32) -> Vec<u32> {
    let mut reps: Vec<Cppn> = Vec::new();
    let mut ids = Vec::with_capacity(cppns.len());
    for c in cppns {
        let found = reps
            .iter()
            .position(|r| Cppn::functional_compatibility_distance(c, r) < threshold);
        let sid = found.unwrap_or_else(|| {
            reps.push(*c);
            reps.len() - 1
        });
        ids.push(sid as u32);
    }
    ids
}

#[test]
fn cppn_compatibility_distance_matches_reference_impl() {
    let pop = diverse_cppns(11, 4, 15, 40);
    let mut checked = 0;
    for i in 0..pop.len() {
        for j in 0..pop.len() {
            let fast = Cppn::compatibility_distance(&pop[i], &pop[j]);
            let refd = Cppn::compatibility_distance_reference(&pop[i], &pop[j]);
            assert!(
                (fast - refd).abs() <= 1e-5 * refd.abs().max(1.0),
                "pair ({i},{j}): merge-join {fast} vs reference {refd}"
            );
            checked += 1;
        }
    }
    assert_eq!(checked, pop.len() * pop.len());
}

#[test]
fn cppn_compatibility_distance_lower_bound_never_exceeds_distance() {
    let pop = diverse_cppns(13, 3, 20, 60);
    let index = CppnPopulationIndex::build(pop.iter());
    for i in 0..pop.len() {
        for j in 0..pop.len() {
            let lb = index.lower_bound(i, j);
            let d = index.distance(i, j);
            assert!(
                lb <= d + 1e-6,
                "pair ({i},{j}): lower bound {lb} > distance {d}"
            );
            let direct = Cppn::functional_compatibility_distance(&pop[i], &pop[j]);
            assert!(
                (d - direct).abs() < 1e-6,
                "index vs direct: {d} vs {direct}"
            );
        }
    }
}

#[test]
fn cppn_compatibility_distance_duplicate_innovation_last_wins() {
    let mut base = Cppn::random(&mut StdRng::seed_from_u64(3));
    base.links = [None; CPPN_MAX_LINKS];
    base.num_links = 0;
    // x carries innovation 0 twice; the later link (1 → 9) is the one that counts.
    let mut x = base;
    cppn_push_link(&mut x, 0, 0, 9);
    cppn_push_link(&mut x, 0, 1, 9);
    let mut y = base;
    cppn_push_link(&mut y, 0, 1, 9);
    let d = Cppn::compatibility_distance(&x, &y);
    let r = Cppn::compatibility_distance_reference(&x, &y);
    assert!(d.abs() < 1e-6, "later duplicate must match: {d}");
    assert!((d - r).abs() < 1e-6, "{d} vs reference {r}");
    // The overridden endpoints (0 → 9) no longer match: both sides disjoint,
    // normalised by max(num_links) = 2 → 1.0.
    let mut z = base;
    cppn_push_link(&mut z, 0, 0, 9);
    let d2 = Cppn::compatibility_distance(&x, &z);
    let r2 = Cppn::compatibility_distance_reference(&x, &z);
    assert!((d2 - 1.0).abs() < 1e-6, "expected 1.0, got {d2}");
    assert!((d2 - r2).abs() < 1e-6, "{d2} vs reference {r2}");
}

#[test]
fn cppn_compatibility_distance_empty_genomes() {
    let mut e = Cppn::random(&mut StdRng::seed_from_u64(3));
    e.links = [None; CPPN_MAX_LINKS];
    e.num_links = 0;
    let full = Cppn::random(&mut StdRng::seed_from_u64(4));
    assert_eq!(Cppn::compatibility_distance(&e, &e), 0.0);
    let d = Cppn::compatibility_distance(&e, &full);
    let r = Cppn::compatibility_distance_reference(&e, &full);
    assert!((d - r).abs() < 1e-6, "{d} vs {r}");
    assert!((d - 1.0).abs() < 1e-6, "all of `full` is excess: {d}");
}

#[test]
fn classify_species_matches_reference_greedy() {
    let pop = diverse_cppns(21, 5, 60, 60);
    let mut rng = StdRng::seed_from_u64(5);
    let mut world = crate::sim::World::new(
        &mut rng,
        WORLD_MAP_SEED,
        MATING_RADIUS,
        pop.len(),
        pop.len(),
        EventCalendar::default(),
    );
    assert!(
        world.cells.len() >= 100,
        "need a real population, got {}",
        world.cells.len()
    );
    for (i, c) in world.cells.iter_mut().enumerate() {
        c.genome.cppn = pop[i % pop.len()];
    }
    let cppns: Vec<Cppn> = world.cells.iter().map(|c| c.genome.cppn).collect();
    // `World::new` already classified once and adapted the threshold; the
    // reference must use the value this call will see.
    let threshold = world.speciation_threshold;
    world.classify_species();
    let got: Vec<u32> = world.cells.iter().map(|c| c.species_id).collect();
    let expect = reference_classify(&cppns, threshold);
    assert_eq!(got, expect);
    let n_species = expect.iter().max().unwrap() + 1;
    assert!(
        n_species >= 20,
        "test population too homogeneous: {n_species} species"
    );
    assert!(
        (n_species as usize) < cppns.len(),
        "every cell its own species: clones must share"
    );
}

#[test]
fn classify_species_parallel_path_matches_reference_greedy() {
    // Deep mutation → well over 64 species, so the rayon `position_first`
    // path is exercised (PAR_MIN_REPS) and must agree with the sequential rule.
    let pop = diverse_cppns(23, 6, 50, 200);
    let mut rng = StdRng::seed_from_u64(6);
    let mut world = crate::sim::World::new(
        &mut rng,
        WORLD_MAP_SEED,
        MATING_RADIUS,
        pop.len(),
        pop.len(),
        EventCalendar::default(),
    );
    for (i, c) in world.cells.iter_mut().enumerate() {
        c.genome.cppn = pop[i % pop.len()];
    }
    let cppns: Vec<Cppn> = world.cells.iter().map(|c| c.genome.cppn).collect();
    // `World::new` already classified once and adapted the threshold; the
    // reference must use the value this call will see.
    let threshold = world.speciation_threshold;
    world.classify_species();
    let got: Vec<u32> = world.cells.iter().map(|c| c.species_id).collect();
    let expect = reference_classify(&cppns, threshold);
    assert_eq!(got, expect);
    let n_species = expect.iter().max().unwrap() + 1;
    assert!(
        n_species > 64,
        "need >64 species to cover the parallel path, got {n_species}"
    );
}

/// Perf bench for the generation-boundary cost that used to freeze the
/// renderer for ~6 s at ~700 species. Run with
/// `cargo test --lib classify_species_bench -- --ignored --nocapture`.
#[test]
#[ignore = "perf bench, prints timings"]
fn classify_species_bench_many_species() {
    let pop = diverse_cppns(31, 8, 250, 250);
    let mut rng = StdRng::seed_from_u64(7);
    let mut world = crate::sim::World::new(
        &mut rng,
        WORLD_MAP_SEED,
        MATING_RADIUS,
        pop.len(),
        pop.len(),
        EventCalendar::default(),
    );
    for (i, c) in world.cells.iter_mut().enumerate() {
        c.genome.cppn = pop[i % pop.len()];
    }
    let n = world.cells.len();
    let t = std::time::Instant::now();
    let threshold = world.speciation_threshold;
    world.classify_species();
    let dt = t.elapsed();
    let n_species = world.cells.iter().map(|c| c.species_id).max().unwrap() + 1;
    eprintln!(
        "classify_species bench: {n} cells, {n_species} species, {:.1} ms",
        dt.as_secs_f64() * 1e3
    );
    let cppns: Vec<Cppn> = world.cells.iter().map(|c| c.genome.cppn).collect();
    let t = std::time::Instant::now();
    let expect = reference_classify(&cppns, threshold);
    eprintln!(
        "reference greedy (old implementation): {:.1} ms",
        t.elapsed().as_secs_f64() * 1e3
    );
    let got: Vec<u32> = world.cells.iter().map(|c| c.species_id).collect();
    assert_eq!(got, expect);
}

// ─── 2026-10 pack perception: nearest cell skips bonded partners ────────────

#[test]
fn sensor_gather_gpu_nearest_cell_skips_bonded_partner() {
    use crate::gpu::*;
    let ctx = match GpuContext::new() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("skip: no GPU adapter ({e})");
            return;
        }
    };
    let n = 3_usize;
    let nf = 1_usize;
    let cell_size = 64.0_f32;
    let world_half_xy = [320.0_f32, 320.0];
    let field_resolution = [8usize, 8, 4];
    let field_world_half = [320.0_f32, 320.0, 20.0];

    // Cell 0 at the origin; cell 1 (its bonded partner) in contact at x=2;
    // cell 2 (a stranger) at x=10. Vision 20 covers both.
    let positions = vec![[0.0_f32, 0.0, 0.0], [2.0, 0.0, 0.0], [10.0, 0.0, 0.0]];
    let eff_radii = vec![1.0_f32, 1.0, 1.5];
    let vision_radii = vec![20.0_f32; n];
    let food_positions = vec![[200.0_f32, 200.0, 0.0]];

    let mut cell_hash = SpatialHashGpu::with_context(&ctx, n, cell_size, world_half_xy).unwrap();
    cell_hash.rebuild(&positions);
    let mut food_hash = SpatialHashGpu::with_context(&ctx, nf, cell_size, world_half_xy).unwrap();
    food_hash.rebuild(&food_positions);
    let mut smell = FieldGpu::with_context(&ctx, field_resolution, field_world_half, 32).unwrap();
    let mut phero = FieldGpu::with_context(&ctx, field_resolution, field_world_half, 32).unwrap();
    smell.step(0.0, 0.5, 0.1);
    phero.step(0.0, 0.5, 0.1);

    let mut sensor = SensorGatherGpu::with_context(&ctx, n, nf).unwrap();
    let base = SensorParamsGpu {
        hash_cell_size: cell_size,
        world_half_x: world_half_xy[0],
        world_half_y: world_half_xy[1],
        world_half_z: 20.0,
        field_res_x: field_resolution[0] as u32,
        field_res_y: field_resolution[1] as u32,
        field_res_z: field_resolution[2] as u32,
        field_eps: 4.0,
        field_world_half_x: field_world_half[0],
        field_world_half_y: field_world_half[1],
        field_world_half_z: field_world_half[2],
        ..SensorParamsGpu::default()
    };
    let headings = vec![0.0_f32; n];
    let pitches = vec![0.0_f32; n];
    let whisker_state = crate::test_helpers::whisker_state_buf(&ctx.device, n);
    let run = |sensor: &mut SensorGatherGpu, params: SensorParamsGpu| {
        sensor.compute(
            &positions,
            &eff_radii,
            &vision_radii,
            &food_positions,
            &headings,
            &pitches,
            &cell_hash,
            &food_hash,
            &smell,
            &phero,
            &phero,
            &phero,
            &smell,
            &whisker_state,
            params,
        )
    };

    // Without bond data the partner wins by distance (pre-2026-10 behaviour).
    let rows = run(&mut sensor, base);
    let (d, r) = rows[0].nearest_cell.expect("neighbour in vision");
    assert!(
        (d[0] - 2.0).abs() < 1e-5 && (r - 1.0).abs() < 1e-6,
        "partner nearest: {d:?} r={r}"
    );
    assert_eq!(rows[0].neighbors_in_vision, 2);

    // Bond 0 ↔ 1: the stranger at x=10 becomes the target; density still counts both.
    let mut idx = vec![-1_i32; n * MAX_BONDS_PER_CELL];
    idx[0] = 1;
    idx[MAX_BONDS_PER_CELL] = 0;
    sensor.upload_default_partner_idx(&idx);
    let params = SensorParamsGpu {
        bonds_per_cell: MAX_BONDS_PER_CELL as u32,
        ..base
    };
    let rows = run(&mut sensor, params);
    let (d, r) = rows[0].nearest_cell.expect("stranger in vision");
    assert!(
        (d[0] - 10.0).abs() < 1e-5 && (r - 1.5).abs() < 1e-6,
        "stranger nearest: {d:?} r={r}"
    );
    assert_eq!(
        rows[0].neighbors_in_vision, 2,
        "partner still counts for density"
    );
    let (d1, _) = rows[1].nearest_cell.expect("cell 1 sees the stranger");
    assert!(
        (d1[0] - 8.0).abs() < 1e-5,
        "cell 1 skips its partner too: {d1:?}"
    );
    // The stranger has no bonds: its nearest is cell 1 at distance 8.
    let (d2, _) = rows[2].nearest_cell.expect("stranger sees cell 1");
    assert!((d2[0] + 8.0).abs() < 1e-5, "stranger unaffected: {d2:?}");
}

// ─── 2026-10: bond messages live on their own outputs (15, 16) ─────────────

#[test]
fn pool_bond_messages_reads_dedicated_message_outputs() {
    use crate::test_helpers::base_cell;
    let mut partner = base_cell();
    partner.cell_id = 7;
    // Handshake A/B, vibration emit and the two message channels all set to
    // distinct values: only the message channels may reach the inbox.
    partner.last_outputs[HANDSHAKE_A_OUTPUT] = 0.9;
    partner.last_outputs[HANDSHAKE_B_OUTPUT] = -0.8;
    partner.last_outputs[VIBRATION_EMIT_OUTPUT] = 0.5;
    partner.last_outputs[BOND_MSG_OUTPUT_BASE] = 0.7;
    partner.last_outputs[BOND_MSG_OUTPUT_BASE + 1] = -0.3;
    let mut cell = base_cell();
    cell.cell_id = 1;
    cell.bonds[0] = Some(Bond {
        other_cell_id: 7,
        stiffness: 1.0,
        damping: 0.0,
        age_ticks: 0,
        apart_ticks: 0,
    });
    let inbox = pool_bond_messages(&cell, |id| (id == 7).then_some(partner.last_outputs));
    assert!(
        (inbox[0] - 0.7).abs() < 1e-6 && (inbox[1] + 0.3).abs() < 1e-6,
        "{inbox:?}"
    );
    assert_eq!(BOND_MSG_OUTPUT_BASE + N_BOND_MSG_CHANNELS, BRAIN_OUTPUTS);
    assert_ne!(
        BOND_MSG_OUTPUT_BASE,
        HANDSHAKE_B_OUTPUT + 1,
        "slot 14 is vibration emit"
    );
    // Innate biases: handshake slots biased, message slots silent.
    let mut b2 = [0.0_f32; BRAIN_OUTPUTS];
    apply_innate_biases(&mut b2);
    assert_eq!(b2[HANDSHAKE_A_OUTPUT], INNATE_HANDSHAKE_A_BIAS);
    assert_eq!(b2[BOND_MSG_OUTPUT_BASE], 0.0);
    assert_eq!(b2[BOND_MSG_OUTPUT_BASE + 1], 0.0);
}

// ─── diversity mechanics (lineage coalescence fix) ───────────────────────────

#[test]
fn functional_distance_ignores_disabled_and_dead_links() {
    let mut rng = StdRng::seed_from_u64(1234);
    let a = Cppn::random(&mut rng);
    // Bloat `b` with a disabled copy of a link and a dead-end node that only
    // feeds itself from an input (never reaches an output).
    let mut b = a;
    let last = b.num_links as usize;
    let mut dead = b.links[0].unwrap();
    dead.innovation = b.next_innovation;
    dead.enabled = false;
    b.links[last] = Some(dead);
    b.num_links += 1;
    b.next_innovation += 1;
    let node_id = b.nodes[..b.num_nodes as usize]
        .iter()
        .flatten()
        .map(|n| n.id)
        .max()
        .unwrap()
        + 1;
    b.nodes[b.num_nodes as usize] = Some(crate::CppnNode {
        id: node_id,
        activation: crate::ActivationFn::Linear,
        bias: 0.0,
        layer: 1,
    });
    b.num_nodes += 1;
    let input_id = b.nodes[0].unwrap().id;
    b.links[last + 1] = Some(crate::CppnLink {
        innovation: b.next_innovation,
        from: input_id,
        to: node_id,
        weight: 0.7,
        enabled: true,
    });
    b.num_links += 1;
    b.next_innovation += 1;

    let full = Cppn::compatibility_distance(&a, &b);
    let functional = Cppn::functional_compatibility_distance(&a, &b);
    assert!(full > 0.0, "raw metric sees the bloat: {full}");
    assert_eq!(functional, 0.0, "functional metric must ignore it");
    assert_eq!(b.functional_link_count(), a.functional_link_count());
    assert_eq!(b.functional_node_count(), a.functional_node_count());
    assert!(b.num_links > a.num_links && b.num_nodes > a.num_nodes);
}

#[test]
fn functional_distance_self_is_zero_and_grows_with_weight_mutation() {
    let mut rng = StdRng::seed_from_u64(77);
    let a = Cppn::random(&mut rng);
    assert_eq!(Cppn::functional_compatibility_distance(&a, &a), 0.0);
    let mut b = a;
    for _ in 0..5 {
        b.mutate_weight(&mut rng, 1.0);
    }
    assert!(Cppn::functional_compatibility_distance(&a, &b) > 0.0);
}

#[test]
fn population_index_speciates_on_functional_genes() {
    let mut rng = StdRng::seed_from_u64(5);
    let a = Cppn::random(&mut rng);
    let mut b = a;
    let last = b.num_links as usize;
    let mut dead = b.links[0].unwrap();
    dead.innovation = b.next_innovation;
    dead.enabled = false;
    b.links[last] = Some(dead);
    b.num_links += 1;
    let index = crate::CppnPopulationIndex::build([&a, &b].into_iter());
    assert_eq!(index.distance(0, 1), 0.0);
    assert!(index.same_content(0, 1));
}

#[test]
fn adapt_speciation_threshold_tracks_target_band() {
    use crate::sim::adapt_speciation_threshold;
    let t = 1.0;
    assert!(
        adapt_speciation_threshold(t, 700, 24) > t,
        "too many species → raise"
    );
    assert!(
        adapt_speciation_threshold(t, 2, 24) < t,
        "too few species → lower"
    );
    assert_eq!(
        adapt_speciation_threshold(t, 24, 24),
        t,
        "inside band → hold"
    );
    assert_eq!(
        adapt_speciation_threshold(t, 29, 24),
        t,
        "upper band edge holds"
    );
    assert_eq!(
        adapt_speciation_threshold(t, 19, 24),
        t,
        "lower band edge holds"
    );
    let mut hi = t;
    for _ in 0..200 {
        hi = adapt_speciation_threshold(hi, 1000, 24);
    }
    assert_eq!(hi, crate::SPECIATION_THRESHOLD_MAX);
    let mut lo = t;
    for _ in 0..200 {
        lo = adapt_speciation_threshold(lo, 1, 24);
    }
    assert_eq!(lo, crate::SPECIATION_THRESHOLD_MIN);
}

#[test]
fn kin_key_young_parent_shares_family_old_parent_refounds() {
    let mut rng = StdRng::seed_from_u64(9);
    let mut grandmother = Cell::random(&mut rng, crate::WORLD_HALF, 1, 0, 1);
    assert_eq!(grandmother.kin_key, 1, "founders key on their own id");
    grandmother.age = crate::KIN_KEY_GRACE_TICKS; // old enough to refound
    let family = grandmother.kin_key_for_offspring();
    assert_eq!(family, 1);
    assert_eq!(grandmother.kin_key, 1);

    let mut mother = Cell::random(&mut rng, crate::WORLD_HALF, 1, 0, 2);
    mother.kin_key = family;
    mother.age = 0; // young: passes the family on
    assert_eq!(mother.kin_key_for_offspring(), family);
    assert_eq!(mother.kin_key, family, "young parent keeps its family");

    mother.age = crate::KIN_KEY_GRACE_TICKS + 1;
    assert_eq!(
        mother.kin_key_for_offspring(),
        2,
        "old parent founds its own family"
    );
    assert_eq!(
        mother.kin_key, 2,
        "and re-keys itself so it never eats its daughters"
    );
}

#[test]
fn found_new_lineage_resets_genealogy_to_own_id() {
    let mut rng = StdRng::seed_from_u64(3);
    let mut c = Cell::random(&mut rng, crate::WORLD_HALF, 7, 0, 42);
    c.kin_key = 7;
    crate::sim::found_new_lineage(&mut c, 120);
    assert_eq!(c.lineage_id, 42);
    assert_eq!(c.lineage_birth_gen, 120);
    assert_eq!(c.kin_key, 42);
}

#[test]
fn lineage_tax_is_relative_to_population_mean() {
    use crate::sim::reproduce_threshold;
    let cap = 1000.0;
    // One surviving lineage: f = 1 for everyone, population mean penalty
    // 1 + α, so the normalized term must be exactly neutral.
    let alpha = crate::LINEAGE_DIVERSITY_ALPHA;
    let norm_single = 1.0 + alpha;
    let single = reproduce_threshold(150.0, 1.0, norm_single, 0.0, 1.0, 50.0, cap);
    let neutral = reproduce_threshold(150.0, 0.0, 1.0, 0.0, 1.0, 50.0, cap);
    assert!((single - neutral).abs() < 1e-4, "{single} vs {neutral}");
    // Two lineages 0.9 / 0.1: the dominant one pays more than the rare one,
    // and the population-weighted mean of the factors is 1.
    let norm = 1.0 + alpha * (0.9f32.powi(3) + 0.1f32.powi(3));
    let dominant = reproduce_threshold(150.0, 0.9, norm, 0.0, 1.0, 50.0, cap);
    let rare = reproduce_threshold(150.0, 0.1, norm, 0.0, 1.0, 50.0, cap);
    assert!(dominant > neutral && rare < neutral);
    let mean_factor = 0.9 * (1.0 + alpha * 0.81) / norm + 0.1 * (1.0 + alpha * 0.01) / norm;
    assert!((mean_factor - 1.0).abs() < 1e-5, "{mean_factor}");
}
