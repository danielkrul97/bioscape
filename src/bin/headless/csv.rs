//! CSV per-generation logging and analytics for headless harness.

use bioscape::sim::stats::{
    attack_entropy, behavioral_entropy, bond_cluster_roots, largest_bond_cluster, mean_std,
    normalized_shannon, saturation_frac, w1_effective_rank_avg, w1_row_norm_avg,
    ALTRUIST_STATE_THRESHOLD,
};
use bioscape::sim::{World, EDGE_FRAC_THRESHOLD};

use bioscape::{
    Cell, EventCalendar, SpatialGrid, GRID_CELL_SIZE,
    N_PHEROMONE_CHANNELS, TICKS_PER_GENERATION, WORLD_HALF,
};
use std::io::{BufWriter, Write};
use std::path::Path;

/// Flow columns (`births`, `xover_*`, the Price `*_sel_*` / `*_trans` terms)
/// describe the generation that just ended; see `write_stats`.
pub const CSV_HEADER: &str = "gen,cells,spd_avg,spd_dev,vis_avg,vis_dev,len_avg,wid_avg,hgt_avg,asp_avg,asp_dev,spk_avg,spk_max,food,density,lineages,oldest,ph_emit_ch0_avg,ph_emit_ch1_avg,ph_emit_ch2_avg,ph_emit_ch0_dev,ph_emit_ch1_dev,ph_emit_ch2_dev,ph_burst_score_ch0,ph_burst_score_ch1,ph_burst_score_ch2,abs_x,abs_y,edge_frac,corner_frac,mean_x,mean_y,energy_avg,births,deaths,fertile_ticks,atk_emit,predation_events,recurrent_io,nn_dist_avg,density_avg,density_dev,dmg_avg,noise_avg,bonds_formed,bonds_broken,mean_bond_count,bond_active_frac,bond_signal_avg,adhesion_entropy,bond_stiff_avg,bond_damp_avg,state_avg,state_dev,altruist_frac,fov_avg,fov_dev,temp_avg,topt_avg,topt_dev,carnivore_avg,gain_vis_avg,gain_chem_avg,gain_def_avg,gain_vis_dev,gain_chem_dev,gain_def_dev,cppn_compat,shock_active_count,shock_hazard_intensity_max,shock_climate_offset,shock_food_factor,lineage_count,behavioral_entropy_attack,weight_diversity_w1_norm,spike_count_avg,spike_complexity_avg,spike_total_length_avg,spike_gene_length_avg,ticks_per_sec,coop_food_solved,coop_food_failed,coop_food_arrivals_avg,bonded_attack_eff,swarm_attack_frac,pack_attack_frac,flank_attack_frac,vib_emit_avg,vib_amp_avg,vib_grad_mag_avg,gain_mech_avg,gain_mech_dev,maze_active,maze_in_goal_frac,maze_unique_reach_frac,maze_first_reach_total,lr_avg,lr_std,decay_avg,decay_std,w_norm_avg,neural_spike_frac,izhikevich_frac,repro_avg,repro_std,birth_avg,birth_std,altruism_avg,altruism_std,cluster_bonus_avg,cluster_bonus_std,attack_gate_avg,attack_gate_std,size_ratio_avg,size_ratio_std,defense_avg,defense_std,rw_eatfood_avg,rw_novelty_avg,rw_predation_avg,rw_escape_avg,rw_damage_avg,rw_bondformed_avg,rw_mating_avg,brain_w1_rank_avg,hidden_n_avg,hidden_n_max,rw_hazard_avoided_avg,rw_threat_escaped_avg,vib_emit_active_avg,complexity_floor,cppn_nodes_avg,cppn_links_avg,behavioral_entropy,species_count,elite_coverage,sexual_pref_avg,bond_inherit_pref_avg,cluster_size_max,morphogen_max,kin_key_count,speciation_threshold,functional_links_avg,xover_match_frac,xover_count,hidden_n_sel_surv,hidden_n_sel_repro,hidden_n_trans,cppn_nodes_sel_surv,cppn_nodes_sel_repro,cppn_nodes_trans,hidden_n_trans_reinject,cppn_nodes_trans_reinject,reinject_count,brain_cost_avg,regrowth_avg,regrowth_min,regrowth_depleted_frac,speed_cell_avg,speed_centroid_avg,cluster3_mobility_ratio,big_cluster_count,big_cells_frac,big_rot_coh,big_trans_coh,largest_rot_coh,largest_trans_coh,mill_cells_frac,align_gain_avg,align_gain_sel_surv,align_gain_sel_repro,align_gain_trans,pred_gain_energy,pred_drain_energy,births_no_space,age_deaths,intact_cell_ticks,lesion_cell_ticks,intact_births,lesion_births,intact_deaths,lesion_deaths";

/// Sprint 48: versioned binary header pro checkpoint files.
/// Sprint 66 bump: Cell rozšířen o `cell_id` + `bonds`, BRAIN_OUTPUTS 9→10.
/// Sprint 68 bump: Genome rozšířen o `bond_stiffness` + `bond_damping`,
/// Bond rozšířen o `stiffness` + `damping`. Starší V1/V2 už nelze
/// deserializovat — load vrací error.
/// Sprint 103 bump: BRAIN_HIDDEN 32→50, BRAIN_INPUTS 53→71. Brain weight
/// arrays resize → V3 savefiles incompatible.
/// Sprint 126 bump: multi-channel pheromones (3 fields), BRAIN_INPUTS_SENSORY
/// 21→27, BRAIN_INPUTS 71→77, BRAIN_OUTPUTS 10→12. V4 savefiles incompatible.
///
/// `gen` column convention (load-bearing for cross-seed analysis): each row is
/// labelled with `world.clock.generation`, i.e. the snapshot taken *at the
/// start* of generation N (the pre-loop baseline row is N=0, the initial state).
/// `clock.advance()` increments the generation before this write runs, so the
/// per-generation *flow* counters in the same row — `births`, `deaths`,
/// `fertile_ticks`, `predation_events`, `bonds_formed`/`bonds_broken`,
/// `coop_food_*` — describe the generation that just ENDED (N−1), since they are
/// reset only after this write (headless `main.rs`). When joining flows to a
/// generation, subtract one from `gen`. This off-by-one is intentional and
/// pinned by `csv_tests.rs`; do not silently relabel.
pub fn write_stats<W: Write>(w: &mut W, world: &World, ticks_per_sec: f64) -> std::io::Result<()> {
    let n = world.cells.len();
    if n == 0 {
        // Empty-pop row: zero-padded cell metrics + actual world counters.
        // Sprint 111: shocks exist nezávisle na cell pop, takže reportujeme.
        // Sprint 128: coop events also independent.
        let (shock_active, shock_hazard_max) = shock_summary(world);
        let shock_food_factor =
            bioscape::food_density_shock_multiplier(&world.events.events, world.clock.generation);
        let coop_arrivals_avg = if world.coop_food_events_gen > 0 {
            world.coop_food_arrivals_sum_gen as f64 / world.coop_food_events_gen as f64
        } else {
            0.0
        };
        let maze_active: u8 = if world.obstacles.is_some() { 1 } else { 0 };
        return writeln!(
            w,
            // Column count MUST match the populated row written below (regression
            // test `empty_and_populated_rows_have_same_column_count`). Layout (approx):
            //   gen, cells, 11×0(cell metrics), food, density,
            //   17×0(lineages..mean_y), 0(energy_avg), births, deaths, fertile_ticks,
            //   0(atk_emit), predation, 6×0(recurrent..noise),
            //   bonds_formed, bonds_broken, 21×0(bond..gain_def_dev), 0(cppn_compat),
            //   shock_active, shock_hazard_max, 0.000(climate), shock_food_factor,
            //   0(lineage_count), 0.000, 0.000, 3×0(spike),
            //   ticks_per_sec, coop_solved, coop_failed, coop_arrivals_avg,
            //   bonded_attack_eff, swarm_attack_frac, pack_attack_frac, flank_attack_frac,
            //   maze_active, maze_in_goal_frac, maze_unique_reach_frac, maze_first_reach_total,
            //   …, 0(kin_key_count), speciation_threshold, 0.00(functional_links_avg),
            //   xover_match_frac, xover_count, 6×Price terms, 2×trans_reinject, reinject_count,
            //   brain_cost_avg, 3×regrowth (population-independent), 3×0(mobility),
            //   7×0(mill), 0(align_gain_avg), 3×Price terms(align_gain), 2×predation energy, births_no_space, age_deaths, 6×lesion tally
            "{},0,0,0,0,0,0,0,0,0,0,0,0,{},{:.3},0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,{},{},{},0,{},0,0,0,0,0,0,{},{},0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,{},{:.3},0.000,{:.3},0,0.000,0.000,0,0,0,0.000,{:.1},{},{},{:.3},0.000,0.000,0.000,0.000,0.000,0.000,0.000,0.000,0.000,{},0.000,0.000,{},0.000000,0.000000,0.0000,0.0000,0.000,0.0000,0.0000,0.00,0.00,0.00,0.00,0.000,0.000,0.000,0.000,0.000,0.000,0.000,0.000,0.0000,0.0000,0.000,0.0000,0.000,0.000,0.000,0.000,0.000,0,0.00,0,0.000,0.000,0.0000,0,0.000,0.000,0.000,0,0,0.0000,0.0000,0,0.0000,0,{:.3},0.00,{:.4},{},{:.5},{:.5},{:.5},{:.5},{:.5},{:.5},{:.5},{:.5},{},{:.5},{:.4},{:.4},{:.4},0.0000,0.0000,0.0000,0,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,{:.5},{:.5},{:.5},{:.1},{:.1},{},{},{},{},{},{},{},{}",
            world.clock.generation,
            world.foods.len(),
            world.density_factor,
            world.births_gen,
            world.deaths_gen,
            world.fertile_ticks_gen,
            world.predation_events_gen,
            world.bonds_formed_gen,
            world.bonds_broken_gen,
            shock_active,
            shock_hazard_max,
            shock_food_factor,
            ticks_per_sec,
            world.coop_food_solved_gen,
            world.coop_food_failed_gen,
            coop_arrivals_avg,
            maze_active,
            world.goal_first_reach_tick.len() as u64,
            world.speciation_threshold,
            xover_match_frac(world),
            world.xover_count_gen,
            world.price_terms[0].sel_surv,
            world.price_terms[0].sel_repro,
            world.price_terms[0].trans,
            world.price_terms[1].sel_surv,
            world.price_terms[1].sel_repro,
            world.price_terms[1].trans,
            world.price_terms[0].trans_reinject,
            world.price_terms[1].trans_reinject,
            world.reinject_count_gen,
            brain_cost_avg(world),
            world.resource.mean(),
            world.resource.min(),
            world.resource.frac_below(REGROWTH_DEPLETED_THRESHOLD),
            world.price_terms[2].sel_surv,
            world.price_terms[2].sel_repro,
            world.price_terms[2].trans,
            world.pred_gain_energy_gen,
            world.pred_drain_energy_gen,
            world.births_no_space_gen,
            world.age_deaths_gen,
            world.lesion.cell_ticks[0],
            world.lesion.cell_ticks[1],
            world.lesion.births[0],
            world.lesion.births[1],
            world.lesion.deaths[0],
            world.lesion.deaths[1],
        );
    }
    let mut spd_sum = 0.0_f64;
    let mut spd_sumsq = 0.0_f64;
    let mut vis_sum = 0.0_f64;
    let mut vis_sumsq = 0.0_f64;
    let mut len_sum = 0.0_f64;
    let mut wid_sum = 0.0_f64;
    let mut hgt_sum = 0.0_f64;
    let mut asp_sum = 0.0_f64;
    let mut asp_sumsq = 0.0_f64;
    let mut spk_sum = 0.0_f64;
    let mut spk_max = 0.0_f64;
    let mut spike_count_sum = 0_u64;
    let mut spike_complexity_sum = 0.0_f64;
    let mut spike_total_length_sum = 0.0_f64;
    let mut spike_gene_length_sum = 0.0_f64;
    // Sprint 126: per-channel emit statistics. ph_emit_sum nahrazen polem
    // (avg + sumsq pro stddev). burst_score = mean ((emit_now - emit_prev)²)
    // — vyšší = víc bursty (vs. continuous emission).
    let mut ph_emit_sums = [0.0_f64; N_PHEROMONE_CHANNELS];
    let mut ph_emit_sumsq = [0.0_f64; N_PHEROMONE_CHANNELS];
    let mut ph_burst_sums = [0.0_f64; N_PHEROMONE_CHANNELS];
    let mut atk_emit_sum = 0.0_f64;
    let mut recurrent_io_sum = 0.0_f64;
    let mut density_sum = 0.0_f64;
    let mut density_sumsq = 0.0_f64;
    let mut dmg_sum = 0.0_f64;
    let mut noise_sum = 0.0_f64;
    let mut energy_sum = 0.0_f64;
    let mut abs_x_sum = 0.0_f64;
    let mut abs_y_sum = 0.0_f64;
    let mut x_sum = 0.0_f64;
    let mut y_sum = 0.0_f64;
    let mut edge_count = 0_u64;
    let mut corner_count = 0_u64;
    let mut lineages: std::collections::HashSet<u64> = std::collections::HashSet::new();
    let mut oldest_age: u64 = 0;
    // Sprint 67 bond/adhesion diagnostics: per-cell aggregates pro CSV.
    let mut bond_signal_sum = 0.0_f64;
    let mut total_bonds = 0_u64;
    let mut bonded_cells = 0_u64;
    let mut adhesion_hist = [0_u64; bioscape::ADHESION_TYPE_COUNT as usize];
    // Sprint 68: gene-level diagnostics — mean of bond_stiffness / bond_damping
    // přes celou populaci. Porovnáním s initial draw centerem (BOND_STIFFNESS=4.0,
    // BOND_DAMPING=0.6) se dá detekovat selekční drift.
    let mut bond_stiff_sum = 0.0_f64;
    let mut bond_damp_sum = 0.0_f64;
    // Sprint 80: bistable cell_state diagnostics. Mean + std + altruist_frac
    // (cells s state > 0.6 = committed k altruist attractoru). Bimodální
    // distribuce (mean okolo 0.5, std velký, altruist_frac mezi 0.3-0.7) =
    // očekávaný steady-state. Unimodální drift k 0 = celá populace selfish
    // = food share zcela vypnutý → tissue regime collapsuje.
    let mut state_sum = 0.0_f64;
    let mut state_sumsq = 0.0_f64;
    let mut altruist_count = 0_u64;
    // Sprint 83: per-gen FOV diagnostika. Init populace = π (full sphere);
    // pokles avg + růst dev = aktivní selekce na užší kužel.
    let mut fov_sum = 0.0_f64;
    let mut fov_sumsq = 0.0_f64;
    // Sprint 85: thermal niche metric. Mean temperature na cell pozicích —
    // posun směrem k THERMAL_BOTTOM (~4) = populace migrovala ke dnu (cold,
    // pomalý metabolism), posun k THERMAL_TOP (~30) = surface dwellers.
    let mut temp_sum = 0.0_f64;
    // Sprint 87: thermal_optimum gen statistics. Mean + std → speciation
    // ukazuje, jak se populace rozčlenila mezi cold-prefer / warm-prefer
    // fenotypy. Gen 0 mean ≈ (BOTTOM+TOP)/2 = 17 (uniform init), std ≈ 7.5
    // (uniform sigma).
    let mut topt_sum = 0.0_f64;
    let mut topt_sumsq = 0.0_f64;
    // Sprint 93: per-cell diet diagnostic.
    let mut carnivore_sum = 0.0_f64;
    // Sprint 97: per-category sensor_gain means + stddev. Specialization
    // signal — high stddev (bimodální distribuce) = role differentiation
    // mezi cells. Low stddev s drift v meanu = uniform shift, pokles bez
    // specializace. Mean alone nerozliší tyto dva režimy.
    let mut gain_sum = [0.0_f64; bioscape::N_SENSOR_CATEGORIES];
    let mut gain_sumsq = [0.0_f64; bioscape::N_SENSOR_CATEGORIES];
    for c in &world.cells {
        carnivore_sum += c.genome.carnivore_score as f64;
        for k in 0..bioscape::N_SENSOR_CATEGORIES {
            let g = c.genome.sensor_gains[k] as f64;
            gain_sum[k] += g;
            gain_sumsq[k] += g * g;
        }
    }
    let cell_count = world.cells.len();
    let carnivore_m = if cell_count > 0 {
        carnivore_sum / cell_count as f64
    } else {
        0.0
    };
    let gain_mean_dev = |k: usize| -> (f64, f64) {
        if cell_count == 0 {
            return (0.0, 0.0);
        }
        let n = cell_count as f64;
        let m = gain_sum[k] / n;
        let var = (gain_sumsq[k] / n - m * m).max(0.0);
        (m, var.sqrt())
    };
    let (gain_vis_m, gain_vis_d) = gain_mean_dev(bioscape::SENSOR_CATEGORY_VISION);
    let (gain_chem_m, gain_chem_d) = gain_mean_dev(bioscape::SENSOR_CATEGORY_CHEMISTRY);
    let (gain_def_m, gain_def_d) = gain_mean_dev(bioscape::SENSOR_CATEGORY_DEFENSIVE);
    let (gain_mech_m, gain_mech_d) = gain_mean_dev(bioscape::SENSOR_CATEGORY_MECHANO);
    // Vibration field stats — per-cell aggregates so the row reports what
    // the brain actually saw this tick (sample + gradient at each cell's
    // position), plus the population's mean emission rate.
    let mut vib_emit_sum = 0.0_f64;
    let mut vib_emit_active_sum = 0.0_f64;
    let mut vib_amp_sum = 0.0_f64;
    let mut vib_grad_mag_sum = 0.0_f64;
    for c in &world.cells {
        let pos = c.position;
        vib_emit_sum += bioscape::vibration_emit_for_cell(c) as f64;
        vib_emit_active_sum += bioscape::vibration_active_emit_for_cell(c) as f64;
        vib_amp_sum += world.vibration.sample(pos) as f64;
        let g = world
            .vibration
            .gradient_at(pos, bioscape::VIBRATION_SAMPLE_EPSILON);
        vib_grad_mag_sum += ((g[0] * g[0] + g[1] * g[1] + g[2] * g[2]) as f64).sqrt();
    }
    let vib_emit_m = if cell_count > 0 {
        vib_emit_sum / cell_count as f64
    } else {
        0.0
    };
    let vib_emit_active_m = if cell_count > 0 {
        vib_emit_active_sum / cell_count as f64
    } else {
        0.0
    };
    let vib_amp_m = if cell_count > 0 {
        vib_amp_sum / cell_count as f64
    } else {
        0.0
    };
    let vib_grad_mag_m = if cell_count > 0 {
        vib_grad_mag_sum / cell_count as f64
    } else {
        0.0
    };
    // Sprint 107: speciation distance diagnostic. Sample N pairs random,
    // průměr compatibility_distance na CPPN. Indicator of population-wide
    // genetic divergence (vyšší = víc speciation).
    let cppn_compat_m: f64 = {
        let n_cells = world.cells.len();
        if n_cells < 2 {
            0.0
        } else {
            let pairs = n_cells.clamp(2, 50);
            let mut sum = 0.0_f64;
            let mut count = 0u32;
            for k in 0..pairs {
                let i = k % n_cells;
                let j = (k + n_cells / 2) % n_cells;
                if i != j {
                    sum += bioscape::Cppn::compatibility_distance(
                        &world.cells[i].genome.cppn,
                        &world.cells[j].genome.cppn,
                    ) as f64;
                    count += 1;
                }
            }
            if count > 0 {
                sum / count as f64
            } else {
                0.0
            }
        }
    };
    let current_gen = world.clock.generation;
    for c in &world.cells {
        let s = c.genome.max_speed as f64;
        let v = c.genome.vision_radius as f64;
        let l = c.phenotype.body_length as f64;
        let wd = c.phenotype.body_width as f64;
        let hg = c.phenotype.body_height as f64;
        let aspect = if wd > 1e-6 { l / wd } else { 0.0 };
        let spk = c.phenotype.primary_spike_length() as f64;
        spd_sum += s;
        spd_sumsq += s * s;
        vis_sum += v;
        vis_sumsq += v * v;
        len_sum += l;
        wid_sum += wd;
        hgt_sum += hg;
        asp_sum += aspect;
        asp_sumsq += aspect * aspect;
        spk_sum += spk;
        let fov = c.genome.vision_fov as f64;
        fov_sum += fov;
        fov_sumsq += fov * fov;
        // Sprint 86: temperature includes diurnal + seasonal cycles. Snapshot
        // se bere v aktuálním clock state — temp_avg pak odráží environmental
        // teplotu cells **v okamžiku end-of-gen**, ne time-averaged.
        temp_sum += bioscape::temperature_at_z(
            c.position[2],
            WORLD_HALF,
            world.clock.tick,
            world.clock.generation,
        ) as f64;
        let topt = c.genome.thermal_optimum as f64;
        topt_sum += topt;
        topt_sumsq += topt * topt;
        if spk > spk_max {
            spk_max = spk;
        }
        // Sprint 123: per-cell aggregates pro multi-spike observability.
        spike_count_sum += c.phenotype.spike_count as u64;
        spike_total_length_sum += c.phenotype.total_spike_length() as f64;
        // Genome lengths: the phenotype sum above includes in-life morphing.
        let gene_n = c.genome.spike_count.min(bioscape::SPIKE_SLOTS as u8) as usize;
        spike_gene_length_sum += c.genome.spikes[..gene_n]
            .iter()
            .map(|s| s.length as f64)
            .sum::<f64>();
        let active_n = c.phenotype.spike_count.min(bioscape::SPIKE_SLOTS as u8) as usize;
        if active_n > 0 {
            let mut cmplx_sum = 0.0_f64;
            for slot in 0..active_n {
                cmplx_sum += c.phenotype.spikes[slot].complexity as f64;
            }
            spike_complexity_sum += cmplx_sum / active_n as f64;
        }
        // Sprint 126: per-channel emit aggregates + burst score (累积 variance
        // ze squared tick-to-tick deltas, /TICKS_PER_GENERATION pro mean).
        // last_emit reflektuje právě emitovanou hodnotu (post emit_pheromones).
        for ch in 0..N_PHEROMONE_CHANNELS {
            let cur = c.last_emit[ch] as f64;
            ph_emit_sums[ch] += cur;
            ph_emit_sumsq[ch] += cur * cur;
            ph_burst_sums[ch] += c.burst_accum[ch] as f64;
        }
        atk_emit_sum += c.last_outputs[6].max(0.0) as f64;
        // Sprint 28 adoption metric: mean hidden activity over the active
        // neurons → ∈ [0, 1]. ~0 means the brain ignores its recurrent state.
        let hidden_n = c.genome.brain.hidden_n as usize;
        let mut h_abs = 0.0_f64;
        for &h in c.last_hidden.iter().take(hidden_n) {
            h_abs += c.genome.neuron_model.activity(h) as f64;
        }
        recurrent_io_sum += h_abs / hidden_n.max(1) as f64;
        // Sprint 29 quorum sensing metric: index 13 = local_density input.
        let dens = c.last_inputs[13] as f64;
        density_sum += dens;
        density_sumsq += dens * dens;
        // Sprint 30 damage signal adoption: index 14 = damage input. Když roste
        // napříč generacemi, populace je pod selekčním tlakem (predace/hazard),
        // pokud zůstává ~0, žádná nedobrovolná energy loss neprobíhá.
        dmg_sum += c.last_inputs[14] as f64;
        noise_sum += world
            .map
            .sample([c.position[0], c.position[1], c.position[2]]) as f64;
        energy_sum += c.energy as f64;
        let nx = (c.position[0] / WORLD_HALF[0]).clamp(-1.0, 1.0);
        let ny = (c.position[1] / WORLD_HALF[1]).clamp(-1.0, 1.0);
        let ax = nx.abs();
        let ay = ny.abs();
        x_sum += nx as f64;
        y_sum += ny as f64;
        abs_x_sum += ax as f64;
        abs_y_sum += ay as f64;
        let near_x = ax >= EDGE_FRAC_THRESHOLD;
        let near_y = ay >= EDGE_FRAC_THRESHOLD;
        if near_x || near_y {
            edge_count += 1;
        }
        if near_x && near_y {
            corner_count += 1;
        }
        lineages.insert(c.lineage_id);
        let age = current_gen.saturating_sub(c.lineage_birth_gen);
        if age > oldest_age {
            oldest_age = age;
        }
        // Sprint 67 bond/adhesion diagnostics.
        bond_signal_sum += c.last_outputs[9].max(0.0) as f64;
        let cell_bonds = c.bonds.iter().filter(|b| b.is_some()).count() as u64;
        total_bonds += cell_bonds;
        if cell_bonds > 0 {
            bonded_cells += 1;
        }
        let t_idx = (c.genome.adhesion_type as usize) % adhesion_hist.len();
        adhesion_hist[t_idx] += 1;
        // Sprint 68 gene means.
        bond_stiff_sum += c.genome.bond_stiffness as f64;
        bond_damp_sum += c.genome.bond_damping as f64;
        // Sprint 80 cell_state.
        let cs = c.cell_state as f64;
        state_sum += cs;
        state_sumsq += cs * cs;
        if c.cell_state > ALTRUIST_STATE_THRESHOLD {
            altruist_count += 1;
        }
    }
    let nf = n as f64;
    let spd_m = spd_sum / nf;
    let vis_m = vis_sum / nf;
    let len_m = len_sum / nf;
    let wid_m = wid_sum / nf;
    let hgt_m = hgt_sum / nf;
    let asp_m = asp_sum / nf;
    let spk_m = spk_sum / nf;
    let spd_d = ((spd_sumsq / nf) - spd_m * spd_m).max(0.0).sqrt();
    let vis_d = ((vis_sumsq / nf) - vis_m * vis_m).max(0.0).sqrt();
    let asp_d = ((asp_sumsq / nf) - asp_m * asp_m).max(0.0).sqrt();
    // Sprint 126: per-channel emit/burst means + std. ph_burst is normalized
    // per-tick (suma squared deltas / ticks_per_gen) — comparable napříč gens.
    let ticks_per_gen = TICKS_PER_GENERATION as f64;
    let mut ph_emit_m = [0.0_f64; N_PHEROMONE_CHANNELS];
    let mut ph_emit_d = [0.0_f64; N_PHEROMONE_CHANNELS];
    let mut ph_burst_m = [0.0_f64; N_PHEROMONE_CHANNELS];
    for ch in 0..N_PHEROMONE_CHANNELS {
        let m = ph_emit_sums[ch] / nf;
        ph_emit_m[ch] = m;
        ph_emit_d[ch] = ((ph_emit_sumsq[ch] / nf) - m * m).max(0.0).sqrt();
        ph_burst_m[ch] = ph_burst_sums[ch] / (nf * ticks_per_gen);
    }
    let atk_emit_m = atk_emit_sum / nf;
    let recurrent_io_m = recurrent_io_sum / nf;
    let energy_m = energy_sum / nf;
    let abs_x_m = abs_x_sum / nf;
    let abs_y_m = abs_y_sum / nf;
    let x_m = x_sum / nf;
    let y_m = y_sum / nf;
    let edge_f = edge_count as f64 / nf;
    let corner_f = corner_count as f64 / nf;
    let density_m = density_sum / nf;
    let density_d = ((density_sumsq / nf) - density_m * density_m)
        .max(0.0)
        .sqrt();
    let dmg_m = dmg_sum / nf;
    let noise_m = noise_sum / nf;
    // Sprint 67 bond/adhesion diagnostics.
    let bond_signal_m = bond_signal_sum / nf;
    let mean_bond_count = total_bonds as f64 / nf;
    let bond_active_frac = bonded_cells as f64 / nf;
    // Shannon entropy of adhesion_type distribution, normalized by log2(K)
    // (K = ADHESION_TYPE_COUNT) — uniformní distribuce → 1.0, monokultura → 0.0.
    let adhesion_entropy = normalized_shannon(&adhesion_hist);
    // Sprint 68 gene means.
    let bond_stiff_m = bond_stiff_sum / nf;
    let bond_damp_m = bond_damp_sum / nf;
    // Sprint 80 cell_state stats.
    let state_m = state_sum / nf;
    let state_d = ((state_sumsq / nf) - state_m * state_m).max(0.0).sqrt();
    let altruist_frac = altruist_count as f64 / nf;
    // Sprint 83 vision_fov stats.
    let fov_m = fov_sum / nf;
    let fov_d = ((fov_sumsq / nf) - fov_m * fov_m).max(0.0).sqrt();
    // Sprint 85 thermal niche — mean teplota.
    let temp_m = temp_sum / nf;
    // Sprint 87 thermal_optimum gen.
    let topt_m = topt_sum / nf;
    let topt_d = ((topt_sumsq / nf) - topt_m * topt_m).max(0.0).sqrt();
    // Sprint 29 spatial clustering metric: mean nearest-neighbor distance.
    let nn_dist_m = {
        let positions: Vec<[f32; 3]> = world.cells.iter().map(|c| c.position).collect();
        mean_nearest_neighbor_distance(&positions)
    };
    // Sprint 111: shock observability + diversity metrics (Shannon attack
    // entropy, brain w1 frobenius std).
    let (shock_active, shock_hazard_max) = shock_summary(world);
    // Sprint 112: per-population mean climate offset (suma signed offsetů /
    // n). Identical 0.0 když events.empty nebo žádný ClimateShift aktivní.
    let climate_offset_avg: f64 = if n > 0 {
        let sum: f64 = world
            .cells
            .iter()
            .map(|c| world.climate_offset_at([c.position[0], c.position[1]]) as f64)
            .sum();
        sum / nf
    } else {
        0.0
    };
    let lineage_count = lineages.len();
    let behavioral_entropy_attack = attack_entropy(&world.cells);
    let weight_diversity_w1_norm = w1_frobenius_std(&world.cells);
    // Sprint 113: globální FoodCrash multiplikátor (1.0 default, < 1.0 při
    // aktivním FoodCrash). Single per-gen scalar — žádný spatial average.
    let shock_food_factor =
        bioscape::food_density_shock_multiplier(&world.events.events, world.clock.generation);
    let spike_count_avg = if n > 0 {
        spike_count_sum as f64 / nf
    } else {
        0.0
    };
    let spike_complexity_avg = if n > 0 {
        spike_complexity_sum / nf
    } else {
        0.0
    };
    let spike_total_length_avg = if n > 0 {
        spike_total_length_sum / nf
    } else {
        0.0
    };
    let spike_gene_length_avg = if n > 0 {
        spike_gene_length_sum / nf
    } else {
        0.0
    };
    // Sprint 128: coop food per-gen events (solved/failed) + mean arrivals per
    // event (přes všechny zaniklé v gen, vč. expired-without-trigger).
    let coop_arrivals_avg = if world.coop_food_events_gen > 0 {
        world.coop_food_arrivals_sum_gen as f64 / world.coop_food_events_gen as f64
    } else {
        0.0
    };
    let bonded_attack_eff = if world.bonded_attacks_gen > 0 && world.solo_attacks_gen > 0 {
        let b_avg = world.bonded_attack_gain_sum_gen / world.bonded_attacks_gen as f64;
        let s_avg = world.solo_attack_gain_sum_gen / world.solo_attacks_gen as f64;
        if s_avg > 0.0 {
            b_avg / s_avg
        } else {
            0.0
        }
    } else {
        0.0
    };
    let swarm_attack_frac = if world.attack_victims_gen > 0 {
        world.swarm_attacks_gen as f64 / world.attack_victims_gen as f64
    } else {
        0.0
    };
    let pack_attack_frac = if world.swarm_attacks_gen > 0 {
        world.pack_attacks_gen as f64 / world.swarm_attacks_gen as f64
    } else {
        0.0
    };
    // 2026-10: share of swarm victims that were hit from ≥2 sides (flank bonus).
    let flank_attack_frac = if world.swarm_attacks_gen > 0 {
        world.flank_attacks_gen as f64 / world.swarm_attacks_gen as f64
    } else {
        0.0
    };
    // Maze navigation metrics — all zero when `world.obstacles` is None,
    // i.e. no `--maze` flag. `maze_in_goal_frac` is the per-tick fraction of
    // the population inside the goal zone, averaged over the generation;
    // `maze_unique_reach_frac` is distinct cells that touched the goal this
    // gen / current pop; `maze_first_reach_total` is the cumulative count of
    // cell_ids that have ever first-touched the goal across all generations.
    let maze_active: u8 = if world.obstacles.is_some() { 1 } else { 0 };
    let maze_in_goal_frac = if maze_active == 1 && n > 0 {
        world.goal_zone_ticks_gen as f64 / (TICKS_PER_GENERATION as f64 * nf)
    } else {
        0.0
    };
    let maze_unique_reach_frac = if maze_active == 1 && n > 0 {
        world.goal_unique_reachers_gen.len() as f64 / nf
    } else {
        0.0
    };
    let maze_first_reach_total = world.goal_first_reach_tick.len() as u64;
    // Sprint 140: per-cell rate stats from Sprint 136/137 genome fields.
    let (lr_avg, lr_std) = mean_std(world.cells.iter().map(|c| c.genome.learning_rate as f64));
    let (decay_avg, decay_std) = mean_std(
        world
            .cells
            .iter()
            .map(|c| c.genome.trace_decay_per_sec as f64),
    );
    // Sprint 187: per-cell reproduction threshold + birth donation (r/K
    // niche tracking — two axes that should correlate negatively if pure
    // r and K strategies emerge as distinct attractors).
    let (repro_avg, repro_std) = mean_std(
        world
            .cells
            .iter()
            .map(|c| c.genome.reproduce_at_energy as f64),
    );
    let (birth_avg, birth_std) = mean_std(world.cells.iter().map(|c| c.genome.birth_energy as f64));
    // Sprint 187: per-cell altruism + cluster bonus. Polymorphism vs
    // convergence in long runs answers the kin-selection question.
    let (altruism_avg, altruism_std) = mean_std(
        world
            .cells
            .iter()
            .map(|c| c.genome.altruism_share_frac as f64),
    );
    let (cluster_bonus_avg, cluster_bonus_std) = mean_std(
        world
            .cells
            .iter()
            .map(|c| c.genome.cluster_share_bonus as f64),
    );
    // Sprint 187: per-cell aggression traits. attack_gate drift down = hawk
    // pressure, drift up = dove. defense_contribution drift up = altruistic
    // defense emerging (parallel to altruism_share_frac).
    let (attack_gate_avg, attack_gate_std) =
        mean_std(world.cells.iter().map(|c| c.genome.attack_gate as f64));
    let (size_ratio_avg, size_ratio_std) = mean_std(
        world
            .cells
            .iter()
            .map(|c| c.genome.predation_size_ratio as f64),
    );
    let (defense_avg, defense_std) = mean_std(
        world
            .cells
            .iter()
            .map(|c| c.genome.defense_contribution as f64),
    );
    // Sprint 187: per-cell reward weights (7 kinds). Means only — stds skipped
    // for CSV compactness (variance can be inferred from per-tick events).
    let mut rw_means = [0.0_f64; bioscape::N_REWARD_KINDS];
    if n > 0 {
        for c in world.cells.iter() {
            for (m, w) in rw_means.iter_mut().zip(c.genome.reward_weights.iter()) {
                *m += *w as f64;
            }
        }
        for m in rw_means.iter_mut() {
            *m /= nf;
        }
    }
    // Sprint 140: mean L2 norm across w1 rows of all cells. Synaptic
    // scaling (S138) caps row norms at `W_NORM_CAP`; this metric tracks
    // how close the population sits to the cap on average.
    let w_norm_avg = w1_row_norm_avg(&world.cells);
    // Sprint 142 SNN bridge: end-of-gen snapshot fraction of hidden
    // activations close to tanh saturation (|h| > 0.8). Acts as a
    // passive proxy for "spike events" without the per-tick GPU readback
    // a true STDP path would need; informs whether the population is
    // running in a saturated regime (high frac) or staying in the
    // responsive zone (low frac).
    let neural_spike_frac = saturation_frac(&world.cells);
    // Sprint 149: fraction of population on the Izhikevich neuron model.
    // Activates with `MutationConfig::model_flip_rate > 0` — pre-S149 runs
    // produce 0.0 throughout. Tracking how this fraction evolves answers
    // whether SNN cells carve a niche worth investing in.
    let izhikevich_frac = if n > 0 {
        let count = world
            .cells
            .iter()
            .filter(|c| matches!(c.genome.neuron_model, bioscape::NeuronModel::Izhikevich))
            .count();
        count as f64 / nf
    } else {
        0.0
    };
    // Mean effective rank of the hidden layer's input weights. The
    // environment-pressure decade asks "does evolution use brain capacity";
    // every other column is a behavioural proxy — this is the only one that
    // measures the capacity directly. 1.0 = rank-1 collapse (every hidden
    // neuron the same receptive field), → hidden_n = fully decorrelated.
    let w1_eff_rank = w1_effective_rank_avg(&world.cells);
    // Brain topology size. `hidden_n` (active hidden-neuron count) is now an
    // inherited + mutated genome gene — was hardcoded `BRAIN_HIDDEN_DEFAULT`.
    // These columns show whether selection grows or shrinks the hidden layer.
    let hidden_n_sum: u64 = world
        .cells
        .iter()
        .map(|c| c.genome.brain.hidden_n as u64)
        .sum();
    let hidden_n_avg = hidden_n_sum as f64 / nf;
    let hidden_n_max = world
        .cells
        .iter()
        .map(|c| c.genome.brain.hidden_n)
        .max()
        .unwrap_or(0);
    // Sprint 203: complexity & open-endedness metrics. `complexity_floor` is
    // the simplest surviving brain (min active hidden count) — the ratchet
    // target, expected to rise once selection rewards computation. `cppn_*`
    // track structural genome size; `behavioral_entropy` is strategy-space
    // diversity. `species_count` is a placeholder (0) here — Sprint 204 fills
    // it from the CPPN speciation gate.
    let complexity_floor = world
        .cells
        .iter()
        .map(|c| c.genome.brain.hidden_n)
        .min()
        .unwrap_or(0);
    let cppn_nodes_avg = world
        .cells
        .iter()
        .map(|c| c.genome.cppn.num_nodes as f64)
        .sum::<f64>()
        / nf;
    let cppn_links_avg = world
        .cells
        .iter()
        .map(|c| c.genome.cppn.num_links as f64)
        .sum::<f64>()
        / nf;
    let behavioral_entropy_strategy = behavioral_entropy(&world.cells);
    // Sprint 204: distinct CPPN-compatibility species assigned at the last
    // generation boundary by `World::classify_species`.
    let species_count = world
        .cells
        .iter()
        .map(|c| c.species_id)
        .collect::<std::collections::HashSet<u32>>()
        .len() as u64;
    // Sprint 206: occupied cells of the MAP-Elites archive — open-endedness
    // proxy (how much of strategy space the population has ever covered).
    let elite_coverage = world.elite_archive.len() as u64;
    // Family keys of the clonal-predation exclusion (see `Cell::kin_key`) and
    // the speciation metric's gene count: both show whether the diversity
    // mechanics still have something to act on.
    let kin_key_count = world
        .cells
        .iter()
        .map(|c| c.kin_key)
        .collect::<std::collections::HashSet<u64>>()
        .len() as u64;
    let functional_links_avg = world
        .cells
        .iter()
        .map(|c| c.genome.cppn.functional_link_count() as f64)
        .sum::<f64>()
        / nf;
    // S213: mean sexual-vs-asexual preference gene — reveals which reproduction
    // strategy evolution favours (1.0 = all sexual, 0.0 = all asexual division).
    let sexual_pref_avg = if n > 0 {
        world
            .cells
            .iter()
            .map(|c| c.genome.sexual_pref as f64)
            .sum::<f64>()
            / nf
    } else {
        0.0
    };
    // S225: mean heritable heading-coupling gain along bonds.
    let align_gain_avg = if n > 0 {
        world
            .cells
            .iter()
            .map(|c| c.genome.align_gain as f64)
            .sum::<f64>()
            / nf
    } else {
        0.0
    };
    // S213: mean division bond-inheritance gene — tracks whether selection
    // favours heritable multicellularity (1.0 = always inherit, 0.0 = never).
    let bond_inherit_pref_avg = if n > 0 {
        world
            .cells
            .iter()
            .map(|c| c.genome.bond_inherit_pref as f64)
            .sum::<f64>()
            / nf
    } else {
        0.0
    };
    // Axis C morphogenesis diagnostics. `cluster_size_max` = largest bonded
    // connected component (organism size). `morphogen_max` = deepest interiority
    // reached (cluster compactness proxy).
    let morphogen_max = world.morphogen.values().copied().fold(0.0_f32, f32::max) as f64;
    let cluster_roots = bond_cluster_roots(&world.cells);
    let cluster_size_max = largest_bond_cluster(&cluster_roots) as f64;
    let velocities: Vec<[f32; 3]> = world.cells.iter().map(|c| c.velocity).collect();
    let mobility = mobility_from_clusters(&velocities, &cluster_roots);
    let positions: Vec<[f32; 3]> = world.cells.iter().map(|c| c.position).collect();
    let mill = mill_from_clusters(
        &positions,
        &velocities,
        &cluster_roots,
        [bioscape::WORLD_HALF[0], bioscape::WORLD_HALF[1], 0.0],
    );
    writeln!(
        w,
        "{},{},{:.2},{:.3},{:.2},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{},{:.3},{},{},{:.3},{:.3},{:.3},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.2},{},{},{},{:.3},{},{:.3},{:.2},{:.3},{:.3},{:.3},{:.3},{},{},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.2},{:.2},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{},{:.3},{:.3},{:.3},{},{:.3},{:.3},{:.3},{:.3},{:.3},{:.4},{:.1},{},{},{:.3},{:.3},{:.3},{:.3},{:.3},{:.4},{:.4},{:.4},{:.3},{:.3},{},{:.4},{:.4},{},{:.6},{:.6},{:.4},{:.4},{:.3},{:.4},{:.4},{:.2},{:.2},{:.2},{:.2},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.4},{:.4},{:.3},{:.4},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.2},{},{:.3},{:.3},{:.4},{},{:.3},{:.3},{:.3},{},{},{:.4},{:.4},{:.0},{:.4},{},{:.3},{:.2},{:.4},{},{:.5},{:.5},{:.5},{:.5},{:.5},{:.5},{:.5},{:.5},{},{:.5},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.5},{:.5},{:.5},{:.1},{:.1},{},{},{},{},{},{},{},{}",
        world.clock.generation,
        n,
        spd_m,
        spd_d,
        vis_m,
        vis_d,
        len_m,
        wid_m,
        hgt_m,
        asp_m,
        asp_d,
        spk_m,
        spk_max,
        world.foods.len(),
        world.density_factor,
        lineages.len(),
        oldest_age,
        ph_emit_m[0],
        ph_emit_m[1],
        ph_emit_m[2],
        ph_emit_d[0],
        ph_emit_d[1],
        ph_emit_d[2],
        ph_burst_m[0],
        ph_burst_m[1],
        ph_burst_m[2],
        abs_x_m,
        abs_y_m,
        edge_f,
        corner_f,
        x_m,
        y_m,
        energy_m,
        world.births_gen,
        world.deaths_gen,
        world.fertile_ticks_gen,
        atk_emit_m,
        world.predation_events_gen,
        recurrent_io_m,
        nn_dist_m,
        density_m,
        density_d,
        dmg_m,
        noise_m,
        // Sprint 67 bond/adhesion diagnostics.
        world.bonds_formed_gen,
        world.bonds_broken_gen,
        mean_bond_count,
        bond_active_frac,
        bond_signal_m,
        adhesion_entropy,
        // Sprint 68 gene means.
        bond_stiff_m,
        bond_damp_m,
        // Sprint 80 cell_state diagnostics.
        state_m,
        state_d,
        altruist_frac,
        // Sprint 83 vision_fov diagnostics.
        fov_m,
        fov_d,
        // Sprint 85 thermal niche.
        temp_m,
        // Sprint 87 thermal_optimum gen.
        topt_m,
        topt_d,
        // Sprint 93 diet diagnostic.
        carnivore_m,
        // Sprint 97 sensor_gain category means + stddev.
        gain_vis_m,
        gain_chem_m,
        gain_def_m,
        gain_vis_d,
        gain_chem_d,
        gain_def_d,
        // Sprint 107: CPPN speciation distance.
        cppn_compat_m,
        // Sprint 111: shock state + diversity metrics.
        // Sprint 112: shock_climate_offset = mean signed temperature offset
        // přes všechny cells z aktivních ClimateShift shocků (0.0 default).
        // Sprint 113: shock_food_factor = global FoodCrash multiplikátor
        // (1.0 default, clamp na FOOD_CRASH_MIN_FACTOR floor).
        shock_active,
        shock_hazard_max,
        climate_offset_avg,
        shock_food_factor,
        lineage_count,
        behavioral_entropy_attack,
        weight_diversity_w1_norm,
        // Sprint 123/125 multi-spike observability.
        spike_count_avg,
        spike_complexity_avg,
        spike_total_length_avg,
        spike_gene_length_avg,
        ticks_per_sec,
        // Sprint 128: cooperative food packet events.
        world.coop_food_solved_gen,
        world.coop_food_failed_gen,
        coop_arrivals_avg,
        bonded_attack_eff,
        swarm_attack_frac,
        pack_attack_frac,
        flank_attack_frac,
        // Vibration / mechanosensory diagnostics. Emit is the population's
        // mean motion-driven amplitude per tick; amp + grad_mag are sampled
        // at each cell's position so they reflect what the brain actually
        // read this tick.
        vib_emit_m,
        vib_amp_m,
        vib_grad_mag_m,
        gain_mech_m,
        gain_mech_d,
        maze_active,
        maze_in_goal_frac,
        maze_unique_reach_frac,
        maze_first_reach_total,
        // Sprint 140
        lr_avg,
        lr_std,
        decay_avg,
        decay_std,
        w_norm_avg,
        // Sprint 142
        neural_spike_frac,
        // Sprint 149
        izhikevich_frac,
        // Sprint 187
        repro_avg,
        repro_std,
        birth_avg,
        birth_std,
        altruism_avg,
        altruism_std,
        cluster_bonus_avg,
        cluster_bonus_std,
        attack_gate_avg,
        attack_gate_std,
        size_ratio_avg,
        size_ratio_std,
        defense_avg,
        defense_std,
        rw_means[0], // EatFood
        rw_means[1], // Novelty
        rw_means[2], // Predation
        rw_means[3], // EscapedAttack
        rw_means[4], // Damage
        rw_means[5], // BondFormed
        rw_means[6], // MateSignalAccepted
        w1_eff_rank,
        hidden_n_avg,
        hidden_n_max,
        rw_means[7], // HazardAvoided
        rw_means[8], // ThreatEscaped
        // Brain-controlled vibration emit (rectified last_outputs[14] ×
        // MAX_ACTIVE_EMIT, averaged over the population). Compare with
        // `vib_emit_m` (total) — passive component = total − active.
        vib_emit_active_m,
        // Sprint 203: complexity & open-endedness metrics.
        complexity_floor,
        cppn_nodes_avg,
        cppn_links_avg,
        behavioral_entropy_strategy,
        species_count,
        // Sprint 206: MAP-Elites archive coverage (occupied behavioural cells).
        elite_coverage,
        // S213: mean sexual_pref gene.
        sexual_pref_avg,
        // S213: mean bond_inherit_pref gene.
        bond_inherit_pref_avg,
        // Axis C: morphogenesis diagnostics.
        cluster_size_max,
        morphogen_max,
        kin_key_count,
        world.speciation_threshold,
        functional_links_avg,
        xover_match_frac(world),
        world.xover_count_gen,
        world.price_terms[0].sel_surv,
        world.price_terms[0].sel_repro,
        world.price_terms[0].trans,
        world.price_terms[1].sel_surv,
        world.price_terms[1].sel_repro,
        world.price_terms[1].trans,
        world.price_terms[0].trans_reinject,
        world.price_terms[1].trans_reinject,
        world.reinject_count_gen,
        brain_cost_avg(world),
        world.resource.mean(),
        world.resource.min(),
        world.resource.frac_below(REGROWTH_DEPLETED_THRESHOLD),
        mobility.speed_cell_avg,
        mobility.speed_centroid_avg,
        mobility.cluster3_mobility_ratio,
        mill.big_cluster_count,
        mill.big_cells_frac,
        mill.big_rot_coh,
        mill.big_trans_coh,
        mill.largest_rot_coh,
        mill.largest_trans_coh,
        mill.mill_cells_frac,
        align_gain_avg,
        world.price_terms[2].sel_surv,
        world.price_terms[2].sel_repro,
        world.price_terms[2].trans,
        world.pred_gain_energy_gen,
        world.pred_drain_energy_gen,
        world.births_no_space_gen,
        world.age_deaths_gen,
        world.lesion.cell_ticks[0],
        world.lesion.cell_ticks[1],
        world.lesion.births[0],
        world.lesion.births[1],
        world.lesion.deaths[0],
        world.lesion.deaths[1],
    )
}

/// Mean brain-metabolism drain per cell per second over the generation.
fn brain_cost_avg(world: &World) -> f64 {
    if world.brain_cost_cell_secs_gen > 0.0 {
        world.brain_cost_energy_gen / world.brain_cost_cell_secs_gen
    } else {
        0.0
    }
}

fn xover_match_frac(world: &World) -> f64 {
    if world.xover_links_gen == 0 {
        return 0.0;
    }
    world.xover_matched_gen as f64 / world.xover_links_gen as f64
}

/// Grid cells with resource below this count as depleted (`regrowth_depleted_frac`).
const REGROWTH_DEPLETED_THRESHOLD: f32 = 0.2;

#[derive(Debug, Default, Clone, Copy, PartialEq)]
struct Mobility {
    speed_cell_avg: f64,
    /// Size-weighted mean over bond clusters (singletons included) of the
    /// speed of the cluster's mean member velocity.
    speed_centroid_avg: f64,
    /// Over clusters of ≥ 3 cells: size-weighted centroid speed divided by
    /// mean member speed. A cluster spinning in place moves its cells but not
    /// its centroid (→ 0); pure translation gives 1. 0 without such clusters.
    cluster3_mobility_ratio: f64,
}

/// `cluster_of[i]` labels cell `i`'s cluster with an index `< velocities.len()`.
fn mobility_from_clusters(velocities: &[[f32; 3]], cluster_of: &[usize]) -> Mobility {
    let n = velocities.len();
    assert_eq!(cluster_of.len(), n, "one cluster label per cell");
    if n == 0 {
        return Mobility::default();
    }
    let norm = |v: [f64; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    let mut size = vec![0usize; n];
    let mut vel_sum = vec![[0.0_f64; 3]; n];
    let mut speed_sum = vec![0.0_f64; n];
    let mut cell_speed_total = 0.0_f64;
    for (v, &c) in velocities.iter().zip(cluster_of) {
        let v = [v[0] as f64, v[1] as f64, v[2] as f64];
        let speed = norm(v);
        cell_speed_total += speed;
        size[c] += 1;
        speed_sum[c] += speed;
        for a in 0..3 {
            vel_sum[c][a] += v[a];
        }
    }
    let mut centroid_weighted = 0.0_f64;
    let mut big_centroid_weighted = 0.0_f64;
    let mut big_cell_speed = 0.0_f64;
    for c in 0..n {
        if size[c] == 0 {
            continue;
        }
        // size × |mean velocity| = |Σ velocity|.
        let weighted = norm(vel_sum[c]);
        centroid_weighted += weighted;
        if size[c] >= 3 {
            big_centroid_weighted += weighted;
            big_cell_speed += speed_sum[c];
        }
    }
    Mobility {
        speed_cell_avg: cell_speed_total / n as f64,
        speed_centroid_avg: centroid_weighted / n as f64,
        cluster3_mobility_ratio: if big_cell_speed > 0.0 {
            big_centroid_weighted / big_cell_speed
        } else {
            0.0
        },
    }
}

/// Clusters at or above this size count as organisms for the mill diagnostics;
/// the size-weighted `cluster3_mobility_ratio` is dominated by the many small
/// clusters, whose uncoordinated motion already scores ~1/sqrt(size).
const BIG_CLUSTER_MIN: usize = 8;
/// A big cluster is a "mill" when its members circle the centroid coherently
/// while the centroid itself barely moves.
const MILL_ROT_MIN: f64 = 0.6;
const MILL_TRANS_MAX: f64 = 0.3;

#[derive(Debug, Default, Clone, Copy, PartialEq)]
struct MillStats {
    big_cluster_count: usize,
    /// Share of all cells living in clusters of >= `BIG_CLUSTER_MIN`.
    big_cells_frac: f64,
    /// Size-weighted mean over big clusters of |Σ r'×v'| / Σ |r'||v'| with
    /// r', v' relative to the cluster centroid: rigid spin → 1, random → ~1/sqrt(n).
    big_rot_coh: f64,
    /// Size-weighted mean over big clusters of |Σ v| / Σ |v|: translation → 1.
    big_trans_coh: f64,
    largest_rot_coh: f64,
    largest_trans_coh: f64,
    /// Share of all cells living in big clusters classified as mills.
    mill_cells_frac: f64,
}

/// `wrap_half[a]` > 0 marks a toroidal axis; member positions are unwrapped
/// around the first member before the centroid is taken so a cluster
/// straddling the seam is not torn in two.
fn mill_from_clusters(
    positions: &[[f32; 3]],
    velocities: &[[f32; 3]],
    cluster_of: &[usize],
    wrap_half: [f32; 3],
) -> MillStats {
    let n = positions.len();
    assert_eq!(velocities.len(), n, "one velocity per cell");
    assert_eq!(cluster_of.len(), n, "one cluster label per cell");
    if n == 0 {
        return MillStats::default();
    }
    // Ordered by cluster label so equal-size clusters tie-break the same way
    // in every process; a hash map would make `largest_*` run-dependent.
    let mut members: std::collections::BTreeMap<usize, Vec<usize>> = std::collections::BTreeMap::new();
    for (i, &c) in cluster_of.iter().enumerate() {
        members.entry(c).or_default().push(i);
    }
    let norm = |v: [f64; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    let cross = |a: [f64; 3], b: [f64; 3]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let unwrap = |a: f32, b: f32, half: f32| -> f64 {
        let d = (a - b) as f64;
        if half > 0.0 {
            let w = 2.0 * half as f64;
            d - (d / w).round() * w
        } else {
            d
        }
    };
    let mut stats = MillStats::default();
    let mut big_cells = 0usize;
    let mut rot_weighted = 0.0_f64;
    let mut trans_weighted = 0.0_f64;
    let mut mill_cells = 0usize;
    let mut largest = 0usize;
    for ids in members.values() {
        let size = ids.len();
        if size < BIG_CLUSTER_MIN {
            continue;
        }
        let r0 = positions[ids[0]];
        let rel: Vec<[f64; 3]> = ids
            .iter()
            .map(|&i| {
                let p = positions[i];
                [
                    unwrap(p[0], r0[0], wrap_half[0]),
                    unwrap(p[1], r0[1], wrap_half[1]),
                    unwrap(p[2], r0[2], wrap_half[2]),
                ]
            })
            .collect();
        let vel: Vec<[f64; 3]> = ids
            .iter()
            .map(|&i| [velocities[i][0] as f64, velocities[i][1] as f64, velocities[i][2] as f64])
            .collect();
        let mut centroid = [0.0_f64; 3];
        let mut vel_sum = [0.0_f64; 3];
        let mut speed_sum = 0.0_f64;
        for (r, v) in rel.iter().zip(&vel) {
            for a in 0..3 {
                centroid[a] += r[a] / size as f64;
                vel_sum[a] += v[a];
            }
            speed_sum += norm(*v);
        }
        let v_c = [vel_sum[0] / size as f64, vel_sum[1] / size as f64, vel_sum[2] / size as f64];
        let mut ang = [0.0_f64; 3];
        let mut ang_max = 0.0_f64;
        for (r, v) in rel.iter().zip(&vel) {
            let rp = [r[0] - centroid[0], r[1] - centroid[1], r[2] - centroid[2]];
            let vp = [v[0] - v_c[0], v[1] - v_c[1], v[2] - v_c[2]];
            let c = cross(rp, vp);
            for a in 0..3 {
                ang[a] += c[a];
            }
            ang_max += norm(rp) * norm(vp);
        }
        let rot = if ang_max > 0.0 { norm(ang) / ang_max } else { 0.0 };
        let trans = if speed_sum > 0.0 { norm(vel_sum) / speed_sum } else { 0.0 };
        stats.big_cluster_count += 1;
        big_cells += size;
        rot_weighted += rot * size as f64;
        trans_weighted += trans * size as f64;
        if rot >= MILL_ROT_MIN && trans <= MILL_TRANS_MAX {
            mill_cells += size;
        }
        if size > largest {
            largest = size;
            stats.largest_rot_coh = rot;
            stats.largest_trans_coh = trans;
        }
    }
    if big_cells > 0 {
        stats.big_cells_frac = big_cells as f64 / n as f64;
        stats.big_rot_coh = rot_weighted / big_cells as f64;
        stats.big_trans_coh = trans_weighted / big_cells as f64;
        stats.mill_cells_frac = mill_cells as f64 / n as f64;
    }
    stats
}

/// Sprint 111: aktivní shock summary pro CSV. Vrací `(count, hazard_intensity_max)`,
/// kde max je `intensity * shock_ramp_factor(event, gen)` přes všechny aktivní
/// `HazardPulse` eventy. Bez aktivních eventů nebo žádný HazardPulse → `(0, 0.0)`.
pub fn shock_summary(world: &World) -> (u32, f64) {
    let gen = world.clock.generation;
    let tick = world.clock.tick;
    let mut count: u32 = 0;
    let mut hazard_max: f64 = 0.0;
    for event in world.events.active(gen, tick) {
        count += 1;
        if matches!(event.kind, bioscape::ShockKind::HazardPulse) {
            let factor = bioscape::shock_ramp_factor(event, gen);
            let intensity = (event.intensity * factor) as f64;
            if intensity > hazard_max {
                hazard_max = intensity;
            }
        }
    }
    (count, hazard_max)
}

/// Sprint 111: zapíše scheduled shock events do sidecar CSV vedle hlavního
/// out_path (`events_seed{seed}.csv`). Caller už ověřil, že `events` není prázdný.
pub fn write_events_sidecar(
    out_path: &Path,
    seed: u64,
    events: &EventCalendar,
) -> std::io::Result<()> {
    let dir = out_path.parent().unwrap_or_else(|| Path::new("."));
    let sidecar = dir.join(format!("events_seed{}.csv", seed));
    let file = std::fs::File::create(&sidecar)?;
    let mut w = BufWriter::new(file);
    writeln!(
        w,
        "start_gen,duration_gen,kind,intensity,center_x,center_y,radius"
    )?;
    for e in &events.events {
        let kind = match e.kind {
            bioscape::ShockKind::HazardPulse => "hazard_pulse",
            bioscape::ShockKind::ClimateShift => "climate_shift",
            bioscape::ShockKind::FoodCrash => "food_crash",
        };
        let cx = e
            .center_xy
            .map(|c| format!("{:.2}", c[0]))
            .unwrap_or_default();
        let cy = e
            .center_xy
            .map(|c| format!("{:.2}", c[1]))
            .unwrap_or_default();
        let r = e.radius.map(|r| format!("{:.2}", r)).unwrap_or_default();
        writeln!(
            w,
            "{},{},{},{:.3},{},{},{}",
            e.start_gen, e.duration_gen, kind, e.intensity, cx, cy, r
        )?;
    }
    w.flush()?;
    Ok(())
}

/// Sprint 111: per-cell brain w1 Frobenius norm, pak std přes všechny cells.
/// `std = sqrt(mean((x_i - mean)²))`. Empty population → 0.0.
pub fn w1_frobenius_std(cells: &[Cell]) -> f64 {
    if cells.is_empty() {
        return 0.0;
    }
    let norms: Vec<f64> = cells
        .iter()
        .map(|c| {
            let mut sumsq = 0.0_f64;
            for row in c.genome.brain.w1.iter() {
                for &w in row.iter() {
                    sumsq += (w as f64) * (w as f64);
                }
            }
            sumsq.sqrt()
        })
        .collect();
    let n = norms.len() as f64;
    let mean = norms.iter().sum::<f64>() / n;
    let var = norms.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / n;
    var.sqrt()
}

/// Mean distance from each item to its nearest neighbour: toroidal xy via
/// min-image, full 3D distance (the grid candidate set is z-band limited, so
/// an xy-only metric would not match it). Grid lookup with an expanding
/// radius: start at GRID_CELL_SIZE and double until a neighbour turns up or
/// the radius exceeds the world diagonal — typical nn dist is < 50, so the
/// first pass almost always succeeds. Items without a neighbour count as 0.
fn mean_nearest_neighbor_distance(positions: &[[f32; 3]]) -> f64 {
    let n = positions.len();
    if n < 2 {
        return 0.0;
    }
    let mut grid: SpatialGrid<usize, ()> = SpatialGrid::new(GRID_CELL_SIZE, WORLD_HALF);
    grid.rebuild(positions.iter().enumerate().map(|(i, p)| (i, *p, ())));
    let world_diag = (4.0
        * (WORLD_HALF[0] * WORLD_HALF[0]
            + WORLD_HALF[1] * WORLD_HALF[1]
            + WORLD_HALF[2] * WORLD_HALF[2]))
        .sqrt();
    let mut sum = 0.0_f64;
    for (i, &pi) in positions.iter().enumerate() {
        let mut min_d2 = f32::MAX;
        let mut search_r = GRID_CELL_SIZE;
        while min_d2 == f32::MAX && search_r <= world_diag {
            grid.for_each_in_radius_toroidal(pi, search_r, WORLD_HALF, |j, pj, _| {
                if i == j {
                    return;
                }
                let d = bioscape::min_image_delta(pi, pj, WORLD_HALF);
                let d2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                if d2 < min_d2 {
                    min_d2 = d2;
                }
            });
            search_r *= 2.0;
        }
        if min_d2 < f32::MAX {
            sum += min_d2.sqrt() as f64;
        }
    }
    sum / n as f64
}

#[cfg(test)]
#[path = "csv_tests.rs"]
mod tests;

#[cfg(test)]
mod nn_dist_tests {
    use super::mean_nearest_neighbor_distance;

    #[test]
    fn nn_dist_uses_full_3d_distance() {
        // B sits 5 units from A in xy but 190 above it; C is 50 away in-plane.
        // An xy-only metric would call B the nearest to A.
        let positions = [[0.0, 0.0, -95.0], [5.0, 0.0, 95.0], [50.0, 0.0, -95.0]];
        let d_ab = (5.0_f64 * 5.0 + 190.0 * 190.0).sqrt();
        let expected = (50.0 + d_ab + 50.0) / 3.0;
        let got = mean_nearest_neighbor_distance(&positions);
        assert!(
            (got - expected).abs() < 1e-3,
            "got {got}, expected {expected}"
        );
    }

    #[test]
    fn nn_dist_expanding_radius_reaches_far_z_plane() {
        // The only neighbour is three z-buckets away: the first 64-unit pass
        // misses it and the doubling radius has to pick it up.
        let positions = [[0.0, 0.0, -95.0], [5.0, 0.0, 95.0]];
        let d_ab = (5.0_f64 * 5.0 + 190.0 * 190.0).sqrt();
        let got = mean_nearest_neighbor_distance(&positions);
        assert!((got - d_ab).abs() < 1e-3, "got {got}, expected {d_ab}");
    }

    #[test]
    fn nn_dist_wraps_across_world_seam() {
        let positions = [
            [-959.0, 0.0, 0.0],
            [959.0, 0.0, 0.0],
            [0.0, -539.0, 0.0],
            [0.0, 539.0, 0.0],
        ];
        let got = mean_nearest_neighbor_distance(&positions);
        assert!((got - 2.0).abs() < 1e-3, "got {got}");
    }
}
