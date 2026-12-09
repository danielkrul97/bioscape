//! Fused GPU tick: the whole per-tick GPU chain (fields → sensor → brain →
//! motor → step → plasticity → collision + on-device delta apply → eat_food →
//! predate → food_spawn → batch copy) is submitted by `tick_begin` and waited
//! on once in `tick_end`. The legacy `tick_legacy` keeps 4-5 blocking waits.
//!
//! Semantics that differ from the legacy path (all one tick of latency on
//! quantities that change by `rate × dt` per tick):
//! - collision / predate / eat_food / food_spawn read phenotype dims as of the
//!   tick start (the legacy path ran `apply_morph` in between; `mass` was
//!   already tick-start on both paths);
//! - `apply_hazards` sees post-collision positions;
//! - the food-spawn budget is decided from the pre-eat food count and its RNG
//!   seeds are drawn before the chain (same draw order relative to the other
//!   RNG consumers, so the two paths stay independently deterministic but are
//!   not bit-identical to each other);
//! - the regrowth spawn gate sees the resource field before this tick's eats
//!   and regrowth step;
//! - `apply_food_gravity` runs before the chain so both food hashes and the
//!   CPU eat resolve index the same `foods`.

use super::*;

/// GPU work submitted by `tick_begin`, consumed by `tick_end`.
pub(super) struct PendingTick {
    /// Population the chain was dispatched for; readbacks are sized by it.
    n: usize,
    dt: f32,
    generation_ended: Option<u64>,
    download_inputs: bool,
    eat_dispatched: bool,
    /// `(attempts, budget)` when a food-spawn burst was encoded.
    spawn: Option<(usize, usize)>,
}

pub(super) fn tick_pipeline_from_env() -> bool {
    !matches!(
        std::env::var("BIOSCAPE_TICK_PIPELINE").ok().as_deref(),
        Some("0") | Some("off") | Some("false")
    )
}

impl World {
    /// The fused path needs the full GPU pipeline; `--gpu-profile` serialises
    /// every dispatch anyway, so it keeps the legacy per-phase marks.
    pub fn fused_tick_enabled(&self) -> bool {
        self.tick_pipeline
            && self
                .gpu_full
                .as_ref()
                .is_some_and(|gpu| !gpu.profiler.enabled())
    }

    pub fn has_pending_tick(&self) -> bool {
        self.pending_tick.is_some()
    }

    /// Drain an in-flight tick, if any, so the CPU state is consistent before
    /// anything mutates the world outside the tick loop.
    pub fn finish_pending_tick(&mut self, rng: &mut impl RngExt) -> Option<u64> {
        if self.pending_tick.is_some() {
            self.tick_end(rng)
        } else {
            None
        }
    }

    /// Submit the whole tick's GPU chain. Returns with the GPU busy; call
    /// `tick_end` (same tick, any time later) to wait and apply the results.
    pub fn tick_begin(&mut self, rng: &mut impl RngExt) {
        assert!(
            self.pending_tick.is_none(),
            "tick_begin called with a tick already in flight"
        );
        macro_rules! timed {
            ($field:ident, $call:expr) => {{
                let _t = Instant::now();
                $call;
                self.bench_timings.$field += _t.elapsed().as_secs_f64() * 1e6;
            }};
        }
        let dt = 1.0 / FIXED_TIMESTEP_HZ;
        let generation_ended = self.tick_prologue(dt);
        timed!(apply_food_gravity, self.apply_food_gravity(dt));

        let n = self.cells.len();
        let download_inputs = self.download_inputs_each_tick;
        let spawn_budget = self.spawn_food_budget();
        let spawn = if n > 0 && spawn_budget > 0 {
            let k = spawn_budget * MAX_SPAWN_ATTEMPTS;
            Some((k, spawn_budget, Self::food_spawn_seeds(rng, k)))
        } else {
            None
        };
        if n == 0 {
            self.pending_tick = Some(PendingTick {
                n,
                dt,
                generation_ended,
                download_inputs,
                eat_dispatched: false,
                spawn: None,
            });
            return;
        }

        timed!(brain_act, self.brain_act_gpu_full_submit(dt));
        self.dispatch_plasticity_step(dt);

        let mut encoder = {
            let gpu = self.gpu_full.as_ref().expect("gpu_full Some");
            gpu.cells
                .device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("fused-tick-encoder"),
                })
        };
        timed!(
            resolve_collisions,
            self.collision_encode_fused(&mut encoder)
        );
        let eat_dispatched;
        timed!(
            eat_food,
            eat_dispatched = self.eat_food_encode_fused(&mut encoder)
        );
        timed!(predate, self.predate_encode_fused(&mut encoder));
        if let Some((k, _, seeds)) = spawn.as_ref() {
            timed!(
                spawn_food,
                self.spawn_food_encode_fused(&mut encoder, *k, seeds)
            );
        }
        {
            let gpu = self.gpu_full.as_mut().expect("gpu_full Some");
            gpu.cells
                .download_full_copy_into(&mut encoder, n, download_inputs);
            gpu.cells.queue().submit(Some(encoder.finish()));
        }
        self.pending_tick = Some(PendingTick {
            n,
            dt,
            generation_ended,
            download_inputs,
            eat_dispatched,
            spawn: spawn.map(|(k, budget, _)| (k, budget)),
        });
    }

    /// Wait for the chain submitted by `tick_begin`, then run every CPU phase
    /// of the tick in the legacy order.
    pub fn tick_end(&mut self, rng: &mut impl RngExt) -> Option<u64> {
        let pending = self
            .pending_tick
            .take()
            .expect("tick_end called without tick_begin");
        macro_rules! timed {
            ($field:ident, $call:expr) => {{
                let _t = Instant::now();
                $call;
                self.bench_timings.$field += _t.elapsed().as_secs_f64() * 1e6;
            }};
        }
        let PendingTick {
            n,
            dt,
            generation_ended,
            download_inputs,
            eat_dispatched,
            spawn,
        } = pending;
        if n == 0 {
            // The legacy path keeps regrowing an extinct world; match it.
            self.step_resource_regrowth(dt);
            self.tick_epilogue(rng);
            return generation_ended;
        }

        timed!(brain_act, {
            {
                let gpu = self.gpu_full.as_mut().expect("gpu_full Some");
                let s = &mut gpu.scratch;
                gpu.cells.download_full_read_into(
                    n,
                    download_inputs,
                    &mut s.dl_inputs,
                    &mut s.dl_hiddens,
                    &mut s.dl_outputs,
                    &mut s.dl_velocities,
                    &mut s.dl_angular,
                    &mut s.dl_pitch,
                    &mut s.dl_headings,
                    &mut s.dl_pitches,
                    &mut s.dl_positions,
                    &mut s.dl_ages,
                    &mut s.dl_cooldowns,
                    &mut s.dl_energies,
                );
            }
            self.brain_act_gpu_full_writeback(n, download_inputs);
        });
        timed!(emit_pheromones, self.emit_pheromones(dt));
        timed!(apply_morph, self.apply_morph(dt));
        self.apply_brain_metabolism(dt);
        self.apply_bond_alignment(dt);
        self.apply_redqueen_pressure(dt);
        self.step_resource_regrowth(dt);
        timed!(apply_hazards, self.apply_hazards(dt));
        timed!(resolve_collisions, {
            self.reset_collision_scratch(n);
            let result = {
                let gpu = self.gpu_full.as_ref().expect("gpu_full Some");
                gpu.collision.await_result(n)
            };
            self.collision_result_to_scratch(&result, n, false);
            self.collision_bond_phases();
        });
        timed!(predate, {
            let result = {
                let gpu = self.gpu_full.as_mut().expect("gpu_full Some");
                gpu.predate.await_result()
            };
            self.predate_apply(&result);
        });
        timed!(eat_food, self.eat_food(eat_dispatched, n));
        if let Some((k, budget)) = spawn {
            timed!(spawn_food, {
                let result = {
                    let gpu = self.gpu_full.as_mut().expect("gpu_full Some");
                    gpu.food_spawn.await_result()
                };
                self.spawn_food_push(&result, k, budget);
            });
        }
        self.tick_epilogue(rng);
        generation_ended
    }

    /// Hash from the post-step GPU positions → collision → on-device delta
    /// apply + velocity cap → hash from the post-collision positions (read by
    /// predate and food_spawn).
    fn collision_encode_fused(&mut self, encoder: &mut wgpu::CommandEncoder) {
        let n = self.cells.len();
        self.fill_collision_scratch();
        let gpu = self.gpu_full.as_mut().expect("gpu_full Some");
        let s = &gpu.scratch;
        gpu.cell_hash
            .dispatch_from_buffer_into(encoder, gpu.cells.position_buffer(), n);
        gpu.collision.dispatch_into_cells(
            encoder,
            &gpu.cells,
            n,
            &s.lt_eff_radii,
            &s.lt_max_axes,
            bytemuck::cast_slice(&s.lt_body_dims),
            &s.lt_adhesion_types,
            &s.lt_partner_idx,
            &s.lt_bond_stiff,
            &s.lt_bond_damp,
            &s.lt_bond_rest_cos,
            &gpu.cell_hash,
        );
        gpu.collision
            .apply_deltas_into(encoder, &gpu.cells, n, VELOCITY_CAP_FACTOR);
        gpu.cell_hash
            .dispatch_from_buffer_into(encoder, gpu.cells.position_buffer(), n);
    }

    fn eat_food_encode_fused(&mut self, encoder: &mut wgpu::CommandEncoder) -> bool {
        let n = self.cells.len();
        if self.foods.is_empty() {
            return false;
        }
        let params = self.eat_food_params();
        self.fill_eat_food_scratch();
        let gpu = self.gpu_full.as_mut().expect("gpu_full Some");
        let s = &gpu.scratch;
        gpu.food_hash.dispatch_into(encoder, &s.lt_food_positions);
        gpu.eat_food.encode_from_cells(
            encoder,
            &gpu.cells,
            n,
            &s.lt_body_dims,
            &s.lt_carnivore,
            &s.lt_max_axes,
            &s.lt_food_positions,
            &s.lt_food_kinds,
            &s.lt_food_age_ticks,
            &gpu.food_hash,
            params,
        );
        true
    }

    fn predate_encode_fused(&mut self, encoder: &mut wgpu::CommandEncoder) {
        let n = self.cells.len();
        let params = self.predate_params();
        self.fill_predate_scratch();
        let gpu = self.gpu_full.as_mut().expect("gpu_full Some");
        let s = &gpu.scratch;
        gpu.predate.encode_from_cells(
            encoder,
            &gpu.cells,
            n,
            &s.lt_bodies,
            &s.lt_spikes_packed,
            &s.lt_spike_counts,
            &s.lt_attack_gates,
            &s.lt_predation_size_ratios,
            &s.lt_defense_pool,
            &s.lt_lineage_ids,
            &gpu.cell_hash,
            gpu.collision.bond_partner_idx_buffer(),
            params,
        );
    }

    fn spawn_food_encode_fused(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        k: usize,
        seeds: &[[u32; 4]],
    ) {
        let n = self.cells.len();
        let params = self.food_spawn_params();
        let cells = &self.cells;
        let gpu = self.gpu_full.as_mut().expect("gpu_full Some");
        let s = &mut gpu.scratch;
        s.lt_max_axes.clear();
        s.lt_max_axes
            .extend(cells.iter().map(|c| c.phenotype.max_axis()));
        gpu.food_spawn.seed_attempts(seeds);
        if self.regrowth_enabled {
            gpu.food_spawn.upload_regrowth(self.resource.as_slice());
        }
        gpu.food_spawn.encode_from_cells(
            encoder,
            &gpu.cells,
            k,
            n,
            &s.lt_max_axes,
            &gpu.cell_hash,
            params,
        );
    }
}
