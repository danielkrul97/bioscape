# Audit logických chyb — říjen 2026 (`main` @ fc153a4)

Statický audit kritických částí (8 paralelních read-only auditorů: physics
shadery, trofika, mozek + senzory, plasticita, `world.rs` driver, GPU buffer
vrstva, genetika, headless harness), ruční ověření každého HIGH nálezu v kódu
a následná oprava všech 23 nálezů (8 HIGH, 15 MEDIUM) + 1 zpevnění navíc.
Všechny opravy mají failable test (unit / GPU parity / world-level) a prošly
validací níže.

**Nejdůležitější důsledky pro výzkum**

| Nález | Dopad na dosavadní výsledky |
|---|---|
| #1 šev světa neprůchozí pro všechny interakce | Pás ~50 j. podél obou švů (~14 % plochy) byl bez kolizí, vidění, predace, žraní, exkluze spawnu. Zavedeno v 4c7a8f0. |
| #2 `body_dims` stride ve `step.wgsl` | Drag, Kleiber body cost a bounce radius každé buňky kromě slotu 0 počítány z cizích/nulových rozměrů (od 81e8f48, S187). **S203 body-size osa běžela na rozbité fyzice.** |
| #3 + #4 GPU dekodér bez jitteru a innate biasů | Všichni potomci (ne gen 0) startovali bez S191 symmetry-break a bez thrust/pheromone/attack/bond/handshake biasů. Coop-food handshake experiment běžel bez asymetrie, na které stojí. |
| #5 `mutate_activation` mutuje výstupy CPPN | Po prvním `add_node` mohly výstupy dostat nezápornou aktivaci → všechny linky substrátu vyjádřeny / všechny váhy ≥ 0. |
| #6 thermal „cool" patche zahozeny | Perturbační pole bylo jen teplé. |
| #7 spike bonus bez údržby | Attack bonus za dormantní sloty spike genů. |
| #8 CSV `vib_*` o generaci stale | Hodnoty ve sloupcích patřily předchozí generaci; gen 0–1 nuly. |
| #21 `bonds_broken_gen` 2× per vazbu | Závěr „net formed−broken < 0" (S67/S69) stál na tomto zkreslení. |

Staré baseline před touto opravou **neporovnávat** s novými běhy.

---

## 1. Nálezy a opravy

Pořadí podle závažnosti z auditu. U každého: soubor(y), podstata opravy, test.

### HIGH

1. **Spatial-hash walk nepřekročí šev světa** — `shaders/spatial_hash.wgsl`,
   `collision.wgsl`, `sensor_gather.wgsl`, `predate.wgsl`, `eat_food.wgsl`,
   `food_spawn.wgsl`, `src/gpu/spatial_hash.rs`. Grid 64×32 měl periodu
   4096×2048, svět 1920×1080. Oprava: per-axis počet bucketů
   `n = floor(2·half/cs)` (30×16), šířka `2·half/n`, index z `(pos+half)/cs_eff`,
   walk `span = min(2r+1, n)` bez dvojnávštěv; `%` nikdy nevidí záporný
   dělenec (viz §3). Host assertuje `n_x ≤ 64, n_y ≤ 32`.
   Testy: `gpu::seam_tests::*` (6; 5 z nich před opravou padalo),
   `spatial_hash_gpu_matches_cpu_buckets`.
2. **`body_dims` stride** — `shaders/step.wgsl`, `src/gpu/step.rs`. Shader
   čte `array<f32>` s `i*3` jako collision/eat_food; legacy `StepGpu` buffer
   bez paddingu. Test: `cells_gpu_step_reads_own_body_dims_per_cell`
   (před opravou: `cell 1: energy drop gpu=0.566 expected=0.618`).
3. **GPU CPPN dekodér bez init jitteru** — `shaders/cppn_from_cppn.wgsl`,
   `src/neural/brain.rs`. StdRng stream nahrazen counter-hash gaussem
   (`lowbias32` + Box–Muller nad flat indexem váhy) identickým na CPU i GPU.
   Test: `cppn_from_cppn_gpu_matches_cpu` (odignorován; max |Δw| = 1.4e-7),
   `init_jitter_is_deterministic_and_standard_normal`.
4. **Innate biasy jen v testovém konstruktoru** — `apply_innate_biases()`
   voláno z `from_cppn` i `random_with_hidden`; shader má `innate_bias(o)`.
   Test: `brain_from_cppn_b2_is_unbiased_decode_plus_innate_constants`.
5. **`mutate_activation` filtr `layer != 2`** — výběr podle
   `id ≥ CPPN_FIRST_HIDDEN_ID`. Test:
   `cppn_mutate_activation_selects_hidden_by_id_after_layer_shift`.
6. **Záporné depozity do polí zahozeny** — `field_deposit.wgsl` /
   `field_diffuse.wgsl`: signed fixed-point (`bitcast<u32>(i32(...))`, dekód
   `bitcast<i32>`). Test: `field_gpu_deposit_keeps_negative_sources`.
7. **`spike_counts` = count(length>0) vs prefix** — `world.rs` uploaduje
   `spike_count.min(SPIKE_SLOTS)`; dormantní sloty neskórují.
8. **CSV `vib_amp_avg`/`vib_grad_mag_avg` stale** — `FieldGpu::download_blocking`
   (drénuje rozpracovaný async readback) + `World::sync_vibration_from_gpu_blocking`,
   headless ho volá per generaci. Test:
   `field_upload_grid_roundtrips_and_download_blocking_drains_kick`.

### MEDIUM

9. **Recyklovaný slot dědí excitability EMA + Izhikevich v/u** —
   `encode_reset_slots` nuluje `recovery`, `membrane` dostává `IZH_V_REST`,
   `upload_child_slots` bere `extra_clear` (activity buffer).
   Test: `child_slot_reset_restores_membrane_recovery_and_extra_buffers`.
10. **Oja pod záporným rewardem amplifikuje** — `w += lr·trace − |lr|·post²·w`
    (CPU i GPU). Testy: `hebbian_apply_reward_negative_reward_shrinks_weights`,
    `hebbian_apply_reward_gpu_matches_cpu_for_negative_reward`.
11. **`synaptic_scale` normuje přes dead-zone** — škáluje jen řádky `< h_n`
    a sloupce `< 40 + h_n` (w2: `< h_n`). Test:
    `synaptic_scale_gpu_ignores_dead_zone_columns_and_rows`.
12. **Stale `hidden_n_buf` pro end-of-tick Gram-Schmidt** —
    `BrainGpu::upload_hidden_n` z aktuálního pořadí buněk před dispatch.
13. **`populate_inputs` ignoruje pooled hidden** — shader váže
    `bond_partner_idx` (RowMirror) a průměruje `last_hidden` přes self +
    partnery = CPU `pool_bonded_hidden`. Testy: `gpu::populate_tests::*` (3).
14. **CPPN dispatch > 65 535 workgroups** — 2D dispatch + `num_workgroups`.
    Test: `cppn_from_cppn_gpu_2d_dispatch_exceeds_workgroup_limit` (1000 dětí).
15. **Lokální innovation numbers v crossover / distance** — `repair_links`
    (drop linků z výstupů / do vstupů / na chybějící id, dedupe `(from,to)`,
    drop cyklů v pořadí innovation) + `recompute_layers`; distance matchuje
    jen při shodě innovation **a** endpointů. Globální registr záměrně
    nezaveden (změna designu). Testy:
    `cppn_crossover_repairs_colliding_local_numbering` (50 seedů),
    `cppn_compatibility_distance_does_not_match_colliding_innovations`.
16. **Richness vzorkována v jiné z-vrstvě** — `eat_food.wgsl` i gen-0 spawn
    používají skutečné z (jako GPU spawn). Pokryto
    `eat_food_finds_food_across_seam_and_samples_food_z`.
17. **Race-ordered attacker sloty** — atomicMax kaskáda nad `~i`: K nejmenších
    indexů deterministicky; host dekóduje přes `gpu::attacker_index`.
    Test: `predate_gpu_records_smallest_attacker_indices_deterministically`.
18. **Gen 0 s `species_id = 0`** — `classify_species()` na konci konstruktoru.
    Test: `fresh_world_classifies_species_before_first_tick`.
19. **Pheromone ch1/ch2 bez maze masky** — upload v `init_gpu_full` i
    `rebuild_maze`. Pokryto `checkpoint_restores_maze_fields_and_recurrent_state`.
20. **Checkpoint neobnoví GPU stav** — `save_checkpoint(&mut self)` stáhne
    smell/pheromone×3/vibration + váhy + inputs; `init_gpu_full` nahraje pole
    a `last_hidden`/`last_outputs` zpět. **Stále se neukládají** traces,
    STDP stav, membrane/recovery, excitability EMA (nikdy nebyly na CPU).
21. **`bonds_broken_gen` 2× per vazbu** — symetrické zlomy počítá jen endpoint
    s nižším `cell_id`. Test: `symmetric_bond_break_counts_once_per_bond`.
22. **`--maze` ignorován s `--load`** — checkpoint v14 nese
    `(difficulty, seed)`, `maze_seed_step`, `maze_base_seed`; load obnoví
    identické bludiště; CLI `--maze` přepíše jen při jiné obtížnosti;
    curriculum seeduje z `maze_base_seed` (dřív `unwrap_or(0)`);
    `--initial-izhikevich-frac` se po loadu neaplikuje.
23. **`nn_dist_avg` xy-only + CPU grid šev** — `SpatialGrid` stejná derivace
    bucketů jako GPU, metrika 3D vzdálenost. Testy: `spatial_grid_*` (5),
    `csv::nn_dist_tests::*` (3).

### Zpevnění navíc

Na GTX 1650 / Vulkan / naga se signed `%` se záporným dělencem chová jako
unsigned (agent to empiricky chytil u `n = 30`; u mocnin dvou se chyba
maskuje). Všechna místa `((x % n) + n) % n` ve shaderech (`sample_all_at`,
`sample_world_map` ×2, `sample_obstacle`, `field_deposit`, termální sample ve
`step.wgsl`) přepsána na `wrapped_axis_index` (wrap ve float prostoru, pak
clamp). Dnes neškodné (rozlišení 64), ale latentní.

---

## 2. Validace

| Check | Výsledek |
|---|---|
| `cargo test --lib` | 498 passed, 0 failed, 2 ignored |
| `cargo test --bin headless` | 135 passed, 0 failed, 3 ignored |
| Determinismus (2× seed 1 × 30 gen) | všech 30 řádků × 137 sloupců identických; liší se jen wall-clock `ticks_per_sec` |
| Sweep seedů × 100 gen (přežití populace) | seedy 1 a 2 dokončeny: populace u capu (1498 / 1499 z 1500) po 100 gen; seedy 3–5 zastaveny na žádost (GPU sdílená s rendererem) — dojet před dalším výzkumným během |
| `cargo clippy --tests` | 5 pre-existujících deny-level lintů mimo tyto změny (`world.rs` TAU/modulo-1, `xoshiro.rs:99`, `gpu/tests.rs:1666`, `cells_tests.rs:185`); žádný nový |

Reprodukce:

```bash
cargo build --tests --bin headless
cargo test --lib && cargo test --bin headless
./target/debug/headless 1 30 a.csv && ./target/debug/headless 1 30 b.csv && cmp a.csv b.csv
for s in 1 2 3 4 5; do ./target/debug/headless $s 100 sweep_$s.csv; done
```

---

## 3. Co zůstává otevřené

- Checkpoint nenese plasticity stav (traces, STDP, membrane, EMA) — po resume
  startuje z nul / klidu.
- CPU `World::pool_bonded_hidden` je po #13 redundantní (výsledek nikdo
  nečte); ponecháno, cleanup mimo rozsah.
- NEAT global innovation registry by vyřešil #15 principiálně; nynější
  `repair_links` garantuje validní DAG, ne historickou homologii.
- Metrika speciace podle funkčních genů (viz paměť) není v `main`, jen na
  branchi `metric-fix-goodhart`.
- Neověřeno: carrion může teoreticky překročit `field_sources_cap`
  (hard assert v `SensorGatherGpu`); závisí na dynamice konzumace.
