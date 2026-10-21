# Perf audit — říjen 2026 (`main` @ 2c51b73)

Empirická + statická analýza výkonu headlessu i rendereru. Měřeno na volné GPU
(GTX 1650, Vulkan, driver 580.142), i5-12400F, `--release` (fat LTO), seed 1.
Artefakty měření (stderr, CSV, profily, instrumentační diff) jsou v
`data/profiling/perf-audit-2026-10/` (gitignored).

**Hlavní závěry**

| Fakt | Hodnota |
|---|---|
| Steady-state u capu (pop ≈ 1 497) | **43 ticků/s = 23,2 ms/tick** |
| CPU vytížení headlessu | 26 % jednoho jádra (user 13,7 s / 55,8 s wall) |
| GPU během běhu | 92 % busy, 1 920 MHz P0 — tick je **GPU-kernel-bound**, ne CPU |
| Fixní režie ticku (pop 20, cap 20) | 5,2 ms/tick (192 t/s) → ~40 dispatchů + 5 blokujících pollů |
| Hebbian/plasticity stack (hebbian_step + synaptic_scale + reward-apply) | **~17,6 ms = 72 % ticku** |
| brain_forward (dřív považovaný za #1) | 1,57 ms = 6 % ticku |
| Vestavěný `--gpu-profile` bez instrumentace vidí | 5,3 ms z 23 ms (77 % GPU času ve slepých místech) |
| Renderer | 3 ticky/frame (strop), 14–15 FPS, sim 44 t/s; gizmos/vsync bez vlivu |
| `size_of::<Cell>()` | 45 984 B (Genome 44 048, Brain 37 644, Cppn 6 152) |

Mimo perf byl nalezen a empiricky potvrzen **korektnostní bug: heading a pitch
buněk se na GPU cestě po narození nikdy nemění** (sekce 1).

---

## 0. Metodika a reprodukce

```bash
cargo build --release --bin headless --bin bioscape        # 4 min 39 s (fat LTO)

# steady-state u capu (phase timings po gen 1 jdou na stderr)
target/release/headless 1 4 runA.csv 0 200.0 1400
# growth phase (default 200 buněk)
target/release/headless 1 6 runC.csv
# škálování fixní režie
target/release/headless 1 1 s20.csv 0 200.0 20 20
target/release/headless 1 1 s700.csv 0 200.0 700 700
# per-shader profil (vestavěný, se slepými místy)
target/release/headless 1 3 runB.csv 0 200.0 1400 --gpu-profile
# plný profil — nejdřív aplikovat instrumentaci (jen pod --gpu-profile, default path nezměněn)
git apply data/profiling/perf-audit-2026-10/profiler_instrumentation.diff
cargo build --release --bin headless
target/release/headless 1 2 runP.csv 0 200.0 1400 --gpu-profile
git checkout -- src/sim/world.rs src/gpu/profiler.rs
# heading test
target/release/headless 1 3 h.csv 0 200.0 200 1500 --dump-dir /tmp/dump --dump-every 1 --dump-top 30
#   → porovnat "heading"/"pitch" stejného cell_id v gen_000001 vs gen_000003
# renderer (90 s, --diag loguje fps / ticks_per_frame / render_overhead)
timeout 90 target/release/bioscape --diag
BIOSCAPE_NO_VSYNC=1 BIOSCAPE_NO_GIZMOS=1 timeout 90 target/release/bioscape --diag
```

Statickou část dělali čtyři nezávislí read-only reviewery (GPU vrstva, WGSL
shadery, renderer + CSV, CPU knihovna); jejich nálezy jsou níže označené jako
ověřené čtením kódu, číselné dopady jsou buď změřené (uvedeno), nebo odhad.

## 1. KRITICKÉ (korektnost): heading a pitch jsou zmražené od narození

**Evidence (empirická):** dump stejných buněk přes 3 generace — `heading`
identický na 4 desetinná místa, `pitch` = 0.0000, přitom `angular_velocity`
≠ 0 a směr `velocity` se mění (28 buněk viděných ve ≥ 2 generacích, všech 28
shodných). Příklad: cell 87 heading 3.2637 v gen 1, 2 i 3 (age 600 → 1 800).

**Mechanismus (ověřeno čtením):**
- `brain_act_gpu_full` každý tick volá `upload_metadata(&energies, &headings,
  &pitches, …)` (`src/sim/world.rs:1827`), které přepíše `heading_buf` /
  `pitch_buf` CPU hodnotami (`src/gpu/cells.rs:1029-1031`).
- `step.wgsl:130,134,318-319` heading/pitch na GPU integruje a zapíše zpět, ale
  `download_full_copy_into` (`src/gpu/cells.rs:661-700`) heading ani pitch
  **nečte** a CPU writeback (`world.rs:2073-2085`) je nenastavuje.
- Jediný CPU zápis `cell.heading` je `Cell::integrate_kinematics`
  (`src/cell.rs:452,460`) v CPU `step`, které je při `gpu_full` přeskočené
  (`world.rs:2531-2540`).
- Výsledek: motor (`motor.wgsl:55`) dává tah vždy podél heading z narození;
  výstupy mozku 0 (turn) a 7 (pitch) mají jen vnitro-tickový efekt na drag
  frame. Buňky nemohou zatáčet ani měnit výšku; i FOV ve `sensor_gather` a
  orientace elipsoidu v rendereru jsou zmražené.
- Historie: upload headingu per tick vznikl v S62 (`15ce018`), skip CPU `step`
  v S63; od Wave N (GPU mandatory) se to týká všech běhů. Větev
  `metric-fix-goodhart` (`fe65641`) heading readback také nemá.

**Dopad:** veškerá selekce na "steering" (foraging, maze, whiskers, call-response)
běžela na simu, kde směr pohybu určuje jen náhodný heading z narození +
kolize/bondy/brownian. Oprava (readback heading/pitch v batchi, zrušit jejich
per-tick upload) nutně změní trajektorie všech běhů — všechny dosavadní baseline
(včetně tuningu v memory notes) jsou pod tímto bugem.

Související menší korektnostní nález: `CellsGpu::swap_to` (`cells.rs:1363-1457`)
přesouvá při smrti jen brain weights, xoshiro, turn_rate, learning_rate a
trace_decay — **ne** `neuron_models_buf`, `reproduce_at_energies_buf`,
`membrane`/`recovery` ani `activity_avg` excitability. Přesunutá buňka zdědí
hodnoty mrtvé buňky; `populate_inputs.wgsl:116` z `reproduce_at_energies` počítá
`energy_norm` (vstup mozku), takže přeživší po swapu dostávají špatný vstup.

## 2. Měření

### 2.1 Per-fáze (gen 1, n = 1 497, bez profileru) — µs/tick

| fáze | µs | poznámka |
|---|---|---|
| resolve_collisions | 10 870 | absorbuje hebbian_step + excitability + hazard reward-apply (viz 2.3) |
| brain_act | 7 327 | absorbuje synaptic_scale + novelty reward-apply z konce předchozího ticku + 6 field kroků |
| eat_food | 816 | |
| predate | 691 | |
| spawn_food | 593 | |
| apply_hazards | 161 | CPU část; GPU dispatch je absorbovaný jinde |
| reproduce | 157 | běží každý tick, kdy pop < cap (i 1 497/1 500) |
| update_smell + update_pheromone | 192 | CPU add_source + submit, GPU exec absorbován |
| emit_pheromones / apply_morph / apply_food_gravity / die | 68 / 60 / 33 / 52 | |

### 2.2 Škálování s populací

| pop | ticky/s | ms/tick | brain_act | resolve_collisions |
|---|---|---|---|---|
| 20 | 192 | 5,2 | 3,15 | 0,66 |
| 100 | 143 | 7,0 | 4,03 | 1,20 |
| 336 | 102 | 9,8 | 4,30 | 3,27 |
| 700 | 75 | 13,3 | 5,35 | 5,19 |
| 1 497 | 43 | 23,2 | 7,33 | 10,87 |

Fixní část ~5 ms/tick je řetěz ~40 dispatchů/submitů + 5 blokujících pollů +
6 difuzí polí (65 536 voxelů každá) — nezávislá na populaci.

### 2.3 Plný per-shader profil (instrumentovaný, n ≈ 1 499, 24,5 ms/tick měřeno)

| stage | µs/tick | % | poznámka |
|---|---|---|---|
| **hebbian_step** | **8 049** | 32,9 | row-per-lane, nekoalescovaný zápis traces |
| **synaptic_scale** | **4 205** | 17,2 | thread-per-cell, každý tick (`SCALING_PERIOD_TICKS = 1`) |
| **reward_hazard** | **3 443** | 14,1 | odměna pro **1 499 buněk každý tick** (viz H3) |
| brain_forward | 1 571 | 6,4 | thread-per-cell |
| sensor_gather | 657 | 2,7 | |
| reward_novelty | 579 | 2,4 | 20 buněk/tick |
| reward_mate | 516 (54 % ticků) | 2,1 | 1,9 buněk/tick |
| collision_shader | 515 | 2,1 | |
| reward_eat | 490 | 2,0 | 9,8 buněk/tick, dispatch bezpodmínečný |
| reward_predate | 488 (94 %) | 2,0 | 6 buněk/tick |
| eat_food / predate | 462 / 380 | | |
| reward_bond | 329 (48 %) | | 1,6 buněk/tick |
| spatial_hash + collision_hash | 283 + 212 | 2,0 | 6 rebuildů hashe/tick celkem |
| field_* (smell, 3× pheromone, vibration, thermal) | 271 + 272 + 220 + 110 = 873 | 3,6 | 6 submitů |
| food_spawn | 231 | | hash rebuild + poll pro ≤ 25 kandidátů |
| download / excitability / populate | 228 / 209 / 116 | | |
| stdp_encode_pre + izhikevich + stdp_step | 263 | 1,1 | pro 4 Izhikevich buňky z 1 499 |
| ostatní (step, motor, brownian, cppn, swaps, uploads…) | < 70 každý | | |

Counters: `predate_attackers` 718/tick (útok je běžný — skip predate se nevyplatí),
`births` 0,96/tick, `deaths` 0,88/tick, `izhikevich_cells` 4,1.

Growth fáze (n 200 → 508, 11,4 ms/tick): synaptic_scale 1,94 ms, reward_hazard
1,78 (349 buněk = všechny), hebbian_step 1,71, brain_forward 0,86; reward_eat
0,44 ms pro 2 buňky a reward_novelty 0,46 ms pro 3,6 buněk → **reward-apply
dispatch stojí ~0,45 ms bez ohledu na počet odměněných buněk** (jediná aktivní
lane sériově streamuje 2 × 18 KB).

### 2.4 Renderer (seed 266669 z `bioscape.json`, cap 1 000, 90 s)

| konfigurace | ticky/frame (2. půlka) | FPS | frame ms | render_overhead | sim ticky/s |
|---|---|---|---|---|---|
| default (vsync, gizmos) | 3,00 | 14,4 | 70,6 | 3,8 ms | 44 (gen = 13,7 s) |
| `BIOSCAPE_NO_VSYNC=1 BIOSCAPE_NO_GIZMOS=1` | 3,00 | 14,9 | 67,3 | 2,7 ms | 44,5 |

Frame = 3 × sim tick (~22 ms) + ~3 ms renderu. Kreslení není problém; tick
policy a cena ticku ano.

## 3. HIGH

### H1 — Hebbian/plasticity kernely jsou nekoalescované a dominují ticku (15,7 ms = 64 %)
- `shaders/hebbian_step.wgsl:81-99`: workgroup per cell, ale lane h vlastní celý
  řádek (`t_off + h*85 + in`) → sousední lanes 340 B od sebe, 45/64 resp. 15/64
  aktivních lanes; 27 MB čtení + 27 MB zápis/tick. **8,0 ms/tick.**
- `shaders/synaptic_scale.wgsl:42,160-205`: thread-per-cell, stride 18 240 B
  mezi sousedními lanes, privátní pole `w1_row[85]`/`w2_row[45]`; běží každý
  tick (`src/params/reproduction.rs:189`), GS blok každých 10. **4,2 ms/tick.**
- `shaders/hebbian_apply_reward.wgsl:53-107`: thread-per-cell; aktivní lane
  sériově prochází 4 560 × (R w, R trace, W w). Pro hazard (všechny buňky)
  **3,4 ms**, pro ostatní 5 sites ~0,3–0,6 ms každý i při 2–20 buňkách.
- Memory bound by to bylo ~190 MB/tick ≈ 2–3 ms → potenciál **≈ −13 ms/tick
  (43 → ~95 t/s u capu)**.
- Fix: element-per-lane koalescované verze. hebbian_step a apply_reward jsou
  element-wise → **bit-identické** (koalescovaný `hebbian_step_co` už existuje v
  commitu `fe65641` na větvi `metric-fix-goodhart`, md5-ověřený, +43 % t/s —
  **v `main` není**). Pro apply_reward navíc kompaktní dispatch: upload indexů
  odměněných buněk, 1 workgroup per odměněná buňka. synaptic_scale má per-row
  normu (redukce) → rychlá verze mění pořadí sčítání (ne bit-identická); dřívější
  pokus thread-per-row s GS na lane 0 regredoval 1,8× — potřeba shared-memory
  redukce normy + element-wise scale pass.

### H2 — `--gpu-profile` má slepá místa, která schovávají 77 % GPU času
- `GpuProfiler::mark` je volán jen v `brain_act_gpu_full`, collision, predate,
  eat_food (`src/sim/world.rs`); `resume()`/`frame_start()` před každou z těchto
  oblastí vypustí vše nenaměřené. hebbian_step, excitability, synaptic_scale,
  6 reward-apply sites, 6 field kroků, food_spawn, cppn a swapy se do profilu
  nikdy nedostanou — proto byl dosud "#1" brain_forward (29,8 % z 5,3 ms), zatímco
  reálně je 6 % ticku.
- Fix: `data/profiling/perf-audit-2026-10/profiler_instrumentation.diff`
  (126 řádků, aktivní jen pod `--gpu-profile`, přidává i per-tick countery
  odměněných buněk / útočníků / births / deaths). Doporučuji merge.

### H3 — Hazard Damage reward se aplikuje všem buňkám každý tick (3,4 ms + sémantika)
- `src/sim/world.rs:2767-2825`: `in_hazard = drain > 0`; `hazard_drain(noise)` =
  `HAZARD_DRAIN_PER_SEC × (HAZARD_FLOOR + HAZARD_AMP × noise)` (`world.rs:4453`,
  `src/params/thermal.rs:66-68`: FLOOR 0, AMP 1) a `WorldMap::sample` je kladný → counter
  `rewarded_cells_hazard` = **1 499,04 / tick** (100 % ticků). `HazardAvoided`
  tedy nikdy nevystřelí a každý tick běží plný `upload_rewards` + apply_reward +
  stdp_apply přes všechny buňky.
- Fix je designová otázka (práh na noise / drain), ale perf efekt je jistý: po
  opravě H1 zůstane ~0,3 ms, po zavedení prahu prakticky 0.

### H4 — Renderer: fixed-timestep catch-up pinuje 3 ticky/frame → 15 FPS; speed presety okno zamrazí
- `src/renderer/setup.rs:504-505` `max_delta` 50 ms, `src/renderer/mod.rs:125`
  `Time::<Fixed>::from_hz(60)`: Bevy clampuje delta a **pak** násobí
  `relative_speed`, FixedMain běží dokud overstep ≥ 16,7 ms → při ticku > 11 ms
  vždy 3 ticky/frame (měřeno 3,00). Presety 10×/100×/1000× (`src/renderer/input.rs:40-50`)
  dají až 30/300/3 000 ticků na frame (~0,6 s / 6 s / 1 min na frame).
- `src/renderer/systems/sim_tick.rs:166-172`: `cell_entity.0 = world_cells[slot]`
  kopíruje celý 46 KB `Cell` do každé entity každý tick → 69 MB/tick u capu,
  3× za frame; renderer použije < 200 B z toho (hypotéza na velikost dopadu,
  kopie ověřena). Renderer tick je ~22 ms vs headless ~15 ms při stejné populaci.
- Fix: vlastní tick budget (N ticků nebo X ms wall na frame, `discard_overstep`),
  `max_delta` škálovat 1/relative_speed; sync jednou za frame a kopírovat
  render-projekci (~150 B), ne `Cell`. Dlouhodobě sim na vlastním threadu.

### H5 — Fixní režie ~5 ms/tick: ~28–42 submitů, 5 blokujících pollů, 13–24 bind groupů/tick
- Per tick (ověřeno čtením `src/gpu/*`): 28 bezpodmínečných submitů (až 42 s
  eventy), 4 bezpodmínečné + 1 skoro-bezpodmínečný `poll(wait)`, ~100
  `write_buffer` (z toho ~30 16–128 B uniform params), 13–24 `create_bind_group`
  (sensor_gather.rs:377, stdp.rs:125/225/337, izhikevich.rs:154, step.rs:588,
  hebbian.rs:330/401, excitability.rs:153, collision.rs:818, predate.rs:424,
  eat_food.rs:309, synaptic_scale.rs:139, food_spawn.rs:288) — jen brain /
  populate / motor / brownian / cppn cachují podle `cells.epoch()`.
- Při pop 20 to je 5,2 ms/tick; u capu ~20 % ticku. Nejsnazší kroky: cache bind
  groupů (vzor epoch už existuje), sloučit predate + eat_food + spawn_food pod
  jeden poll (eat_food nezávisí na výstupech predate; spawn_food čte jen cell
  hash), 6 field kroků do jednoho encoderu, sdílený per-tick uniform blok.

## 4. MEDIUM

### M1 — Redundantní/stále stejné per-tick uploady (~1,8 MB/tick)
- Kolize: `lt_bond_rest_cos` n × 100 f32 = 600 KB zero-fill + flatten každý tick
  (`world.rs:2866-2891`, upload `collision.rs:758-762`) + 4 × 60 KB bond bufferů;
  mění se jen při formaci/zlomu bondu (~1,6/tick). Držet GPU-resident, zapisovat
  jen dotčené sloty.
- `sensor_gather.rs:339-375` znovu nahrává positions/eff_radii/headings/pitches,
  které `upload_metadata` nahrálo o 40 řádků dřív; `hidden_n` 2×/tick
  (brain.rs:511, izhikevich.rs:153); genome konstanty (max_speed, vision,
  attack_gate, size_ratio, lineage, spikes 120 KB) každý tick v predate/eat_food.
- Readback `last_inputs` 510 KB/tick (`cells.rs:661-700`) čte headless jen
  jednou za generaci (`csv.rs:317,323`) — 55 % D2H bytů.
- Zero-fill přes `write_buffer` s čerstvým `vec!` (~470 KB/tick: collision.rs:802-808,
  predate.rs:367-383, spatial_hash.rs:468 6 × 32 KB) → `encoder.clear_buffer`.

### M2 — 6 rebuildů spatial hashe/tick, jeden zcela redundantní
- cell hash: `world.rs:1848, 2902, 3392, 3860`; food hash: `1849, 3637`. Rebuild
  v `spawn_food_dispatch` (3860) hashuje stejné pozice jako predate (3392) —
  mezi nimi se buňky nehýbou. ~0,5 ms/tick celkem (profil: spatial_hash 283 +
  collision_hash 212 + podíl v predate/eat/food_spawn).

### M3 — Per-birth / per-death GPU chatter
- Smrt: `swap_to` = encoder + 10 copy + submit + `reset_persistent_brain_state_at`
  (9 `write_buffer`, 18 KB `vec![0u8]`) **per buňku** (`cells.rs:1363-1457, 1291-1343`).
  Narození: 6 skalárních `write_buffer` + stejný reset = 15 zápisů/dítě
  (`world.rs:4051-4069`). Steady state ~1/tick (OK), ale tick s hazard pulse /
  food crash o 100 úmrtích = 100 submitů + 900 write_bufferů. Jeden encoder na
  tick; děti sedí v souvislém rozsahu slotů → jeden zápis per buffer.

### M4 — Izhikevich/STDP dispatche běží pro ~4 buňky z 1 500
- `world.rs:1943,1945,1954`: stdp_encode_pre + izhikevich (1 500 WG) + stdp_step
  každý tick + stdp_apply při každém reward dispatchi; 263 µs/tick + 4 bind
  groupy pro 0,3 % populace. Skip, když je počet Izhikevich buněk 0 (CPU to zná).

### M5 — Field difuze: 6 submitů, workgroup (4,4,4)
- `shaders/field_diffuse.wgsl:61` `@workgroup_size(4,4,4)` → warp pokrývá 4×4×2
  voxelů, každý ze ~15 loadů/voxel sahá na 8 fragmentů místo 1–2 linek;
  6 × 65 536 voxelů/tick = 0,87 ms (3,6 %). `(64,1,1)` je bit-identické; 6
  field kroků sloučit do jednoho encoderu.

### M6 — Renderer: zbytečná per-frame práce
- `draw_vibration_gizmos` (`src/renderer/gizmos.rs:88-111`, default ON) kreslí
  1 500 kruhů × 32 segmentů z `VibrationResource`, které nikdo nikdy nezapisuje
  (jediné zápisy jsou nulové inserty v `setup.rs:487`, `input.rs:355`).
- `sync_spikes` (`systems/spikes.rs:23-61`): 7 500 entit/frame s bezpodmínečným
  `*vis = …` → change detection každý frame i v pauze; `sync_transforms`
  (`transforms.rs:14-26`) totéž pro 1 500 transformů.
- ~16 000 skrytých `FoodEntity` meshů (`setup.rs:450-467`, `input.rs:445-464`),
  které nikdo nečte (sim food žije ve `World.foods`).
- Inspector: `sync_selection_snapshot` (`inspector/picking.rs:73-91`) při vybrané
  buňce dělá **blokující GPU download každý frame** (`download_brain_at` →
  submit + map_async + poll), plus 4× lineární `find_cell_idx_by_id`.
- `setup.rs:294-447` staví druhou kompletní `GpuFullPipeline` (třetí wgpu
  device, ~20 pipelines, ~28 MB brain weights + fields + hashes), kterou sim
  nepoužívá (god-mode / maze / restart píšou do ní, ne do `World.gpu_full`).

### M7 — `brain_forward.wgsl` thread-per-cell (1,57 ms, po H1 opět #1)
- `shaders/brain_forward.wgsl:79-119`: 24 workgroupů, 4 500-iterační sériová
  smyčka per lane, 5 privátních polí s dynamickým indexem, stride 18 240 B.
  Workgroup-per-cell verze (`brain_forward_wg.wgsl`) existuje v `fe65641`
  (není bit-identická, +8–12 % u capu; sensor_gather WG varianta tam je
  bit-identická, ale perf ~0).

### M8 — Release profil: fat LTO + codegen-units=1 = 4 min 39 s build pro GPU-bound binárku
- `Cargo.toml [profile.release]`; dřívější měření (memory notes) ukázalo
  release == debug v ticks/s, protože CPU není bottleneck. `release-debug`
  profil (thin LTO, 16 CGU) staví ~2× rychleji. Fat LTO nechat jen pro finální
  dlouhé sweepy, pokud vůbec.

### M9 — Per-generační CPU špičky (headless)
- `classify_species` (`world.rs:1078-1097`): O(N × S) volání
  `Cppn::compatibility_distance` (`cppn.rs:579-622`), každé alokuje 2 FxHashMapy
  + kopie 6 KB Cppn per buňku; při S ≈ 50–90 odhad 0,1–0,8 s na hraničním
  ticku. Linky jsou innovation-ascending → merge-join bez alokací.
- `w1_effective_rank_avg` (`csv.rs:1026-1061`) O(N·h²·(40+h)) f64 ≈ 100–200 ms/gen;
  `sync_brains_from_gpu` 27 MB readback + 2 × 56 MB kopií (`world.rs:3896-3914`,
  `cells.rs:1089-1150`); `update_elite_archive` eager `or_insert((c.genome, age))`
  = 66 MB kopií/gen (`world.rs:1116`) → `or_insert_with`.

### M9 — dodatek 2026-10-21: per-gen špička byla reálně 6 s, ne 2 ms
- Odhad „5–15 druhů" neplatí: headless CSV ukazují 600–800 druhů od ~30. generace,
  v rendereru při 2000 buňkách trvalo `classify_species` ~6 s na hraničním ticku
  (jedno vlákno Compute Task Pool na 100 %, GPU 18–25 %, hlavní vlákno čeká) —
  každých ~26 s výpadek 6 s.
- Oprava: `compatibility_distance` je merge-join nad linky seřazenými podle
  innovation (`link_keys_sorted`, žádná alokace, stejná sémantika včetně
  „poslední link s danou innovation vyhrává"); `classify_species` indexuje
  populaci jednou (`CppnPopulationIndex`), identické genomy řeší hash zkratkou,
  dolní mez vynechá beznadějné dvojice a první shodu hledá paralelně
  (`position_first`, greedy pořadí zachováno). Výsledné `species_id` jsou totožné;
  liší se jen pořadí sčítání f32 u váhového členu metriky.

## 5. LOW / prověřeno a odloženo

- **CPU per-tick fáze celkem ≈ 0,7 ms (3 %)** — AoS `Vec<Cell>` s 46 KB stride,
  `elite_pool` kopie každý tick při pop < cap (`world.rs:4323-4328`), O(F²)
  `pair_fertile`, FxHashMap churn (`step_morphogenesis`, `collect_fertile`,
  `contact_progress`), 6 × `vec![0.0; n]` rewards — vše měřitelně malé
  (reproduce 157 µs, apply_morph 60 µs u capu). Řešit až po GPU položkách.
- `pool_bonded_hidden` (`world.rs:2323-2346`) je mrtvá práce: `pooled_hidden`
  nikdo nečte (ani shadery). ~50–100 µs/tick, ale hlavně dead code.
- `apply_food_gravity` `retain_mut(age_step)`: `value_factor` klesne na 0 až po
  120 000 ticích → retain nikdy nic neodstraní (16 k foodů/tick naprázdno).
- Rayon na malých smyčkách (writeback 1 MB) — overhead ≈ práce; ponechat.
- Skip predate při nulových útočnících — neplatí, 48 % buněk útočí.
- Repo hygiena: `.claude/worktrees` = **11 GB** (7 locked agent worktrees) +
  prunable `/tmp/bioscape-pgo`.

## 6. Doporučené pořadí

1. **Rozhodnout heading/pitch bug** (sekce 1) — mění všechny trajektorie; ideálně
   před jakýmkoliv perf tuningem, aby se baseline neměřil na rozbitém simu.
2. Merge instrumentace profileru (H2) — bez ní se nedá nic z dalšího ověřit.
3. H1: koalescovaný `hebbian_step` (bit-identický, hotový na `fe65641`) →
   kompaktní `hebbian_apply_reward` (bit-identický) → `synaptic_scale`
   (vyžaduje přijmout změnu zaokrouhlení). Očekávání: 43 → ~90 t/s u capu.
4. H3 sémantika hazard rewardu.
5. H5 + M1–M5 (bind-group cache, merge pollů, clear_buffer, resident bond data,
   skip Izhikevich, field fusion) — další ~3–5 ms/tick a hlavně nižší fixní floor.
6. H4 + M6 renderer (tick budget, projekční struct místo `Cell`, vibration gizmo
   off, duplikovaná pipeline pryč).

## 7. Stav oprav (2026-10-19, main)

| Položka | Stav | Commit |
|---|---|---|
| Heading/pitch zmražené (sekce 1) | opraveno, mění trajektorie | `97c1b12` |
| `swap_to` přesouvá jen část slotu | opraveno (celý slot vč. Izhikevich, STDP, excitability) | `97c1b12` |
| H1 hebbian_step / apply_reward / synaptic_scale | opraveno, md5-identické; GS jako samostatný thread-per-cell průchod | `afc0d15`, `2ebc4ec`, `e3baca1`, `626f4f7` |
| H2 slepý profiler | opraveno; GS a ne-GS ticky v oddělených bucketech | `918c939`, `626f4f7` |
| H3 hazard reward | výkon opraven (kompaktní dispatch); sémantika (`HazardAvoided` nikdy) čeká na rozhodnutí | `2ebc4ec` |
| H4 renderer tick policy + 46 KB kopie | opraveno (budget 40 ms/snímek, `CellView`), testy budgetu | `b98bdee`, `22c3f70` |
| H5 fixní režie | bind-group cache, fúze polí, clear_buffer, batch swapů, jeden poll pro predate + eat_food | `bbd481b`, `074a739`, `563e542` |
| M1 redundantní uploady | opraveno (`RowMirror`, sensor nad `CellsGpu`, last_inputs per gen) | `3a025fd`, `bbd481b` |
| M2–M5, M7 | opraveno (M7 není bit-identické) | `bbd481b`, `074a739`, `99c4972` |
| M6 renderer | opraveno; god-mode/maze nyní působí na sdílený `World` | `b98bdee` |
| M8 release profil | thin LTO, md5-identické, stejný CPU čas/tick; inkrementální headless 48 s → 19 s | `4298f2d` |
| M9 per-gen CPU | `sync_brains` + elite archive opraveny; `classify_species` na main jen ~2 ms (5–15 druhů) | `cd4797d` |

**Ověření.** Každý bit-identický krok porovnán md5 CSV (bez sloupce `ticks_per_sec`) proti referenci
z předchozího stavu (seed 1 growth 6 gen + seed 2 cap 3 gen). `cargo test`: lib 464, renderer 28,
headless 128 testů, vše zelené. Renderer: smoke test na soukromém Xvfb displeji (1000× rychlost,
maze on/off, restart, pauza, všech 7 god-mode akcí) bez paniky.

**Výsledek** (seed 2, init 1400 = u capu, 3 gen; měřeno průběžně při volné GPU):

| Stav | ticky/s |
|---|---|
| `main` @ 2c51b73 | 43–44 |
| + hebbian_step | 64 |
| + kompaktní reward apply | 74–80 |
| finální (`590bec2`) | 92 |

Za souběžné GPU zátěže (hra + desktop) vyšel finální build rychlejší v každé střídané dvojici:
u capu 27–46 vs 23–27 t/s, při 20 buňkách 87–91 vs 66 t/s. Absolutní čísla pod zátěží nejsou
reprezentativní.

**Otevřené.** Sémantika hazard rewardu (H3) je výzkumné rozhodnutí. Pheromone kanály ch1/ch2
nejsou při maze maskované (`rebuild_maze`, `init_gpu_full`) — difundují skrz zdi; mimo scope
perf práce. 55 ms čekání na hranici generace byl GS tick (tick 600 je vždy GS tick); po
`626f4f7` je GS tick ~2,5× kratší.
