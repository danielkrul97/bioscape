# Tick pipelining (fused GPU tick) — 2026-10-21

## Problém
Jeden tik GPU simulace dělal 4 blokující `device.poll(Wait)` (5 na tiky se spawnem
potravy): brain/motor/step readback → kolize → predace → eat_food → food_spawn. Mezi
čekáními CPU plnilo scratch a nahrávalo stejné pozice třikrát; GPU mezitím stálo.
Baseline před změnou (GTX 1650, seed 1, 1500 buněk): headless 14,2 ms/tik (70 tiků/s),
renderer ~1 tik na snímek. Mapa závislostí a baseline: scratchpad `pipe/tick_map.md`,
`pipe/baseline.md` (session 2026-10-21).

## Řešení
Fused tik (`src/sim/world/fused.rs`, přepínač `BIOSCAPE_TICK_PIPELINE`, default zapnuto;
`0`/`off`/`false` vrací legacy cestu `tick_legacy`; `--gpu-profile` zůstává na legacy
cestě, protože profiler serializuje každý dispatch):

```
tick_begin:  prologue (clock, eventy, fields, id map, pooling) → apply_food_gravity
             → brain chain (uploads, hash, sensor, populate, forward, motor, brownian, step)
             → hebbian_step + excitability
             → [jeden encoder] hash z GPU pozic → collision → apply_deltas (GPU)
               → hash z post-kolizních pozic → food_hash → eat_food → predate
               → food_spawn (každý 4. tik) → batch copy   → submit, bez čekání
tick_end:    JEDEN wait (batch readback) → writeback → pheromony, morph, metabolismus,
             red queen, hazardy → bond prune/formation z kontaktů → predate apply
             → eat resolve → spawn push → epilogue (coop, reproduce, deaths, scaling)
```

Nové GPU API: `SpatialHashGpu::dispatch_from_buffer_into` (hash z `cells.position_buf`),
`CollisionGpu::apply_deltas_into` + `shaders/collision_apply.wgsl` (pos += Δ, vel += Δv,
cap `max_speed × VELOCITY_CAP_FACTOR`, zrcadlo CPU fáze 2), `PredateGpu::encode_from_cells`
+ `await_result` (pozice/heading/pitch kopií z `CellsGpu`, útok přímo z `last_outputs`
přes `attack_stride/attack_offset`), `EatFoodGpu::encode_from_cells`,
`FoodSpawnGpu::encode_from_cells` + `await_result`.

Renderer (`sim_tick`): split-phase — `finish_pending_tick` na začátku FixedUpdate,
`tick_begin` na konci; GPU počítá tik, zatímco Bevy extrahuje a renderuje snímek.
God-mode před zásahem do světa rozpracovaný tik dokončí (`finish_pending_tick`).
Headless: `tick()` = `tick_begin` + `tick_end`.

## Sémantické rozdíly proti legacy (1 tik latence, fyzikálně zanedbatelné)
- collision / predate / eat_food / food_spawn čtou rozměry fenotypu (eff_radius, max_axis,
  body_dims) ze začátku tiku, ne po `apply_morph` téhož tiku (`mass` byl tick-start už dřív).
- `apply_hazards` vidí post-kolizní pozice.
- Rozpočet spawnu potravy se rozhoduje z počtu potravy před eat (legacy: po eat); seedy
  RNG se táhnou před chainem, pořadí RNG spotřeby vůči ostatním konzumentům se nemění.
- `apply_food_gravity` běží před chainem (obě food hashe i CPU eat resolve indexují tytéž
  `foods`).
Důsledek: fused a legacy nejsou bit-identické navzájem; každá cesta je deterministická
run-to-run. Legacy cesta je bit-identická s binárkou před změnou.

## Testy
- `src/gpu/pipeline_collision_tests.rs`: hash z bufferu == hash z uploadu; `apply_deltas`
  == CPU apply (bit-exact bez capu, < 1e-5 s capem); nulové delty = identita.
- `src/gpu/pipeline_trophic_tests.rs`: predate / eat_food / food_spawn z `CellsGpu` ==
  legacy upload cesta (bit-exact).
- `src/bin/headless/world_tests.rs`: determinismus fused i legacy (2 světy × 60 tiků),
  split-phase == jednorázový `tick`, `finish_pending_tick` bez `tick_begin` je no-op,
  agregáty legacy vs fused po 30 ticích (energie ±2 %, populace ±5 %, pozice zakladatelů).

## Validace
| Check | Výsledek |
|---|---|
| `cargo test --lib` | 516 prošlo, 3 ignorované |
| `cargo test --bin headless` | 141 prošlo, 3 ignorované |
| Legacy (`BIOSCAPE_TICK_PIPELINE=0`) vs binárka před změnou, seed 1 × 8 gen | bit-identické CSV (liší se jen `ticks_per_sec`) |
| Fused 2× stejný seed, 8 gen | bit-identické CSV (liší se jen `ticks_per_sec`) |
| Shoda per-tick fyziky legacy vs fused (200 buněk, 30 tiků) | pozice zakladatelů ±0,004 jednotky až do první diskrétní události; energie ±2 %; populace ±5 % |
| Rychlost headless, GPU volná, seed 1 × 8 gen, průměr gen 4–8 | base (před změnou) 76,5; legacy 77,1; fused 78,3 / 79,8 tiků/s → fused/legacy ×1,02–1,04 (celý běh: 84 → 86–88 tiků/s) |
| A/B 3 seedy × 30 gen, průměr gen 10–30 (legacy / fused) | cells 1498 / 1499; food 5453 / 5433; predace 5053 / 4662 (rozptyl seedů 3377–6139); bonds_formed 3362 / 2761; energie 51,8 / 49,3; porody 833 / 800; flank 0,50 / 0,50 |
| Kontrola `bonds_formed` z identického startu, 6 seedů × 3 gen (součet fused/legacy) | gen 1: 0,92; gen 2: 1,06; gen 3: 0,89 — po seedech oběma směry, tedy drift, ne systematický efekt |
| Renderer tiků/s legacy vs fused (Xvfb, 100×, gen 2–4, binárka před upgradem; GPU sdílená s druhým rendererem na ploše, util ~97 %) | legacy 25,7 → fused 27,2 tiků/s (×1,06) |

## Výsledek
Fused tik je korektní (determinismus, parita, agregáty v šumu), ale zrychlení je malé:
headless ×1,02–1,04, renderer ×1,06. Premisa návrhu (GPU stojí během CPU fází a při
4–5 čekáních) se nepotvrdila jako dominantní: tik je GPU-bound (~13 ms GPU práce z
~13 ms tiku), synchronizační latence byla řádově pod 1 ms. Další výkon je v kernelech
(viz níže), ne v orchestraci. Fused cesta zůstává default, protože je jednodušší
(jeden wait, žádné re-uploady pozic) a otevírá cestu k překrytí s dalšími CPU fázemi.

## Otevřené body
- Overlap v headless je jen s CSV/statistikou generace; skutečné překrytí CPU post-fáze
  s GPU dalšího tiku by vyžadovalo GPU-side energetiku/porody (1-tick lag fyziky byl
  v minulosti zamítnut).
- Největší GPU stage (`reward_hazard` 2,2 ms, `synaptic_scale_gs` 16,7 ms každý 10. tik)
  pipelining neřeší; jsou to kandidáti na kernel optimalizaci.
- `ATTACK_OUTPUT` konstanta žije v `src/gpu/predate.rs`; `world.rs` stále používá literál 6.
