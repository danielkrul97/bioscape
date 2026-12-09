# Audit výpočtů — listopad 2026 (`main` @ b39ee21 + necommitnutý S223–S232 strom)

Statický audit výpočtů v šesti oblastech. Každou prošel jeden read-only
auditor:

- fyzika a kontakt,
- energie a trofika,
- mozek, plasticita a senzory,
- genetika a reprodukce,
- statistiky a skripty,
- CPU↔GPU plumbing.

Každý nález s vysokou a střední závažností jsem pak ručně ověřil v kódu. Po
sloučení duplicit vyšlo asi 40 nálezů. Pět jednoznačných chyb je opraveno,
šestá (adheze) na pokyn uživatele. Ve druhém kole přibylo osm oprav
z backlogu, které nemění balanc (#7–#14), a ve třetím kole na pokyn
uživatele šest fyzikálních oprav, které balanc mění (#15–#20, zatím bez A/B).
Po dlouhém běhu, který skončil stází, přibyla oprava krunýře (#21) a věková
úmrtnost (#22, nový mechanismus, ve výchozím stavu vypnutý). Páté kolo
(#23–#25) míří na selekci: skutečná páka na přítok jídla, porody u stropu
podle energie a lézní test jako měřidlo selekce na mozek. Šesté kolo (#26)
zavírá energetickou díru mršin cenou těla při porodu.
Ostatní nálezy jsou v §3 a §4, buď jako otevřená rozhodnutí, nebo jako
backlog.

Předchozí audit je v [`logic-audit-2026-10.md`](logic-audit-2026-10.md). Jeho
opravy drží: Perram–Wertheim kontakt, CPPN dekodér CPU = GPU, layouty všech
25 param struktur, Price rozklad i CSV hlavička jsou ověřené jako správné.

**Nejdůležitější důsledky pro výzkum**

| Nález | Dopad na dosavadní výsledky |
|---|---|
| #1 advekce polí obráceně pro v < 0 | Smell, 3 feromonové kanály, vibrace i termální perturbace driftovaly po celou dobu od S202 k +x/+y místo po curl gyrech. Polovina toku tak tlačila proti proudu. |
| #2 Izhikevichova skrytá vrstva ≈ −1 | Izhikevichovy buňky měly skrytou vrstvu prakticky konstantní (asi −0,96 při I = 20) a byly tedy v podstatě slepé. Hebb na nich běžel jako trvalá deprese (post ≈ −1). Metriky `neural_spike_frac`, `recurrent_io` a `brain_cost_avg` je počítaly jako saturované. **Nárůsty v S221/RM8 (`izhikevich_frac` +57 %, `neural_spike_frac` +42 %, `recurrent_io` +28 %) jsou z velké části jeden artefakt.** V bězích s cenou mozku > 0 (S219/S220) platil tichý Izhikevichův neuron plnou cenu. |
| #3 klimatické šoky na GPU no-op | ClimateShift od přechodu na `--gpu-full` nic nedělal, přestože CSV `shock_climate_offset` logoval nenulu. Analýzy šoků s klimatem nemají fyzikální podklad. |
| #4 Price okno před `--bond-align` | První generace ukázala falešnou selekci `align_gain` (+X). Přes 100 generací to dělá asi +0,03 za generaci, řádově jako reálný drift v S225. |
| #6 adheze bez `dt` (60× silnější) | Vazby a agregáty stály z velké části na nefyzikálně silné adhezi: po opravě je vazeb o 63 % méně a buněk ve velkých shlucích o 67 % méně. **Závěry S226–S228 o agregátech (atraktor agregátu, predace z boku, `--birth-needs-space` jako default) je potřeba znovu ověřit.** Mozkové metriky se nezměnily. |
| #5 skvrny jídla neperiodické přes šev | Na x = ±960 byla pevná hrana v hustotě jídla (akceptace 0,83 proti 0,48), která nedriftovala. |

Staré baseline před touto opravou **neporovnávat** s novými běhy.

---

## 1. Opravy

1. **Upwind advekce se znaménkovým CFL** — `shaders/field_diffuse.wgsl`.
   Upstream soused už nese znaménko rychlosti, takže krok musí být
   `c − |cfl|·(c − up)`. Při v < 0 se pole posouvalo po proudu a bez difuze
   bylo schéma nestabilní, protože anti-difundovalo. Difuze 0,08–0,15 ho v
   běhu stabilizovala.
   Test: `gpu::field_tests::field_gpu_advects_along_negative_and_positive_flow`.
   Kill-check na starém shaderu: `vx=-60: shift +4.24 voxels, want -5`.
2. **Kódování Izhikevichova výstupu** — `src/neural/brain.rs`,
   `shaders/brain_forward_izhikevich.wgsl`.
   - Skrytá vrstva je nově `2·min(spikes / IZH_FULL_SCALE_SPIKES, 1) − 1` s
     plnou škálou 2 spiky za tick (125 Hz) místo 32. Realistické proudy dávají
     ≲ 1 spike za tick.
   - Symetrické [−1, 1] zůstává záměrně, protože regulátor excitability
     (`excitability.wgsl`) cílí na h = 0.
   - Nový `NeuronModel::activity(h)` vrací |h| pro perceptron a frekvenci
     (h+1)/2 pro Izhikevich. Používají ho `brain_metabolism_cost`,
     `stats::saturation_frac` (`neural_spike_frac`), CSV `recurrent_io` a
     dump `BrainStats`.
   - `recurrent_io` teď sčítá jen `hidden_n` slotů. Pro perceptron je to beze
     změny, protože mrtvé sloty jsou 0. Dělitel opravuje #13.

   Testy: `tests::izhikevich_moderate_current_spans_hidden_range` (kill-check
   se starou škálou: `mean hidden at I=20 … -0.957`) a
   `brain_metabolism_cost_silent_izhikevich_is_free`.
3. **ClimateShift na GPU** — `src/events.rs` (`climate_shock_gpu_terms`),
   `src/gpu/step.rs`, `shaders/step.wgsl` (`climate_offset_at`),
   `src/sim/world.rs`.
   - `StepParamsGpu` vyrostl ze 148 na 224 B. Nese globální offset a až 4
     lokální události `(cx, cy, r, peak)`.
   - Shader zrcadlí smoothstep a toroidní min-image z CPU
     `climate_shock_offset`.
   - Víc než 4 souběžné lokální události se zahazují (`shortcut:` komentář).

   Test: `gpu::tests::step_gpu_applies_climate_shocks`. Ověřuje CPU↔GPU
   paritu s jednou globální a jednou lokální událostí přes šev a to, že
   odběr energie se šokem roste. Původní kód šok ignoroval, takže rozdíl by
   byl 0.
4. **Price okno vs. přepis `align_gain`** — `World::set_bond_align_gain`
   znovu otevírá Price okno, takže přepis z CLI nebo MCP se nezapočte jako
   selekce. Při volání uprostřed generace okno jen zkrátí.
   Test: `align_gene_tests::set_bond_align_gain_is_not_price_selection`.
5. **Periodický vzor skvrn jídla** — `periodic_wavenumber`
   (`src/physics_utils.rs`).
   - `FoodSpawnParamsGpu`: `_pad0` je nově `food_patch_scale_y` a
     `food_patch_scale` je `food_patch_scale_x`. Velikost zůstává 96 B.
   - Výsledné vlnové číslo je x 0,006 → 0,006545 (2 periody) a y 0,006 →
     0,005818 (1 perioda).

   Test: `physics_utils::periodic_tests::food_patch_wavenumber_is_seamless_on_both_axes`.
6. **Adheze bez `dt` (A-1)** — `shaders/collision.wgsl`. Velikost
   `ADHESION_STRENGTH` je zrychlení, takže se do Δv přičítá jako
   `a·falloff·dt`, stejně jako bond pružiny od S192.
   - Původně se k rychlosti přičítalo 8 u/s každý tick, tj. 480 u/s². Buňka
     stejného typu pak z dosahu adheze neutekla ani plným tahem za 600 ticků.
     S `×dt` uteče za 19–80 ticků podle `max_speed`.
   - Hodnota konstanty 8 zůstává, protože jde jen o opravu jednotek, ne o
     přeladění.
   - Opraveno na pokyn uživatele jako samostatné A/B rameno.

   Testy: CPU reference v `collision_gpu_matches_cpu`,
   `collision_oriented_ellipsoid_matches_cpu` a
   `collision_z_edge_no_double_count` nově počítají `×dt`. Na starém shaderu
   všechny tři padaly.

Druhé kolo (z backlogu, bez změny balancu):

7. **Přetečení bufferu jídla (F-3)** — `World::clamp_foods_to_gpu_capacity`
   běží na začátku každého tiku (`tick_prologue`) a zahodí nejnovější jídlo
   nad pevnou kapacitu GPU (sensor pool = jídlo + coop jídlo). Pokrývá
   spawn, mršiny, MCP i god-mode najednou. MCP `spawn_food` vrací skutečně
   přidaný počet.
   Test: `food_over_gpu_capacity_is_dropped_not_panicking`.
   Kill-check bez ořezu: `sensor food capacity overflow` (panic).
8. **Šev `WorldMap` (B-4)** — `src/world_map.rs`. Základní lattice je v x/y
   periodický (`% bnx`, škála `bnx/nx`), z zůstává ohraničené. Mapa bohatosti
   je proto pro každý seed jiná než dřív.
   Test: `tests::world_map_is_seamless_across_xy_wrap`.
   Kill-check se starou mapou: `x seam 0.156 > interior 0.124`.
9. **Mršiny na švu (B-8)** — `die_and_drop_carrion` pozici xy zavíjí
   (`wrap_position_xy`) místo ořezu na hranu.
10. **Pole u z-stěn (C-3)** — `shaders/sensor_gather.wgsl`,
    `shaders/field_deposit.wgsl`, `src/chemistry.rs`. Index z se ořízne na
    krajní vrstvu místo vrácení 0 / zahození. Vzorkování tak odpovídá
    zero-flux stěnám difuze: buňka u stropu nevidí falešný gradient a buňka
    přesně na z = +100 už není slepá a její depozit se neztratí.
    Test: `smell_field_z_clamps_to_edge_layer`. Nahrazuje dva testy, které
    staré chování přímo vyžadovaly (`…_ignores_out_of_bounds_z`,
    `…_sample_out_of_z_range_returns_zero`).
    Kill-check se starým `chemistry.rs`: `source on the ceiling was dropped`.
11. **Poloměr pro stěny bludiště (A-3)** — `shaders/step.wgsl`,
    `src/cell.rs`. Poloměr je `CELL_RADIUS × effective_radius` (podlaha 2,5
    zůstává). `StepParamsGpu._pad_c0` je nově `cell_radius_const`, velikost
    224 B se nemění. Jen pro běhy s `--maze`. Bez vlastního testu.
12. **`altruist_frac` (E-8)** — CSV i MCP používají
    `stats::ALTRUIST_STATE_THRESHOLD = 0,6`. CSV se nemění, MCP dřív
    používalo 0,5.
13. **`recurrent_io` (E-3)** — průměr aktivity dělí `hidden_n` místo 45, takže
    nezávisí na velikosti mozku. **Hodnoty jsou zhruba 2× vyšší než v
    sweepech BASE/FIX/ADH, ty s novými běhy nesrovnávat.**
14. **`--load` (F-4)** — headless při načtení checkpointu aplikuje
    `--max-population` a `--mating-radius` z CLI. Úvodní výpis a řádek
    `gpu-full cap` ukazují skutečné hodnoty světa.

Třetí kolo — fyzika (na pokyn uživatele, **mění balanc**, bez A/B):

15. **Kontakt podle hmotností (A-4)** — `shaders/collision.wgsl`.
    Depenetrace i nepružný impulz se dělí podílem `m_j/(m_i+m_j)` místo 50/50.
    Hybnost se zachovává a rychlost přibližování se dál ruší přesně. Lehká
    buňka 0,5 narážející 90 u/s do stojící 4,5 teď obě skončí na 9 u/s
    (dřív 45 u/s, tedy +180 jednotek hybnosti z ničeho).
    Test: CPU reference v `collision_gpu_matches_cpu` (náhodné hmotnosti
    0,3–6) počítá s podíly hmotností.
    Kill-check: s dělením 50/50 parita padá.
16. **Kousnutí podle natočeného elipsoidu (B-2)** — `shaders/predate.wgsl`.
    Dosah kousnutí je stejný přesný Perram–Wertheimův kontakt jako u kolize.
    Pomocné funkce elipsoidů se přesunuly do sdíleného
    `shaders/ellipsoid.wgsl`, které se při vytváření pipeline předřadí kolizi
    i predaci. Rozměry těla jdou do predace v bufferu `bodies`
    (`[l, w, h, shell]`) místo `eff_radii`, protože binding budget je plný.
    Efektivní poloměr pro brány velikosti se počítá jako `(l+w+h)/3`.
    Test: `predate_gpu_bite_range_uses_oriented_contact` (jehla zepředu se
    dá kousnout, placka shora přes mezeru ne).
    Kill-check: se starým chováním test padá.
17. **Krunýř jako pancíř (B-1)** — `shaders/predate.wgsl`. Každé kousnutí
    ztratí `shell × SHELL_ABSORB_PER_TICK` (2,0) a útočníkův zisk se zmenší
    stejným faktorem, takže invariant „predace energii jen přesouvá“ platí.
    Krunýř 1,5 zastaví 3,0 z kousnutí 4,2. Odstraněno CPU
    `apply_shell_absorb`, které krátilo jen signál pro mozek (o `×dt`, tedy
    60× slaběji). Bonus za útok z boku (flank) krunýř neubírá a hazard
    také ne.
    Test: `predate_gpu_shell_absorbs_bite_and_gain_alike`. Pět starých testů
    `apply_shell_absorb` je smazaných.
    Kill-check: se starým chováním test padá.
18. **Vázané páry se neodrážejí (A-5)** — `collision.wgsl`,
    `reproduction.rs::bond_impulse`. Když se pár překrývá a přibližuje,
    tlumení vazby se vynechá, protože kontaktní tlumení už rychlost
    přibližování zastaví. Dřív se obě tlumení sečetla a pár se odrazil
    (restituce reálně 0,91).
    Test: `overlapping_closing_bond_leaves_damping_to_contact`.
    Kill-check: se starým chováním test padá.
19. **Náklon na dorazu (A-6)** — `shaders/step.wgsl`, `src/cell.rs`. Když je
    náklon na ±15° a rychlost tlačí dál do dorazu, rychlost se vynuluje.
    Tělo tak hned reaguje na obrácený příkaz (dřív viselo ~41 ticků).
    Test: `pitch_velocity_stops_at_the_pitch_limit`.
    Kill-check: se starým chováním test padá.
20. **Izotropní difuze (C-5)** — `shaders/field_diffuse.wgsl`,
    `src/chemistry.rs`. Váha stencilu pro každou osu je ∝ 1/dx², normovaná
    tak, aby součet zůstal 6·D. Difuze je pak stejná ve světových jednotkách
    a mez stability D < 1/6 se nemění. Na voxelech 30 × 16,9 × 12,5 u se
    pole v ose x šíří ~3,3× méně (difuzivita), v y zhruba stejně a v z
    ~1,7× víc než dřív.
    Test: `smell_field_diffusion_is_isotropic_in_world_units`.
    Kill-check: se starým chováním test padá.

**Čtvrté kolo: po dlouhém běhu (viz §3, stáze)**

21. **Krunýř bez imunity (oprava #17)** — `shaders/predate.wgsl`. Krunýř se
    odečítá z kousnutí `drain × (1 + spike_bonus)` dřív, než ho zmenší obrana
    partnerů a hroty oběti; dřív se odečítal až po nich, takže vázaná buňka
    od `shell ≥ 0,84` nebrala z kousnutí bez hrotu nic. Teď krunýř 1,5
    propustí nejméně 29 % kousnutí a s plnou obranou partnerů zbude 0,48
    ze 4,2. `shell_absorb` se násobí živým `predation_drain_mult`, takže
    podíl krunýře drží i při jiné síle kousnutí. `src/lib.rs` hlídá při
    překladu, že `MAX_SHELL_THICKNESS × SHELL_ABSORB_PER_TICK` je menší než
    `PREDATION_DRAIN_PER_TICK`.
    Test: `predate_gpu_shell_and_partner_defense_do_not_stack_to_immunity`.
    Kill-check: se starým vzorcem test padá (kousnutí 0).
22. **Věková úmrtnost (nový mechanismus)** — `World::die_and_drop_carrion`,
    `age_death_probability` (`src/sim/world.rs`). Každý tik buňka zemře
    s pravděpodobností Weibullova hazardu (tvar 4) se zadaným mediánem dožití;
    na energii nezávisí, takže se nedá přeplatit. Parametr
    `lifespan_median_gens` (0 = vypnuto, výchozí): headless
    `--lifespan-median-gens`, renderer `bioscape.json` a živě přes MCP
    `set_params`. Při mediánu 6 generací zemře věkem do 2 generací 0,9 %
    buněk a do 12 generací všechny. Vypnutý hazard nespotřebuje žádné
    náhodné číslo, takže běhy bez něj jsou beze změny. Úmrtí věkem počítá
    `age_deaths` (CSV sloupec na konci, MCP `get_stats` a `get_history`).
    Stárnutí ze S42 (přirážka k údržbě těla) zůstává beze změny.
    Testy: `half_the_cohort_survives_to_the_median_lifespan`,
    `zero_median_switches_the_hazard_off`,
    `age_hazard_kills_well_fed_cells_and_counts_them`.
    Kill-check: s vypnutým voláním i s chybným exponentem testy padají.

**Páté kolo: selekce**

23. **`food_factor_mult` škáluje i přítok jídla** —
    `World::spawn_food_budget`. Násobitel dřív zmenšoval jen cílovou zásobu.
    Spawn jel plnou kvótou 5 jídel/tik, dokud zásoba ležela pod cílem, tedy
    prakticky vždy, takže přítok (~3000 jídel ≈ 60 k energie za generaci)
    na něm nezávisel. Teď se stejným násobitelem násobí i kvóta
    (zaokrouhleno na celá jídla na dávku, tedy kroky po 5 %). Při 1,0 je
    chování beze změny. Renderer: `food_factor_mult` v `bioscape.json`,
    headless `--food`, živě MCP `set_params`.
    Test: `food_multiplier_scales_the_influx_not_only_the_target`.
    Kill-check: se starou kvótou test padá.
24. **Porody u stropu podle energie** — `World::ration_fertile`. Když je
    plodných buněk víc než volných míst, seřadí se podle energie sestupně a
    vyřadí se ty, které nemají vedle sebe místo pro potomka (jinak by
    obklíčená bohatá buňka každý tik zabrala místo, které nevyužije). Dřív
    rozhodovalo pořadí slotů. Když rozpočet porodů neváže, nemění se nic.
    Test: `rationing_puts_the_richest_parents_with_room_first`.
    Kill-check: bez řazení i bez filtru místa test padá.
25. **Lézní test (měřidlo selekce na mozek)** — `is_lesioned`,
    `gpu_hidden_n` (`src/sim/world.rs`), `LesionTally` (`src/sim/stats.rs`).
    Zadaný podíl buněk běží s nulovým počtem skrytých neuronů: výstupy si
    nechají biasy, ale nezávisí na tom, co buňka vnímá. Členství určuje hash
    `cell_id`, takže je náhodné vůči genotypu, nedědí se a nespotřebuje
    náhodné číslo. Zvlášť pro lézované a ostatní se počítají buňko-tiky,
    porody (kredit každému rodiči) a úmrtí; `relative_fecundity` je poměr
    porodů na buňko-tik (1 = výpočet mozku žádné potomky navíc nepřináší).
    Parametr `lesion_fraction` (0 = vypnuto, výchozí): headless
    `--lesion-fraction`, renderer `bioscape.json`, živě MCP `set_params`.
    Výstup: MCP `get_stats` → `flows_this_generation.lesion`,
    `get_history`, šest sloupců na konci CSV.
    Testy: `lesioned_cells_run_with_the_hidden_layer_off`,
    `lesion_membership_matches_the_requested_fraction`,
    `ratios_compare_per_cell_tick_rates`.
    Kill-check: bez vynulování skryté vrstvy GPU test padá.

**Šesté kolo: zachování energie**

26. **Cena těla při porodu** — `BIRTH_BODY_COST`
    (`src/params/reproduction.rs`), `World::division_cost`,
    `World::mating_cost` (`src/sim/world.rs`). Smrt vždy položila 2 mršiny
    po 30 energii (po účinnosti 0,5 až 30 pro jedlíky), ať buňka zemřela
    s jakoukoli energií, kdežto porod jen přesunul `birth_energy` z rodiče
    na potomka; každý životní cyklus tak energii přidával. Teď rodič platí
    navíc cenu těla rovnou výnosu mršin (2 × 30 × 0,5 = 30): při dělení
    celou, při páření každý rodič polovinu. Potomek dostává stejně jako
    dřív. Odmítnutý porod vrací i cenu těla. Práh plodnosti má podlahu
    `birth_energy` + cena těla + rezerva 20 (dřív bez ceny těla), aby
    rodič porodem nespadl pod rezervu; slevy prahu za vzácné chování a
    druh se tím zastaví o 30 energie výš. Zakladatelé a buňky vložené přes
    MCP tělo neplatí. Parametr `birth_body_cost` (0 = těla zdarma jako
    dřív): headless `--birth-body-cost`, renderer `bioscape.json`, živě MCP
    `set_params`.
    Testy: `a_birth_charges_the_parents_for_the_body_once`,
    `fertility_floor_covers_the_body_cost`, rozšířené testy vracení
    (`surrounded_parent_gets_no_child_and_its_energy_back`,
    `refused_mating_refunds_both_parents_…`).
    Kill-check: dělení bez ceny těla, plná cena pro oba rodiče při páření,
    vracení bez ceny těla i práh bez ceny těla — každá z těch chyb shodí
    aspoň jeden test.

---

## 2. Validace

| Check | Výsledek |
|---|---|
| `cargo test --no-default-features -- --test-threads=2` | lib 593 passed / 3 ignored, MCP 69 passed, headless 163 passed / 3 ignored; 0 failed |
| `cargo check --bins` (default features, renderer) | OK |
| Druhé kolo (#7–#14): `cargo test --no-default-features -- --test-threads=2` | 826 passed / 6 ignored, 0 failed |
| Kill-check testů #7, #8, #10 | na původním kódu padají, na opraveném procházejí |
| Třetí kolo (#15–#20): `cargo test --no-default-features -- --test-threads=2` | 826 passed / 6 ignored, 0 failed; kill-check všech šesti nových testů na starém chování padá |
| Čtvrté kolo (#21, #22): `cargo test --no-default-features --no-fail-fast -- --test-threads=2` | 830 passed / 6 ignored, 0 failed; kill-check tří nových testů padá. Bez A/B a bez dlouhého běhu: jestli opravy stázi odstraní, není změřeno |
| Páté kolo (#23–#25): `cargo test --no-default-features --no-fail-fast -- --test-threads=2` | 835 passed / 6 ignored, 0 failed; kill-check čtyř chování (kvóta, řazení, filtr místa, vypnutá skrytá vrstva) na rozbitém kódu padá |
| #23 v reálném běhu: headless, seed 566669, strop 3500, nastavení rendereru, n = 1 na rameno (`data/audit_2026_11/food_r5/`) | Přítok 1,0 proti 0,6: průměr generací 6–16 je 1920 proti 1387 buňkám a 1125 proti 776 porodům za generaci. Přítok 0 od startu: vymření v generaci 25. Páka tedy působí. |
| #23 u stropu: živý renderer, tentýž seed | Při 0,6 populace došla ke stropu 3500 v generaci 41; po snížení na 0,3 (generace 44) se za 10 generací nezměnila (3492 → 3474). Příčina viz §3 „Mršiny“. Větvený pokus z jednoho uloženého stavu nedoběhl (headless jel 3–14 tiků/s a do limitu 45 min neuložil). |
| #25 první měření: 5 % lézovaných, generace 0–36 (headless 0,6), 0–22 (headless 1,0), 0–54 (renderer) | Relativní plodnost lézovaných 1,26 (headless 0,6; 3512 porodů, 33 z 36 generací nad 1), 1,13 (headless 1,0), asi 1,3 (renderer, vzorek 9 generací); relativní úmrtnost 0,81 a 0,82. Kontrola A/A (léze bez účinku → poměr 1) neproběhla. |
| Šesté kolo (#26): `cargo test --no-default-features --no-fail-fast -- --test-threads=2` | 837 passed / 6 ignored, 0 failed; čtyři kill-checky (dělení bez ceny těla, dvojí cena při páření, vracení bez ceny, práh bez ceny) shodí aspoň jeden test |
| #26 v živém běhu: renderer na Xvfb, seed 566669, strop 3500, jídlo 0,6, n = 1 (`data/audit_2026_11/bodycost_r6/`); srovnání = tentýž seed a nastavení bez ceny těla z téhož dne | Bez vymření. Populace v generaci 40: 1016 (bez ceny těla 3493 v generaci 41, tedy u stropu). Po snížení jídla na 0,3 v generaci 40 klesla za 7 generací na 505 a tam se ustálila (bez ceny těla 3492 → 3474 za 10 generací). Porody ~300 za generaci (dřív ~3800), predační události 1–4 tis. za generaci (dřív 115–135 tis.), `carnivore_avg` 0,21 → 0,11 (dřív → 0,41), průměrná energie 52–64 (dřív 32–36). Relativní plodnost lézovaných beze změny: 1,27. |
| Kill-check testů #1, #2 | na původním kódu padají, na opraveném procházejí |
| A/B sweep BASE vs FIX (opravy 1–5), seedy 1–5 × 100 gen (`data/audit_2026_11/`) | 5/5 dojelo, 0 vymření, populace u stropu (~1500). Populačně neutrální: porody +3 %, druhy +8 %, `cluster_size_max` −4 %, `brain_w1_rank_avg` −2 %, `behavioral_entropy` +10 % (4/5, p = 0,11), predace −24 % (1/5, p = 0,19) — nic významné. Změnily se jen neurální metriky (nový význam): `neural_spike_frac` 0,93 → 0,03, `recurrent_io` 0,49 → 0,03 (obojí 0/5, p < 0,01). Hodnoty BASE byly artefakt — počítaly tiché Izh neurony jako saturované. Viz §3 „Izh neurony tiché“. |
| A/B sweep FIX vs ADH (oprava 6 navíc), seedy 1–5 × 100 gen | 5/5 dojelo, 0 vymření, populace u stropu. **Silná změna fyziky agregátů:** `mean_bond_count` 3,8 → 1,4 (−63 %), `bonds_formed` −81 %, `bond_active_frac` −35 %, `big_cells_frac` 0,40 → 0,13 (−67 %), `cluster_size_max` 24,9 → 19,7 (−21 %, p = 0,02) — vše 0/5 seedů nahoru. `speed_cell_avg` 92 → 54 (−41 %) při nezměněné `speed_centroid_avg` (−3 %), `cluster3_mobility_ratio` 0,31 → 0,61 (5/5), `big_rot_coh` 0,19 → 0,53 (5/5): stará adheze pumpovala rychlost do pohybu uvnitř shluků, který shlukem nehýbal. Predace −39 % (1/5, p = 0,04). Mozek beze změny (`brain_w1_rank_avg` −0 %, `hidden_n_avg` −1 %), porody −8 % a druhy −11 % nevýznamné. Tick +21 %. |

Reprodukce:

```bash
cargo test --no-default-features -- --test-threads=2
cargo build --release --no-default-features --bin headless
BIN=target/release/headless ARMS="FIX=" JOBS=2 \
  scripts/complexity_sweep.sh data/audit_2026_11 100 1 2 3 4 5
```

---

## 3. Otevřená rozhodnutí (mění balanc, neopraveno)

- **F-2 bistabilní `cell_state` (S80) nikdy neběží** —
  `Cell::update_cell_state` volá jen CPU `World::step`, které v GPU režimu
  hned vrací.
  - `cell_state` se mění jen dědičností a diferenciací morfogenem, přitom
    řídí `bonded_food_share`.
  - Ladění morfogenu pro osu C proběhlo s touto dynamikou mrtvou.
  - Je potřeba rozhodnout, jestli ji zapojit (s A/B během), nebo smazat i s
    konstantami.
- **D-1 spodní mez prahu reprodukce** — `reproduce_threshold`
  (`world.rs:5591`).
  - Novelty faktor `1 − 0,8·(1 − bf)` se na rozdíl od lineage faktoru
    nenormalizuje populačním průměrem.
  - Pro bin s četností ≤ 0,2 je proto surový práh pod mezí
    `birth_energy + 20`. Pak na buňku nepůsobí gen `reproduce_at_energy`,
    druhový fitness sharing (S205) ani rare-vs-common (S211).
  - Vzorec je ověřený, kolika buněk se to týká, se zatím neměřilo.
- **Izh neurony jsou v evolvovaných populacích tiché i po opravě #2** (nové,
  z A/B FIX).
  - Ve FIX má ≥ 2 spiky/tik jen 1–5 % skrytých neuronů a průměrná aktivita
    je ~0,02–0,13, přitom 71–96 % buněk má Izhikevich.
  - `neural_spike_frac` per seed kopíruje podíl perceptronových buněk, takže
    Izh neurony přispívají ~0. Skrytá vrstva většiny buněk tedy dává
    konstantu −1 a výstup na vstupech přes ni nezávisí.
  - Oprava #2 škálování nestačí: proudy v populaci jsou pod prahem pálení
    (test #2 ověřil rozsah při I = 20; skutečné proudy v populaci jsem
    neměřil). Je potřeba rozhodnout, jestli zvednout
    proudový zisk Izh vrstvy, nebo zjistit, proč selekce Izh drží (cena
    mozku je v RM8 defaultu 0).
- **Dlouhý běh končí stází** (živý běh rendereru se všemi 20 opravami, seed
  566669, 2219 generací, n = 1; checkpoint
  `data/checkpoints/frozen_gen2219_seed566669.bin`).
  - Od generace ~1000 se nic nehýbe: úmrtí klesla z ~3000 na ~300–450 za
    generaci, populace je u stropu 3500, takže porody = úmrtí; průměrná
    energie 219 při prahu reprodukce 100. `hidden_n` 15,6 → 5,7,
    `w1_rank` 4,3, CPPN na stropu 64 uzlů / 256 spojů.
  - Krunýř z #17 dával s obranou vazeb imunitu (`shell_thickness`
    1,37 ± 0,12, 96 % buněk ve vazbě, drain na predační událost 0,41 proti
    2,66 v ADH sweepu před #17). Opraveno v #21.
  - Stárnutí ze S42 nezabíjelo: 25 nejstarších buněk (76–146 generací) mělo
    průměrnou energii 289 proti 219 v populaci a 40 buněk s nejnižší energií
    mělo medián věku 4,5 generace proti průměru 15. Proto #22.
  - Otevřené: jestli #21 a #22 stázi odstraní, ukáže až běh přes ~1000
    generací; sweep 5 × 100 ji nezachytí. Mozek se zmenšoval už při vysoké
    obměně (22,8 neuronu v gen 100 ve sweepech, 15,6 v gen 318), takže
    obměna sama poptávku po mozku nevytvoří. Medián 6 generací je odhad,
    ne změřená hodnota.
- **Mršiny vyráběly energii z ničeho** — vyřešeno v #26 (cena těla při
  porodu). Zbývá ověřit přes víc seedů a delší horizont: populace
  v jediném běhu mezi generacemi 24 a 40 pomalu rostla (750 → 1030), takže
  není vyloučeno, že ke stropu dojde později. Predace po opravě téměř
  zmizela (viz §2); jestli se vrátí jako skutečný lov, nebo zůstane
  okrajová, ukáže až delší běh.
- **Skrytá vrstva zatím potomky nepřináší, spíš ubírá** (nové, první
  měření #25). Buňky s vypnutou skrytou vrstvou (výstupy jen z biasů) mají
  ve třech nezávislých bězích o 13–30 % víc porodů na buňko-tik a o ~18 %
  nižší úmrtnost než buňky s celým mozkem. Platí pro mladé světy
  (do generace 54), jeden seed. Souhlasí se zápornou selekcí na `hidden_n`
  v Price rozkladu a s úbytkem neuronů v dlouhém běhu. Dokud je poměr ≥ 1,
  selekce mozek nezlepšuje; lézní test je měřidlo, podle kterého poznat,
  že nějaká změna prostředí poptávku po mozku vytvořila (poměr < 1).
- **Sezóny, rampa nedostatku a `food_crash` nemění přítok jídla** (nové).
  Všechny jdou přes `density_factor`, který škáluje jen cílovou zásobu;
  kvóta spawnu na něm nezávisí (#23 ji váže jen na `food_factor_mult`).
  Rampa S193 na 0,5 do generace 100 a sezónní cyklus ±15 % jsou tedy
  v běžném režimu bez účinku. Zapojit je znamená změnit výchozí dynamiku
  všech běhů (přítok by do generace 100 klesl na polovinu), proto je to
  ponecháno na rozhodnutí.

## 4. Backlog (neopraveno)

Střední:

- **E-4:** `bonds_formed` nepočítá vazby zděděné při dělení.

Drobné:

- **Energie a jídlo:**
  - B-5: odměna za predaci počítá čistou změnu energie.
  - B-6: jídlo s nulovou hodnotou se sní a dostane plnou odměnu.
  - B-7: biny obrany pokrývají jen polovinu rozsahu.
  - B-9: u32 akumulátor predace přeteče při multiplikátorech ≥ 10.
  - B-11: kužel hrotů pro sběr jídla není zapojený, přestože s ním S231 doc
    počítá.
  - B-12: odměnu za dozrálé jídlo dostane nejbližší buňka, ne ta, která ho
    zpracovávala.
- **Mozek a pole:**
  - C-4: mrtvé rekurentní sloupce jsou u vázaných buněk aktivní a GPU s CPU
    je při plasticitě zpracovávají různě.
  - C-6: silná inhibice (I < −215) rozpálí Izhikevichův neuron.
- **Genetika:** D-3: 17 % zakladatelů začíná pod `MIN_BODY_WIDTH`.
- **Metriky a skripty:**
  - E-5: `diversity_summary.py` nevidí vymření.
  - E-6: `price_summary.py` padá při t ≈ 0.
  - E-7: `w_norm_avg` zahrnuje i nepoužité sloupce.
  - E-9: `cppn_compat` je na jiné škále než práh speciace.
  - E-10: MCP `in_goal_frac` je uprostřed generace podhodnocené.

**Rozpor s `docs/`, ne chyba:** `Cppn::crossover` dědí nepárové geny od obou
rodičů, kdežto `docs/03-neuroevoluce.md:40` popisuje NEAT, kde je dědí jen
zdatnější rodič. Je to záměr a S219 s tím počítá.
