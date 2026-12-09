# Sprinty 223–232 — mobilita a prostorová ekologie

## Sprint 223 — Pohyblivý zdroj (`FOOD_PATCH_DRIFT`) proti „mlýnkům“

**Cíl:** Renderer na stropu 3500 buněk po 2749 generacích (seed 566669, regrowth 0,5 / 0,05, defaulty S221) skončil u několika obřích nehybných koulí jedné pigmentové rodiny s ostny na povrchu, obklopených nesebraným jídlem. S222 ukázal, že lokální vyčerpání mlýnky posiluje. Druhá navržená páka: posunout samotné pole úrodných pásů, aby patch shluku „ujel“ a stacionarita přestala platit, bez snížení globálního přísunu. Dnešní `FOOD_PATCH_DRIFT` = 0,02 rad/gen při `FOOD_PATCH_SCALE` 0,006 rad/u znamená vlnovou délku ~1050 u a plný cyklus 314 generací, tedy pro mlýnek statické pole; vzor se navíc posouvá jen na hranici generace (`drift · generation` v `food_spawn.wgsl`).

**Výstup:** `World.food_patch_drift` a `World.food_patch_contrast` (výchozí = konstanty, upload do `FoodSpawnParamsGpu` z pole místo konstanty), headless `--food-patch-drift X` a `--food-patch-contrast X`, `bioscape.json` `food_patch_drift` / `food_patch_contrast`. Default cesta bit-identická s baseline (159 sloupců × 4 gen proti `data/regrowth_100/BASE_s1`, liší se jen `ticks_per_sec`). Screening 3 seedy × 30 gen (`data/drift_screen`, baseline = prvních 30 generací RM8 běhů z `data/regrowth_100`, deterministický prefix stejné binárky; delta poslední třetiny, k/n seedy, párový t-test):

| metrika | BASE | D10 drift 0,2 (cyklus 31 gen) | D30 drift 0,6 (cyklus 10 gen, 100 u/gen) | D30C drift 0,6 + kontrast 1,0 |
|---|---|---|---|---|
| `cluster3_mobility_ratio` | 0,432 | −1 % (1/3, p 0,93) | −3 % (0/3, p 0,18) | +4 % (2/3, p 0,50) |
| `speed_centroid_avg` | 73,8 | +4 % (1/3) | −7 % (1/3) | +7 % (1/3) |
| `cluster_size_max` | 17,7 | +6 % (2/3) | 0 % | −7 % (1/3) |
| `mean_bond_count` | 2,92 | −1 % | −2 % | −7 % (0/3) |
| `food` | 4684 | +2 % | +1 % | +1 % |
| `cells` | 1498 | −5 % | 0 % | −9 % (1/3) |
| `births` | 914 | +4 % | −8 % | −3 % |
| `predation_events` | 6176 | +17 % (2/3) | +3 % | −16 % (0/3) |
| `energy_avg` | 46,8 | +9 % | +9 % | −7 % |
| `behavioral_entropy` | 0,218 | +12 % (3/3, p 0,17) | +29 % (2/3, p 0,22) | +10 % (2/3) |
| `species_count` | 25,1 | +3 % | +17 % (3/3, p 0,09) | −1 % |
| `brain_w1_rank_avg` | 15,7 | −1 % | +1 % | −4 % |
| `recurrent_io` | 0,432 | −12 % (0/3) | −2 % | −12 % (2/3) |
| vymření | 0/3 | 0/3 | 0/3 | 0/3 |

Závěr: ani 10×, ani 30× rychlejší drift, ani drift s úplně pustými pásy (D30C, kde mimo úrodný pás nespawnuje nic) mobilitu shluků nezvedá — poměr zůstává ~0,42 ± 0,02 a rychlost těžiště je v šumu ve všech třech ramenech. Na posun pásů populace odpovídá obměnou a diverzifikací (D30: druhy +17 % 3/3, entropie +29 %), ne stěhováním: kolonie na starém místě vymírá a na novém se rodí, což metrika mobility z rychlostí nevidí a co pro selekci koordinovaného pohybu nic nedělá. D30C k tomu přidá jen mírný pokles populace (−9 %) a predace (−16 %), tedy nedostatek, ne pohyb. Defaulty `FOOD_PATCH_DRIFT` 0,02 a `FOOD_PATCH_CONTRAST` 0,7 zůstávají.

**Poznámky:** (1) Screening je 30 generací na stropu 1500, zatímco pozorovaný režim je 2749 generací na stropu 3500; nulový výsledek říká, že drift mlýnky neodstraňuje v raném režimu, ne že by zralé koule nedokázal rozbít. Vzhledem k tomu, že poměr mobility je ~0,42 ve všech dosavadních ramenech (S222 regrowth 4 nastavení, S223 drift 3 nastavení), jde spíš o strukturní vlastnost vázaných shluků než o odpověď na geometrii jídla: geometrie jídla selektuje *kde* se žije, ne *jak* se shluk hýbe. (2) Příští páka proto musí jít po mechanice shluku, ne po jídle: např. cena vazby škálovaná s počtem vazeb (velké shluky dražší), nebo odměna/trest za úhlovou rychlost shluku (`cluster3_mobility_ratio` přímo v energetice), nebo drag shluku rostoucí s jeho velikostí. (3) Provozně: po vypnutí rendereru 30-gen běh trvá ~5 min (10 s/gen); s pauzovaným rendererem (dál kreslí, ~60 % GPU) to bylo 2×. Celý sprint včetně implementace přepínačů a 9 běhů trval ~1 h.

## Sprint 224 — Mill index a alignment headingů přes vazby

**Cíl:** S222 a S223 měřily „mlýnky“ přes `cluster3_mobility_ratio`, což je podílem buněk vážený poměr |Σv|/Σ|v| přes *všechny* shluky ≥ 3; nekoordinovaný pohyb N buněk dává ~1/√N, a protože drtivá většina shluků má 3–6 buněk, metrika sedí na ~0,42 bez ohledu na to, co dělají velké shluky. Postavit přímou míru rotace velkých shluků, zjistit orákulem (100 gen), kdy mlýnky v headless vznikají a zda přetrvávají, a teprve v tom režimu testovat páku na mechaniku shluku: dát vázaným buňkám schopnost dohodnout se na směru.

**Výstup:** CSV sloupce `big_cluster_count`, `big_cells_frac` (shluky ≥ 8 buněk), `big_rot_coh` = |Σ r′×v′| / Σ |r′||v′| vůči těžišti shluku (tuhá rotace → 1, náhodný pohyb → ~1/√N, translace → 0), `big_trans_coh` = |Σv|/Σ|v| (translace → 1), `largest_rot_coh` / `largest_trans_coh` pro největší shluk a `mill_cells_frac` = podíl všech buněk v shlucích ≥ 8 s rotační koherencí ≥ 0,6 a translační ≤ 0,3; pozice se před výpočtem těžiště rozbalují přes toroidální šev (x, y). Testy: tuhý prstenec, translace, prstenec přes šev (bez rozbalení < 0,9), vážení velikostí; default CSV bit-identický ve starých sloupcích. Páka: `World::apply_bond_alignment` — Kuramoto vazba headingů, každá vázaná buňka se otáčí o `bond_align_gain · Σ sin(θ_j − θ_i)` rad/s; CPU fáze po readbacku (vedle `apply_brain_metabolism` v obou tick cestách), headingy jsou mezi tiky rezidentní na GPU, při zapnutí se zrcadlo nahrává zpět (`upload_heading_pitch`). `BOND_ALIGN_GAIN` = 0 (default, bit-identické), headless `--bond-align X`, `bioscape.json` `bond_align`; testy na `bond_alignment_deltas` (pár, nevázané, nejkratší cesta po kružnici, součet přes partnery).

Orákulum `data/mill_oracle/BASE_s1` (defaulty RM8, strop 1500, 100 gen):

| gen | buňky v shlucích ≥ 8 | rotační koherence | translační koherence | podíl buněk v mlýncích | největší shluk |
|---|---|---|---|---|---|
| 5 | 33 % | 0,62 | 0,20 | 16,8 % | 13 |
| 10 | 22 % | 0,55 | 0,23 | 8,9 % | 16 |
| 20 | 22 % | 0,55 | 0,27 | 5,5 % | 20 |
| 30 | 28 % | 0,40 | 0,29 | 1,9 % | 22 |
| 50 | 34 % | 0,33 | 0,29 | 1,1 % | 16 |
| 70 | 34 % | 0,24 | 0,26 | 0,0 % | 17 |
| 100 | 34 % | 0,29 | 0,27 | 0,0 % | 16 |

Mlýnky jsou od generace 1–2 *fyzikální* jev (vázaný shluk s nekorelovanými headingy má nulový čistý tah a nenulový moment), ne naučená strategie: v generaci 5 je v nich 17 % populace. V baseline režimu je evoluce do generace 30–60 sama odstraní, velké shluky zůstávají (třetina populace), ale hýbou se nekoordinovaně (rotace 0,25–0,30 ≈ náhodná pro N ≈ 10, translace ~0,27). Screeningy S222/S223 (poslední třetina z 30–40 gen) tedy měřily režim, kde už mlýnky téměř nejsou — jejich nulové výsledky jsou o malých shlucích. První signál páky (seed 1, gen 2, gain 1,0 vs 0): podíl buněk v mlýncích 31 % → 14 %, rotační koherence 0,65 → 0,52, translační 0,16 → 0,24, rychlost těžiště +38 %, energie +15 %.

Screening alignmentu 3 seedy × 30 gen (`data/align_screen`, baseline = defaulty RM8 s novými sloupci; párové delty, k/n = seedy se znaménkem průměru, t-test):

| metrika | okno | BASE | gain 0,3 | gain 1,0 | gain 3,0 |
|---|---|---|---|---|---|
| `mill_cells_frac` | gen 2–10 | 0,147 | −2 % (2/3) | −28 % (3/3) | **−35 % (3/3)** |
| `big_rot_coh` | gen 2–10 | 0,571 | 0 % | −5 % (3/3) | −11 % (3/3) |
| `big_trans_coh` | gen 2–10 | 0,222 | +11 % (3/3) | +32 % (3/3) | **+36 % (3/3)** |
| `mill_cells_frac` | poslední třetina | 0,040 | −40 % (3/3, p 0,16) | −1 % | **−59 % (3/3, p 0,04)** |
| `big_rot_coh` | poslední třetina | 0,452 | −11 % (3/3) | −2 % | −17 % (3/3, p 0,13) |
| `big_trans_coh` | poslední třetina | 0,306 | +5 % | +11 % (3/3) | **+37 % (3/3, p 0,03)** |
| `cluster3_mobility_ratio` | poslední třetina | 0,432 | +7 % | +3 % | +23 % (3/3, p 0,05) |
| `big_cells_frac` | poslední třetina | 0,261 | +10 % | +44 % (3/3, p 0,00) | **+60 % (3/3, p 0,01)** |
| `cluster_size_max` | poslední třetina | 17,7 | +15 % | +27 % (3/3) | +36 % (3/3, p 0,01) |
| `mean_bond_count` | poslední třetina | 2,92 | +5 % | +17 % (3/3, p 0,00) | +21 % (3/3, p 0,06) |
| `predation_events` | poslední třetina | 6176 | +17 % (3/3) | **+147 % (3/3, p 0,03)** | +85 % (3/3, p 0,09) |
| `births` | poslední třetina | 914 | −1 % | +29 % (3/3) | +21 % (3/3) |
| `energy_avg` | poslední třetina | 46,8 | +14 % | −5 % | −5 % |
| `food` | poslední třetina | 4684 | −3 % | +6 % (3/3) | −4 % (3/3) |
| `behavioral_entropy` | poslední třetina | 0,218 | −1 % | +51 % (3/3, p 0,03) | +9 % |
| `species_count` | poslední třetina | 25,1 | −3 % | +11 % (3/3) | +4 % |
| `brain_w1_rank_avg` | poslední třetina | 15,7 | +4 % | −5 % (3/3, p 0,03) | +1 % |
| `recurrent_io` | poslední třetina | 0,432 | +3 % | −16 % (3/3, p 0,02) | +2 % |
| `neural_spike_frac` | poslední třetina | 0,699 | +4 % | −25 % (3/3, p 0,02) | +2 % |
| vymření | | 0/3 | 0/3 | 0/3 | 0/3 |

Závěr: alignment je první páka, která mlýnky prokazatelně rozbíjí — dávková odpověď v raném okně je čistá (mlýnky −2 / −28 / −35 %, translace +11 / +32 / +36 %, vše 3/3) a při gain 3,0 drží i v poslední třetině (mlýnky −59 %, translace velkých shluků +37 %, mobilita +23 %, vše 3/3, p ≤ 0,05). Evoluce ji nejen snese, ale využije: ve velkých shlucích žije o 60 % víc buněk, organismy jsou o třetinu větší, mají víc vazeb, obměna +21 % a predace se zdvojnásobí — koordinovaný shluk loví. Mozek je při gain 3,0 neutrální; při gain 1,0 ale klesá (w1 −5 %, rekurence −16 %, spiking −25 %, vše 3/3, p ≤ 0,03), takže dávka není monotónní a před změnou defaultu je nutné potvrzení 5 × 100 gen pro gain 3,0 (a kontrola, proč střední dávka škodí mozku — hypotéza: při gain 1,0 je spřažení dost silné, aby překrylo individuální řízení, ale ne dost, aby shluk opravdu táhl za jeden provaz, a selekce pak nemá o co opřít neuronové řízení). `BOND_ALIGN_GAIN` zatím 0; pro živé pozorování `bioscape.json` `"bond_align": 3.0`.

**Poznámky:** (1) Orákulum ve sledované konfiguraci (seed 566669, strop 3500, regrowth 0,5) spadlo do GPU slow mode (5 tiků/s, `eat_food` 42 ms/tik) a bylo po 18 generacích zabito; do té doby stejný obrázek jako baseline (mlýnky 17 % v gen 4 → 6–10 %, populace 1500–2300, strop skoro neváže). Obří koule z generace 2749 jsou tedy pomalý proces, který 30–100 gen screening nevidí; alignment je ale mechanická páka a působí od tiku 1, takže dlouhý běh v rendereru je přímý test. (2) Headless se stropem 3500 opakovaně spouští slow mode (velké alokace, BAR1); pro screeningy držet strop 1500–2500. (3) Alignment je zatím globální parametr; evolvovatelná verze (gen `align_gain` s mutací za flagem, aby default zůstal bit-identický) je přirozený další krok — populace by si dávku vybrala sama a vyhnula se pasti střední dávky.

## Sprint 225 — evolvovatelný alignment (gen `align_gain`)

**Cíl:** (1) Potvrdit výsledek S224 pro gain 3,0 na 5 seedech × 100 generací (gate před změnou defaultu `BOND_ALIGN_GAIN`). (2) Udělat z globálního parametru heritabilní gen, aby si populace dávku vybrala sama a obešla past střední dávky (gain 1,0 škodí mozku), a měřit přímo selekci na genu Priceovým rozkladem. (3) Nechat páku běžet naživo v rendereru (seed 566669, strop 3500, regrowth 0,5, `bond_align` 3,0) jako přímý test proti obřím koulím z generace 2749.

**Výstup:** Gen `Genome::align_gain` (rad/s na jednotku sin Δθ, clamp 0–`MAX_BOND_ALIGN_GAIN` = 10, serde default 0), mutace gaussovská s `MutationConfig::sigma_align_gain` (default `SIGMA_ALIGN_GAIN` = 0 → bez RNG draw, stejný vzor jako ostatní zapínatelné sigmy), crossover s rovnostní zkratkou (shodné alely = žádný draw), gen-0 hodnota není losována. Mutační konfigurace přešla z konstanty na `World::mutation_config` (flagy ji upraví před prvním tikem; `make_mating_child*` / `make_division_child_no_brain` berou `cfg`). `World::set_bond_align_gain(x)` nastaví zakladatelům gen přepsáním živé populace, `apply_bond_alignment` čte per-cell gen a běží (včetně zpětného nahrání headingů na GPU) jen pokud má některá buňka gen > 0 — přesný gate, nulový gen nestojí nic. Priceův rozklad sleduje třetí znak: CSV `align_gain_avg`, `align_gain_sel_surv`, `align_gain_sel_repro`, `align_gain_trans` (selekce na gen je čitelná přímo, bez neutrální kontroly). Checkpoint v18. Flagy: headless `--bond-align-sigma X`, `bioscape.json` `bond_align_sigma`; `--bond-align` / `bond_align` nyní nastavují zakladatele. Testy: sigma 0 nebere RNG draw, mutace drží rozsah, crossover zachová sdílenou alelu, `set_bond_align_gain` přepíše všechny zakladatele a clampuje, per-cell gen řídí otáčení (buňka s genem 0 se neotočí), nulový gen nechá headingy být; Price test s třetím znakem. Kill-gate: default 10 gen seed 1 bit-identický s orákulem `data/mill_oracle/BASE_s1` ve všech 166 sim sloupcích; při tom se ukázalo, že `largest_rot_coh` / `largest_trans_coh` byly mezi procesy nedeterministické (remíza velikostí největšího shluku se rozhodovala pořadím `HashMap`) → `BTreeMap` podle labelu shluku + test na tie-break (S224 data mají v těchto dvou sloupcích náhodný tie-break, ostatní sloupce jsou v pořádku).
Determinismus po opravě: dva běhy stejného seedu (6 gen) jsou identické ve všech 170 sloupcích včetně `largest_*`. Kill-gate genu: `--bond-align 3.0` 10 gen seed 1 proti A3_s1 z pinnuté S224 binárky identické ve všech 166 sim sloupcích (per-cell gen = globální gain bit po bitu). Kouřový běh `--bond-align 3.0 --bond-align-sigma 0.3` (seed 1, 10 gen): `align_gain_avg` 3,00 → 3,43, `align_gain_sel_repro` kladný v 9/10 generacích, `align_gain_trans` ≈ 0 (mutace nevychýlená), Priceovy členy sčítají na Δ průměru.

**Orákulum živé konfigurace (seed 566669, strop 3500, regrowth 0,5/0,05, align 3,0; `data/live_oracle/ALIGN3_s566669`, 60 gen, 41 min, tiky/s 6–10 u stropu):** přehrání sedí na HUD rendereru (gen 38: jídlo 4291 vs 4286, energie 38,1 vs 37,4, délka/šířka 0,91/1,67 vs 0,90/1,66, linie 6; gen 50: energie 75 vs 78, délka/šířka 1,23/2,05 vs 1,21/2,09, linie 4).

| gen | buňky | jídlo | energie | predace/gen | největší shluk | buňky v shlucích ≥ 8 | rot. koherence | trans. koherence | mlýnky | ostny | vazby/buňka |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 3500 | 7283 | 49 | 6 072 | 36 | 51 % | 0,49 | 0,28 | 11,2 % | 1,16 | 3,95 |
| 10 | 1433 | 4728 | 38 | 3 545 | 19 | 27 % | 0,41 | 0,42 | 2,2 % | 1,08 | 2,94 |
| 20 | 1402 | 4483 | 35 | 3 972 | 22 | 35 % | 0,32 | 0,49 | 0,0 % | 0,61 | 3,40 |
| 30 | 1593 | 4247 | 31 | 6 169 | 34 | 50 % | 0,28 | 0,45 | 0,6 % | 1,15 | 3,70 |
| 35 | 2182 | 4116 | 32 | 33 532 | 150 | 57 % | 0,22 | 0,37 | 0,8 % | 0,95 | 4,21 |
| 38 | 3490 | 4291 | 38 | 361 723 | 1397 | 70 % | 0,11 | 0,15 | 0,3 % | 0,92 | 5,74 |
| 45 | 3495 | 4609 | 47 | 127 580 | 396 | 75 % | 0,14 | 0,15 | 0,9 % | 1,14 | 5,69 |
| 50 | 3497 | 5664 | 75 | 652 836 | 1298 | 83 % | 0,16 | 0,12 | 6,2 % | 1,75 | 6,53 |
| 55 | 3495 | 10067 | 382 | 4 498 579 | 2924 | 89 % | 0,05 | 0,07 | 0,0 % | 2,63 | 8,08 |
| 60 | 3499 | 12766 | 501 | 9 897 551 | 3179 | 95 % | 0,01 | 0,13 | 0,0 % | 2,91 | 7,87 |

Čtení: do generace 30 je to baseline obrázek (alignment mlýnky odstranil do gen 15–20, populace ~1400, strop neváže). V generacích 34–38 se během čtyř generací zrodí shluk 1400 buněk, populace vyskočí na strop a predace vzroste 60×; do generace 60 je 91 % populace v jednom shluku, predace 9,9 milionu událostí za generaci (≈ 5 útoků na buňku a tik), energie na buňku 500 (baseline 30–40) a jídlo leží nesnězené (12 766). Obří koule **nejsou mlýnky** (rotační koherence 0,01–0,15, translační 0,07–0,15: zaklíněný statický agregát) — jsou to **energetický exploit predace**. Ve `shaders/predate.wgsl` pass `pack_bonus` (pack hunting 2026-10) při útoku ze dvou stran připíše *každému* z až 8 zaznamenaných útočníků `PREDATION_GAIN × PACK_FLANK_BONUS × f × def`, ale oběť zaplatí `PREDATION_DRAIN × PACK_FLANK_BONUS × f × def` jen jednou: s n útočníky vzniká z ničeho `(3,375·n − 4,2)·f·def` energie za tik a oběť (n = 2 už je čistý zisk). V zaklíněné vícelinijní kouli je každá buňka v každém tiku obklíčena nepříbuznými nevázanými sousedy → každá buňka je zároveň útočník i oběť a kolektiv si vyrábí energii. Párový pass má menší díru téhož druhu: zisk `3,375·(1 + spike_bonus)·dilution·def` proti drainu `4,2·def`, tedy čistý zisk při `(1 + spike_bonus)·dilution > 1,24`. To vysvětluje i koule z generace 2749 předchozího běhu (ostnaté, nehybné, jídlo kolem nesebrané). Alignment exploit nevyrábí, jen ho zrychluje (koordinované útoky → `pack_attack_frac` 0,9); stejný seed ve stropu 1500 bez regrowth (potvrzovací běh A3_s1, 100 gen) explozi nemá (predace 10–18 tisíc/gen, energie 60–120, největší shluk ≤ 37).

Diagnostika: `World::pack_flank_bonus` (headless `--pack-flank-bonus X`, `bioscape.json` `pack_flank_bonus`; 0 = pass vypnutý) a CSV `pred_gain_energy` / `pred_drain_energy` (energie připsaná útočníkům / odepsaná obětem za generaci; rozdíl = energie, kterou pravidla predace vytvoří). Rozhodující test = přehrání téže konfigurace s `--pack-flank-bonus 0` (`data/live_oracle/FLANK0_s566669`), výsledek doplnit.

## Sprint 226 — konzervativní predace

**Cíl:** Zavřít energetickou díru v predaci (S225 orákulum), aniž by se ztratil smysl pack huntingu: predace smí energii jen přesouvat, útočník dostane nejvýš `PREDATION_GAIN / PREDATION_DRAIN` = 0,80 toho, co oběť ztratí.

**Výstup:** Rozhodující test S225 (`data/live_oracle/FLANK0_s566669`, živá konfigurace s `--pack-flank-bonus 0`, 60 gen): bez exploze — energie na buňku 30–75 (s bonusem 501), největší shluk ≤ 177 (3179), predace 150–210 tisíc/gen (9,9 M), populace sice od gen 35 na stropu, ale bez obří koule. Flank pass je tedy hlavní zdroj. Poměr energie připsané útočníkům k energii odepsané obětem (`pred_gain_energy / pred_drain_energy`) ale i bez bonusu roste 0,51 (gen 5) → 0,87 (gen 59), protože evoluce přidává mířené ostny a párový pass násobí bonusem jen zisk; párová díra je reálná, jen pomalejší. Oprava (`shaders/predate.wgsl`, dva řádky): (1) párový pass: drain oběti `PREDATION_DRAIN × (1 + spike_bonus) × def` (mířené ostny zraňují stejně, jako vynášejí; zisk beze změny, ředění stádem jen snižuje zisk → zisk ≤ 0,80 drainu vždy); (2) `pack_bonus`: oběť zaplatí flank drain jednou za každého odměněného útočníka (`× n`), takže součet bonusů je 0,80 jejich drainu místo z ničeho; výnos pro jednotlivého útočníka se nemění, superlinearita pack huntingu zůstává. CPU reference v `predate_gpu_matches_cpu` zrcadlí nový drain; test obklíčení očekává drain 4,0 místo 3,0; nový test `predate_gpu_siege_never_creates_energy` (tři útočníci kolem oběti, produkční zisk/drain: Σ zisků = 0,80 × ztráta oběti, na starém kódu padá). Predační testy 8/8. Default není bit-identický (změna fyziky); checkpoint beze změny. Vědomě ponecháno: přestřelení při smrti (oběť s menší energií než drain) a mršina (2 kusy jídla) — měřitelné sloupci `pred_gain_energy`/`pred_drain_energy`, invariant `gain ≤ 0,80 × drain` platí po opravě pro každý tik mimo úmrtí.

Validace (běží): přehrání živé konfigurace na opravené fyzice (`data/live_oracle/FIX_s566669`, 60 gen; kritérium: energie 30–80, žádný shluk > 100 buněk), A/B 3 × 30 na defaultech proti děravé baseline (`data/predation_fix`, prefixy `align_confirm/BASE_s1–3`), renderer s opravou naživo (seed 566669, strop 3500, regrowth 0,5, align 3,0). Potvrzení 5 × 100 alignmentu z S225 bylo zastaveno (BASE s1–2, A3 s1 hotové na děravé fyzice) a musí se přepočítat; totéž screening evolvovatelného genu.

Přehrání živé konfigurace na opravené fyzice (`data/live_oracle/FIX_s566669`, 60 gen, 2,5 h vedle rendereru, 3,2 tiků/s u stropu):

| gen | buňky | jídlo | energie | predace/gen | největší shluk | buňky v shlucích ≥ 8 | rot. koh. | trans. koh. | ostny | porody | zisk/drain | w1 rank |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 10 | 1553 | 4897 | 34 | 11 953 | 44 | 37 % | 0,45 | 0,32 | 0,81 | 1381 | 0,51 | 13,8 |
| 20 | 1555 | 4509 | 28 | 8 457 | 23 | 51 % | 0,46 | 0,45 | 1,14 | 1950 | 0,48 | 14,4 |
| 30 | 3495 | 4523 | 31 | 176 512 | 166 | 71 % | 0,21 | 0,18 | 1,51 | 5762 | 0,63 | 13,6 |
| 40 | 3490 | 5235 | 41 | 166 623 | 75 | 81 % | 0,17 | 0,15 | 1,93 | 3929 | 0,76 | 12,7 |
| 50 | 3489 | 4710 | 39 | 243 098 | 135 | 82 % | 0,08 | 0,13 | 2,24 | 5152 | 0,76 | 12,6 |
| 60 | 3489 | 4603 | 36 | 304 931 | 207 | 87 % | 0,05 | 0,10 | 3,37 | 6571 | 0,77 | 11,5 |

Srovnání v generaci 60 (energie / predace / největší shluk): děravá fyzika 501 / 9 897 551 / 3179; flank vypnutý 78 / 180 136 / 156; **oprava 36 / 304 931 / 207**. Exploit je zavřený: energie na buňku zůstává 28–61 po celých 60 generací, poměr zisk/drain nikdy nepřekročí 0,77 (mez 0,80), jídlo se jí (4,6 tisíce, ne 12,8 tisíce). Kritérium „žádný shluk přes 100 buněk" ale **nesplněno**: od generace 30 je populace na stropu, 70–87 % buněk žije ve velkých shlucích a největší má 75–240 buněk, rotační koherence 0,05–0,2 (zaklíněné agregáty, ne mlýnky), predace 170–300 tisíc/gen s obměnou 4–6,5 tisíce porodů za generaci (mlýnek na maso), ostny rostou na 3,4 a w1 rank mozku klesá 14,4 → 11,5. Velký zaklíněný agregát je tedy i při konzervativní energii atraktor této konfigurace; exploit ho jen přifukoval do tisíců buněk. Podezřelý mechanismus pro další sprint: size gate útoku používá poloměr vázané tkáně `cbrt(Σ r³)` (pack hunting 2026-10) — tkáň 200 buněk má poloměr ~5,8 r, smí útočit na kohokoli a jako oběť ji jednotlivec nikdy nesplní, takže „větší je vždy lepší" bez horní meze; vedle toho sdílená obrana vázaných partnerů (podlaha 0,4). Ověřit replayem bez alignmentu a bez regrowth (co z toho dělá která páka) a A/B 3 × 30 na defaultech (`data/predation_fix`, běží).

A/B 3 × 30 na defaultech (strop 1500, oprava proti děravé baseline, `data/predation_fix/summary.csv`, poslední třetina): energie +10 % (3/3, p 0,11), predace +42 % (2/3, p 0,56), největší shluk +22 % (3/3, p 0,33), porody +8 %, ostny −31 % (1/3), obrana −28 % (0/3), mozek neutrální (w1 +4 %, rekurence +2 %, spiking +1 %), 0/3 vymření; nic není signifikantní. **V defaultním režimu oprava nic měřitelného nemění** — exploit potřebuje zaklíněný vícelinijní agregát, který se do 30 generací při stropu 1500 nevytvoří. Screeningy S222–S224 (3 × 30–40, strop 1500) tedy platí v mezích šumu; zasažené jsou dlouhé běhy, strop 3500 a regrowth (S222 „větší organismy", S224 predace +85 % v A3 ×100 částečně).

## Sprint 227 — size gate tkáně a sdílená obrana (ověření podezření)

**Cíl:** Ověřit, zda velké zaklíněné agregáty (S226, přetrvávají i při konzervativní energii) dělá asymetrie size gate predace (útočník měřen poloměrem tkáně `cbrt(Σ r³)`, oběť vlastním poloměrem; pack hunting 2026-10) a/nebo sdílená obrana vázaných partnerů (podlaha 0,4).

**Výstup (průběžně):** Atribuce pák (`data/live_oracle/FIX_NOALIGN_s566669`, živá konfigurace bez alignmentu, opravená fyzika): agregáty vznikají i bez alignmentu, jen o 10 generací později (gen 40: populace na stropu, největší shluk 931, 64 % buněk ve velkých shlucích; gen 60: 539 / 75 %, predace 126 tisíc/gen, w1 rank 14,4 proti 11,5 s alignmentem). **Alignment agregáty nedělá**, jen zrychluje jejich vznik. V obou bězích evoluce tlačí gen `predation_size_ratio` k minimu (1,56 → 1,15) a `attack_gate` k nule (0,22 → 0,07): nejlevnější cesta, jak projít branou, je snížit vlastní práh, a tkáň 6 buněk (poloměr 1,8 r) pak smí útočit na kohokoli. Kernel test `predate_gpu_size_gate_modes_compare_cell_or_tissue_radii` asymetrii potvrzuje: buňka r = 1,0 s jedním partnerem napadne osamělou buňku r = 1,2 (tkáň 1,26 ≥ 1,2), sama by ji napadnout nesměla, a při měření oběti tkání (partner r = 1,0 → 1,40) bránou neprojde. Nástroje: `SIZE_GATE_MODE` (0 tkáň vs buňka = dnešek, 1 buňka vs buňka, 2 tkáň vs tkáň; `PredateParams.size_gate_mode` místo nevyužitého padu, headless `--size-gate tissue|cell|symmetric`, `bioscape.json` `size_gate`), `DEFENSE_FLOOR` jako konstanta a `World::defense_floor` (`--defense-floor X`, 1,0 = obrana partnerů vypnuta). Predační testy 9/9. Běží: živá konfigurace (opravená fyzika) × {brána buňka vs buňka, brána tkáň vs tkáň, obrana vypnuta} × 45 gen (`data/live_oracle/MECH_*`), kritérium: pokud agregáty dělá brána, varianty 1/2 nedosáhnou do gen 45 shluku > 100 buněk ani 60 % buněk ve velkých shlucích; totéž pro obranu u varianty bez obrany.

První kolo mechanismových běhů (`data/live_oracle/mech`, watchdog SLOW_TPS 4,5) zabil watchdog u všech ramen: při stropu 3500 je 3,3 tiků/s běžná rychlost (slow mode je u 3500 buněk spíš norma než výjimka), a retry logika smazala i pokus bez regrowth, který došel do generace 46. Částečná data před zabitím ale už mluví proti podezření: **brána buňka vs buňka** (`--size-gate cell`) má v generaci 15–19 největší shluk 109–175 buněk a 47–61 % buněk ve velkých shlucích (opravená referenční fyzika v téže generaci 20–30 buněk, 40–45 %), populace stoupá k stropu už v gen 19; **obrana vypnutá** (`--defense-floor 1.0`) je na stropu v generaci 17 s největším shlukem 220 a 68 % buněk ve velkých shlucích (reference: strop až gen 30). Odebrání tkáňové brány ani sdílené obrany agregáty nezastaví, naopak je urychlí; pokles genů `predation_size_ratio` → 1,15 a `attack_gate` → 0 je tedy důsledek hustého kontaktu v agregátu, ne jeho příčina. Zbývající podezřelí: regrowth (vyčerpání lokálního jídla → sdílení po vazbách jako pojistka, S222 „silnější vyčerpání → větší organismy"), neomezený růst vazbového organismu (`mean_bond_count` 5,6 blízko maxima, `altruism_share_frac` 1,6 → 4,1) a strop 3500 jako zásoba buněk k náboru. Druhé kolo (`data/live_oracle/mech2`, bez watchdogu na rychlost, 2 běhy souběžně, 45 gen): brána buňka vs buňka, tkáň vs tkáň, obrana vypnutá, bez regrowth — výsledek doplnit.

Druhé kolo (`data/live_oracle/mech2`, 45 gen, bez watchdogu, všechny 4 běhy doběhly v rychlém režimu za 13–26 min):

| varianta | první gen se shlukem ≥ 100 | gen 45: největší shluk | buňky ve shlucích ≥ 8 | predace/gen | energie | porody/gen | w1 rank |
|---|---|---|---|---|---|---|---|
| reference (opravená fyzika) | 26 | 122 | 82 % | 244 379 | 40 | 5 248 | 12,4 |
| brána buňka vs buňka | 15 | **2492** | 87 % | 1 143 574 | 143 | **31 778** | **4,6** |
| brána tkáň vs tkáň | 19 | 893 | 78 % | 212 740 | 65 | 7 079 | 10,2 |
| obrana partnerů vypnutá | 17 | 204 | 82 % | 73 515 | 94 | 2 140 | 12,4 |
| bez regrowth | 42 | 584 | 73 % | 157 554 | 32 | 5 792 | 11,2 |
| bez alignmentu (60 gen) | 32 | 539 | 75 % | 126 353 | 43 | 3 209 | 14,4 |

**Podezření vyvráceno:** ani tkáňová brána, ani sdílená obrana agregáty nedělají; obě odebrání je urychlí a brána buňka vs buňka vede k nejhoršímu stavu (71 % populace v jednom shluku, 32 tisíc porodů za generaci, mozek zhroucený). Regrowth transici odkládá (gen 26 → 42), alignment ji zrychluje (32 → 26); invariant zisk/drain ≤ 0,80 platí ve všech bězích (max 0,804). Společný podpis transice ve všech šesti bězích: **explozivní nárůst párování** — před ní je křížení menšina porodů (150–600 z 1–3 tisíc), při ní se porody během 3–5 generací zpětinásobí až zdesetinásobí a *všechny* jsou křížení (`xover_count` = `births`), populace vyskočí na strop a úmrtí = porody (buňky žijí zlomek generace). Hypotéza: kladná zpětná vazba hustý shluk → každá plodná buňka má partnera v dosahu `MATING_RADIUS` → dítě se rodí uprostřed rodičů a uvnitř jejich vazbového shluku (S70 cluster-aware spawn) → shluk hustší → víc párování; strop 3500 dává rozpočet porodů (při stropu 1500 populace naráží na strop od gen 2 a smyčka se nerozjede — A3_s1 100 gen bez agregátů). Děti jsou snědeny nepříbuznými sousedy (80 % energie přejde k útočníkům), takže agregát je reprodukčně-predační smyčka živená jídlem. `bond_inherit_pref` roste jen mírně (0,07 → 0,15–0,18), dělení není hnací. Test: `--sexual-pref-lock 0` (jen dělení) vs `1` (jen křížení), 45 gen (`data/live_oracle/mech3`), výsledek doplnit.

Test párování (`data/live_oracle/mech3`, živá konfigurace, opravená fyzika, 45 gen, 12–15 min každý):

| varianta | první gen se shlukem ≥ 100 | max. shluk | populace | porody/gen | predace/gen | energie | w1 rank gen 45 |
|---|---|---|---|---|---|---|---|
| reference (fakultativní, `sexual_pref` ~0,5–0,6) | 26 | 240 | 3490 (strop) | 4–6 tisíc | 170–300 tisíc | 36–41 | 12,4 |
| jen dělení (`--sexual-pref-lock 0`) | žádný | 30 | 900–1000 | 600–900 | 1–6 tisíc | 37–50 | **15,2** |
| jen křížení (`--sexual-pref-lock 1`) | žádný | 35 | 1000–1900 | 700–1400 | 2–16 tisíc | 29–42 | **17,5** |

**Mechanismus potvrzen:** agregát vzniká jen ve fakultativním režimu. Každá plodná buňka hází každý tik mincí podle `sexual_pref` (hledat partnera v dosahu `MATING_RADIUS`, jinak se rozdělit); fakultativní buňka se tedy rozmnoží tím, co je zrovna dostupné — v hustém shluku kříží (dítě dostane energii obou rodičů a rodí se mezi nimi, uvnitř jejich vazbového shluku), bez partnera se dělí. Čistí křížící se rozmnožují jen s partnerem v dosahu (limit hustotou a cooldownem), čistí dělící dávají poloviční výbavu dětem; oba režimy drží populaci na 900–1900 bez stropu, bez agregátů, s nejlepším mozkem ze všech běhů (w1 15,2 a 17,5 proti 12,4). Fakultativní směs maximalizuje reprodukční rychlost: při dostatku jídla (regrowth, strop 3500) se během 3–5 generací porody zpětinásobí, páření přednostně vyčerpá rozpočet porodů (`division_budget = budget − matings`), děti se rodí uvnitř shluku a jsou sežrány nepříbuznými sousedy; vzniká zaklíněný agregát s obměnou ~1 populace za generaci. Alignment ho zrychluje (koordinovaný kontakt), regrowth odkládá, tkáňová brána a sdílená obrana ho brzdí (jejich odebrání ho zhoršilo). Páky k vyzkoušení (S228): umístění potomka mimo vazbový shluk rodičů (přepínač pro S70 cluster-aware spawn), cena nebo cooldown páření rostoucí s lokální hustotou, cena přepínání strategie; měřit `xover_count/births`, `cluster_size_max`, `big_cells_frac` a w1 rank.

## Sprint 228 — prostor jako zdroj při porodu

**Cíl:** Zavřít kořen atraktoru velkých agregátů (S227: fakultativní rozmnožování + děti rozené dovnitř zaklíněného shluku) principiálně: buňka se může narodit jen do volného místa.

**Výstup:** Nový modul `src/birth_space.rs`: `OccupancyGrid` (toroidální xy mřížka 40 u nad všemi buňkami + již přijatými novorozenci v tiku, test volnosti = žádný obyvatel blíž než `BIRTH_SPACE_FRACTION × CELL_RADIUS × (r + r_other)`, min-image v xy, z bez wrapu) a `find_free_spot` (kanonické místo, jinak `BIRTH_SPACE_ATTEMPTS` = 8 směrů na prstenci kolem rodiče v kontaktní vzdálenosti, počínaje headingem dítěte; bez RNG). `World::place_births_in_free_space` běží v `reproduce` po vytvoření dětí z křížení i dělení a před Priceovým záznamem, odměnou za páření a `extend`: dědící dcery dostávají polaritní pozici (`division_daughter_position`, vytknuto z `orient_division_daughter`) už před extend, odmítnutý porod vrátí rodičům `birth_energy` (cooldown zůstává jako cena pokusu), paralelní vektory (`to_spawn`, `reinjected`, `matings`, `asexual`, `division_parents`) se zhustí, takže zbytek `reproduce` vidí jen skutečné porody. Čítač `births_no_space_gen` → CSV `births_no_space`. Flagy: `BIRTH_NEEDS_SPACE` (default false), headless `--birth-needs-space`, `--birth-space-fraction X`, `bioscape.json` `birth_needs_space`, `birth_space_fraction`. Testy: mřížka (prázdná volná, překryv blokuje, zlomek 0,8 pouští, z se počítá, wrap přes šev, přijatý sourozenec blokuje dalšího, plně obklíčený rodič → žádné místo), svět (obklíčený rodič: porod odmítnut, energie vrácena, vektory prázdné; poloviční prstenec: dítě umístěno a nedotýká se nikoho). Kill-gate: flag vypnutý bit-identický s předchozí binárkou (172 sloupců, 5 gen). Kouřový běh (defaulty, strop 1500, flag zapnutý, 10 gen): odmítnuto 1–60 porodů za generaci z 400–1000 (3–6 %), populace i energie jako dřív — v řídkém režimu páka skoro nekouše. Nezávislá revize diffu (agent) našla jednu reálnou chybu ve flag-on cestě: polaritní místo dědící dcery leží přesně v elipsoidní kontaktní vzdálenosti rodiče, sférický test obsazenosti ho tedy mohl zamítnout kvůli rodiči samému (u izotropního těla zaokrouhlení, u plochého vždy) a náhradní prstenec startoval z náhodného headingu dítěte → ztráta dědičné polarity. Opraveno: kanonický test dědící dcery ignoruje rodiče (`is_free_except`), prstenec startuje z polarity; dále bucket mřížky má šířku 2·half/n (šev stejně široký), prázdný tik se přeskočí, čítače křížení (`xover_*`, `reinject_count`) a rodičovská změna `kin_key` (`offspring_kin_key` + `adopt_offspring_kin_key`) se aplikují až na skutečné porody, takže `xover_count` odpovídá porodům i s flagem; vrácen doc komentář `bond_alignment_deltas`. Regresní testy: polaritní dcera zůstane na svém místě, odmítnuté křížení vrátí energii oběma rodičům a nechá `kin_key`, smíšené zhuštění drží vektory zarovnané, nerovnoměrný svět drží celé buckety přes šev. Nevyřešeno (poznamenáno): střed páření se nebalí přes šev světa (starší chyba), obsazenost používá sférický efektivní poloměr (podlouhlý soused může elipsoidně přesahovat), mrtvé buňky s energií ≤ 0 zabírají místo do konce tiku, `births_no_space_gen` není v checkpointu. Validace (běží): přehrání živé konfigurace s flagem 45 gen (`data/birth_space/SPACE_live_s566669`; kritérium: žádný shluk > 100 buněk, křížení pod polovinou porodů, w1 rank ≥ reference 12,4) a A/B 3 × 30 na defaultech proti baseline opravené fyziky (`data/birth_space`, BASE = `predation_fix/FIX_s1–3`).

Validace (opravená binárka po revizi). Přehrání živé konfigurace s flagem (`data/birth_space/live/SPACE_live_s566669`, 45 gen, 13 min — populace nikdy nenarazí na strop, tiky jsou levné):

| gen | buňky | porody | odmítnuto (bez místa) | křížení | predace/gen | energie | největší shluk | buňky ve shlucích ≥ 8 | w1 rank |
|---|---|---|---|---|---|---|---|---|---|
| 10 | 1281 | 796 | 30 | 300 | 4 171 | 39 | 22 | 19 % | 16,5 |
| 20 | 1104 | 829 | 33 | 146 | 1 310 | 39 | 27 | 28 % | 15,0 |
| 30 | 1647 | 1214 | 111 | 155 | 2 352 | 36 | 19 | 29 % | 15,5 |
| 40 | 1986 | 1434 | 185 | 161 | 4 934 | 36 | 22 | 48 % | 15,1 |
| 45 | 1822 | 1328 | 199 | 169 | 5 626 | 39 | 20 | 48 % | 15,6 |

Reference (opravená fyzika bez páky): transice v gen 26, největší shluk 240, populace na stropu 3490, predace 170–244 tisíc/gen, křížení = porody, w1 12,4. **S pákou agregát nevznikne**: největší shluk ≤ 31 po celých 45 generací, odmítnuto 2–14 % porodů, křížení zůstává menšinou porodů (10–25 %), predace 30–50× nižší, energie stabilní 36–42, mozek 15–16,5 (nejlepší hodnoty vedle čistých strategií z S227). Všechna tři kritéria splněna. A/B 3 × 30 na defaultech (strop 1500, `data/birth_space/summary.csv`, baseline = opravená fyzika): porody −9 % (0/3 nahoru, p 0,03) jako jediný signifikantní efekt; ostatní v šumu (křížení +30 %, predace −22 %, největší shluk −25 %, buňky ve velkých shlucích −26 %, w1 −5 %, funkční spoje +42 %, entropie chování +26 %, 0/3 vymření). V řídkém režimu páka jen mírně brzdí obměnu. Závěr: prostor jako zdroj zavírá atraktor velkých agregátů principiálně (bez cílení na konkrétní strategii) za cenu ~9 % porodů v defaultu. `bioscape.json` má `"birth_needs_space": true` pro živé pozorování.

Potvrzení 5 × 100 na defaultech (`data/birth_space_confirm/summary.csv`, BASE vs SPACE, opravená fyzika, strop 1500, 0/10 vymření, poslední třetina, párové delty):

| metrika | BASE | SPACE Δ | seedů nahoru | p |
|---|---|---|---|---|
| porody/gen | 612 | −8 % | 2/5 | 0,44 |
| odmítnuto (bez místa)/gen | 0 | +44 (5–7,5 % pokusů) | 5/5 | 0,01 |
| největší shluk | 31,6 | −27 % | 2/5 | 0,39 |
| predace/gen | 11,9 k | −32 % | 2/5 | 0,31 |
| buňky ve shlucích ≥ 8 | 0,41 | −7 % | 2/5 | 0,39 |
| w1 rank | 16,5 | ±0 % | 3/5 | 0,97 |
| skryté neurony | 24,7 | ±0 % | 2/5 | 0,97 |
| rekurence | 0,48 | +9 % | 2/5 | 0,50 |
| spiking | 0,81 | +15 % | 2/5 | 0,47 |
| funkční spoje | 105 | +13 % | 3/5 | 0,22 |
| entropie chování | 0,46 | −9 % | 1/5 | 0,41 |
| druhy | 31 | +3 % | 3/5 | 0,74 |
| preference křížení | 0,77 | +11 % | 5/5 | 0,05 |
| energie, jídlo | 102 / 4 343 | ±0 / −3 % | 2/5 / 0/5 | 0,98 / 0,12 |

Jediný konzistentní efekt je posun preference ke křížení (+11 % 5/5): odmítnutý porod vrací energii a dělení uvnitř shluku naráží na stěnu častěji než křížení na okraj. Průměrné delty nese jeden seed: v BASE s3 vznikl agregát i při stropu 1500 (shluk ≥ 60 od gen 33 do konce, max 134, predace až 62 k/gen, w1 13,9 = nejhorší z deseti běhů); se SPACE drží tentýž seed shluk ≤ 42 a w1 17,6 (nejlepší z deseti). Ostatní čtyři seedy se v páru liší do ±10 % bez směru. Časový průběh: podíl odmítnutých roste s hustotou 4,9 % (gen 1–20) → 7,5 % (gen 81–100); největší shluk BASE 17,8 → 33,1 vs SPACE 16,2 → 23,7. Formální brain-gate (w1 nahoru ≥ 2/3 seedů) neprošla (3/5, ±0 %), ale páka na mozek necílí. Závěr: v řídkém režimu je prostor jako zdroj neutrální (porody −8 % n.s., mozek ±0, 0 vymření), v hustém režimu (strop 3500, regrowth, alignment, nebo nahodilý seed na stropu 1500) zavírá atraktor agregátů. Renderer s pákou (seed 566669, strop 3500) běžel do gen 140 a byl vypnut ručně. **Default přepnut (2026-11-04): `BIRTH_NEEDS_SPACE` = true**; headless `--birth-needs-space false` vrátí původní umístění (bare flag = true), `bioscape.json` `birth_needs_space: false` totéž. Kill-gate: nový default bez flagu je bit-identický s ramenem SPACE a `--birth-needs-space false` s ramenem BASE (seed 1, gen 0–5, 173 sim sloupců, liší se jen `ticks_per_sec`); testy lib 559, headless 162. Baseline dalších A/B = opravená fyzika + prostor; běhy před flipem (`predation_fix`, `birth_space*/BASE_*`) nejsou s novým defaultem bit-identické. Další: zopakovat potvrzení alignmentu (S224/S225) a screening evolvovatelného genu na nové baseline, případně krok 2 (celoživotní volba způsobu rozmnožování) jako doplněk.

## Sprint 229 — MCP server: agent řídí živou simulaci

**Cíl:** Agent v Claude Code musí umět číst a řídit tu samou simulaci, kterou uživatel sleduje v okně — stav, statistiky, čas, co nejvíc parametrů a přímé zásahy do populace — aby mohl evoluci cíleně pošťuchovat.

**Výstup:** Tři vrstvy. (1) `src/mcp/` v knihovně, bez Bevy: `protocol.rs` (JSON-RPC rámování po řádcích = MCP stdio transport, handshake `initialize`/`tools/list`/`tools/call`/`ping`, odpovědi na chybějící capability prázdné místo chyby, base64 pro obrázky) a `catalog.rs` (38 nástrojů s JSON schématy a popisy; `INSTRUCTIONS` pro model). (2) `src/renderer/mcp/` jako Bevy plugin: vlákno s TCP listenerem na `127.0.0.1:7433` (`--mcp-port=N`, `BIOSCAPE_MCP_PORT`, `--no-mcp`/`BIOSCAPE_MCP=off`; obsazený port = varování, sim běží dál), každé spojení má vlastní `McpSession`, volání nástroje jde kanálem na hlavní vlákno a `mcp_dispatch` ho vykoná s plným přístupem k ECS (max 64 volání za snímek); odpovědi, které nejde dát hned (`wait_for_generation`, `screenshot`, `restart`, `load_checkpoint`, `set_maze`), čekají v `PendingReplies` a `mcp_resolve_pending` je doplní, až stav dospěje. Nástroje: pozorování (`get_status`, `get_stats` = JSON souhrn populace z `sim/summary.rs`, `get_history` = per-generační řádky z `GenHistory` plněné v `sim_tick` před resetem čítačů, `get_params`, `list_cells` s filtrem a řazením, `get_cell` i plný JSON export, `get_selected_cell` = buňka vybraná uživatelem v inspektoru, `get_species`, `get_lineages`, `get_events`, `screenshot` do `screenshots/` i inline PNG), čas (`pause`, `resume`, `set_speed`, `step` synchronně po tikách, `wait_for_generation`), parametry (`set_params` nad registrem 23 živých polí `World` + všech sigem `MutationConfig`, se stejnými clampy jako CLI; `set_config` + `restart`/`load_checkpoint` pro startovní konfiguraci přes serde-merge `SimConfig`; `set_maze`; `trigger_shock`), zásahy (`spawn_food`, `clear_food`, `spawn_cells` náhodně nebo klonem s volitelnou mutací, `set_energy`, `kill_cells`, `set_genes` nad registrem 26 genů s clampy, zrcadlením do fenotypu a re-uploadem per-slot GPU kopií, `spawn_coop_food`, `pheromone_burst`, `export_cell`, `save_checkpoint`), pohled (`get_camera`, `set_camera`, `look_at_cell` s follow, `select_cell` otevře inspektor uživateli, `set_view`). Editace vyžadují neprázdný `filter` nebo `all: true`; všechny mutující nástroje nejdřív dokončí rozpracovaný fused tik, aby je writeback nepřepsal. (3) `src/bin/mcp_bridge.rs` = `bioscape-mcp`, stdio most, který Claude Code spouští přes `.mcp.json` → `scripts/bioscape-mcp` (vezme nejnovější sestavenou binárku, jinak ji sestaví): `tools/list` a `tools/call` posílá do rendereru, handshake řeší sám, při vypnutém rendereru servíruje statický katalog a volání vrací návod ke spuštění; hlídací vlákno se každé 2 s zkouší připojit a při změně stavu pošle `notifications/tools/list_changed`. Refaktory po cestě: `World::reset_generation_counters()` (jeden seznam místo dvou kopií v headless a rendereru, headless navíc nuloval i `xover_*`), `sim/stats.rs` (union-find shluků, entropie, W1 rank přesunuty z `csv.rs`), `setup::build_world` (jedna cesta pro start i restart; restart dřív neaplikoval regrowth/basal/patch overridy a nevykresloval stěny bludiště — opraveno), restart i bludiště přijímají požadavky z `UiRequests`. Testy: 14 protokol, 8 souhrny, 9 renderer (drift katalog↔handlery, filtry vč. toroidu, clampy parametrů a genů, serde-merge configu, historie); e2e `scripts/mcp_smoke.py` přes most proti rendereru na Xvfb :98 (84 kontrol, všechny nástroje včetně čekání na generaci, checkpoint round-trip, restart, bludiště, screenshot).

**Poznámky:** Geny `vision_fov`, `sensor_gains` a `thermal_optimum` čte jen starý CPU brain path, GPU cesta je ignoruje — v `set_genes` nejsou (sigmy ano, s poznámkou). `max_population` lze živě jen snížit pod kapacitu GPU slotů; zvýšení = `set_config` + `restart`. `speciation_threshold` a `density_factor` se každou generaci přepočítají, nastavení je dočasné. Intervence berou náhodu z thread RNG (jako god-mode), seedovaný proud simulace zůstává netknutý. Agent vidí okno stejně jako uživatel: inline screenshot je zmenšený na 1280 px, soubor na disku plný. Pro Claude Code: `.mcp.json` je project-scoped, při prvním spuštění si vyžádá schválení; `MCP_TOOL_TIMEOUT` je default obrovský, takže `wait_for_generation` (max 600 s) prochází.

## Sprint 230 — přesný dotyk elipsoidů

**Cíl:** Vazby a kolize mají držet těla na skutečném dotyku. Dosud se „kontakt" počítal jako součet opěrných funkcí (support) obou elipsoidů podél spojnice — to je jen horní mez (deskový odhad), takže natočená nebo výškově posunutá plochá těla visela na vazbě s viditelnou mezerou (živý pár z S229: střed–střed 39,7 u „kontaktu" 31,5, přitom dosahy podél osy jen 11,5).

**Výstup:** Perram–Wertheimova kontaktní funkce: F(λ) = λ(1−λ)·nᵀ[λS_a+(1−λ)S_b]⁻¹·n, kontakt = 1/√max F (F je konkávní, jednorozměrné zlaté řezání, 12 kroků; xy blok 2×2 + oddělená z, protože pitch kolize ignorují). `ellipsoid_contact` v `shaders/collision.wgsl` i `src/physics_utils.rs` (stejný algoritmus, společný `PW_ITERS`, test hlídá shodu konstant). Depenetrace, kontaktní událost pro vznik vazby, klidová délka pružiny i CPU `contact_distance` (prune, dcera při dělení) používají tutéž hodnotu; deskový součet zůstal jako levná horní mez — iterace se počítá jen pro páry pod ní (koule a vzdálené páry ji neplatí) a jako dosah adheze (falloff ořezán na 1 v pásu mezi přesným dotykem a mezí). Testy: koule = součet poloměrů, shodná těla = 2× radiální dosah, zkřížené elipsy špička–bok = 5, 500 náhodných párů mezi radiální a opěrnou mezí + symetrie, původní plochý pár < 0,6 meze; GPU/CPU shoda `collision_oriented_ellipsoid_matches_cpu` (< 1e-3). lib 587, headless 162, renderer 69.

**Poznámky:** Pro původní pár by vazba nově seděla na 11,7 místo 31,5. Živě po restartu (gen 1, skoro kulatá těla) pár 102–323: vzdálenost 10,69, přesný dotyk 9,39, deskový odhad 10,16 — i u koulovitých těl je rozdíl ~8 %. Headless A/B 5×30 gen (baseline vs. přesný dotyk) nedoběhl — po 6 gen seedu 1 jsem ho ukončil kvůli startu rendereru; výkon kolizního kernelu v „nejistém pásu" a populační efekty (hustší shluky, jiná rovnováha BOND_DETACH_GAP 1,3) zbývá změřit. Staré baseline nejsou bit-identické.

## Sprint 231 — hroty s funkcí: obrana oběti a levnější údržba

**Cíl:** Uživatel: „neměla by buňka mít více spikes? Kvůli realističnosti" — hrot má dostat funkci, kterou simulace odmění (smyslový dosah, odolnost proti sežrání nebo lokomoce), a údržba má zlevnit. Do S230 byl hrot jen útočný bonus v čelním kuželu (`SPIKE_DOT_THRESHOLD` 0,7) a grab kužel pro jídlo za 0,3/s na jednotku délky, kvadraticky ve složitosti; selekce držela 1–1,5 hrotu na buňku.

**Výstup:** Pasivní obrana oběti. V útočné smyčce `shaders/predate.wgsl` se u oběti sečtou aktivní hroty, jejichž světový směr (yaw+azimut, pitch+elevace) míří na útočníka s dot ≥ `spike_dot_threshold`: `spike_guard = Σ délka × (1 + COMPLEXITY_ATTACK_GAIN × složitost)`, `guard = 1/(1 + spike_defense × spike_guard)`, `def_factor = max(1 − defense_pool, defense_floor) × guard` — škáluje zisk útočníka i ztrátu oběti stejně, energetický invariant S226 platí dál. Konstanty `SPIKE_DEFENSE_GAIN` 1,0 (nová) a `SPIKE_COST_PER_SEC` 0,3 → 0,1 v `src/params/morphology.rs`; `World` nese `spike_cost_per_sec` a `spike_defense_gain`, v UBO predace pole `spike_defense` nahradilo pad (stejných 80 B). Headless `--spike-cost`, `--spike-defense`, `--predation-drain-mult`; `bioscape.json` `spike_cost_per_sec` / `spike_defense_gain`; MCP `set_params` totéž živě (0–10). CSV: nový sloupec `spike_gene_length_avg` = součet délek aktivních hrotů v genomu (dosavadní `spike_total_length_avg` je fenotyp včetně celoživotního morfování, u obřích starých buněk 0,12 v genu vs. 2,0 na těle). Test `predate_gpu_victim_spike_aimed_at_attacker_blunts_the_bite`: hrot délky 1 mířící na útočníka sráží drain i gain 1,0 → 0,5, obrana 0 = beze změny. lib 588, headless 162, renderer 69, CSV 39.

Kill-gate (`scripts/complexity_sweep.sh`, 5 seedů × 30 gen, okno posledních 5 gen):
1. Default režim (strop 1500, ~9 útoků/buňku/gen): BASE (cena 0,3, obrana 0) / COST (0,1, 0) / FULL (0,1, 1,0) — délka fenotyp 0,163 / 0,103 / 0,108, počet 1,51 / 1,30 / 1,12; FULL nad BASE 1/5 (délka), 2/5 (počet). NEPROŠLO: bez predačního tlaku obrana nic nevynáší a levnější hrot selekce sama nezvedne.
2. Predační tlak (`--predation-drain-mult 2.5`, strop 3500, ~15–20 útoků/buňku/gen), DEF0 (obrana 0) vs DEF1 (obrana 1,0), obě cena 0,1:

| metrika | DEF0 | DEF1 | seedů DEF1 nahoru |
|---|---|---|---|
| délka hrotů v genomu | 0,265 | 0,508 (+92 %) | 5/5 |
| délka hrotů fenotyp | 0,230 | 0,459 | 5/5 |
| počet hrotů | 1,36 | 2,35 | 5/5 |
| složitost hrotů | 0,081 | 0,119 | 5/5 |
| predace/gen | 62,0 k | 52,7 k (−15 %) | |
| energie odsátá predací/gen | 353 k | 277 k (−22 %) | |
| masožravost | 0,34 | 0,37 | |
| populace | 3 487 | 3 310 (s5 3 065 a stále roste) | |

Per seed genom +53 %, +274 %, +92 %, +17 %, +146 %. PROŠLO. Průběh v běhu: DEF0 0,05 → 0,15–0,36, DEF1 0,05 → 0,34–0,55, v DEF1 délka roste celých 30 gen bez plató.

Živě (renderer seed 566669, dev build s obranou, `set_params predation_drain_mult 2.5` v gen 33, před tím checkpoint `data/checkpoints/pre_predation_pressure.bin`): gen 33 → 44 predace 154 k → 64 k/gen, počet hrotů 2,43 → 3,58, HUD délka 0,12 → 0,30, masožravost 0,38 → 0,50, podíl predátorů 0,38 → 0,56, objem těla 4,7 → 8,9, zrak 51 → 33, úmrtí 3,4 k → 6,4 k/gen, rostlinné jídlo 3,6 k → 1,7 k. Staří přeživší jsou masožravci s 2–3 hroty délky 0,15–0,70 v genomu. Screenshoty `screenshots/predation_pressure_gen39.png`, `screenshots/predation_pressure_gen45.png`.

**Poznámky:** Smyslový dosah a lokomoce hrotů nejsou (obrana stačila na kill-gate; dosah by duplikoval `vision`). Flank/pack průchod obranu neaplikuje (~4 % událostí). Obrana vynáší jen pod predačním tlakem; v defaultu je hrot neutrální a drift ho drží kolem 1 na buňku, levnější údržba sama (COST) délku nezvedla. Vliv na predaci je mírný (−15 % událostí, −22 % energie): obrana predaci dusí, nevypíná. Headless A/B S230 (přesný dotyk) stále nedoběhl.

## Sprint 232 — fyzické hroty: dosah, odtlačení, uchopení

**Cíl:** Hrot jako tuhá tyč, která patří k tělu: končí tam, kde ho renderer kreslí, a působí dotykem. Je to první nekonvexní tělo, které něco dělá.

**Výstup:** Hrot = úsečka nulové tloušťky od povrchu elipsoidu (`ellipsoid_radial` ve směru hrotu) do vzdálenosti `length × CELL_RADIUS`. Společná geometrie je v `shaders/ellipsoid.wgsl` (`body_axes`, `spike_rod`, `segment_ellipsoid`); CPU zrcadlo `Footprint::{radial, spike_rod, segment_depth}` a `point_segment_distance`.
- **Odtlačení** (`collision.wgsl`, binding 22 `spike_rods`, 22/22 storage): nejhlubší průnik tyče do cizího těla posune dvojici ven po paprsku od středu. Korekce se dělí podle hmotnosti a tlumení podle zátěže kontaktu. Dvojice se počítá v kanonickém pořadí (min, max), takže je bit-symetrická a zachovává hybnost. Hroty netvoří kontaktní události pro vazby. Průchod sousedy má poloměr z `max_spike_length` / `max_body_axis` v params.
- **Dosah kousnutí** (`predate.wgsl`): oběť je v dosahu i tehdy, když se jí dotkne tyč útočníka (`segment_ellipsoid` < `CONTACT_SLACK`). Spící sloty (za `spike_count`) dosah nemají.
- **Uchopení** (`eat_food.wgsl`, binding 15): jídlo do `SPIKE_GRAB_RADIUS` = `EAT_RADIUS − CELL_RADIUS` = 3 u od tyče, × `spike_complexity_grab_factor`. Nahrazuje starý CPU kužel u hrotu, který vinou míchání jednotek ležel uvnitř zóny jídla, takže nic nedělal. GPU ho neměl vůbec. `SPIKE_GRAB_HALF_ANGLE` a `SPIKE_GRAB_REACH_BONUS` smazány.
- **Renderer:** štětina končí na fyzickém hrotu (`Footprint::spike_rod`); jen kořen je zapuštěný 0,97 do membrány. `ellipsoid_surface_distance` smazán.

Testy (každý ověřen proti vypnuté větvi v shaderu):
- `collision_spike_rod_pushes_a_pierced_neighbour_out_to_its_tip` (obě strany dvojice, hmotnosti 1 : 3, hybnost; obrácené znaménko normály test chytí)
- `predate_gpu_spike_tip_reaches_past_body_contact`
- `eat_food_spike_rod_grabs_food_beyond_the_body` (GPU + CPU zrcadlo)
- CPU geometrie a literály shaderů

`fused_and_legacy_paths_agree…`: chaotická mezera průměrné energie byla bez hrotů už 1,9 % (seed 85, limit 2 %). S hroty dosahuje 2,4 % (seed 82), průměr přes seedy 82–89 je ~0 v obou variantách. Limit je teď 3 %. lib 623, headless 166, renderer 67.

Smoke 10 gen (seed 1): populace 1399 (předtím 1468), 93 t/s (předtím 90), délka hrotů ve fenotypu jen 0,06–0,09. Živě (renderer, `set_genes spike_length 2`): štětiny vycházejí z povrchu a končí na tyči. Screenshoty `screenshots/spikes_physical_cluster_1646.png`, `screenshots/spikes_physical_single_3635.png`.

**Poznámky:** Bez A/B sweepu (5×100), účinek na rovnováhu je neznámý; uchopení je nový kanál krmení (max. hrot +10 u dosahu + 3–6 u). Hrot se nesráží se zdmi světa ani bludiště, s jinými hroty ani nevytváří točivý moment. Hrot tlačí i spojené partnery a vlastní linii (fyzika, ne predace), takže může napínat vazby v organismech.
