# Sprinty 254–263 — energetická bilance

## Sprint 254 — sdílení jídla bez ražení energie

**Cíl:** Zjistit, jestli někde vzniká energie z ničeho, a zavřít to. Buňky v rendereru tvořily koberce sledující vyvinutý altruismus.

**Výstup:** Dva neplacené zdroje:
- Sdílení přes vazby: dárce dostal celou sklizeň a partneři navíc `sklizeň × altruismus × stav`, bez odečtu u dárce. Gen 0–5 znamenal až 6× hodnotu jídla.
- Bonus masožravcům (S212): `6 × podíl kořisti × carnivore_score`/s, který nikdo neplatil.

Oprava:
- Dárce platí každý převod (`push_bond_share` v `src/sim/world.rs`) a rozdá nejvýš celou sklizeň (`bonded_food_share` ořízne podíl na ≤ 1).
- Gen `altruism_share_frac` má rozsah 0–1 (init 0–1, výchozí 0,5).
- `CARNIVORE_RARITY_BONUS` zrušen.
- Test `bond_share_is_paid_by_the_donor` hlídá, že převody dávají v součtu nulu; bez odečtu u dárce selže.

Sweep 5 seedů × 100 gen (flagy jako renderer: food 0,6, bond-align 3,0, regrowth, lifespan 6). Průměr gen 91–100, párový t-test:

| metrika | před | po | p |
|---|---|---|---|
| buněk | 1320 | 512 | 0,001 |
| porody/gen | 955 | 286 | 0,003 |
| spojených | 83 % | 52 % | 0,001 |
| max shluk | 57 | 12 | < 0,001 |
| buněk ve velkých shlucích | 71 % | 10 % | < 0,001 |
| altruismus | 3,14 | 0,26 | < 0,001 |
| masožravost | 0,16 | 0,04 | 0,025 |
| predace/gen | 62 700 | 4 000 | 0,009 |
| rychlost | 68,5 | 73,7 | 0,49 |
| hodnost vah 1. vrstvy | 17,1 | 16,1 | 0,60 |
| uzly CPPN | 17,2 | 12,2 | 0,049 |

**Poznámky:**
- Padělaná energie živila zhruba 60 % populace a byla motorem koberců. Výsledky S187+ o altruismu, příbuzných a agregátech běžely na ní, s novými běhy je neporovnávat.
- Altruismus teď stojí dárce, takže klesá na ~0,2, ale nemizí.
- Funkční míry mozku (hodnost vah, hidden_n) jsou neutrální; pokles uzlů CPPN je u bloat metriky.
- Rychlost se mezi seedy liší (+20 až −13), pohyblivé organismy samy nevznikly.
- Neopraveno: útočník dostane plný zisk i z oběti, která má méně energie, než kolik kousnutí ubere (malý únik).
- Číslování od 254, protože S233–S253 jsou na větvi `metric-fix-goodhart`.

## Sprint 255 — vzhled buněk v3 v rendereru

**Cíl:** Přenést schválený návrh `docs/design/bunky-v3.html` do Bevy rendereru celý: shader, nové organely, sníh, dno a post-processing, řízené ze stavu simulace.

**Výstup:**
- `assets/shaders/bio_material.wesl`, temné pole:
  - membrána: tenký jasný okraj, mýdlový film, ray-march tělem (granule ve dvou protiběžných vrstvách, lipidy podle věku, svítící jádro podle energie, tep), voronoiová kostra podle `shell`, lyze s hořícími okraji trhlin
  - jádro: chromatin, jadérko, prstenec `cell_state`
  - stigma, chitinové ostny s jedovým hrotem u masožravců, můstky s pulzy
  - rozsivky: centrické (paprsky areol) i penátní (rýhy, raphe)
  - mršiny: díry a bakteriální světélkování
  - dno: kaustiky a jiskry
- Paleta v3 se sloupcem `glow` (`visual/pigment.rs`). Nové druhy tagu: `KIND_VACUOLE` 9, `KIND_FLAGELLUM` 10, `KIND_BURST` 11.
- Stabilní seed v tagu (`seed_frac(cell_id)`): u membrány v nibble `state`, jinde v `age`. Dřív se seed počítal z pozice a vzory při pohybu „vřely“.
- Nové entity:
  - kontraktilní vakuola a bičík: děti membrány, protiškálované. Tep bičíku řídí rychlost (`CellView::speed_frac`).
  - mrak 48 úlomků při lyzi (`burst_mesh`, dítě ducha)
  - rozsivka penátní u 40 % rostlinné potravy (`food_hash`)
  - silnější ostny u masožravců
- Mořský sníh odstraněn úplně (`visual/snow.rs`, `KIND_SNOW`, `BIOSCAPE_NO_SNOW`): bokeh verze působila jako statické kruhy a uživatel sníh nechce.
- Téma (`visual/theme.rs`): ACES s expozicí +0,585 EV, což odpovídá three.js ACESFilmic s expozicí 0,9. Dále bloom s prahem, viněta a chromatická aberace; ve světlém tématu jsou vypnuté.
- Sedimentové dno je vidět ve výchozím stavu (M ho dál skrývá).
- Vykreslování potravy jde přepnout za běhu i při pauze: klávesa F nebo MCP `set_view {food}` (`ShowFood`). Simulace se nemění; `BIOSCAPE_NO_FOOD` teď jen startuje se skrytou potravou.
- Kamera pro stream: `scripts/camera_director.py` přes MCP točí pomalé jízdy (přelet, oblouk kolem shluku, sestup, odjezd, portrét, umírající, celek) spojené přelety a občasným střihem. Sleduje tlumenou dráhu buňky nebo shluku, takže smrt buňky záběr nepřeruší; simulaci nemění. Kvůli ní umí `set_camera` i `z` a `fov_deg` (10–75°).
- Hlídání streamu: `stream_youtube.sh start` spouští i kameru a watchdog, který nahodí spadlý, zamrzlý nebo vymřelý renderer (od generace 0), kameru, kodér i smyčku. Ověřeno zabíjením a zmrazováním procesů na odděleném displeji.
- Zvuk streamu: `--features audio` hraje do soukromého null sinku PulseAudia, odkud ho bere ffmpeg. Místo šumu je to temný ambient, který hraje simulace (`src/renderer/audio/synth.rs`, d frygická): narození a smrti v záběru jsou tóny podle barvy buňky, generace je úder srdce, hlad napíná podkres a počet buněk ho plní. Vibrace se snímaly v z = 0, i když buňky žijí u dna; teď v nejhlasitější vrstvě pod středem záběru.
- Testy: 70/70 testů binárky `bioscape`, nové testy na seed, sítě, bičík, vakuolu, rozsivky a téma. Kontraktní testy shader ↔ Rust hlídají nové druhy i sloupec glow; úmyslná změna druhu a jedné barvy v shaderu oba testy shodila.
- Snímky: `screenshots/v3port-f-*.png` (Xvfb přes MCP: buňka, kolonie, masožravec, lyze, celek, světlé téma; ještě se sněhem), bez sněhu `screenshots/v3port-nosnow/`, výchozí stav `screenshots/v3port-base/`.

**Poznámky:**
- Výkon A/B stejnou binárkou, rameno B s původním shaderem přes `BEVY_ASSET_ROOT`, střídavě 2× na rameno, sim na max rychlosti, Xvfb:

  | pohled | nový shader | starý shader |
  |---|---|---|
  | celek | 94 / 90 t/s | 85 / 91 t/s |
  | detail | 125 / 104 t/s | 113 / 121 t/s |

  Rozdíl je pod šumem (počty buněk mezi fázemi kolísají). Render bez simulace drží v obou ramenech 16,7 ms, protože strop 60 Hz na Xvfb nejde vypnout. Přesnou cenu shaderu na GPU tedy neznáme.
- Z návrhu se nepřeneslo:
  - DOF jako post-proces: průhledné buňky nezapisují hloubku, takže Bevy `DepthOfField` by rozmazal všechno.
  - filmové zrno: Bevy 0.20 ho nemá, vlastní render node se nevyplatil
  - světelné kužely: pevné kulisy, ve velkém světě nedávají smysl
  - textový podpis „BIOSCAPE“
- Bičík je u všech buněk čistě vizuální, simulace pohon nemodeluje jinak než dřív.
