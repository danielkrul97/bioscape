# Pack hunting — 2026-10-21

Výchozí stav (analýza 2026-10-21): vázané buňky si zprávy posílaly správně, ale
pack hunting se nemohl vyvinout. Čtyři příčiny a jejich řešení:

## 1. Kanál zpráv byl sdílený s handshakem a zdaněný
- Výstupy 12/13 sloužily zároveň jako role A/B coop handshaku (práh, daň
  `HANDSHAKE_SIGNAL_COST` každý tik) i jako zprávy po vazbách. Navíc
  `pool_bond_messages` indexovalo `BRAIN_OUTPUTS - 2 + k`, tedy po přidání
  vibračního výstupu (slot 14) četlo handshake B a vibrační emisi místo zpráv.
- Nově `BRAIN_OUTPUTS = 17`: 12/13 = handshake (`HANDSHAKE_A_OUTPUT`,
  `HANDSHAKE_B_OUTPUT`, innate biasy a daň beze změny), 14 = vibrace,
  15/16 = zprávy po vazbách (`BOND_MSG_OUTPUT_BASE`), bez daně, bez jiného
  čtenáře, bez innate biasu. Layout vah: `W2 = 17×45`, `B2_OFFSET 4635`,
  `WEIGHTS_PER_CELL 4652` (shadery + `gpu/context.rs` piny),
  `CHECKPOINT_VERSION 15`.

## 2. Člen packu neviděl kořist
- Senzor nejbližší buňky (sloty 2, 3, 6, 16) bral i vázané partnery, kteří jsou
  v kontaktu, takže každá buňka v tkáni „viděla" jen partnera.
- `sensor_gather.wgsl` dostal `bond_partner_idx` (binding 19) a partnery pro
  cíl přeskakuje (do hustoty se stále počítají); CPU cesty zrcadlí.

## 3. Sdílení smyslů (Sprint 97) na GPU-full nikdy neběželo
- `pool_bonded_sensors` existovalo jen ve staré větvi `brain_act_gpu`.
- `populate_inputs.wgsl` nyní počítá senzorický řádek funkcí `sensory_row`
  i pro partnery a max-magnitude pooluje kategorie vision/chemistry/defensive/
  mechano (stejná množina slotů jako CPU `sensor_slot_category`). Reset
  `damage_accums` se přesunul do samostatného passu `clear_damage`, aby čtení
  partnerova damage nezávodilo s jeho resetem.

## 4. Výnos koordinace byl záporný
- Herd dilution oběti počítala i útočníky a jejich partnery (pack si ředil
  vlastní zisk); poměr velikostí platil pro každého útočníka zvlášť; žádný
  bonus za koordinaci.
- `predate.wgsl`: `herd_count` vynechá útočníky a buňky vázané na útočníka;
  size gate používá `cluster_radius = cbrt(Σ r³)` přes útočníka a jeho
  partnery; nový pass `pack_bonus` (po `attack`) přidá při útoku ze dvou stran
  (min. párový cos ≤ `PACK_FLANK_MIN_COS`) každému zaznamenanému útočníkovi
  `PREDATION_GAIN × PACK_FLANK_BONUS × f` a oběti odpovídající drain,
  f = (1 − min cos)/2. Kvůli limitu 22 storage bufferů na stage jsou
  `energy_gain`/`attacker_gain_sum` fixed-point atomiky a příznak obklíčení je
  bit 31 `victim_attacker_count`. CSV: nový sloupec `flank_attack_frac`.

## Testy
- `pool_bond_messages_reads_dedicated_message_outputs`,
  `sensor_gather_gpu_nearest_cell_skips_bonded_partner`,
  `populate_inputs_pools_partner_senses_and_resets_damage_once`,
  `predate_gpu_herd_dilution_ignores_attackers_and_their_partners`,
  `predate_gpu_size_gate_uses_bonded_cluster_radius`,
  `predate_gpu_flank_bonus_rewards_attacks_from_two_sides`;
  upravené reference: `predate_gpu_matches_cpu`, `predate_attacks_across_seam`.
