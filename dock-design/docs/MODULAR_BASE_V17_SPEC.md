# BeniDock v17.4 — Modular Stage-1 "Dumb Safe Base" Engineering Specification

**Operating Temperature Rating:** **`0°C to +70°C`** commercial indoor (matching `onsemi LM393DR2G` commercial grade).

**Boards Produced (Quadrant-I Gerbers + BOM/CPL + EasyEDA-Verified Assembly Overlay):**
- **Base Board (`88.0 × 60.0 mm`, 2-layer, 1 oz Cu, 1.6 mm FR-4):** [modular_base_v17_88x60mm_gerbers.zip](../pcb/modular_base_v17_88x60mm/modular_base_v17_88x60mm_gerbers.zip)
- **Bare Pogo Carrier (`5.8 × 46.0 mm`, 2-layer, 1 oz Cu, 1.6 mm FR-4):** [pogo_carrier_v17_5p8x46mm_gerbers.zip](../pcb/pogo_carrier_v17_5p8x46mm/pogo_carrier_v17_5p8x46mm_gerbers.zip)
- **Generator, 10-Way DRC & Independent 25-px/mm Gerber Rasterizer:** [generate_modular_base_v17.py](../scripts/generate_modular_base_v17.py)
- **Verified Netlist, Independent Bounds & Rasterizer Report:** [netlist_verified.json](../pcb/modular_base_v17_88x60mm/netlist_verified.json)
- **EasyEDA-Transformed Pin-1 / CPL Assembly Overlay:** [modular_base_v17_88x60mm_assembly_overlay.png](../renders/modular_base_v17_88x60mm_assembly_overlay.png)
- **Interactive 3D Viewer (Illustrative Model):** [modular_dock_3d.html](../docs/modular_dock_3d.html)

---

## 0. Mandatory Gate 0 — Robot-Side Charging Interface & Mechanical Invariants (DO NOT SKIP)

> [!CAUTION]
> **BeniDock v17.4 is a hardware-gated `15 V` DC dock power switch (`0–70°C`) — NOT a CC/CV Li-ion battery charger.** It switches the external `15 V / 3 A` brick directly through to `J2` (`XT30`) and does **not** perform constant-current charge regulation or 4S `16.8 V` termination.
>
> 1. **Verify Beni's Charging Input Rating & Polarity Independently** (carried verbatim from [DOCK_DESIGN_SPEC.md](../docs/DOCK_DESIGN_SPEC.md#L43)): Confirm polarity, `15 V` charger-input rating, and maximum allowable transient overvoltage via OEM pinout, traced onboard charger/BMS path, or measurement against a known-good OEM dock — **never inject `15 V` experimentally to discover polarity**, and **NEVER connect this dock to contacts that expose raw 4S Li-ion cells without an onboard charger/BMS**.
> 2. **Mandatory Mechanical Polarization (PRIMARY Reverse-Docking Protection):** **`Q_REV` senses negative voltage ONLY — it CANNOT detect a `0 V` (dead, disconnected, or input-FET-isolated) reversed robot!** Mechanical cradle polarization / asymmetrical guide rails MUST physically prevent a 180°-rotated robot from making **reversed electrical contact** with the pogo pins (not merely prevent `SW1+SW2` closure). Qualify mechanical rejection in **BT0** before any electrical test.
> 3. **Diode-Steered First-Touch Sensitivity + Mechanical Pre-Mate Dwell (for Secondary Active Reverse-Voltage Veto `Q_REV`):** `D_MIL` (`1N4148W`) blocks the external `100 nF` Miller pull-down on reversed contact (internal `Q2` `C_gd = 143 pF` typ sensitivity: `~0.899 V` at `1 µs`, `~0.714 V` at `84 µs` — model sensitivity only, not a hard bound; verify channel conduction vs capacitive terminal current in **BT6a**!). In addition, for a live reversed battery (`<= -2.5 V` at `0°C`), the Mill-Max `7939` pogo pins MUST achieve stable contact **at least `5 ms`** (`>= 1.5 mm` lead at `<= 0.1 m/s`) before `SW1+SW2` close so BOTH `PERM_OV_G` (`<= 170 µs` @ `-2.5 V`, `<= 5.6 µs` @ `-16.8 V`) AND the level-shifted `PERM_OV_FET` gate (discharging independently through `100 kΩ` `R_LVL_OV`: `~124 µs` typ / `~248 µs` 2× assumption to `< 0.30 V`) settle well before Belly closure.
> 4. **Enclosure Recess & `J2` PTH Fit Dry-Fit (`ctrl_box.stl`):**
>    - The `88.0 × 60.0 mm` PCB sits `10.0 mm` behind the outer `+X` wall of `ctrl_box.stl` (`108 × 78 mm`); dry-fit the actual `5.5 × 2.1 mm` barrel plug overmold through the `+X` wall cutout before final assembly.
>    - `J2` (`AMASS XT30PW-M30.G.Y`) drills are centered in Excellon (`Ø1.15 mm` / `Ø1.85 mm`), but JLCPCB's standard PTH tolerance (`+0.13 / -0.08 mm`) spans `1.07–1.28 mm` and `1.77–1.98 mm` (wider than AMASS's `1.10–1.20 mm` / `1.80–1.90 mm` spec). Qualify physical fit on arrival before soldering (or order upgraded hole tolerance if zero rework is required).
> 5. **Umbilical Cable-Short Boundary:** `J3` places `BELLY_OK` at **Pin 1** with **Pin 2 (`GND`)** as its **only** adjacent neighbor, so **zero adjacent-pin shorts** (`1–2`, `2–3`, `3–4`, `4–5`) can defeat the belly interlock. A non-adjacent internal cable short directly from Pin 3 (`+3V3_SW`) to Pin 1 (`BELLY_OK`) remains electrically indistinguishable from closing `SW1+SW2`; use jacketed, strain-relieved cabling and verify open-dock `0 V` behavior during **BT2** and periodic checks.

---

## 1. Architecture & Complete Safety Fixes (Council + Fable 5.2 + Review-Loop R1–R5)

| Safety / DFM Domain | v17.4 Hardware Implementation | Analytical / Model Target (`0–70°C`) *(Mandatory Bench Qualification: BT0–BT10)* |
|---|---|---|
| **Reverse-Backfeed Blocker (`R1-1`, `R2-1`)** | **TI `LM74700QDBVRQ1` (`C2941042`, `-65..+65 V`)** wired to exact TI DBV pinout (`1=VCAP, 2=GND, 3=EN, 4=CATHODE/MID, 5=GATE, 6=ANODE`) + **`C_MID = 1.0 µF/50 V X7R`** directly on `MID` (`CATHODE`), driving **`Q1` (`DMT6016LSS-13`, `+60 V / 16 mΩ`)**. | Cuts reverse current from a docked `+16 V` robot to `VBUS_15V`/`J1` in `< 1 µs` (`-11 mV` threshold) even if `J1` is unplugged or AC mains drop while `SW1+SW2` remain closed. Separately verified against `DATASHEET_PIN_TABLE`. |
| **Combined `40.8 V` Fault Margin (`R1-4`)** | `Q1` (`+60 V` `DMT6016LSS-13`) + `Q2` (`-60 V` `DMP6023LSS-13`, `C154911`) + `D1` (`SMBJ24CA`) + `C_MILLER` (`50 V X7R`). | **`19.2 V` real margin** over simultaneous `+24 V` brick + `-16.8 V` reversed robot (`40.8 V` port-to-port); `D_OUT` deleted. |
| **Diode-Steered Miller Snubber & First-Touch Reverse Sensitivity (`R4-1/4`, `R5-1/3/4`)** | `C_MILLER` (`100 nF/50 V`) -> **`D_MIL` (`1N4148W`) \|\| `R_MIL_RST` (`470 kΩ`)** -> `R_MILLER` (`1 kΩ`) -> `VPOGO_PLUS`. | **First-touch model sensitivity** (incl. internal `Q2` `C_iss=2569 pF, C_gd=143 pF` typ, NOT a guaranteed bound): `0.899 V` @ `1 µs`, `0.764 V` @ `10 µs`, `0.714 V` @ `84 µs` (`0.2 A` into `1 µF`). **Sustained cold-break** (`dt = 10 ns`, `1500 µs` horizon + `>=200 µs` tail + `500 nF` negative control caught!): **Nom** `38.1 / 38.8 µs` (`0.008 mJ`); **Slow WC** (`106 nC` model assumption, `+20% C`): **`52.5 / 53.2 µs` (`0.013 mJ`)**. Pure `100 µF` cap soft-start = `2.20 A` (`0.68 ms`) **after full reset (`τ = 47 ms`, `~141 ms` to 95%)** — qualify short-off-time bounce in **BT2a/b**! |
| **Secondary Active Reverse-Voltage Veto & Separate Gate Discharge (`M2`, `R3-1`, `R5-2`)** | Common-base `Q_REV` (`MMBT3904`) + `D_REV1/D_REV2` (`1N4148W`) + `R_REV` (`3.3 kΩ`) discharging `C_PERM_OV = 10 nF` (`R_PERM_OV = 33 kΩ`), plus independent `PERM_OV_FET` discharge via `R_LVL_OV = 100 kΩ`. | **Defense-in-depth for live reverse voltage `<= -2.5 V` ONLY** (Gate 0 #2 covers `0 V` reversed robot!). `0°C` node **`PERM_OV_G`**: `169.5 µs` @ `-2.5 V`, `5.6 µs` @ `-16.8 V` (`75 mW` in `R_REV`). Separate node **`PERM_OV_FET`** (`AO3400A` `C_iss = 630 pF` typ / `1260 pF` 2× via `100 kΩ`): `74.6 µs` to `0.65 V`, **`124 / 248 µs` to `0.30 V`** (still `>20×` faster than `5 ms` pre-mate; include in **BT4b** & **BT6a**!). |
| **Outward-Rounded 23-Param Window Comparator + Level-Shifted Permission FETs (`R3-2`, `R4-2/3`, `R5-5/6`)** | `U_CMP` (`LM393DR2G`, `0–70°C`) on `CMP_VCC` (`3× 3.3 kΩ` -> `BZT52C10` `10 V`) + `U_REF` (`CJ431` `C3113` Basic, `0 pF` cap) + `R_W = 10k/3.3k/5.1k`, `R_HYS_OV = 470 kΩ`, `R_HYS_UV = 1.0 MΩ`, `R_PERM_OV/UV = 33 kΩ`, `C_VS = 1 nF`, plus `D_LVL_OV/UV` (`1N4148W`) + `R_LVL_OV/UV` (`100 kΩ`). | **23-param coordinate-ascent box extrema (outward-rounded; reproduced vs 2^22 full enumeration; model extrema, not datasheet guarantees):** **UV** fall `9.82–11.84 V`, rise `10.41–12.62 V` (`< 14.25 V`, hys `>= 0.51 V`); **OV** fall `16.81–19.47 V` (`> 15.75 V`), rise `17.22–19.74 V` (`< 20 V`, hys `>= 0.25 V`). **16-corner WC at `9.82 V`:** `CMP_VCC_min = 5.241 V >= 5.0 V`, `I_KA_min = 1.097 mA >= 1.0 mA`, `V_OV_REF_max = 1.192 V << 3.241 V` CM ceiling. **Level-shifted `Q_PERM_OV/UV`:** **ON** `PERM_OV_G = 2.37–2.68 V` -> `V_GS >= 1.79 V >> 1.45 V`; **OFF** (`V_OL = 0.70 V` @ `70°C`): **modeled estimate** `V_GS ≈ 0.47 V`, `I_stack ≈ 2.5 µA` (`25 mV` across `R_GS`) — **mandatory hot bench leakage check in BT3/BT4a if operated >40°C!** |
| **Loss-of-Toggle AC Watchdog (`R1-2`, `R2-6`)** | Inverted cap ratio `C_CP = 47 nF << C_CP_HOLD = 2× 220 nF (440 nF)`, `D_CP1/2 = 1N4148W`, `R_CP_PD = 2× 470 kΩ (235 kΩ)`. | **Loss-of-toggle detector** (not a precision frequency discriminator): rejects DC HIGH, DC LOW, and single edges (`0.268 V < 0.65 V` min `V_th`); conducts after ~4–11 edges (`2.06 V` @ `1 kHz` nominal; `250 Hz` holds `~1.66 V`); symmetric cutoff `65/119 ms` stop-LOW vs `73/133 ms` stop-HIGH. |
| **Adjacent-Short-Proof 5-Pin `J3` & Unilateral Belly Telemetry (`R1-5`, `R2-2`)** | **5-pin `JST S5B-XH-A(LF)(SN)` (`C263757`)** with **`1=BELLY_OK, 2=GND, 3=+3V3_SW, 4=SW_WL, 5=SW_WR`** + unilateral `Q_TEL_BELLY` (`MMBT3904` open-collector `BELLY_TEL_N`). | Rejects legacy 6-pin v16 harness; **zero** adjacent-pin shorts can arm `Q_BELLY`; Smart Card physically cannot back-drive `BELLY_OK`. |
| **Verified True 4-Wire Kelvin Shunt & Thermal-Safe `VBUS_EXP` (`R1-6`, `R3-3`)** | Force traces enter **bottom** half of `R_SHUNT.1/2`; `KELVIN_P` (`J_EXP_B.4`) and `KELVIN_N` (`J_EXP_B.5`) exit **top** edges (`> 1.2 mm` gap) on isolated nets. `VBUS_EXP` fed via dedicated `D_EXP` + `PTC_EXP` (`1206L025/30V`, `C49318349`). | **Automated Gerber pad-removal flood-fill assertion PASSES** on BOTH `R_SHUNT.1` and `R_SHUNT.2` (deleting either pad completely disconnects `J_EXP_B.4`/`J_EXP_B.5` from `J2.1`/`J1.2`!). `PTC_EXP` thermally limits stiff-supply faults; on a `3 A` hiccup/PD brick, a short may fold back the shared rail into safe fail-dead shutdown & recovery (**BT7**). |
| **Exact Footprints & EasyEDA-Verified CPL (`R1-8/9/11`, `R2-5`, `R3-6`)** | `J1`: exact XKB `1.0×3.5 mm` slots / `5.90 mm` pitch. `J2`: exact AMASS `10.00 mm` anchors with centered `Ø1.15 / Ø1.85 mm` Excellon drills (verify fit across JLCPCB `+0.13/-0.08 mm` PTH tolerance). All **29** polarized placements verified against EasyEDA library `0°` pad vectors! | Zero via-in-pad (`vip_clr = 0.155 mm`), `min_clr = 0.182 mm`, `gerber_opens = 0`, `gerber_shorts = 0`, `silk_overlap_px = 0`, `kelvin_pad_removal_4wire_isolated = True`. |

---

## 2. Circuit Block Diagram & Exact Pinouts

### Power Path (`0` Vias on Positive `1.2–1.8 mm` Top Trunk; `3× 0.40 mm` Vias -> `2.0 mm` Bottom GND Return)
```
J1.1 (+15V, XKB 5A) ──[F1: 4.0A Fast]── VBUS_15V ──┬── [D1: SMBJ24CA] / [C_IN: 2.2uF/50V] ── GND
                                                   ├── [U_ID: TI LM74700-Q1 (1=VCAP,2=GND,3=EN,4=MID,5=GATE,6=ANODE)]
                                                   ├── Q1 (DMT6016LSS-13 +60V N-FET, S=VBUS_15V, D=MID)
                                                   │     └── [C_MID: 1.0uF/50V X7R] ── GND  (TI required cathode cap!)
                                                   └── Q2 (DMP6023LSS-13 -60V P-FET, S=MID, D=VPOGO_PLUS)
                                                               │     └─ Gate <-[C_MILLER 100nF]-[D_MIL 1N4148W || 470k]-[1k]- VPOGO_PLUS
J2.2 (XT30 +) ◄─────────────────────── VPOGO_PLUS ◄────────────┴── [D2: SMBJ18CA] / [C_OUT: 1uF/50V] / [R_BLEED: 33k]
                                            └── [R_LED: 10k]─[D_LED_REV: 1N4148W]─[LED_LIVE: Red 0603]── GND
J2.1 (XT30 -) ──(bot edge)──[R_SHUNT: 10mOhm 3W]──(bot edge)── GND (3x 0.40mm vias -> 2.0mm bot bus -> J1.2)
                 (top edge)                       (top edge)
                     └─ KELVIN_P -> J_EXP_B.4         └─ KELVIN_N -> J_EXP_B.5 (100% pad-removal isolated!)
```
*Note: `LED_LIVE` monitors `VPOGO_PLUS` directly, so it glows red whenever pad voltage exceeds `~2.5 V` — including when an external `+16 V` robot battery is present on `J2` while `Q2` is OFF (~1.4 mA).*

### Expansion Headers (`J_EXP_A` 1×7 Horizontal + `J_EXP_B` 1×5 Vertical — Perpendicular Keyed!)
| Header | Pin | Net | Function / Protection |
|---|---|---|---|
| **J_EXP_A** (`PM254-1-07-Z-8.5`, `C2897370`) | 1 | `VBUS_EXP` | `15 V` feed via dedicated `D_EXP` (`B5819W`) + `PTC_EXP` (`1206L025/30V`, `250 mA` hold / `500 mA` trip) |
| | 2 | `NC_EXPA_KEY` | HV spacing / mechanical keying pin |
| | 3 | `GND` | Stage-2 power & logic ground return (keeps Stage-2 current off `J_EXP_B.5` Kelvin wire!) |
| | 4 | `SMART_ARM` | `1 kHz` nominal 3.3 V toggle (`50%` duty) into loss-of-toggle AC charge pump (`119 / 133 ms` symmetric cutoff) |
| | 5 | `BELLY_TEL_N` | **Unilateral** open-collector belly status (`Q_TEL_BELLY`, active-LOW when seated; pull up on Stage 2) |
| | 6 | `SW_WL_1K` | Left wheel switch telemetry behind `1 kΩ` (`R_S_WL`) |
| | 7 | `SW_WR_1K` | Right wheel switch telemetry behind `1 kΩ` (`R_S_WR`) |
| **J_EXP_B** (`PM254-1-05-Z-8.5`, `C2897368`) | 1 | `3V3_BYP` | `+3V3_SYS` via `10 kΩ`. **Insert Male Shorting Plug (`C492401` + `C100114`) across Pins 1–2 for Dumb Mode!** |
| | 2 | `DUMB_EN` | `Q_BYPASS` gate (`100 kΩ` PD + `100 nF`). Left open / LOW on Stage-2 Smart Card. |
| | 3 | `VPAD_SNS` | Biased Kirchhoff divider (`1.0M/150k/100k` + `BAV99` clamp): `0.294 V @ -16.8 V`, `1.245 V @ 0 V`, `2.137 V @ +15.75 V`. |
| | 4 | `J2_RTN` (`KELVIN_P`) | Isolated top-edge `10 mΩ` shunt Kelvin `+` tap (`0–30 mV` @ `0–3 A` near `0 V` for `INA219`/`INA226`) |
| | 5 | `GND` (`KELVIN_N`) | Isolated top-edge Kelvin `-` tap directly to `R_SHUNT.2` (do NOT draw Stage-2 supply current from Pin 5 — use `J_EXP_A.3`!) |

### Adjacent-Short-Proof 5-Pin J3 Umbilical (`JST S5B-XH-A(LF)(SN)`, `C263757`)
| Pin | Net | Adjacent-Short Safety |
|---|---|---|
| 1 | `BELLY_OK` | **End pin — ONLY adjacent neighbor is Pin 2 (`GND`)!** Short `1–2` forces `0 V` (fail-dead). |
| 2 | `GND` | Ground guard isolating `BELLY_OK` from `+3V3_SW` & wheel switches. |
| 3 | `+3V3_SW` | `+3V3_SYS` behind short-proof `220 Ω` (`R_J3_3V3`). Short `2–3` limits to `15 mA`; short `3–4` affects `SW_WL` only (`BELLY_OK = 0 V`). |
| 4 | `SW_WL` | Left wheel chock switch (`2.2 kΩ` PD + `10 nF`) |
| 5 | `SW_WR` | Right wheel chock switch (`2.2 kΩ` PD + `10 nF`) |

---

## 3. Live-Verified BOM & Realistic Landed Cost (`2026-11-28` JLCPCB API)

- **JLCPCB SMT BOM:** [bom_jlcpcb.csv](../pcb/modular_base_v17_88x60mm/bom_jlcpcb.csv) (`94` placements, `36` unique SKUs)
- **JLCPCB SMT CPL:** [cpl_jlcpcb.csv](../pcb/modular_base_v17_88x60mm/cpl_jlcpcb.csv) (`94` rows, Quadrant-I, EasyEDA library rotations verified!)
- **Self-Soldered THT BOM:** [bom_tht_user.csv](../pcb/modular_base_v17_88x60mm/bom_tht_user.csv) (All real LCSC MPNs including `C492401` + `C100114` male shorting plug!)

| Tier | Count | LCSC SKUs | Feeder Fee |
|---|---:|---|---:|
| **Extended** | 6 SKUs | `C27515` (`F1`), `C2941042` (`U_ID`), `C151586` (`Q1`), `C154911` (`Q2`), `C2903468` (`R_SHUNT`), `C49318349` (`PTC_EXP`) | $18.42 |
| **Preferred / Extended*** | 3 SKUs | `C19077579` (`SMBJ24CA`), `C19077574` (`SMBJ18CA`), `C19077408` (`2× BZT52C10`: `D_Z`, `D_Z_CMP`) — *Note: JLCPCB lists SMBJ18CA/BZT52C10 as Extended/Preferred depending on tier; budget `$9.21` billed until cart confirms any waiver!* | $9.21 ($0.00 if waived) |
| **Basic** | 27 SKUs (84 parts) | `LM393DR2G`, `CJ431` (`C3113`), `HT7533-1`, `5× AO3400A`, `3× MMBT3904`, `9× 1N4148W` (incl. `D_MIL`, `D_LVL_OV/UV`), `2× B5819W`, `BAV99`, `KT-0603R`, `C_MID`, `1 nF C_VS` (`C1588`), passives | $0.00 |
| **User THT** | 5 + 2 plug parts | `C381116` (`J1`), `C431092` (`J2`), `C263757` (`J3` 5P), `C2897370` (`J_EXP_A`), `C2897368` (`J_EXP_B`), `C492401` + `C100114` | — |

**Realistic Total Landed Estimate (2 assembled Stage-1 Base Boards + 5 bare Base + 5 bare Pogo Carriers, shipping & duty incl.):** **`~$64–$72`** (Preferred waived) to **`~$73–$81`** (Preferred billed) + `~$8` fixed-15 V USB-C PD trigger cable.

---

## 4. Automated Verification & Mandatory Pre-Checkout Inspection

- **Independent 25-px/mm Disk-Level Gerber Rasterizer:** `gerber_opens = 0`, `gerber_shorts = 0`, `silk_overlap_px = 0` on BOTH Base Board and Pogo Carrier.
- **Automated 4-Wire Kelvin Pad-Removal Flood-Fill Assertion (`R3-3`):** Deleting `R_SHUNT.1` or `R_SHUNT.2` pad copper from the released `.gtl` Gerber **completely disconnects** `J_EXP_B.4` from `J2.1` and `J_EXP_B.5` from `J1.2`/bottom `GND` bus (`kelvin_pad_removal_4wire_isolated = True`).
- **Datasheet Pin-Table Assertion:** Verified `U_ID` (TI DBV `1–6`), `Q1`, `Q2`, `U_CMP` (`Pin 8 = CMP_VCC`), `U_REF` (`CJ431`), `D_Z_CMP`, `D_MIL`, `D_LVL_OV`, `D_LVL_UV`, `U_LDO`, and `J3` against `netlist_verified.json`.
- **EasyEDA Library `0°` Pin-1 Rotation Transform:** All **29** polarized SMT placements mathematically checked against EasyEDA live library `0°` pad vectors (`dot > 0.75`) and rendered in [modular_base_v17_88x60mm_assembly_overlay.png](../renders/modular_base_v17_88x60mm_assembly_overlay.png). Still visually confirm every polarized part in JLCPCB's 3D Assembly Preview before payment and dry-fit physical `J1`/`J2`/`J3` connectors before soldering.
- **Copper/Drill DRC:** `min_clr = 0.182 mm`, `vip_clr = 0.155 mm` (`0` via-in-SMT-pad), `cy_clr = 0.50 mm`, `m3_clr = 3.60 mm`, `0` vias on positive 3 A trunk, `3× 0.40 mm` GND return vias, exact `1.0×3.5 mm` XKB `G85` slots, centered `Ø1.15/Ø1.85 mm` AMASS `XT30PW-M30` Excellon drills.

---

## 5. Mandatory Bench Qualification Matrix (BT0–BT10 — Run Before Connecting Robot!)

| Test | Setup | Pass Criteria |
|---|---|---|
| **BT0 — Cold Continuity, Mechanical Polarization, Pogo Polarity & Dry Fit** | Unpowered PCB + physical cradle + **mated XT30 pogo harness**, DMM, `J1`/`J2`/`J3` | **Mechanical polarization:** 180°-rotated robot/fixture physically cannot make **reversed electrical contact** with pogo pins or close `SW1+SW2`. **End-to-end polarity:** buzz out `J2.2 (+) -> Carrier P1 (+)` and `J2.1 (-) -> Carrier P2 (-)` directly at the physical pogo tips against XT30 housing markings before first power! Connectors seat cleanly across JLCPCB PTH tolerance (rework/qualify `J2` fit if tight before soldering); `> 10 kΩ` across `J1`, `J2`, `+3V3_SYS-GND`; `J1.2 <-> R_SHUNT.2 < 50 mΩ`; `R_SHUNT.2 <-> J_EXP_B.5 < 150 mΩ`. |
| **BT1 — Fail-Dead Default & Rail Check** | `15.0 V` (`0.2 A` limit) on `J1`; **NO male shorting plug**; close `J3.1 <-> J3.3` | `+3V3_SYS = 3.30 ± 0.15 V`; `CMP_VCC = 8.5–10.5 V` (`>= 5.0 V`); `VREF_2V5 = 2.495 ± 0.03 V`; `PERM_OV_G = 2.37–2.68 V`; `Q_PERM_OV/UV` Gate `>= 1.79 V`; `DUMB_EN < 0.05 V`; `VPOGO_PLUS < 0.06 V`; `LED_LIVE` OFF! |
| **BT2a — Capacitive Soft-Start & Short-Off Bounce (`R5-4`)** | Install male plug (`C492401+C100114`) in `J_EXP_B.1–2`; **`100 µF` capacitor ONLY** on `J2`; (1) cold/reset start (`>= 150 ms` off), (2) **short off/on bounce** (`5 ms` and `20 ms` Belly drop-out after sustained ON into discharged `100 µF`) | (1) After full `C_MILLER` reset (`>= 150 ms`, `τ = 47 ms`), `VPOGO_PLUS` ramps `0 -> 15 V` in `~0.6–0.9 ms` with peak inrush **`< 3.0 A`** (zero brick foldback). (2) Scope **`Q2` `V_DS × I` SOA** and peak inrush on short bounce (note: Stage-1 Dumb mode has no firmware debounce; verify brick survival & safe SOA, or plan a rev-B hardware debounce if switch bounce causes hiccup!). |
| **BT2b — Loaded Start & Sustained Cold-Break Contact-Current Scope (`R4-4`, `R5-3`)** | Actual `15 V / 3 A` brick on `J1`; **`5 Ω` (`3 A`) resistive load** (then `5 Ω \|\|` actual robot input cap if known) on `J2`; toggle `J3.1 <-> J3.3` (incl. short bounce), then physically lift test pogo fixture at normal undock speed | Clean startup without brick hiccup; on Belly open, scope **`\|V_GS\|`** of `Q2`, `I(Q2)`, and **actual contact current at physical pogo separation**: **sustained `I(Q2) < 50 mA` and `\|V_GS\| < 1.0 V` in `< 100 µs` (hard ceiling `< 1.0 ms`, verified over `>= 200 µs` quiet tail)** (diode-Miller ODE: `38.1–52.5 µs` / `38.8–53.2 µs`), and **measured contact current at physical separation `< 50 mA`** with zero arcing/destructive `V_DS` overshoot! |
| **BT3 — UVLO Window, `0 V` Ramp & Hot Off-State Leakage (`R5-5/6`)** | Ramp `J1` `15 V -> 9.0 V -> 14.25 V` with Dumb plug + Belly closed + `3 A` load, PLUS **one slow ramp all the way down to `0 V` and back** (checks `< 3.5 V` LM393 brownout region); **repeat hot (`~60–70°C` board soak) if operating above `40°C`!** | Trips OFF inside strictly outward 24-param **`9.81–11.85 V`** (`> 9.0 V`); re-enables inside **`10.41–12.62 V`** (`< 14.25 V`, `>= 0.51 V` positive hysteresis, zero chatter under 3 A sag). Record any benign `< 3.5 V` brownout pass-through during `0 V` ramp. While tripped (cold AND hot!), verify **`Q_PERM_UV` gate `< 0.50 V` AND `Q2` branch current `< 1 mA` (`VPOGO_PLUS < 0.1 V`)**! |
| **BT4a/b — OVLO Ramp, Hot Leakage AND Verified Fast `15 -> 24 V` Step (`R5-2/5/6`)** | **BT4a (Ramp + Hot):** Ramp `J1` `15 V -> 20 V -> 24 V -> 15.75 V` (Dumb + Belly closed; **repeat hot `~60–70°C` if operating >40°C**). **BT4b (Fast Step):** Fast `15 V -> 24 V` step on `J1` with `Q2` already ON into dummy load (`>= 12 Ω` or `>= 6 A` bench source — **NEVER a `3 A`-limited source into `5 Ω`!**) while **simultaneously scoping `J1`, `PERM_OV_FET`, AND `VPOGO_PLUS`**! | **BT4a:** Trips OFF inside strictly outward 24-param **`16.81–19.47 V` release / `17.21–19.75 V` trip** (`> 15.75 V`, `>= 0.25 V` hys; *note: legal 20 V USB-C PD is `19.0–21.0 V`, so verify each built unit's measured trip point stays below Beni's Gate 0 max continuous voltage!*). While tripped up to `24 V` (cold & hot), **`Q_PERM_OV` gate `< 0.50 V`, `Q2` current `< 1 mA`, `VPOGO_PLUS < 0.1 V`**; `D1`, `R_CMP1..3`, `D_Z_CMP`, `U_LDO` `< 50°C`. **BT4b:** Confirm full `15 -> 24 V` edge arrived on `J1`; measure total turn-off latency (**incl. `~75–248 µs` `PERM_OV_FET` discharge via `100 kΩ` `R_LVL_OV`** + `9.4 µs` `C_VS` + `Q2` turn-off) and **verify peak `VPOGO_PLUS` voltage & duration stay strictly inside Beni's verified charger-input transient rating!** |
| **BT5a — Reversed Barrel (`-15 V` / `-24 V`)** | Apply `-15 V`, then `-24 V` (`0.2 A` limit) to `J1` | `I_in < 1 mA`; `VBUS_PROT = 0.0 V`; `CMP_VCC = 0.0 V`; `LM393` pins 2 & 5 = `0.0 V` (`>= -0.3 V`); `+3V3_SYS = 0 V`; `VPOGO_PLUS = 0 V`. |
| **BT5b — Reverse-Current Blocking on Connected AC-Cut & Exposed `J1` Unplug (`R4-5`)** | `J1 = 15.0 V`, Dumb plug + Belly **CLOSED**; apply `+16.0 V` (`0.5 A` limit) to `J2`; **(a) Unplugged barrel:** unplug `J1` and scope exposed `J1` pin voltage; **(b) Connected brick / AC cut:** with brick still plugged into `J1` and a **signed current probe/ammeter directly in the connected `J1` positive lead** (separate from `J2` local `LED_LIVE`/`R_BLEED` draw!), cut AC mains | **(a) Unplugged `J1`:** exposed `J1` collapses `< 0.5 V` cleanly (`~10–15 ms`) with zero robot hold-up. **(b) Connected `J1` AC-cut:** scope **distinguishes `< 1 µs` LM74700 switching pulse from steady reverse leakage `< 1 mA`** into the connected `J1` branch while brick caps decay at their own bleeder rate; `J2` local draw is only `LED_LIVE + R_BLEED` (`~1.9 mA`). |
| **BT6a/b — First-Touch Reverse Contact, Separate-Node Veto & Unilateral Telemetry (`R5-1/2`)** | **BT6a (Two-Phase):** Powered empty dock (`J1 = 15 V`, Dumb plug, Belly OPEN -> `PERM_OV_G ≈ 2.53 V`). **Phase 1 (First Touch, Belly HELD OPEN):** apply `0 -> -16.8 V` contact via energy-limited fixture (`0.2 A` gives `~84 µs` slew into `1 µF` `C_OUT`; use a separately characterized pulse source if testing faster edges; **record achieved pad slew!**) while scoping **`\|V_GS(Q2)\|`, `Q2` channel/source current (distinguished from `C_OUT`/`C_gd` capacitive displacement!)**, and `VPOGO_PLUS` from `t = 0`. **Phase 2 (Pre-Mate + Belly Close):** inject `-2.5 V` and `-16.8 V` with bouncing contact & `>= 5 ms` pre-mate lead before closing Belly, scoping **BOTH `PERM_OV_G` AND `PERM_OV_FET`** separately! *(0 V reversed robot MUST be blocked mechanically in BT0!)* **BT6b:** Belly open, drive `J_EXP_A.5` (`BELLY_TEL_N`) to `+3.3 V` via `100 Ω` | **BT6a Phase 1:** Record peak `\|V_GS(Q2)\|` at achieved pad slew (modeled `~0.71 V` @ `84 µs`, `~0.90 V` @ `1 µs` w/ `C_gd`) and confirm **zero sustained `Q2` channel conduction (`< 1 mA` after capacitive displacement settles)**. **BT6a Phase 2:** **`PERM_OV_G` `< 0.65 V`** in `< 20 µs` (`-16.8 V`) / `< 0.5 ms` (`-2.5 V`), AND **`PERM_OV_FET` `< 0.30 V`** in `< 350 µs` (`100 kΩ` discharge, well inside `>= 5 ms` pre-mate!); `Q2` branch current `< 1 mA` when Belly closes; `LED_LIVE` OFF. **BT6b:** `BELLY_OK < 0.05 V`; `Q_BELLY` stays OFF. |
| **BT7 — `J3` Adjacent-Pin Shorts & `VBUS_EXP` Short (`R2-2`, `R2-7`)** | `J1 = 15 V` (actual `3 A` brick) & `24 V`: (a) short EVERY adjacent `J3` pair (`1–2`, `2–3`, `3–4`, `4–5`) with `SW_WL` and `SW_WR` closed & Belly open; (b) short `J_EXP_A.1` (`VBUS_EXP`) to `J_EXP_A.3` (`GND`) cold & hot (with `J2` loaded and unloaded) | (a) `Q2` stays strictly **OFF** for ALL 4 adjacent pairs; `2–3` short limits to `~15 mA` (`< 55°C`). (b) Safe thermal protection & fail-dead recovery: on a stiff supply `PTC_EXP` trips `< 0.8 W`; on a `3 A` hiccup/PD brick the shared rail may fold back into clean fail-dead shutdown until short clears (verify recovery). |
| **BT8 — Loss-of-Toggle Watchdog (`SMART_ARM`, `R2-6`)** | Remove Dumb plug; Belly closed; dummy load on `J2`; inject on `J_EXP_A.4`: (a) single `0->3.3 V` edge held HIGH, (b) DC LOW, (c) 3-pulse burst, (d) `250 Hz` & `1 kHz` toggle, then stop HIGH and stop LOW | (a) Single edge `SMART_G < 0.35 V` -> **OFF**; (b) DC LOW -> **OFF**; (c) record actual pad current threshold across bursts/slow toggles; (d) `1 kHz` -> `SMART_G ≈ 2.0–2.2 V` -> **ON**; BOTH stop-LOW and stop-HIGH cut off pad current cleanly within `50–170 ms`! |
| **BT9 — `VPAD_SNS` & True 4-Wire Kelvin Shunt (`R3-3`)** | Apply `-16.8 V`, `0 V`, `+15.0 V` to `J2`; pull `3.0 A` resistive load through `J2` | `VPAD_SNS = 0.29 / 1.25 / 2.09 V (±3%)`; **`J_EXP_B.4 - J_EXP_B.5 = 30.0 ± 1.0 mV` at `3.0 A`** (zero `GND`-bus offset!). |
| **BT10 — 3 A Continuous Thermal Soak** | `15.0 V` input, `3.0 A` (`45 W`) continuous load for 30 min | `Q1`, `Q2`, `U_ID`, `R_SHUNT`, `F1`, `J1`, `J2`, and 3× GND return vias all `< 60°C` (`ΔT < 35°C`); total `J1 -> J2` drop `< 0.25 V`. |
