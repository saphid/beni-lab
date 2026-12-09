# BeniDock v18 r4.2 — eFuse Stage-1 "Dumb Safe Base" (`88.0 × 60.0 mm`, 2-layer)

**Status:** r4.2 order candidate. Nothing ordered.

- **Reviews:** Astra R1 4/10, R2 6/10, R3 7/10 (§0c); Fable tie-breaker 8/10 (§0d). r4 (§0e): Astra R4 7/10, Fable 8.5/10 SHIP-TO-USER. All r4 findings are fixed in r4.1 (§0f); Astra R5 on r4.1: 8/10, all fixed in r4.2 (§0g).
- **Before ordering:** run the JLCPCB 3D/DFM preview and Gate 0.
- **Before connecting the robot:** run bench qualification `BT0–BT10`.

### 0e. r4 — "fix everything before ordering" (2026-11-29)
| Item | r4 change |
|---|---|
| U1 sourcing / fault behaviour | **`TPS259474LRPWR` (C2864845, circuit-breaker, latch-off), 5,395 at JLC.** Restores latch-off behaviour (the 470L is unobtainable until mid-2027) and restarts with dVdt after an OVLO event. The copper is **variant-agnostic**: TPS259470A/L also fit unchanged. |
| ITIMER (nuisance-latch risk Fable raised) | Pin 10 now routed to **`C_ITIMER` 10 nF** (C57112, Basic) in the OUT pocket: overload blanking **8.4 ms typ, 4.6–16 ms** (TI Eq. 6) before the breaker opens. |
| Pins 3/4 | Pin 3 (PG on 474, AUXOFF on 470) → `EFUSE_PG`, 10k pull-up (`R_PG`), to **J_EXP_B.1**. Pin 4 (PGTH on 474) → divider from OUT (r4.1, §0f). |
| Hot-plug ring (BT1b risk) | Bulk damping on VBUS_15V; r4.1 makes it an RCD peak clamp (§0f). |
| THT GND pins solid to planes | **Thermal-relief spokes** (0.50 mm) on J1.2, J2.1, J3.2, J_EXP_A.3, J_EXP_B.5. The 2.2 mm return bus is still solid. |
| Dead `QREV_G` stub, unused pocket vias | Gate escape now lands on R_QG1/R_QG2. Unused vias and stubs are pruned automatically, and the DRC rejects any dangling trace end or single-sided via. |
| Silk collisions / 0.82 mm text | All text is **1.0 mm** with collision-checked placement and ≥ 0.17 mm clear between letters. **15 parts have no reference label:** 10 by design: the 9 U1-pocket parts (C_DVDT, R_IMON_S, R_ILM1, R_ILM2, C_ITIMER, R_OV1, R_OV2A, R_OV2B, R_UV2A) plus R_PGTH_B2. The other 5 (R_EN_PU, R_EN_PD, R_PGTH_B1, R_VPAD_ISO, C_BULK) had no unambiguous spot. The assembly overlay PNG names them all. Every diode has a cathode bar and the electrolytic has a "+" mark. |
| D_LED_REV redundant | Removed (D_OUT already clamps reverse pad voltage). |
| Expansion header stock | J_EXP_B → C50950 (57k in stock). |
| Full turnkey | `bom_jlcpcb_full.csv` + `cpl_jlcpcb_full.csv` add the five THT connectors for JLC through-hole assembly. Each library footprint is verified pad-for-pad against our copper (J1 within 0.07 mm, see §5). |
| Enclosure | `stl/beni_dock_v18_ctrl_box.stl` (new, from `scripts/build_ctrl_box_v18.py`) drops the unused +Y USB-C window and shaves the lid-screw bosses for PCB drop-in (r4.1). |
| C_OUT | Moved 0.7 mm down to make room for C_ITIMER (still on the OUT flare). |

### 0f. r4.1 (Astra R4 7/10 + Fable r4 8.5/10) → resolution
| Finding | Resolution |
|---|---|
| A hard short does not latch via ITIMER (Astra R4-1, Fable 2) | §2.4 and BT5 corrected: fast trip → ~30 µs → current-limited operation, which latches only at **thermal shutdown**. The ITIMER/breaker latch applies to moderate overload only. |
| PG with PGTH on 3.3 V can read high while not conducting (Astra R4-2, Fable 3) | **PGTH now comes from OUT** (TI §8.2.2.4; r4.2 values in §0g). PG is documented as a status flag, not proof of conduction (§4a). |
| 470A is not an order-time drop-in (Astra R4-3) | The fallback now needs its own BOM and its own BT5 pass criteria (§2.4). |
| BT5 back-to-back trips; shorter blanking on closely spaced overloads; peak current (Astra R4-4, Fable 6) | BT5 resets with no load and waits ≥ 100 ms for ITIMER to recharge before each step. A pulse-train case is added. Gate 0 limits peaks to < 6.4 A (2 × I_LIM min). |
| C_BULK: weak part, overdamping claim backwards, reverse bias forbidden by the maker (Fable 1, Astra R4-5/6) | **C_BULK → Panasonic EEE-FT1V470AR 47 µF/35 V, 0.36 Ω (C193627)**, fed through **D_BULK (SS34, Basic)** as an RCD clamp (r4.2 adds the bleed resistor, §0g). |
| BT6 started already reverse-blocking (Astra R4-7) | BT6b: start while charging a battery emulator, then unplug J1. |
| Silk letter gaps 0.05 mm (Astra R4-8) | Letter pitch 0.87 mm: ≥ 0.17 mm clear between strokes. |
| Box fit check only proves Y alignment; PCB corners clear lid bosses by 0.3 mm (Astra R4-9, Fable 4) | Fit check renamed and J2 width set to the 13.3 mm footprint envelope (0.85 mm margin). Bosses are shaved to board + 0.6 mm from the standoff tops up; standoffs are untouched (verified at Z 8.5). Closed-lid plug insertion is now a Gate 0 physical check. |
| U1.IN not scoped during trips; 20 V hot plug (Fable 5) | BT5 scopes U1.IN (≤ 25 V); BT1b adds a 20 V-brick hot plug. |
| Unlabelled count, stale pour area (Astra R4-10, Fable 7/8) | Corrected. |
| Router took a bottom-layer shortcut under U1 and isolated U1.8's GND via (found while re-routing r4.1) | Bottom-layer keepout for signal nets under the OUT side of U1. The Gerber rasterizer caught it before export. |

### 0g. r4.2 (Astra R5 8/10) → resolution
| R5 | Finding | Resolution |
|---|---|---|
| 1 | The clamp had no discharge path: it holds the highest peak seen, so its clamping level ratchets up with repeated plugs (Astra's illustrative sim: 21 V → 28.7 V by plug 10) | **`R_BULK` 10k from C_BULK+ to GND.** C_BULK now sits at VIN − VF, so D_BULK is already conducting a 1.5 mA bias and clamps any overshoot above VIN. After an event, the excess bleeds off in ≈ 0.9 s (*estimate*). R_BULK dissipates 62 mW at 25 V. BT1b now scopes BULK_P and U1.IN over cold **and** 1 s-repeat plugs until the peaks converge, including the 21 V corner with the belly closed. |
| 2 | "Never reverse-biased" was not established (a floating BULK_P) | With the input reversed, D_BULK blocks and R_BULK pulls BULK_P to GND, so BULK_P is bounded between VBUS_15V and 0 V. D_INCL limits VBUS_15V to −0.3 V worst case; it is millivolts in practice. BT10 probes across C_BULK (pass ≥ −0.1 V). |
| 3 | BT6b source voltage could not draw forward charge | BT6b uses a **source/sink** battery emulator at 14.0 V, sinking a verified 1–3 A into J2. |
| 4 | The pulse train never stressed ITIMER recharge (3 ms gap = 20 τ) | Separated-pulse control kept; added a 2 ms on / 0.2 ms off train with ITIMER captured. |
| 5 | PG rows | Reverse-current row → **PG L after deglitch** (TI Table 7-5). §4a describes hysteresis and deglitch. BT2 is qualified on measured IN/OUT, not PG edges. |
| 6 | An open PGTH bottom resistor exposes PGTH to robot voltage | Bottom leg split: `R_PGTH_B1 ‖ R_PGTH_B2` (10k ‖ 10k) with `R_PGTH_T` 47k. PG rises at 11.98–13.07 V and falls at 10.90–11.93 V on OUT. PGTH is 3.50 V at 35.5 V OUT, and 6.38 V with one bottom resistor open at the 35.5 V full-Ipp TVS clamp (6.5 V abs max). |
| 7 | `Q` glyph tail broke the letter spacing | Glyph clipped to its box. The generator now asserts every stroke stays in the unit box. |
| 8 | Idle pad bias ignored the PGTH divider | Model: 24.7 mV idle. BT6 J2 budget now includes the divider's 0.32 mA. |
| 9 | Stale figures | Refreshed from the r4.2 report (below). |

**Fable tie-breaker on r4.2: 9/10, SHIP-TO-USER.** Its re-run lumped model of the real RCD topology (estimates) puts the U1.IN peak at:

| Case | U1.IN peak |
|---|---|
| Cold plug | 15.7–19.0 V |
| Worst re-plug gap | 16.5–21.5 V |
| Contact bounce under load | 18.3–24.3 V |
| 22 A fast trip | 20.1–26.4 V |
| 21 V brick | 21.0–26.2 V (one 28.6 V corner) |

Its follow-ups are all applied:
- 0.1 s re-plug and plug-wiggle cases added to BT1b.
- Decay-time wording fixed (~2 s hot).
- Reverse bound reworded.
- BULK_P moved to the 0.50 mm trace class.
- "OUT/10.4" text fixed.
- J1's pin-1 dot no longer lands on C_BULK's body. |

Generator: [`generate_modular_base_v18.py`](../scripts/generate_modular_base_v18.py). Every number below comes from `netlist_verified.json`. Values marked *estimate* are not guarantees.

---

## 0. r2 change log (Astra R1 + Fable oracle) (review findings → resolution)

| # | Finding (source) | r2 resolution |
|---|---|---|
| 1 | Reversed brick (`J1 = −15 V`) with a live robot (`OUT = +16 V`) puts `31 V` across U1. A −5 % reversed brick is also below the `−15 V` limit (Astra) | **`Q_REV` CJQ13P04** (`C504129`, −40 V, ±20 V Vgs) series P-FET between the fuse and U1. Gate divider is 100k/100k. Reversed input → Q_REV off. U1.IN is bounded by **`D_INCL` (SS34, GND→VBUS_15V)** to about −0.3 V, against an allowed `−4.2 V`. Without the clamp, the datasheet's 100 µA hot leakage bound would give −1.95 V. |
| 2 | Interlock is a veto, not fail-dead; Q_BELLY gate sits directly on J3.1 (Fable) | **Channel A added:** `BELLY_OK → 10k → Q_UVN (MMBT3904) → 47k → Q_UVP (MMBT5401, 150 V PNP)` feeds the UVLO divider. Any open part or a dead 3V3 rail gives `EN = 0 V`. Channel B (Q_BELLY/Q_EN_SHUNT veto) is unchanged. `R_QB = 10k` in series with the Q_BELLY gate. |
| 3 | OVLO margin depended on an unverified D_LDO VF of ≥122 mV (Astra) | OVLO is now **20.0k / (2.70k ‖ 3.00k) taken straight off `VBUS_15V`** (all Basic). No diode term remains. |
| 4 | "500 ns latch-off", "dVdt on every enable", "±6 % IMON", "TRCB −4 mV", 74.5 °C/W "2-layer" (both) | All rewritten from TI SLVSFC9C (May 2026). See §2 and the fault table. |
| 5 | Wrong-brick tolerance overstated (both) | 19 V is **not guaranteed** to be rejected; 24 V is **unsupported**; 20 V is rejected. See §2.2. |
| 6 | 0.30 mm × 1.75 mm power necks are the only heat path; no pours (Fable) | 0.30 mm necks now end ≤0.65 mm past the bar ends and flare at 45° into **top IN/OUT rings (102 / 105 mm²) and bottom spreaders (96 / 90 mm²)** with **10 + 10 thermal vias** (0.8/0.4 mm). |
| 7 | C_IN 12 mm and D_OUT 17 mm from U1, with GND 32 mm away through 4 vias (Fable) | C_IN, C_OUT and D_OUT sit on the flares. Each GND end has its own 0.8/0.4 via to the bottom bus/plane. GND planes now cover both layers. |
| 8 | U1 mask 0.06 mm leaves 0.08 mm webs; signal-pin paste only 68 % of TI (both) | U1 mask expansion is **0.04 mm → 0.12 mm minimum web**, re-measured from `.gts`. Signal pins get the full **0.60 × 0.25 mm** paste. The verifier re-reads all **16** U1 paste openings from `.gtp` (count, size, position). |
| 9 | Gerbers draw with D01 but never set G01 (Astra) | `G01*` in every layer header. The verifier now rejects any file whose first `D01` comes before `G01`. |
| 10 | VPAD_SNS on the header connects straight to the BAV99/+3V3 node (Astra) | `R_VPAD_ISO = 10k`. At a 5 V misdrive, ≤0.11 mA back-feeds +3V3. |
| 11 | Cold-break "57 µs worst case" was not established (Astra) | Replaced by a *typical estimate* (~102 µs) plus a **mechanical lead requirement**. BT4 now measures pogo current at separation. |

### 0b. r3 (Astra R2, 6/10) → resolution

| R2 | Finding | r3 resolution |
|---|---|---|
| 1 | LED_LIVE placed backwards: C2286 pad 1 is the **anode** (+X) | Copper unchanged (cathode pad on GND at −X). Pin numbers now follow the library (1 = A, 2 = K), **CPL 0°**, and the silk cathode bar is on pad 2. The pin-vector check uses the corrected vector. **BT1c** adds a positive "LED lights" test. |
| 2 | Reverse-input voltage bound was not established; the precharged case was ignored | Added `D_INCL` SS34 clamp. The bound now uses I_DSS = 100 µA and resistors at +1 %. Precharged reversal: \|Vds\| = 31.5 V < 40 V. A rated-Ipp negative surge on a precharged input is stated as **not covered**. |
| 3 | Transient tests could pass abs-max violations | BT1b: IN slew **+100 / −10 V/µs**. BT5: OUT **never < −0.8 V, and < −0.3 V only for < 1 µs**. Fast-trip 500 ns is labelled **typical**. |
| 4 | BT3/BT6/BT10 criteria conflict with the circuit | BT3 measures the capacitor-branch current. BT6/BT10 separate J2 load current from current reaching J1. The LED-off requirement applies only with J2 unpowered. |
| 5 | Channel-A bias ignored base currents; the single-fault claims were wrong | The model now solves the loaded node (BELLY_OK ≥ 2.41 V, NPN Ib ≥ 0.16 mA). Fault list rewritten (§3). The **bottom legs are split**: `R_UV2A‖R_UV2B` (10k‖10k) and `R_OV2A‖R_OV2B` (2.7k‖3.0k). One open keeps EN ≤ 4.49 V and OVLO ≤ 3.34 V at 25.2 V. |
| 6 | Q_REV R_DS(on) is 22 mΩ max at −4.5 V | Corrected: 0.30 W at 3 A hot (*estimate*). BT9 now specifies ambient and equilibrium. |
| 7 | GND pour entered all three fiducial mask openings | The pour keeps ≥ 1.25 mm from each fiducial centre. The verifier asserts 0 stray copper px inside every opening. |
| 8 | OVLO is only a steady-state cutoff; the ILM range is extrapolated | Both are labelled as such. **BT2b** adds a slow-ramp wrong-brick J2 peak test. |
| 9 | Header injection with base power absent is unspecified | §4a header rules; BT7 tests powered and unpowered separately. |
| 10 | Verifier blind spots | Checks the full U1 paste multiset (position + size of all 16). NC pads count as distinct nets. Any copper island with no pad is rejected. |

### 0c. r3.1 (Astra R3, 7/10) → resolution

| R3 | Finding | Resolution |
|---|---|---|
| 1 | Energised reversal (C_IN still charged) turns Q_REV **on** and dumps C_IN into the brick | **Excluded from the safety claim.** Reversal is qualified only after VBUS_15V < 1 V. Estimated decay after unplug is 0.14 s, ignoring the LDO load. BT10 verifies the initial state; a separate switched-fixture characterisation is optional. |
| 2 | Current into an open J1 is always zero | BT6 records the open-circuit J1 voltage, then the current into J1 held at 0 V by an ammeter after discharge. |
| 3 | HT7533-1 is ±3 %, not ±2 % | Rail at −3 % → BELLY_OK ≥ 2.39 V and NPN Ib ≥ 0.157 mA. This is a **room-temperature estimate**. |
| 4 | Threshold sweep ignored resistor TCR | The window is now 1 % + 100 ppm/°C × 45 °C = ±1.45 % per arm, in opposite directions. OVLO fall min is 15.78 V and rise max 18.95 V; margins over 15.75/19.00 V are thin (30/50 mV). |
| 5 | Header contract missed J_EXP_A.6/.7; BT7 cited a non-existent LDO limit | §4a now covers every pin; BT7 gets a numeric limit. |
| 6 | BT4 could pass without proving cold break | Requires ~3 A forward before lift, an independent separation timestamp, and current inside ±50 mA **before** separation. |
| 7 | Stale labels and C_UV location | Fixed. |

---

## 1. Power path

`J1 (barrel) → F1 5 A → [D1 SMBJ22CA to GND] → Q_REV (P-FET, D→S) → C_IN + U1 IN → U1 OUT → C_OUT + D_OUT + D2 → J2 (XT30)`

| Ref | Part | LCSC | Tier | Role |
|---|---|---|---|---|
| F1 | 0451005.MRL 5 A | C48467 | Ext | Backup fuse (≥ I_LIM max 4.03 A) |
| D1, D2 | SMBJ22CA bidir | C19077577 | Pref | Input / output TVS |
| **Q_REV** | **CJQ13P04 −40 V SOP-8** | **C504129** | **Ext (new)** | Reverse-input blocker. `R_DS(on)` max is 15 mΩ at −10 V and 22 mΩ at −4.5 V. About 0.30 W at 3 A hot (*estimate*). |
| U1 | **TPS259474LRPWR** (circuit-breaker, latch-off) | **C2864845** | Ext | eFuse, CPL 180°. TPS259470A/L fit the same copper (§0e). |
| **C_BULK** | 47 µF/35 V low-Z alu (Panasonic FT, 0.36 Ω) | C193627 | Ext | RCD peak clamp with D_BULK, CPL 0° ("+" at −X) |
| **D_BULK** | SS34 | C8678 | Basic | Feeds C_BULK from VBUS_15V (A = VBUS_15V, K = C_BULK+), CPL 270° |
| **R_BULK** | 10k 0603 | C25804 | Basic | C_BULK bleed to GND (resets the clamp level, holds C_BULK near 0 V on a reversed input) |
| **D_INCL** | SS34 | C8678 | Basic | **U1.IN negative clamp** (A = GND, K = VBUS_15V), CPL 270° |
| C_IN, C_OUT | 2.2 µF/50 V X7R 1206 | C50254 | Basic | On the flares |
| D_OUT | SS34 | C8678 | Basic | Output inductive-kick clamp, ~6 mm copper from OUT |

- **Q_REV gate:** `Vgs = −VIN/2`. That is `−5.35 V` at the UVLO-fall minimum and `−17.9 V` at the 35.5 V TVS clamp (limit ±20 V). `|Vds|` at D1's negative clamp is 35.5 V (limit 40 V).
- **D1 clamp:** 35.5 V is the clamp at the **16.9 A rated Ipp**, above U1.IN's 28 V absolute maximum. The realistic events are the brick-cable inductance ringing against C_IN at hot plug, and the cable current dumped into IN when U1 fast-trips. **D_BULK + C_BULK + R_BULK** form an RCD clamp. R_BULK keeps C_BULK at VIN − VF with D_BULK already conducting, so any overshoot above VIN dumps into the 47 µF / 0.36 Ω. The excess bleeds back off in ≈ 0.9 s, so the level does not ratchet on repeat plugs. Panasonic forbids reverse voltage on its electrolytics: on a reversed input D_BULK blocks and R_BULK pulls C_BULK to GND, so it is bounded between VBUS_15V (≥ −0.3 V via D_INCL) and 0 V, millivolts in practice. BT10 probes it. The clamp level is unproven until **BT1b/BT5** measure it at U1.IN. If either fails, the no-respin fallback is SMBJ20CA (C78414) for D1, after which BT1b and BT5 must be re-run.
- **D_OUT** only handles transients. TI allows −0.3 V DC and −0.8 V for less than 1 µs on OUT. A continuous negative pad voltage (a reversed robot) is outside the rating, so **Gate 0 mechanical polarization stays mandatory**.

## 2. U1 configuration (TI SLVSFC9C, May 2026)

### 2.1 Thresholds (0–70 °C board, ±1 % resistors, TI threshold and leakage limits)
| Function | Network | Fall [WC] | Rise [WC] | Hys min |
|---|---|---|---|---|
| UVLO (via channel-A PNP, Vce(sat) 0.02–0.30 V) | 47.0k / (10.0k ‖ 10.0k) | 11.50 V [10.91, 12.22] | 12.64 V [12.00, 13.37] | 0.66 V |
| OVLO (direct on VBUS_15V) | 20.0k / (2.70k ‖ 3.00k) | 16.43 V [15.78, 17.29] | 18.09 V [17.35, 18.95] | 0.97 V |

Worst-case values include 1 % initial tolerance plus 100 ppm/°C over 25–70 °C in each arm.

At the 35.5 V clamp the EN pin reaches 3.48 V and the OVLO pin 2.40 V (limit 6.5 V). With one bottom-leg resistor open at 25.2 V, EN reaches 4.49 V and OVLO 3.34 V. All thresholds are **steady-state**: a slowly ramping wrong brick passes through the UVLO–OVLO window before OVLO trips (BT2b).

### 2.2 Wrong brick, evaluated at plug-in with no load
- **15 V +5 % (15.75 V):** enables, because the OVLO fall minimum is 15.78 V (30 mV margin).
- **19 V −5 % (18.05 V):** **not guaranteed cut off** (OVLO rise maximum 18.95 V). Unsupported.
- **20 V −5 % (19.00 V):** cut off in steady state (50 mV margin); U1.IN stays inside its 23 V operating range. A slow ramp may briefly energise J2 first (BT2b).
- **24 V:** **unsupported**. It is above U1's 23 V operating limit, and at +5 % (25.2 V) it is above D1's 24.4 V minimum breakdown, so the TVS may conduct until F1 clears.
- **Reversed 15 V brick:** blocked by Q_REV, with or without a docked robot, **provided VBUS_15V has discharged below 1 V first** (≈0.14 s after unplug at room temperature, up to ~2 s hot, *estimate*). An energised reversal is excluded (§0c). To be verified by BT10.

### 2.3 Current limit, IMON, dVdt
- `R_ILM = 1.00k ‖ 10.0k = 909 Ω`, inside TI's 549–6650 Ω range. `I_LIM = 3.67 A` nominal, **[3.22, 4.03] A**. That range is **extrapolated** from TI's 750 Ω row (−11.1 %/+8.7 %) with ±1 % resistors; TI has no tabulated 909 Ω point.
- **IMON:** `V_ILM = I × G_IMON × R_ILM`. Gain 0.1655 V/A typical. **0.446–0.551 V at 3 A** (165–200 µA/A, ±1 %) before ADC error, about −10 %/+11 %. `R_IMON_S = 33k` isolates the header. A header short to GND raises I_LIM by 2.75 %.
- **dVdt:** TI Eq. 4 gives `SR = 2000 / C[pF] = 2.0 V/ms` → **7.5 ms** to 15 V and **0.204 A** inrush into 102 µF. Scaled by the I_dVdt spread and ±10 % C, the range is 3.9–22.5 ms and ≤0.39 A (*estimate*).
- **dVdt:** the TPS259474 restarts **with dVdt** after an OVLO recovery (the 470x would bypass it). After a fast-trip retry it restarts current-limited. Belly-bounce re-enables use dVdt.
- **ITIMER:** `C_ITIMER = 10 nF` → overload blanking **8.4 ms typ (4.6–16 ms)**. A load between I_LIM and 2×I_LIM is passed for that time; the breaker then opens and latches. During blanking at 2×I_LIM max, U1 dissipates ≤ 2.9 W for ≤ 16 ms.

### 2.4 Fault behaviour (TPS259474**L**, fitted)
| Event | U1 response | PG (J_EXP_B.1) | Latched |
|---|---|---|---|
| Overload, I_LIM < I < 2×I_LIM | Passed for the ITIMER blanking (4.6–16 ms from a fully recharged timer; shorter if overloads repeat), then the circuit breaker opens (t_CB 2 µs) | L | **Yes** |
| Hard short (> 2×I_LIM or > 22 A) | Fast trip 500 ns **typical** (TI gives no maximum), ~30 µs off, then **current-limited operation** (TI Table 7-3: the short itself is not latched) until thermal shutdown | Depends on PGTH: with OUT pulled near 0 V, PGTH < V_PGTH(F) → L | **Yes, via thermal shutdown** |
| Thermal shutdown (TSD 154 °C) | Off | L | **Yes** |
| Reverse current (OUT > IN + 29 mV typ) | BFET off in ~1 µs typ | L after t_PGD deglitch (TI Table 7-5) | No |
| UVLO / reverse input | Off | L | No |
| OVLO | Off; recovery uses dVdt | L **only if PGTH < V_PGTH(F)**: a docked robot holding OUT high can keep PG H | No |

**PG is a status flag, not proof of conduction.** Stage 2 must cross-check `VPAD_SNS_EXP` (output voltage), `VBUS_SNS` (input) and `IMON_ADC` before acting on it.

**Clearing a latch:** EN below V_SD(F) (0.45 V minimum threshold). Lifting the robot opens the belly switch, and both interlock channels pull EN to ~0 V. A SMART_DISABLE pulse or unplugging J1 also clears it.

**470A fallback (not a drop-in for the qualified BOM):** TPS259470ARPWR (C3662799) fits the same copper, but it actively limits a moderate overload instead of breaking the circuit, and it hiccups on thermal shutdown. Its pin 3 AUXOFF can stay high during a short or reverse blocking, and its pin 4 becomes FLT (open drain, loaded by the PGTH divider, not exported). Using it requires a separate BOM revision and re-running BT5 against 470A behaviour.

**Reverse blocking does not discharge the input.** After J1 is unplugged with a robot docked, `C_IN` decays through `R_QG1+R_QG2 ‖ OVLO divider ‖ D_LDO → LDO`: ≈ 0.14 s to < 1 V (*estimate*, ignoring the LDO load). C_BULK drains through R_BULK (τ ≈ 0.47 s). While it drains, D_BULK reverse leakage back-feeds VBUS_15V, so the decay can stretch toward ~2 s when hot (*estimate*). BT6 measures this.

### 2.5 Thermal
At 3 A, U1 dissipates **0.25 W typical / 0.405 W maximum** (R_ON ≤ 45 mΩ). TI's 74.5 °C/W is for a **JEDEC 4-layer** board and does not apply here. No junction-temperature claim is made; **BT9 qualifies it in the closed enclosure.**

## 3. Belly interlock (two independent channels + Stage-2 inhibit)
- **Channel A (feed):** `BELLY_OK` → `R_UVN 10k` → `Q_UVN` gives Ib ≥ 0.157 mA. BELLY_OK is ≥ 2.39 V with all three switches closed (room-temperature estimate), solved with the 3.3 V −3 % rail (HT7533-1), 220 Ω +1 %, three 2.2k pull-downs and both 10k base paths. Its collector sinks 0.23 mA at 12 V through `R_UVP_B 47k` from the `Q_UVP` base (`R_UVP_BE 100k`). Q_UVP saturates (Ib 0.225 mA for a 0.233 mA load) and feeds `R_UV1`. When off, EN ≤ 0.8 mV, which is below V_SD(F).
- **Channel B (veto):** `R_EN_PU 47k / R_EN_PD 15k` from VBUS_PROT bias `EN_SHUNT_G` (2.77 V min at 12 V, 8.68 V max at 35.5 V). `Q_BELLY` (gate via `R_QB 10k`) must be on for `Q_EN_SHUNT` to release EN.
- **Stage 2:** `SMART_DISABLE` → `Q_INH` is a third wired-OR pull-down. It can only disable.
- **Single faults:**
  - An open in the channel-A feed path (`R_UVN`, `Q_UVN`, `R_UVP_B`, `Q_UVP`, `R_UV1`) → EN stays low (dead).
  - An open `R_UVP_BE` does **not** disable the dock. Off-state is then held only by Q_UVP leakage (ICBO × β into 5 kΩ, ≈ 50 mV < V_SD).
  - A shorted Q_UVP or Q_UVN → channel B still vetoes.
  - Channel B opens (`R_EN_PU`, `Q_EN_SHUNT`, `Q_BELLY`) → channel A still needs BELLY_OK.
  - One open bottom-leg resistor (`R_UV2A/B`, `R_OV2A/B`) shifts that threshold but keeps the pin < 6.5 V.
  - **Common cause:** `BELLY_OK` itself held high (a J3.1 short to +3V3_SW; pins 1 and 3 are not adjacent).
- **Cold break:** belly opens → HFET off ≈ **102 µs typical (*estimate*)**. That is BELLY_OK RC + 10k gate RC + Q_EN_SHUNT + TI `t_D,OFF` 25 µs typ, and TI gives no maximum. The robot's pads stay at battery voltage after U1 turns off, so the requirement is **pogo current = 0 at separation**. **Mechanical requirement:** the belly switch opens **≥ 1.0 ms before pogo separation at maximum lift speed**. A short belly bounce may never pull EN low; that is harmless while the pogo pins stay in contact.

## 4. Layout (2-layer, 1 oz)
- **U1 at (45, 20), rotated 180°.** IN and OUT bars exit through 0.30 mm necks (0.20 mm apart) that start flaring 45° outward 0.15 mm past the corner tabs, into:
  - top IN ring 102 mm² and OUT ring 94.7 mm² (small notch for R_PGTH_B2);
  - bottom spreaders 96 / 90 mm²;
  - 10 + 10 thermal vias (0.8/0.4 mm).
- **Pockets inside the rings** hold the TI "close to pin" parts. OUT side: C_DVDT, R_IMON_S, R_ILM1/2, C_ITIMER. IN side: R_OV1, R_OV2A/B, R_UV2A. R_UV2B and C_UV sit on the EN net outside the ring, at (48.5, 29) and (40, 31). Each pocket has grid vias to a local GND fill.
- **GND:** a 2.2 mm bottom return bus runs J2.1 → J1.2. Bottom and top GND planes (4088 / 3432 mm²) are added after routing. Small SMT GND pads are relieved and via-dropped. THT GND pins join the planes through 0.50 mm relief spokes (2–8 per pin). Copper keeps ≥ 2.4 mm from the M3 holes (washer keepout).
- **Verified on the exported files:**
  - Exact-geometry DRC: minimum copper clearance 0.184 mm, ≥ 0.5 mm to the board edge, drill-to-drill ≥ 0.400 mm, minimum mask web 0.12 mm.
  - 25 px/mm Gerber rasterizer: **0 opens / 0 shorts / 0 silk-on-pad**. This also proves GND-plane connectivity.
  - 75/75 BOM↔CPL parity, 0 floating islands, 0 dangling trace ends, 0 single-sided vias, 0 stray copper in fiducial openings, and EasyEDA Pin-1 vectors on all polarized parts (incl. U1 C2864845, C_BULK C193627, D_BULK, Q_REV, Q_UVP).
  - Bottom-layer signal keepout under the OUT side of U1 keeps U1.8's GND via on the pocket plane.
- **Mechanics** are unchanged: 88 × 60 mm, 4× M3 on 80 × 52 mm, and the J1/J2/J3/header positions, so it fits the v16 box. Print `beni_dock_v18_ctrl_box.stl` instead: the same box without the unused +Y USB-C window, and with the lid-screw bosses shaved to board + 0.6 mm above the standoffs. Unshaved, the PCB corners cleared them by only 0.3 mm. Lateral (Y) alignment of J1/J2/J3 to their cutouts is checked: margins 3.0 / 0.85 / 2.55 mm, using the 13.3 mm XT30 footprint envelope. Plug insertion with the lid fitted is **not** modelled; it is a Gate 0 physical check.

## 4a. Expansion header rules
Stage 2 must configure **every sense/telemetry pin as an input (high-impedance) by default**, whether the base is powered or not:

| Pin | Net | Rule |
|---|---|---|
| J_EXP_A.1 | VBUS_EXP (PTC) | Power **out** of the base: about 14.5 V (up to 25 V with a wrong brick). Budget ≤ 150 mA; the 250 mA PTC hold current derates when warm. Never drive. |
| J_EXP_A.3, J_EXP_B.5 | GND | — |
| J_EXP_A.4 | SMART_DISABLE | **The only pin Stage 2 may drive** (0–3.3 V, any time). It only pulls EN down. |
| J_EXP_A.5 | BELLY_TEL_N | Open-collector input to Stage 2; pull-up on Stage 2 only. |
| J_EXP_A.6/.7 | SW_WL_1K / SW_WR_1K | Input only. Driven high with the wheel switch closed, it back-feeds +3V3_SYS through 1 kΩ + switch + 220 Ω. |
| J_EXP_B.1 | EFUSE_PG | Input only. Open-drain status with a 10 kΩ pull-up to +3V3_SYS. It asserts t_PGA after U1 completes inrush with OUT > 11.98–13.07 V, and drops t_PGD after a fault or OUT < 10.90–11.93 V. These bands overlap the UVLO bands, so PG is not a UVLO measurement. It is not proof of conduction (a docked robot can hold OUT up), so cross-check with J_EXP_B.2/.3/.4. |
| J_EXP_B.2/.3/.4 | VBUS_SNS / VPAD_SNS_EXP / IMON_ADC | ADC inputs only. |

## 4b. Assembly note
THT GND pins (J1.2, J2.1, J3.2, J_EXP_A.3, J_EXP_B.5) join the planes through relief spokes, so they hand-solder normally. J2.1 and J1.2 also connect to the 2.2 mm bottom return bus, so use a hotter tip on those two.

## 5. BOM / JLCPCB
- **SMT:** 75 parts, 31 SKUs: 25 Basic, 1 Preferred (SMBJ22CA) and **5 Extended**: U1, F1, PTC_EXP, Q_REV, C_BULK (≈ $3 setup each).
- **Stock (checked 2026-11-29):** U1 C2864845 5,610; C_BULK C193627 3,030; F1 C48467 16k; Q_REV C504129 17k. Re-check U1 and C_BULK at checkout. If U1 is gone, the 470A is a **separate BOM revision**, not a silent swap (§2.4).
- **Two upload sets** in `pcb/modular_base_v18_88x60mm/`:
  - `bom_jlcpcb.csv` + `cpl_jlcpcb.csv`: SMT only. You hand-solder J1, J2, J3, J_EXP_A and J_EXP_B (`bom_tht_user.csv`).
  - `bom_jlcpcb_full.csv` + `cpl_jlcpcb_full.csv`: SMT + the five THT connectors for **JLC through-hole assembly** (delivered fully assembled).
- **THT library check:** each connector's EasyEDA footprint was matched pad-for-pad to our copper (rotation + origin in the full CPL). J1's library footprint is the older XKB rev A0 (6.0 mm pitch); our copper follows XKB rev A1 (2025-04-22, 5.90 mm). Mapped onto ours it is within 0.07 mm, inside the 1.0 × 3.5 mm slots, but JLC's 3D preview of J1 may sit a hair off.
- **Order options:**
  - **PCB:** 2 layers, FR-4, 1.6 mm, 1 oz copper, **ENIG** (not HASL: 0.45 mm-pitch QFN with 0.20 mm IN–OUT gaps), **green** mask (JLC's 0.10 mm minimum dam; U1 webs are 0.12 mm), white silk.
  - **PCBA:** top side. Tick **"Confirm Parts Placement"**. For the full set, enable through-hole assembly; JLC may require Standard rather than Economic PCBA for it.
  - Stencil 0.10–0.12 mm. Accept JLC's U1 DFM note only if it keeps the split IN/OUT apertures.

## 6. Gate 0 & bench qualification (`BT0–BT10`)

> **STOP — do not connect Beni until Gate 0 and BT0–BT10 pass on a current-limited bench supply.**

**Gate 0 (before ordering)**
1. Measure the real 15 V brick's no-load voltage; it must be ≤ 15.75 V because the OVLO recovery minimum is 15.78 V. Record the highest voltage Beni's pads tolerate, since a 19 V-class brick may not be cut off.
2. Measure Beni's charge-pad polarity and V_OC, any backfeed (diode/FET), and charge current. Requirements:
   - Steady current ≤ 3.0 A (I_LIM min 3.22 A).
   - Any excursion above 3.2 A must last < 4.6 ms (minimum ITIMER blanking), counting repeated excursions together, since closely spaced overloads get shorter blanking. Otherwise the breaker latches.
   - No peak may reach 6.4 A (2 × I_LIM min), which triggers the fast trip.
   - If excursions last about 3 ms or more, fit 22 nF for C_ITIMER (C21122, Basic 0603; BOM-only change, blanking 10–35 ms) before ordering.
3. Confirm the cradle keying physically prevents reversed pad contact (BT0).
4. Confirm the belly switch opens ≥ 1.0 ms before pogo separation at maximum lift speed.
5. Print `beni_dock_v18_ctrl_box.stl` and the lid, drop the bare PCB onto the standoffs, fit the lid, and fully insert the real barrel plug, XT30 plug and JST-XH plug.
6. In JLC's Gerber viewer, confirm the three J1 G85 slots (1.0 × 3.5 mm) render as slots. The brick plug must be 5.5 × 2.1 mm, centre-positive.
7. In the JLC 3D preview, check:
   - Pin-1 marks for U1 (180°), Q_REV (270°, pin 1 top-left) and Q_UVP/Q_UVN (270°).
   - C_BULK "+" (pad 1) on the left (−X), toward D_BULK. D_BULK cathode at the top (+Y), toward D_LDO.
   - Cathodes on D_OUT and D_INCL (270°, cathode up) and on **LED_LIVE (0°, cathode on the left / GND pad)**.

**Bench tests**
**BT0 and BT1 run on every assembled board**, not a sample: an IN–OUT solder bridge under U1 would bypass the interlock.
- **BT0 — continuity:** ohm out VBUS_IN, VBUS_FUSED, VBUS_15V, VPOGO_PLUS and GND unpowered; no shorts.
- **BT1 — empty-dock hot plug:** 15 V into J1 with J3 open. `VPOGO_PLUS ≤ 150 mV` (the designed idle bias is 24.7 mV, plus U1 off-state leakage into 33k ‖ 52k) and the LED stays off. Scope +3V3_SYS for oscillation (≤ 50 mV p-p).
  - **BT1b:** with the real brick and a 1.8 m lead, scope **U1.IN (pin-5 flare) and BULK_P**. Run a cold plug (C_BULK discharged), then 10 plugs at 1 s intervals, continuing until successive peaks stop rising; also do 10 unplugs.
    - Pass: every peak ≤ 25 V; rising slew ≤ +100 V/µs and falling slew ≥ −10 V/µs (TI abs max), including ringing; BULK_P returns to VIN − VF between plugs.
    - Add the worst-stress cases (C_IN empty, C_BULK still charged): 10 re-plugs with a ~0.1 s gap (or a relay-chopped input, 100 ms off), and a plug wiggle at 3 A load. Same pass limits.
    - Repeat at the **21 V corner** (20 V brick +5 %, or a 21 V bench source through the same lead) **with the belly closed**. Pass: peak ≤ 28 V, and OUT measured off (OVLO), not merely "no robot power".
    - Re-run BT1b after any D1, D_BULK, C_BULK or R_BULK change.
  - **BT1c:** belly closed and 15 V on J1 → `LED_LIVE` **lights**. Then remove J1 and drive J2 from a 15 V bench supply → the LED lights again (polarity check).
- **BT2 — window:** belly closed; sweep 0 → 21 → 0 V. Turns on in [12.00, 13.37] V and off in [10.91, 12.22] V. OVLO trips off in [17.35, 18.95] V and recovers in [15.78, 17.29] V. Off at 19.5 V and 20.0 V. Qualify every threshold on measured IN and OUT voltages, not PG edges. Record PG (J_EXP_B.1) during the OVLO shutdown, with J2 open and with J2 held at 16.8 V, for information. **Do not apply 24 V.**
  - **BT2b:** with a robot emulator on J2, ramp J1 0 → 20 V at 1 V/s and record the J2 peak. If the robot must never see the 13–18.8 V excursion of a slowly ramping wrong brick, this result decides whether a firmware or mechanical lockout is needed.
- **BT3 — dVdt & bounce:** 100 µF ‖ 15 Ω load; toggle BELLY_OK at 20 Hz. Measure the **capacitor-branch current**, or total current minus V_OUT/15 Ω. Each enable ramps in 3.9–22.5 ms with ≤ 0.4 A capacitor peak. Separately, cause an OVLO excursion while docked: the restart must be dVdt-limited (≤ 0.4 A capacitor peak). Also hot-plug the real brick with the emulator docked and record the J2 inrush.
- **BT4 — cold break:** robot emulator = 3 A electronic load plus 100 µF, with **no** reverse-blocking diode in the emulator.
  - Confirm a forward pogo current of 3.0 ± 0.2 A before lift.
  - Lift at maximum speed and timestamp contact separation independently (a separate continuity sense line on a pogo pin, or a high-speed camera synced to the scope).
  - Pass: pogo current enters ±50 mA **before** the separation timestamp and stays there.
  - Record the margin (separation time minus the current-zero time) and the BELLY_OK → I = 0 latency (expect ~100 µs).
- **BT5 — I_LIM / IMON / breaker.** Before **every** step: remove the load, reset (belly open/close), wait ≥ 100 ms for ITIMER to recharge, then confirm the output is up with PG H. Measure switch current with a probe and OUT and U1.IN with a scope; a low OUT voltage alone does not prove shutdown.
  - **Ramp:** ramp the load slowly to 3.0 A. `IMON_ADC` reads 0.446–0.551 V and PG stays H.
  - **Limit:** keep ramping at ≤ 0.1 A/s until the breaker trips. The trip current is I_LIM; pass: [3.22, 4.03] A. Current falls to ≤ 1 mA and stays there (latched).
  - **Overload timing:** step from 0 to 1.2 × the measured I_LIM. Pass: current flows for 4.6–16 ms, then the breaker trips and latches.
  - **Transient:** a single 2 ms pulse at 1.2 × I_LIM must pass without tripping.
  - **Separated pulses (control):** 2 ms pulses at 1.2 × I_LIM every 5 ms (the gap is ≈ 20 ITIMER recharge time constants). Pass: no trip over 100 pulses.
  - **Tight train:** 2 ms on / 0.2 ms off at 1.2 × I_LIM, with ITIMER (C_ITIMER node) on the scope. Record the incomplete recharge and the pulse count to the trip. Pass: it trips and latches; record the cumulative over-limit time at the trip.
  - **Hard short (moderate source):** record the fast trip (~500 ns typ), the ~30 µs off-time and the current-limited phase (current ≈ I_LIM, not zero) up to thermal shutdown. Pass: thermal shutdown is reached and current falls to ≤ 1 mA. Then **remove the short without touching EN or J1**: the output must stay off (latched). Record the time to shutdown.
  - **Resets:** a latched trip clears with a belly open/close and, separately, with a SMART_DISABLE pulse. Each must restart with dVdt.
  - Scope U1.OUT through every trip. Pass: **never below −0.8 V**, and below −0.3 V **only for < 1 µs** per excursion. Scope U1.IN through every trip: peak ≤ 25 V.
- **BT6 — unplug with robot docked:** J2 at 16.8 V from a 100 mA-limited supply; unplug J1.
  - Record the J2 supply current: OUT-side loads only (33k bleed ≈ 0.5 mA + PGTH divider ≈ 0.32 mA + LED ≈ 1.4 mA + sense ≈ 0.02 mA), so expect ≤ 2.9 mA.
  - Record the open-circuit J1 voltage and the VBUS_15V decay time to < 1 V (expect ≈ 0.14 s at room temperature, up to ~2 s hot). PG goes L (U1 undervoltage shutdown).
  - After the decay, hold J1 at 0 V through a µA-meter. Pass: **≤ 50 µA** (U1 reverse blocking).
  - **BT6b (charging → unplug):** a **source/sink** battery emulator (2-quadrant supply or SMU) on J2 set to 14.0 V with 100 µF, below the loaded J1-side voltage. Verify a forward current of 1–3 A **into J2**, then unplug J1. Capture the J2 current through the zero crossing, the J1 voltage and the U1.IN decay.
    - Pass: after the zero crossing, the reverse current from the emulator into the board is ≤ 5 mA within 10 µs and settles to the BT6 budget (≤ 2.9 mA, OUT-side loads).
    - After the input has decayed (< 1 V, ≈ 0.14 s at room temperature, up to ~2 s hot), J1 stays < 1 V. Charge stored on the input before that is not backfeed.
- **BT7 — Stage-2 isolation (base powered, then base unpowered):**
  - J_EXP_A.4 high → off immediately and PG = L; J_EXP_A.4 low cannot enable with the belly open.
  - Short J_EXP_B.4 → I_LIM shifts < 3 %.
  - Base powered: drive J_EXP_B.3 to 5 V through 1 kΩ → +3V3_SYS rises < 50 mV.
  - Base unpowered (J1 open): drive J_EXP_B.3, then J_EXP_A.6 with the wheel switch closed, to 3.3 V through 1 kΩ. Pass: +3V3_SYS < 1.0 V, EN < 0.45 V and VPOGO_PLUS < 50 mV.
  - Short VBUS_EXP → PTC trips and nothing else is disturbed.
- **BT8 — J3 short-proof & telemetry:** short J3.3 to GND at 15 V → fail-dead, and R_LDO1/2 and U_LDO stay cool. Driving J_EXP_A.5 cannot raise BELLY_OK.
- **BT9 — thermal soak:** 15 V / 3.0 A in the closed ctrl box at a **measured room ambient**. Run until every temperature changes < 1 °C over 10 min (equilibrium). Pass: **U1 case − ambient ≤ 45 °C** and Q_REV case − ambient ≤ 35 °C. Rated ambient is then the 70 °C board rating minus these rises; publish that number.
- **BT10 — reversed brick:** J1 = −15.75 V (0.5 A limit).
  - Cases: J2 open, and J2 held at +16.8 V. Before each, **confirm VBUS_15V < 1 V** with the scope.
  - Scope U1.IN over the first 1 ms of the reversed plug-in. Gate coupling can briefly turn Q_REV on, and D_INCL carries that pulse. Pass: U1.IN ≥ −1.0 V throughout.
  - Pass: Q_REV stays off, and U1.IN stays in [−0.5, +0.5] V after settling (1 s).
  - J1 current after settling ≤ 50 µA plus the D1 TVS leakage limit (≤ 5 µA at 15.75 V).
  - Energised reversal is excluded and not a pass criterion. Optional characterisation: switch the reversal at 15 V precharge and record Vgs, Vds, J1 current and U1.IN slew.
  - The LED must be off **only in the J2-open case**; with J2 driven, J2 powers it.
  - Probe across C_BULK from a discharged start through a 10 min reversed-input dwell, at room temperature and on a hot plate at 70 °C. Pass: C_BULK voltage ≥ −0.1 V throughout.
