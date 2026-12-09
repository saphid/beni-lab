# BeniDock v16 — Complete Verified Single-`3.3 V`-Rail Electrical Schematic, Pin-Level Netlist & Manufacturing Package

> **v16 Council-Hardened First-Try Build ("Clean & Working First Try Without Overcomplicating Anything"):**
> All active electronics sit on a **single turnkey JLCPCB-assembled `88.0 × 60.0 mm` 2-layer Pod Motherboard** (`pcb/pod_motherboard_88x60mm/`) bolted onto 4 exact M3 heat-set posts (`80.0 × 52.0 mm` pitch) inside the `168.9 cm³` External Control Pod. The **4 documented COTS modules** (`Adafruit HUSB238 #5807`, `Pololu D36V6F3 #3791`, `Adafruit INA260 #4226`, `ESP32-C3 SuperMini`) plug directly into board headers with **zero flying pod jumpers**. Both boards ship with **8-way DRC-verified** (`>= 0.160 mm` copper clearance, `>= 0.407 mm` all-holes drill-to-drill wall clearance, `0` duplicate drills, verified continuous `>= 0.75–1.00 mm` copper across all 5 positive load trunks + `2.00 mm` `16.4 mΩ` bottom `GND` return bus, Pin-1 dots & unidirectional diode cathode bars) RS-274X Gerbers, separate PTH + NPTH Excellon drill files, JLCPCB BOM/CPL CSVs, and verified pin-by-pin netlist JSON.
>
> **Do NOT connect Beni until Gate-0 physical/OEM polarity verification AND Bench Tests T0–T11 pass 100% on an unplugged dummy load.**

---

## 1. Functional Power-Path & Single-`3.3 V`-Rail Block Diagram

```text
USB-C PD 45–65 W Brick (15.0 V / 3.0 A)
  │
  ▼ [88.0 × 60.0 mm 2-Layer Pod Motherboard inside 108 × 78 × 28 mm External Control Pod]
[J1: Adafruit HUSB238 USB-C PD Breakout (#5807; OPEN factory 5V & 1A jumpers, CLOSE 15V, leave 2A OPEN -> 15V/3A!)]
  │  Net: VBUS_FUSE_IN
  ▼
[F1: Littelfuse 0451004.MRL — 4.0 A Fast-Blow 2410 SMD Fuse]
  │
  ▼ Net: VBUS_RAW (+15.0 V nom, 14.25–15.75 V PD spec; survives 21.0 V sustained PD fault!)
  ├── D1: SMCJ20A (1500 W unidir TVS, K=VBUS_RAW, A=GND)
  ├── C1: 2.2 µF / 50 V X7R 1206 (GRM31CR71H225KA88L) ──► GND  (Total USB-C cap <= 9.5 µF <= 10 µF USB-C spec!)
  ├──► R_UV1 (10.0 kΩ), R_OV1 (133 kΩ), R_PU (100 kΩ)  <-- UPSTREAM of U4 INA260 -> ZERO idle shunt bias!
  ├──► [U2: Pololu D36V6F3 (#3791, 4-pin: SHDN=NC, VIN=VBUS_RAW, GND, VOUT=+3V3_SYS; 4–50 V in -> 3.3 V / 600 mA)]
  │       │
  │       ▼ Net: +3V3_SYS (ONLY logic rail on the entire dock!)
  │       ├──► U3 (ESP32-C3 SuperMini 3V3 pin; 5V pin UNCONNECTED; +Y pod USB-C flash cutout @ X=+20 mm)
  │       ├──► U4 (INA260 VCC), U5 (STWD100), U6 (SN74LVC1G74), U7 (TLV7021), U8 (SN74LVC1G17), Div A/B/Vref, R_FLT
  │       └──► J3 Pin 1 (+3V3_SYS) ──► [6-Pin JST-XH Umbilical -> Passive Dock Head]:
  │              ├──► SERIES-NO BELLY PERMISSIVE (broken-wire FAIL-DEAD!):
  │              │      +3V3_SYS -> SW1.COM/NO -> SW2.COM/NO -> J3 Pin 2 (BELLY_OK_3V3; R_PD_BELLY=2.20 kΩ -> 1.50 mA wetting!)
  │              ├──► SW_WL.COM/NO -> J3 Pin 3 (SW_WL; R_PD_WL=2.20 kΩ -> 1.50 mA wetting!)
  │              └──► SW_WR.COM/NO -> J3 Pin 4 (SW_WR; R_PD_WR=2.20 kΩ -> 1.50 mA wetting!)
  │
  └──► [U4: Adafruit INA260 (#4226, 0x40; 36 V / 15 A; integrated 2 mΩ shunt, ZERO rework!)]
          │  VIN+ = VBUS_RAW, VIN- = VBUS_SW
          ▼ Net: VBUS_SW (empty-dock I = U1 I_SD 4.4–28.7 µA -> 0.00 mA on 1.25 mA/LSB!)
          ├── C_U1_IN: 0.1 µF / 50 V X7R 0603 (CC0603KRX7R9BB104) ──► GND (local TI-recommended U1 IN bypass; total USB-C cap <= 9.6 µF < 10 µF!)
       [U1: TI TPS259470LRPWR (VQFN-HR-10, exact TI RPW0010A drawing 4225183/A — NO center GND pad!)]
          │  Pin 5=IN(VBUS_SW, 0.30×2.40 mm bar), Pin 6=OUT(EFUSE_OUT, 0.30×2.40 mm bar), Pin 8=GND (dedicated GND via), Pin 3=AUXOFF(NC), Pin 10=ITIMER(NC)
          │  Pin 1=EN/UVLO: R_UV1(10.0k)/R_UV2(1.10k) = 12.15 V rising UVLO (shunted by Q2 Drain!)
          │  Pin 2=OVLO:    R_OV1(133k)/R_OV2(10.0k)  = 17.16 V rising OVLO
          │  Pin 4=FLT:     R_FLT(10.0k) PU to +3V3_SYS -> ESP32 GPIO20
          │  Pin 7=DVDT:    C_DVDT(470 pF C0G) -> GND (~3.5 ms soft-start ramp)
          │  Pin 9=ILM:     R_ILIM(1.37 kΩ 1%) -> GND (3334 / 1370 = 2.43 A thermal latch-off!)
          ▼ Net: EFUSE_OUT
          ├── D_OUT: B340A-13-F (40 V / 3 A Schottky, K=EFUSE_OUT, A=GND)
          ├── C3: 2.2 µF / 50 V X7R 1206 + R_OB: 10.0 kΩ -> GND
          ▼
       [Q3: Diodes Inc DMP4015SSS-13 (SO-8 -40 V / 11 mΩ P-FET — passive -16.8 V reverse-polarity blocker!)]
          │  Pins 1–3 Source = EFUSE_OUT | Pins 5–8 Drain = VPOGO_PLUS
          │  Pin 4 Gate (Q3_GATE): R_G3 (100 kΩ) -> GND + D_Z2 (BZT52C10, K=EFUSE_OUT, A=Q3_GATE -> V_GS=-10 V ON, 0 V OFF!)
          ▼ Net: VPOGO_PLUS ──► [J2: XT30PW-M -> 18 AWG Silicone -> 5.8×46.0 mm Carrier PCB -> 2× Mill-Max 7939 Pins]
          ├── D2: SMBJ18CA (±18 V bidir TVS) + C4: 0.1 µF/50 V + R_BLEED: 33.0 kΩ -> GND (~94.5 mV idle into 10 MΩ, 23 mV into 10 kΩ!)
          ├──► DIV A (ZERO CAP!): R_P1A(1.00 MΩ) + R_P2A(100 kΩ +3V3) + R_P3A(100 kΩ GND) + D_CL1(BAV199) -> U7 Pin 3 (IN+)
          └──► DIV B (ADC!):      R_P1B(820 kΩ)  + R_P2B(150 kΩ +3V3) + R_P3B(100 kΩ GND) + D_CL2(BAV199) + C_DIVB(10 nF) -> GPIO0
```

---

## 2. Verified Zero-Auto-Re-Arm Hardware Interlock (`U5` + `U7` + `U8` + `U6`)

Every IC pin number below is **datasheet-verified** and matches `pcb/pod_motherboard_88x60mm/netlist_verified.json` 1:1:

```text
  BELLY_OK_3V3 (J3 Pin 2; R_PD_BELLY=2.20 kΩ -> GND)
       │
    R_CLR (10.0 kΩ)
       │
   NET_CLR_N ──┬── C_POR (1.0 nF C0G -> GND; 10 µs power-on clear!)
       │       ├── U5 STWD100NXWY3F Pin 1 (WDO, open-drain; Pin 2=GND, Pin 3=EN=GND, Pin 4=WDI<-GPIO10, Pin 5=+3V3)
       │       └── U7 TLV7021DBVR Pin 1 (OUT, open-drain; Pin 2=GND, Pin 3=IN+<-DIV_A, Pin 4=IN-<-VREF_1V47, Pin 5=+3V3)
       │             [VREF_1V47 = R_REF1(124 kΩ to +3V3) / R_REF2(100 kΩ to GND) = 1.4732 V -> trips @ V_pad = -2.06 V in <1 µs!]
       ▼
  [U8: TI SN74LVC1G17DBVR Schmitt-Trigger Buffer (SOT-23-5; unlimited slow Δt/Δv tolerance -> crisp <4 ns output edge!)]
       │  Pin 1=NC, Pin 2=A(NET_CLR_N), Pin 3=GND, Pin 4=Y(NET_CLR_BUF), Pin 5=+3V3_SYS
       ▼ Net: NET_CLR_BUF ──┬──► ESP32 GPIO3 (CLR_SENSE, FALLING ISR!)
                            └──► U6 Pin 6 (CLR_N, async active-LOW clear!)

  [U6: TI SN74LVC1G74DCTR Hardware Arm Latch (SM8/DCT-8 — EXACT TI SCES794G p.4 PINOUT!)]
       • Pin 1 (CLK)   ◄── ESP32 GPIO1 (ARM_CLK + R_ARM_CLK 10 kΩ PD — single-shot edge ONLY, DECOUPLED from 50 Hz WDI!)
       • Pin 2 (D)     ◄── ESP32 GPIO21 (ARM_D + R_ARM_D 10 kΩ PD)
       • Pin 3 (Q_BAR) ──► NC (unconnected inverted output)
       • Pin 4 (GND)   ──► GND
       • Pin 5 (Q)     ──► Net: U6_Q ──► Q_INV (2N7002K) Pin 1 Gate (+ R_QINV 10 kΩ PD to GND)
       • Pin 6 (CLR_N) ◄── NET_CLR_BUF (crisp <4 ns Schmitt edge from U8!)
       • Pin 7 (PRE_N) ──► +3V3_SYS (HIGH)
       • Pin 8 (VCC)   ──► +3V3_SYS (+ C_U6 0.1 µF)

  [Fail-Dead Stage: Q_INV -> R_PU(VBUS_RAW) + D_Z1 -> Q2 -> U1 Pin 1 EN/UVLO]
       • Q_INV (2N7002K): Pin 1=U6_Q, Pin 2=GND, Pin 3=NET_Q2_GATE
       • NET_Q2_GATE: R_PU (100 kΩ) from VBUS_RAW (+15 V: FAIL-DEAD if +3V3 dies!) + D_Z1 (BZT52C10, K=NET_Q2_GATE, A=GND)
       • Q2 (2N7002K): Pin 1=NET_Q2_GATE, Pin 2=GND, Pin 3=NET_EN_NODE (slams U1 Pin 1 = 0.0 V whenever U6_Q=LOW or +3V3 lost!)
```

### Proof of All 7 Fail-Safe Fault Modes (Including Zero Auto-Re-Arm!)
1. **Boot / Idle:** `C_POR` clears `NET_CLR_N` at power-up → `U8` drives `NET_CLR_BUF = LOW` → **`U6 Pin 5 (Q) = LOW`** → `Q_INV OFF` → `Q2 ON` → `U1 Pin 1 (EN/UVLO) = 0.0 V` (**eFuse DISABLED**).
2. **Belly Switch Lift (`> 0.28 mm`) OR Broken Switch Wire:** Series `SW1.NO + SW2.NO` opens → `BELLY_OK_3V3 = 0 V` via `R_PD_BELLY (2.20 kΩ)` → `U8` clears `U6 Q = LOW` in `< 15 µs` while pogo pins still have `+1.480 mm` (`2.96 ms @ 0.5 m/s`) compression left!
3. **Transient Reverse Polarity (`< -2.06 V`) Recovery — ZERO Auto-Re-Arm:** `U7 (TLV7021)` pulls `NET_CLR_N` LOW in `< 1 µs` → `U8` clears `U6 Q = LOW` AND fires `GPIO3` `FALLING` ISR. Even if the reverse voltage vanishes in `< 1 ms` AND even if the MCU missed the ISR, **`GPIO10 (WDI)` NEVER clocks `U6 Pin 1 (CLK)`**, so **`U6 Q` stays hardware-latched `LOW` permanently** until an explicit host `POST /power?on=1` command!
4. **MCU Frozen + `1 ms` Lift & Reseat:** `1 ms` dip clears `U6 Q = LOW`; reseat restores `NET_CLR_BUF = HIGH`, `GPIO1 (ARM_CLK)` stays LOW → **`U6 Q` stays `LOW` permanently!**
5. **MCU Frozen Without Lifting:** `GPIO10 (WDI)` stops toggling → `U5 (STWD100NXWY3F)` asserts `WDO` LOW inside `71–142 ms` → `U8` clears `U6 Q = LOW` permanently!
6. **`+3V3_SYS` Rail Loss (`Pololu D36V6F3` failure):** `Q_INV` turns OFF → `R_PU (100 kΩ)` from `VBUS_RAW` drives `Q2` Gate to `10 V` (`D_Z1`) → `Q2` slams `U1 EN = 0.0 V`!
7. **Sustained `-16.8 V` Reverse Polarity on Pads:** `Q3 (DMP4015SSS)` (`V_GS = 0 V`) blocks `EFUSE_OUT = 0.00 V`; `U7` holds `NET_CLR_N` LOW; Div B keeps `GPIO0 >= +19.74 mV` (zero negative pin stress!).

---

## 3. Umbilical Pinout & Passive Dock Head Splice Map

Route the umbilical cleanly from the passive pedestal **down through the `Ø14 mm` base cable port → `45°`-gabled under-base channel → twin zip-tie strain-relief slots at `X = 76..82 mm` → open rear exit beneath the bumper** (the above-deck rear pedestal slots remain ventilation/inspection slots only):

| Connector | Pin | Net | Wire Gauge / Color | Dock Head Destination |
| :--- | :-: | :--- | :--- | :--- |
| **`J2` (`XT30PW-M`)** | `2 (+ square)` | `VPOGO_PLUS` | `18 AWG` Silicone Red | Pogo Carrier PCB Pad `W1` (`P1`, `Y = -20.0 mm`, `Ø0.88 mm` PTH `>= 0.80 mm` finished) |
| **`J2` (`XT30PW-M`)** | `1 (- chamfer)` | `GND` | `18 AWG` Silicone Black | Pogo Carrier PCB Pad `W2` (`P2`, `Y = +20.0 mm`, `Ø0.88 mm` PTH `>= 0.80 mm` finished) |
| **`J3` (`S6B-XH-A`)** | `1` | `+3V3_SYS` | `24 AWG` Red | Pedestal splice → `SW1.COM`, `SW_WL.COM`, `SW_WR.COM` |
| **`J3` (`S6B-XH-A`)** | `2` | `BELLY_OK_3V3` | `24 AWG` Yellow | `SW2.NO` (after internal series jumper `SW1.NO -> SW2.COM`!) |
| **`J3` (`S6B-XH-A`)** | `3` | `SW_WL` | `24 AWG` Blue | Left Chock `D2F-01L2` `.NO` (via `45°` under-base groove) |
| **`J3` (`S6B-XH-A`)** | `4` | `SW_WR` | `24 AWG` Green | Right Chock `D2F-01L2` `.NO` (via `45°` under-base groove) |
| **`J3` (`S6B-XH-A`)** | `5` | `GND` | `24 AWG` Black | Optional shield/spare ground (unused by `.NO` switches) |
| **`J3` (`S6B-XH-A`)** | `6` | `NC_KEY` | Empty | Polarizing/key pin |

---

## 4. Complete Exact RefDes BOM (Matches `pcb/pod_motherboard_88x60mm/bom_jlcpcb.csv` 1:1!)

- **Fabrication Packages Ready in Repo:**
  - [`pcb/pod_motherboard_88x60mm/`](../pcb/pod_motherboard_88x60mm/) — `pod_motherboard_88x60mm_gerbers.zip` (RS-274X + separate `*.drl` PTH [`172` unique hits] & `*-NPTH.drl` NPTH [`8` hits], exact TI `RPW0010A` `Y=±0.700 mm` L-corners + two split `0.28×1.06 mm` paste windows per bar, verified continuous `>= 0.75–1.00 mm` copper across all 5 positive load trunks + `2.00 mm` `16.4 mΩ` bottom `GND` return bus, Pin-1 dots & 4 unidirectional diode cathode bars), `bom_jlcpcb.csv`, `cpl_jlcpcb.csv` (`52/52` SMT match), `netlist_verified.json` (`88 × 60 mm`, `28` nets, `0` violations across all 8 DRC checks, `0.160 mm` min copper clearance, `0.407 mm` min drill wall).
  - [`pcb/pogo_carrier_5p8x46mm/`](../pcb/pogo_carrier_5p8x46mm/) — `pogo_carrier_5p8x46mm_gerbers.zip`, `bom_jlcpcb.csv`, `netlist_verified.json` (`5.8 × 46.0 mm`, `40.0 mm` pogo pitch, `Ø0.88 mm` nominal PTH drills [JLCPCB `-0.08/+0.13 mm` tol → `0.80–1.01 mm` finished, always `>= 0.788 mm` min] / `Ø2.60 mm` pads seating Mill-Max `Ø1.83 mm` flange).

| Assembly | RefDes | Qty | Exact Verified MPN / SKU | Value / Function | Package |
| :--- | :--- | :-: | :--- | :--- | :--- |
| **User Module** | `J1` | 1 | `ADAFRUIT-5807` | Adafruit HUSB238 USB-C PD (**open `5V` & `1A`, close `15V`, leave `2A` open → `15 V / 3 A`**; Eagle `MR0` `X4` verified) | `20.32 × 23.50 mm` |
| **User Module** | `U2` | 1 | `POLOLU-3791` | Pololu D36V6F3 (`3.3 V / 600 mA`, `4–50 V` in) | `10.2 × 12.7 mm` |
| **User Module** | `U4` | 1 | `ADAFRUIT-4226` | Adafruit INA260 (`36 V / 15 A`, internal `2 mΩ`) | `22.86 × 22.86 mm` |
| **User Module** | `U3` | 1 | `ESP32-C3-SUPERMINI` | ESP32-C3 SuperMini (`2×8` `0.1"` headers) | `18.0 × 22.5 mm` |
| **User THT** | `J2`, `J3` | 2 | `AMASS-XT30PW-M`, `S6B-XH-A(LF)(SN)` | Horizontal `XT30` (`+MP1/MP2`) + right-angle `JST-XH 6-pin` umbilical | THT |
| **JLCPCB SMT** | `U1` | 1 | `TPS259470LRPWR` | `2.43 A` eFuse (`OVLO 17.16 V`, `UVLO 12.15 V`, exact `RPW0010A` footprint) | `VQFN-HR-10_RPW0010A` |
| **JLCPCB SMT** | `Q3` | 1 | `DMP4015SSS-13` | `-40 V / 11 mΩ` P-FET rev-pol blocker | `SO-8` |
| **JLCPCB SMT** | `U5` | 1 | `STWD100NXWY3F` | `71–142 ms` (`102 ms` typ) open-drain WDT | `SOT-23-5` |
| **JLCPCB SMT** | `U8` | 1 | `SN74LVC1G17DBVR` | Schmitt-trigger buffer (`< 4 ns` `CLR_N` edge) | `SOT-23-5` |
| **JLCPCB SMT** | `U6` | 1 | `SN74LVC1G74DCTR` | `3.3 V` hardware arm latch (exact pinout) | `SM8 / SSOP-8` |
| **JLCPCB SMT** | `U7` | 1 | `TLV7021DBVR` | `260 ns` open-drain rev-pol comparator | `SOT-23-5` |
| **JLCPCB SMT** | `Q2, Q_INV` | 2 | `2N7002K-T1-GE3` | Fail-dead `EN` shunt + inverter | `SOT-23` |
| **JLCPCB SMT** | `F1` | 1 | `0451004.MRL` | `4.0 A` Fast-Blow Fuse | `2410` |
| **JLCPCB SMT** | `D1, D2, D_OUT` | 3 | `SMCJ20A`, `SMBJ18CA`, `B340A-13-F` | Input TVS, pad TVS, output Schottky clamp | `SMC / SMB / SMA` |
| **JLCPCB SMT** | `D_Z1, D_Z2` | 2 | `BZT52C10-7-F` | `10 V` gate clamp Zeners (`Q2` & `Q3`) | `SOD-123` |
| **JLCPCB SMT** | `D_CL1, D_CL2` | 2 | `BAV199-7-F` | Ultra-low-leakage Div A / Div B rail clamps | `SOT-23` |
| **JLCPCB SMT** | **25 Resistors (11 values)** | 25 | Yageo `RC0603FR-07*` (`1%`): `8× 10.0k` (`R_UV1, R_OV2, R_FLT, R_OB, R_CLR, R_ARM_CLK, R_ARM_D, R_QINV`), `6× 100k` (`R_G3, R_P2A, R_P3A, R_REF2, R_P3B, R_PU`), `3× 2.20k` (`R_PD_BELLY, R_PD_WL, R_PD_WR`), `1× 1.10k` (`R_UV2`), `1× 1.37k` (`R_ILIM`), `1× 33.0k` (`R_BLEED`), `1× 124k` (`R_REF1`), `1× 133k` (`R_OV1`), `1× 150k` (`R_P2B`), `1× 820k` (`R_P1B`), `1× 1.00M` (`R_P1A`) | Exact netlist values (`8+6+3+8 = 25` resistors total!) | `0603` |
| **JLCPCB SMT** | **11 Capacitors (4 values)** | 11 | `2× 2.2µF/50V X7R` (`C1, C3`: `GRM31CR71H225KA88L`), `6× 0.1µF/50V X7R` (`C4, C_U1_IN, C_U5, C_U6, C_U7, C_U8`: `CC0603KRX7R9BB104`), `1× 10nF/50V` (`C_DIVB`: `CC0603KRX7R9BB103`), `1× 1.0nF C0G` (`C_POR`: `C0603C102J5GACTU`), `1× 470pF C0G` (`C_DVDT`: `C0603C471J5GACTU`) | Exact decoupling & timing caps (`2+6+1+1+1 = 11` caps total!) | `1206 / 0603` |
| **Dock Head** | `P1–P2`, `SW1–4` | 6 | `2× Mill-Max 7939-1-15-20-89-14-11-0`, `2× Omron D2F-01F`, `2× Omron D2F-01L2` | `40.0 mm` pogo pins + belly/chock roller switches | THT / Wire |

---

## 5. Bench Qualification Matrix (**T0–T11** — Run on Unplugged External Control Pod + Dummy Load BEFORE Connecting Beni!)

| # | Test | Pass Criterion |
| :-: | :--- | :--- |
| **T0** | **USB-C PD (`HUSB238`) & `3.3 V` Buck (`D36V6F3`)** | Negotiates `15.0 V ± 5%` on 2–3 real PD bricks; cold-plug & `2.8 A -> 0 A` load-dump peaks at `U1 IN < 26.0 V`; `D36V6F3 = 3.30 ± 0.08 V` across load/Wi-Fi TX. |
| **T1** | **Empty-Dock Dead Pad & Bleed** | `GET /status` reports `ina260_ok=true`, `i_dock_ma < 5 mA`; `POST /power?on=1` returns `409`; `V_pad <= 0.15 V` (`~95 mV` into `10 MΩ`) and `<= 30 mV` into `10 kΩ` (`I_sc < 5 µA`). |
| **T2** | **Single-Switch & Broken-Wire Fail-Dead** | Pressing only `SW1` or only `SW2` OR unplugging `J3` (`JST-XH`) while armed drops `BELLY_OK_3V3 = 0 V` and cuts `U1 EN < 0.05 V` in `< 50 µs` (`1.50 mA` wetting verified). |
| **T3** | **`+3V3_SYS` Rail-Loss Fail-Safe** | While armed at `15.0 V` (USB unplugged), pull `U2 D36V6F3` → `Q_INV` turns OFF, `R_PU` turns `Q2` HARD ON → `U1 EN < 0.05 V` & pads dead indefinitely. |
| **T4** | **Full Arm + `2.0 A` Soak + Real Wi-Fi Load** | Hold `SW1 + SW2 >= 400 ms`, `POST /power?on=1` into `7.5 Ω` (`2.0 A`), poll HTTP at `10 Hz` + inject slow TCP stalls for `5 min` → **ZERO false watchdog trips**; `INA260` within `±2%`. |
| **T5** | **Current Limit (`R_ILIM = 1.37 kΩ`), `FLT` & Thermal Latch** | `5.0 Ω` pulse regulates inside `2.17–2.70 A`; `0.5 Ω` short keeps `U1 IN < 26 V`, `U1 OUT >= -0.60 V (< 1 µs)`, triggers `FLT` disarm, and hardware latches OFF until `EN` cycles. |
| **T6** | **Disarmed Reverse Polarity (`-16.8 V`)** | Apply `-16.8 V` (`50 mA` limit) to pads: `I < 0.75 mA`, `U1 OUT = 0.00 ± 0.05 V`, `GPIO0 >= +0.01 V` (`+19.7 mV` worst-case), `U7 TLV7021` holds `NET_CLR_N < 0.10 V`. |
| **T7** | **Reverse-Current Blocking** | Armed at `15.0 V`, apply `16.8 V` to pads & cut `15 V` input → backfeed into `VBUS_RAW < 0.1 mA`. |
| **T8** | **Hardware OVLO (`17.16 V`) & `20 V` Survival** | Ramp `15 -> 20.5 V` → hardware `U1` OVLO cuts pads dead inside `16.5–17.9 V`; holds `20.0 V` for `60 s` safely (`D36V6F3` rated `50 V`, `INA260` rated `36 V`). |
| **T9** | **Cold-Break Lift (`0.5 m/s`) & Slide-Off** | Scope **in-line contact current** & differential opening-contact V across `7.5 Ω`, `1 kΩ`, and `10 µF || 1 kΩ` at `0.5 m/s` lift (`+1.48 mm / 2.96 ms` worst-tilt margin): `U1` OFF `< 100 µs`, zero arc noise; abrupt load drop disarms `<= 150 ms`; initial open-load arm times out `<= 950 ms`. |
| **T10** | **Armed Reverse Veto & Zero-Auto-Re-Arm Recovery** | Apply transient `0 -> -5 V -> 0 V` step on `R_P1A` while armed (WITHOUT calling `/power?on=0`): `U7 -> U8` clears `U6 Q = LOW` in `< 2 µs` AND **`U6 Q` STAYS `LOW` PERMANENTLY** after `-5 V` is removed (scope verifies zero re-energization across `>= 500 ms` of `50 Hz` `WDI`!). |
| **T11** | **MCU Freeze (`STWD100`) & Freeze + `1 ms` Reseat** | Using `-DDOCK_TEST_HOOKS`: **(a)** freeze `WDI` (`GPIO10`) HI or LO → `STWD100NXWY3F` drops pads dead inside **`71–142 ms`** and latches `U6 Q = LOW` permanently; **(b)** freeze `WDI` + pulse `SW1` open `1 ms` within `10 ms` → `U8 -> U6` latches `LOW` in `< 15 µs` and stays **dead indefinitely** after reseat! |
