/*
 * BeniDock v16 — Clean Single-3.3V-Rail Fail-Dead Safety Interlock Firmware
 * Target: ESP32-C3 SuperMini (Arduino-ESP32 core 2.x, 3.x, or 4.x; USB-CDC REQUIRED!)
 *
 * HARDWARE ARCHITECTURE (Matches docs/ELECTRICAL_SCHEMATIC.md v16 & pcb/pod_motherboard_88x60mm):
 *   1. Single +3.3 V logic rail (Pololu D36V6F3 #3791) on 88x60mm Pod Motherboard powering ESP32-C3,
 *      Adafruit INA260 (#4226), STWD100NXWY3F watchdog (71-142 ms), SN74LVC1G17DBVR Schmitt buffer,
 *      SN74LVC1G74DCTR hardware arm latch (TI DCT: Pin 1=CLK, 2=D, 3=Q_BAR NC, 4=GND, 5=Q, 6=CLR_N, 7=PRE_N, 8=VCC),
 *      and TLV7021DBVR reverse-polarity veto (<1 us @ -2.06 V). Zero strapping pins used.
 *   2. ZERO AUTO-RE-ARM HARDWARE DECOUPLING:
 *      - GPIO10 (WDI) drives ONLY U5 STWD100NXWY3F WDI at 50 Hz (10 ms toggle) from priority-3
 *        FreeRTOS safety task — it NEVER clocks U6 SN74LVC1G74!
 *      - GPIO1 (ARM_CLK) drives U6 Pin 1 (CLK) ONLY ONCE on an explicit POST /power?on=1 arm or
 *        explicit disarm!
 *      - GPIO3 (CLR_SENSE, FALLING ISR) taps U8 SN74LVC1G17 Pin 4 (NET_CLR_BUF) directly feeding
 *        U6 Pin 6 (CLR_N): ANY belly release, broken switch wire, TLV7021 rev-pol veto, or STWD100
 *        timeout asynchronously clears U6 Q=LOW in copper (<15 us) AND fires interlock_clear_isr().
 *        Removing a transient fault CANNOT re-arm U6 Q even if the MCU is frozen or misses the ISR!
 *   3. Dedicated high-priority FreeRTOS safety task (priority 3 vs loop() priority 1):
 *      Owns 100% of INA260 I2C, Divider-B ADC, belly debounce, startup/slide-off/rev-pol cutoffs,
 *      and 50 Hz WDI petting -> completely immune to WebServer / Wi-Fi stalls!
 *   4. Qualification-only /test/freeze endpoint exists ONLY with -DDOCK_TEST_HOOKS for T11(a)/(b).
 */

#include <Arduino.h>
#include <WiFi.h>
#include <WebServer.h>
#include <Wire.h>
#include <driver/gpio.h>
#include <soc/soc.h>
#include <soc/gpio_reg.h>
#include <esp_idf_version.h>
#include <esp_task_wdt.h>
#include <freertos/FreeRTOS.h>
#include <freertos/task.h>

#ifndef HOST_UNIT_TEST
#if !defined(ARDUINO_USB_CDC_ON_BOOT) || (ARDUINO_USB_CDC_ON_BOOT == 0)
#error "Enable ARDUINO_USB_CDC_ON_BOOT=1 so Serial uses USB-CDC (GPIO18/19) and leaves GPIO20/21 free!"
#endif
#endif

// ---------------- User Configuration ----------------------------------------------------------------
#ifndef DOCK_WIFI_SSID
#define DOCK_WIFI_SSID "YOUR_WIFI_SSID"
#endif
#ifndef DOCK_WIFI_PASS
#define DOCK_WIFI_PASS "YOUR_WIFI_PASSWORD"
#endif
#ifndef DOCK_AUTH_TOKEN
#define DOCK_AUTH_TOKEN "CHANGE_ME_LOCAL_DOCK_TOKEN"
#endif

// ---------------- Non-Strapping ESP32-C3 SuperMini Pin Map (ELECTRICAL_SCHEMATIC.md v14) ------------
constexpr gpio_num_t PIN_VPAD_ADC    = GPIO_NUM_0;   // ADC1_CH0: Divider B (820k/150k/100k + BAV199 + 10nF)
constexpr gpio_num_t PIN_ARM_CLK     = GPIO_NUM_1;   // U6 SN74LVC1G74 Pin 1 CLK (10k PD; single-shot edge ONLY!)
constexpr gpio_num_t PIN_CLR_SENSE   = GPIO_NUM_3;   // U8 SN74LVC1G17 Pin 4 NET_CLR_BUF (HIGH = SW1&SW2&WDO&TLV OK!)
constexpr int        PIN_I2C_SDA     = 4;            // Adafruit INA260 SDA
constexpr int        PIN_I2C_SCL     = 5;            // Adafruit INA260 SCL
constexpr gpio_num_t PIN_SW_WL_SENSE = GPIO_NUM_6;   // Left  chock D2F-01L NO (2.2k PD; HIGH = tire seated)
constexpr gpio_num_t PIN_SW_WR_SENSE = GPIO_NUM_7;   // Right chock D2F-01L NO (2.2k PD; HIGH = tire seated)
constexpr gpio_num_t PIN_WDI         = GPIO_NUM_10;  // 50 Hz (10 ms toggle) -> U5 STWD100 Pin 4 WDI ONLY!
constexpr gpio_num_t PIN_EFUSE_FLT_N = GPIO_NUM_20;  // U1 TPS259470LRPWR Pin 4 FLT (10k PU; LOW = fault)
constexpr gpio_num_t PIN_ARM_D       = GPIO_NUM_21;  // U6 SN74LVC1G74 Pin 2 D (10k PD; HIGH = arm, LOW = disarm)

// ---------------- TI INA260 Register Map & Electrical Constants -------------------------------------
constexpr uint8_t  INA260_ADDR                 = 0x40;
constexpr uint8_t  INA260_REG_CONFIG           = 0x00;
constexpr uint8_t  INA260_REG_CURRENT          = 0x01;   // Signed 16-bit, 1.25 mA / LSB (internal 2 mOhm shunt!)
constexpr uint8_t  INA260_REG_BUS_V            = 0x02;   // Unsigned 16-bit, 1.25 mV / LSB
constexpr uint8_t  INA260_REG_MASK_EN          = 0x06;   // Bit 3 (0x0008) = CVRF (Conversion Ready Flag)
constexpr uint8_t  INA260_REG_MFG_ID           = 0xFE;   // Expected: 0x5449 ("TI")
constexpr uint8_t  INA260_REG_DIE_ID           = 0xFF;   // Expected: 0x2270 (mask 0xFFF0 == 0x2270)
constexpr uint16_t INA260_CFG_AVG4_1P1MS       = 0x6327; // AVG=4, VBUSCT=1.1ms, ISHCT=1.1ms, cont -> 8.8ms nom / 9.68ms max
constexpr uint16_t INA260_CVRF_BIT             = 0x0008;
constexpr int      INA_ZERO_SAMPLES            = 8;      // 8 independent CVRF-gated conversions (~75 ms)
constexpr uint32_t INA_CVRF_TIMEOUT_MS         = 25;     // > 9.68 ms max conversion period
constexpr float    INA_ZERO_MAX_MA             = 5.0f;   // Rejects >= 5 mA boot leakage (INA260 max offset +/-5 mA)
constexpr uint32_t SAFETY_TICK_MS              = 10;     // 50 Hz WDI square wave (20 ms period << 71 ms min STWD100!)
constexpr uint32_t DEBOUNCE_STABLE_MS          = 400;    // Fresh 400 ms stability after ANY release/disarm
constexpr uint32_t MAX_ARM_SECONDS             = 14400;  // 4-hour hard session limit
constexpr uint32_t INA_IDLE_STALE_MS           = 500;    // Fail-closed idle staleness limit
constexpr uint32_t INA_ARMED_STALE_MS          = 45;     // Armed staleness limit -> <= 55 ms disarm (<< 100 ms)
constexpr uint32_t DISARM_BLANK_MS             = 20;     // Post-disarm settling before 2-stage CVRF flush
constexpr float    VBUS_MIN_V                  = 13.5f;
constexpr float    VBUS_MAX_V                  = 16.5f;
constexpr float    VPAD_MIN_ARM_V              = -1.40f; // Fixed Kirchhoff window: empty=[-1.25,+1.45]V, rejects +/-3.0V
constexpr float    VPAD_MAX_ARM_V              = 1.55f;
constexpr float    ZERO_CURRENT_MA             = 6.0f;   // Undock & slide-off zero-current threshold (1.25 mA/LSB)
constexpr float    CONTACT_DETECT_MA           = 12.5f;  // < 15 mA Phase-2 full-charge contact threshold
constexpr uint32_t CONTACT_STARTUP_DEADLINE_MS = 900;    // Hard startup deadline if no contact seen (<= 910 ms off!)
constexpr uint32_t LOAD_LOSS_HOLD_MS           = 40;     // Post-contact slide-off hold -> <= 110 ms disarm (<= 150 ms)

// Exact Kirchhoff transfer function for Divider B (820k / 150k +3V3 / 100k GND):
//   V_divB = 1230.0 mV + 68.18182 mV/V * V_pad  (+19.74 mV min @ -16.8 V; <= 2.372 V @ +15.75 V)
constexpr float    VPAD_DIVB_ZERO_MV           = 1230.0f;
constexpr float    VPAD_DIVB_GAIN_MV_PER_V     = 750.0f / 11.0f;

// ---------------- Shared State (Protected by g_mux Spinlock) ----------------------------------------
WebServer server(80);
portMUX_TYPE g_mux = portMUX_INITIALIZER_UNLOCKED;

#ifndef HOST_UNIT_TEST
TaskHandle_t g_safety_task_handle = nullptr;
#endif

bool     g_ina_present          = false;
bool     g_ina_zeroed           = false;
float    g_i_zero_offset_ma     = 0.0f;
volatile bool     g_ina_valid       = false;
volatile uint32_t g_ina_inval_epoch = 0;  // Incremented on every disarm -> forces 2-stage post-disarm CVRF fence
volatile uint32_t g_ina_flush_epoch = 0;
volatile uint8_t  g_ina_flush_stage = 0;  // 0=flush old CVRF, 1=discard straddling CVRF, 2=valid post-disarm!
volatile uint32_t g_ina_valid_epoch = 0;
volatile uint32_t g_disarm_blank_until_ms = 0;
uint32_t g_last_ina_ok_ms       = 0;
uint32_t g_cvrf_low_at_ms       = 0;
bool     g_cvrf_low_known       = false;
float    g_last_vbus_v          = 0.0f;
float    g_last_idock_ma        = 0.0f;
float    g_last_vpad_v          = 0.0f;

volatile bool     g_armed             = false;
volatile bool     g_fault_latched     = false;
volatile uint32_t g_fault_epoch       = 0;
volatile bool     g_clr_ok_prev       = false;
volatile uint32_t g_release_epoch     = 0;
volatile int      g_wdi_level         = 0;

uint32_t g_clr_ok_since_ms       = 0;
uint32_t g_seen_release_epoch    = 0;
uint32_t g_armed_since_ms        = 0;
bool     g_saw_contact           = false;
bool     g_low_load_active       = false;
uint32_t g_low_load_since_ms     = 0;
uint32_t g_last_safety_tick_ms   = 0;
uint32_t g_max_safety_gap_ms     = 0;

#ifdef DOCK_TEST_HOOKS
volatile bool g_test_freeze_active = false;
volatile int  g_test_freeze_level  = 0;
#endif

// ---------------- Direct Register GPIO Helpers (Zero Flash-Text Call in IRAM ISRs!) -----------------
static inline void IRAM_ATTR isr_gpio_write(gpio_num_t pin, int level) {
#ifdef HOST_UNIT_TEST
  gpio_set_level(pin, level);
#else
  if (level) {
    REG_WRITE(GPIO_OUT_W1TS_REG, 1UL << static_cast<uint32_t>(pin));
  } else {
    REG_WRITE(GPIO_OUT_W1TC_REG, 1UL << static_cast<uint32_t>(pin));
  }
#endif
}

static inline void IRAM_ATTR clock_latch_once_locked(int arm_d_level) {
  // Single-shot edge onto U6 SN74LVC1G74 Pin 1 (CLK) with Pin 2 (D) = arm_d_level.
  // Returns ARM_CLK back LOW immediately so no unintended edge can ever occur!
  isr_gpio_write(PIN_ARM_D, arm_d_level);
  isr_gpio_write(PIN_ARM_CLK, 0);
#ifndef HOST_UNIT_TEST
  __asm__ __volatile__("nop; nop; nop; nop;");
#endif
  isr_gpio_write(PIN_ARM_CLK, 1);
#ifndef HOST_UNIT_TEST
  __asm__ __volatile__("nop; nop; nop; nop;");
#endif
  isr_gpio_write(PIN_ARM_CLK, 0);
}

static inline bool read_clr_ok() { return gpio_get_level(PIN_CLR_SENSE)   == 1; }
static inline bool read_sw_wl()  { return gpio_get_level(PIN_SW_WL_SENSE) == 1; }
static inline bool read_sw_wr()  { return gpio_get_level(PIN_SW_WR_SENSE) == 1; }
static inline bool read_flt()    { return gpio_get_level(PIN_EFUSE_FLT_N) == 0; }

// ---------------- Hardware-Priority Disarm & Fault ISRs ---------------------------------------------
void IRAM_ATTR disarm_locked(bool set_fault, bool restart_debounce) {
#ifdef DOCK_TEST_HOOKS
  if (g_test_freeze_active) return;
#endif
  bool was_armed = g_armed;
  g_armed = false;
  clock_latch_once_locked(0); // Immediately clocks U6 SN74LVC1G74 Q = LOW in < 2 us!
  if (set_fault) {
    g_fault_latched = true;
    g_fault_epoch = g_fault_epoch + 1;
  }
  if (restart_debounce) {
    g_clr_ok_prev = false;
    g_release_epoch = g_release_epoch + 1;
  }
  if (was_armed || restart_debounce) {
    g_ina_valid = false;
    g_ina_inval_epoch = g_ina_inval_epoch + 1;
    g_disarm_blank_until_ms = millis() + DISARM_BLANK_MS;
  }
}

void IRAM_ATTR interlock_clear_isr() {
  portENTER_CRITICAL_ISR(&g_mux);
  disarm_locked(false, true);
  portEXIT_CRITICAL_ISR(&g_mux);
}

void IRAM_ATTR fault_isr() {
  portENTER_CRITICAL_ISR(&g_mux);
  disarm_locked(true, true);
  portEXIT_CRITICAL_ISR(&g_mux);
}

void disarm_dock(bool restart_debounce = true) {
  portENTER_CRITICAL(&g_mux);
  disarm_locked(false, restart_debounce);
  portEXIT_CRITICAL(&g_mux);
  g_saw_contact = false;
  g_low_load_active = false;
  g_low_load_since_ms = 0;
}

// ---------------- Sensor Drivers (Called ONLY by Safety Task + setup()) -----------------------------
static float sample_vpad_v() {
  uint32_t sum_mv = 0;
  for (int i = 0; i < 8; ++i) {
    sum_mv += analogReadMilliVolts(static_cast<uint8_t>(PIN_VPAD_ADC));
  }
  float v_div_mv = sum_mv / 8.0f;
  return (v_div_mv - VPAD_DIVB_ZERO_MV) / VPAD_DIVB_GAIN_MV_PER_V;
}

static bool ina260_read_reg16(uint8_t reg, uint16_t* out_val) {
  Wire.beginTransmission(INA260_ADDR);
  Wire.write(reg);
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom(static_cast<int>(INA260_ADDR), 2) != 2) return false;
  uint8_t hi = Wire.read();
  uint8_t lo = Wire.read();
  *out_val = (static_cast<uint16_t>(hi) << 8) | lo;
  return true;
}

static bool ina260_write_reg16(uint8_t reg, uint16_t val) {
  Wire.beginTransmission(INA260_ADDR);
  Wire.write(reg);
  Wire.write(static_cast<uint8_t>(val >> 8));
  Wire.write(static_cast<uint8_t>(val & 0xFF));
  return Wire.endTransmission(true) == 0;
}

bool init_and_zero_ina260() {
  uint16_t mfg = 0, die = 0;
  if (!ina260_read_reg16(INA260_REG_MFG_ID, &mfg) || mfg != 0x5449 ||
      !ina260_read_reg16(INA260_REG_DIE_ID, &die) || (die & 0xFFF0) != 0x2270) {
    portENTER_CRITICAL(&g_mux);
    g_ina_present = false;
    g_ina_zeroed = false;
    g_ina_valid = false;
    portEXIT_CRITICAL(&g_mux);
    return false;
  }
  if (!ina260_write_reg16(INA260_REG_CONFIG, INA260_CFG_AVG4_1P1MS)) {
    portENTER_CRITICAL(&g_mux);
    g_ina_valid = false;
    portEXIT_CRITICAL(&g_mux);
    return false;
  }

  uint16_t dummy = 0;
  if (!ina260_read_reg16(INA260_REG_MASK_EN, &dummy)) return false;

  float sum_ma = 0.0f;
  uint32_t last_origin_ms = millis();
  for (int i = 0; i < INA_ZERO_SAMPLES; ++i) {
    esp_task_wdt_reset();
    uint32_t t_wait = millis();
    bool ready = false;
    while ((millis() - t_wait) <= INA_CVRF_TIMEOUT_MS) {
      uint16_t me = 0;
      if (!ina260_read_reg16(INA260_REG_MASK_EN, &me)) return false;
      if ((me & INA260_CVRF_BIT) != 0) {
        ready = true;
        last_origin_ms = millis();
        break;
      }
      delay(1);
    }
    if (!ready) return false;
    uint16_t raw_i = 0;
    if (!ina260_read_reg16(INA260_REG_CURRENT, &raw_i)) return false;
    sum_ma += static_cast<int16_t>(raw_i) * 1.25f;
  }

  float avg_ma = sum_ma / static_cast<float>(INA_ZERO_SAMPLES);
  if (fabsf(avg_ma) > INA_ZERO_MAX_MA) {
    portENTER_CRITICAL(&g_mux);
    g_ina_present = true;
    g_ina_zeroed = false;
    g_ina_valid = false;
    portEXIT_CRITICAL(&g_mux);
    return false;
  }

  uint16_t raw_v = 0;
  if (!ina260_read_reg16(INA260_REG_BUS_V, &raw_v)) return false;

  portENTER_CRITICAL(&g_mux);
  g_ina_present      = true;
  g_ina_zeroed       = true;
  g_i_zero_offset_ma = avg_ma;
  g_last_vbus_v      = raw_v * 0.00125f;
  g_last_idock_ma    = 0.0f;
  g_last_ina_ok_ms   = last_origin_ms;
  g_cvrf_low_at_ms   = last_origin_ms;
  g_cvrf_low_known   = true;
  g_ina_flush_epoch  = g_ina_inval_epoch;
  g_ina_flush_stage  = 2;
  g_ina_valid_epoch  = g_ina_inval_epoch;
  g_ina_valid        = true;
  portEXIT_CRITICAL(&g_mux);
  return true;
}

static bool poll_ina260_once(uint32_t obs_ms) {
  if (!g_ina_present || !g_ina_zeroed) return false;

  portENTER_CRITICAL(&g_mux);
  uint32_t ep = g_ina_inval_epoch;
  uint32_t blank_until = g_disarm_blank_until_ms;
  bool ep_changed = (g_ina_flush_epoch != ep);
  if (ep_changed) {
    g_ina_flush_epoch = ep;
    g_ina_flush_stage = 0;
    g_ina_valid = false;
  }
  uint8_t stage = g_ina_flush_stage;
  portEXIT_CRITICAL(&g_mux);

  if (stage < 2 && static_cast<int32_t>(obs_ms - blank_until) < 0) {
    return false;
  }

  uint16_t mask_en = 0;
  if (!ina260_read_reg16(INA260_REG_MASK_EN, &mask_en)) {
    portENTER_CRITICAL(&g_mux);
    g_ina_valid = false;
    portEXIT_CRITICAL(&g_mux);
    return false;
  }
  bool cvrf = (mask_en & INA260_CVRF_BIT) != 0;

  if (stage == 0) {
    portENTER_CRITICAL(&g_mux);
    if (g_ina_inval_epoch == ep) {
      g_ina_flush_stage = 1;
      g_cvrf_low_at_ms = obs_ms;
      g_cvrf_low_known = true;
    }
    portEXIT_CRITICAL(&g_mux);
    return false;
  }

  if (!cvrf) {
    g_cvrf_low_at_ms = obs_ms;
    g_cvrf_low_known = true;
    return false;
  }

  if (stage == 1) {
    portENTER_CRITICAL(&g_mux);
    if (g_ina_inval_epoch == ep) {
      g_ina_flush_stage = 2;
      g_cvrf_low_at_ms = obs_ms;
      g_cvrf_low_known = true;
    }
    portEXIT_CRITICAL(&g_mux);
    return false;
  }

  uint16_t raw_i = 0, raw_v = 0;
  if (!ina260_read_reg16(INA260_REG_CURRENT, &raw_i) ||
      !ina260_read_reg16(INA260_REG_BUS_V, &raw_v)) {
    portENTER_CRITICAL(&g_mux);
    g_ina_valid = false;
    portEXIT_CRITICAL(&g_mux);
    return false;
  }

  float vbus = raw_v * 0.00125f;
  float idock = static_cast<int16_t>(raw_i) * 1.25f - g_i_zero_offset_ma;
  uint32_t anchor_ms = g_cvrf_low_known ? g_cvrf_low_at_ms : obs_ms;
  g_cvrf_low_at_ms = obs_ms;
  g_cvrf_low_known = true;

  bool committed = false;
  portENTER_CRITICAL(&g_mux);
  if (g_ina_inval_epoch == ep && g_ina_flush_epoch == ep && g_ina_flush_stage == 2) {
    g_last_vbus_v     = vbus;
    g_last_idock_ma   = idock;
    g_last_ina_ok_ms  = anchor_ms;
    g_ina_valid_epoch = ep;
    g_ina_valid       = true;
    committed         = true;
  }
  portEXIT_CRITICAL(&g_mux);
  return committed;
}

static void update_interlock_debounce_step(uint32_t now_ms) {
#ifdef DOCK_TEST_HOOKS
  if (g_test_freeze_active) return;
#endif
  portENTER_CRITICAL(&g_mux);
  uint32_t cur_epoch = g_release_epoch;
  bool prev = g_clr_ok_prev;
  portEXIT_CRITICAL(&g_mux);

  if (cur_epoch != g_seen_release_epoch) {
    g_seen_release_epoch = cur_epoch;
    g_clr_ok_since_ms = 0;
    prev = false;
  }

  // Schmitt-buffered NET_CLR_BUF requires BOTH SW1.NO & SW2.NO closed AND STWD100 WDO OK AND TLV7021 OK!
  bool clr_ok = read_clr_ok();
  if (clr_ok) {
    if (!prev) {
      portENTER_CRITICAL(&g_mux);
      if (g_release_epoch == cur_epoch) {
        g_clr_ok_prev = true;
        g_clr_ok_since_ms = now_ms;
      }
      portEXIT_CRITICAL(&g_mux);
    }
  } else {
    portENTER_CRITICAL(&g_mux);
    g_clr_ok_prev = false;
    g_clr_ok_since_ms = 0;
    if (g_armed) {
      disarm_locked(false, true);
    }
    portEXIT_CRITICAL(&g_mux);
    g_saw_contact = false;
    g_low_load_active = false;
    g_low_load_since_ms = 0;
  }
}

// ---------------- Deterministic 10 ms Safety Supervisor Step (Immune to Wi-Fi/HTTP!) ----------------
void safety_supervisor_step() {
#ifdef DOCK_TEST_HOOKS
  if (g_test_freeze_active) return;
#endif
  uint32_t now_ms = millis();
  if (g_last_safety_tick_ms != 0) {
    uint32_t gap = now_ms - g_last_safety_tick_ms;
    if (gap > g_max_safety_gap_ms) g_max_safety_gap_ms = gap;
  }
  g_last_safety_tick_ms = now_ms;

  // 1. Update Schmitt-buffered interlock debounce + Divider B ADC + INA260 I2C
  update_interlock_debounce_step(now_ms);
  float vpad = sample_vpad_v();
  portENTER_CRITICAL(&g_mux);
  g_last_vpad_v = vpad;
  portEXIT_CRITICAL(&g_mux);

  if (g_ina_zeroed) {
    poll_ina260_once(now_ms);
  } else {
    static uint32_t last_ina_retry_ms = 0;
    if (!g_armed && (now_ms - last_ina_retry_ms) >= 1000) {
      last_ina_retry_ms = now_ms;
      init_and_zero_ina260();
    }
  }

  // 2. Enforce armed safety invariants (including reverse-polarity defense-in-depth!)
  portENTER_CRITICAL(&g_mux);
  bool armed = g_armed;
  bool flt = g_fault_latched || read_flt();
  bool ina_fresh = g_ina_present && g_ina_zeroed && g_ina_valid &&
                   (g_ina_valid_epoch == g_ina_inval_epoch) &&
                   (g_ina_flush_stage == 2) &&
                   ((now_ms - g_last_ina_ok_ms) <= INA_ARMED_STALE_MS);
  float vbus = g_last_vbus_v;
  float idock = g_last_idock_ma;
  uint32_t ina_ts = g_last_ina_ok_ms;
  uint32_t armed_since = g_armed_since_ms;
  portEXIT_CRITICAL(&g_mux);

  if (armed) {
    if (flt || vpad < VPAD_MIN_ARM_V) {
      portENTER_CRITICAL(&g_mux);
      disarm_locked(true, true);
      portEXIT_CRITICAL(&g_mux);
      g_saw_contact = false;
      g_low_load_active = false;
    } else if ((now_ms - armed_since) >= (MAX_ARM_SECONDS * 1000UL)) {
      disarm_dock(true);
    } else if (!ina_fresh || vbus < VBUS_MIN_V || vbus > VBUS_MAX_V) {
      disarm_dock(true);
    } else if (!g_saw_contact) {
      if ((now_ms - armed_since) >= CONTACT_STARTUP_DEADLINE_MS) {
        disarm_dock(true);
      } else if (static_cast<int32_t>(ina_ts - armed_since) >= 0 && idock >= CONTACT_DETECT_MA) {
        g_saw_contact = true;
        g_low_load_active = false;
        g_low_load_since_ms = 0;
      }
    } else {
      if (idock >= CONTACT_DETECT_MA) {
        g_low_load_active = false;
        g_low_load_since_ms = 0;
      } else if (fabsf(idock) < ZERO_CURRENT_MA) {
        if (!g_low_load_active) {
          g_low_load_active = true;
          g_low_load_since_ms = now_ms;
        } else if ((now_ms - g_low_load_since_ms) >= LOAD_LOSS_HOLD_MS) {
          disarm_dock(true);
        }
      } else {
        g_low_load_active = false;
        g_low_load_since_ms = 0;
      }
    }
  }

  // 3. Toggle ONLY PIN_WDI (GPIO10 @ 50 Hz) to pet U5 STWD100NXWY3F!
  //    NEVER clocks PIN_ARM_CLK (GPIO1) -> hardware latch U6 physically CANNOT auto-re-arm after any trip!
  portENTER_CRITICAL(&g_mux);
#ifdef DOCK_TEST_HOOKS
  if (!g_test_freeze_active)
#endif
  {
    g_wdi_level = !g_wdi_level;
    isr_gpio_write(PIN_WDI, g_wdi_level);
  }
  portEXIT_CRITICAL(&g_mux);
}

#ifndef HOST_UNIT_TEST
void safety_supervisor_task(void* /*arg*/) {
  esp_task_wdt_add(NULL);
  TickType_t last_wake = xTaskGetTickCount();
  for (;;) {
    esp_task_wdt_reset();
    safety_supervisor_step();
    vTaskDelayUntil(&last_wake, pdMS_TO_TICKS(SAFETY_TICK_MS));
  }
}
#endif

// ---------------- HTTP Endpoints (Priority 1 — Zero Direct I2C / Zero Watchdog Coupling!) -----------
static bool check_auth() {
  if (!server.hasHeader("X-Dock-Token")) return false;
  return server.header("X-Dock-Token") == DOCK_AUTH_TOKEN;
}

void send_status_json(int http_code, const char* note = nullptr) {
  portENTER_CRITICAL(&g_mux);
  uint32_t snap_ms       = millis();
  bool armed_snap        = g_armed;
  uint32_t stale_lim     = armed_snap ? INA_ARMED_STALE_MS : INA_IDLE_STALE_MS;
  bool ina_zeroed_snap   = g_ina_zeroed;
  bool ina_ok_snap       = g_ina_present && g_ina_zeroed && g_ina_valid &&
                           (g_ina_valid_epoch == g_ina_inval_epoch) &&
                           (g_ina_flush_stage == 2) &&
                           ((snap_ms - g_last_ina_ok_ms) <= stale_lim);
  float vbus_snap        = g_last_vbus_v;
  float idock_snap       = g_last_idock_ma;
  float vpad_snap        = g_last_vpad_v;
  bool clr_ok_snap       = read_clr_ok();
  bool wl_snap           = read_sw_wl();
  bool wr_snap           = read_sw_wr();
  bool stable_snap       = g_clr_ok_prev && (g_release_epoch == g_seen_release_epoch) &&
                           clr_ok_snap &&
                           ((snap_ms - g_clr_ok_since_ms) >= DEBOUNCE_STABLE_MS);
  bool flt_snap          = g_fault_latched || read_flt();
  uint32_t armed_s       = armed_snap ? ((snap_ms - g_armed_since_ms) / 1000UL) : 0UL;
  uint32_t max_gap_snap  = g_max_safety_gap_ms;
  portEXIT_CRITICAL(&g_mux);

  if (!armed_snap && note != nullptr &&
      (strcmp(note, "already_armed") == 0 || strcmp(note, "armed") == 0)) {
    http_code = 409;
    note = "interlock_dropped_during_arm";
  }

  bool zero_i = ina_ok_snap && (fabsf(idock_snap) < ZERO_CURRENT_MA);

  String json = "{";
  json += "\"v_in_v\":" + String(ina_ok_snap ? vbus_snap : -1.0f, 2) + ",";
  json += "\"i_dock_ma\":" + String(ina_ok_snap ? idock_snap : -1.0f, 1) + ",";
  json += "\"v_pad_v\":" + String(vpad_snap, 2) + ",";
  json += "\"ina260_ok\":" + String(ina_ok_snap ? "true" : "false") + ",";
  json += "\"ina260_zeroed\":" + String(ina_zeroed_snap ? "true" : "false") + ",";
  json += "\"zero_current\":" + String(zero_i ? "true" : "false") + ",";
  json += "\"sw1\":" + String(clr_ok_snap ? "true" : "false") + ",";
  json += "\"sw2\":" + String(clr_ok_snap ? "true" : "false") + ",";
  json += "\"clr_ok\":" + String(clr_ok_snap ? "true" : "false") + ",";
  json += "\"wl_seated\":" + String(wl_snap ? "true" : "false") + ",";
  json += "\"wr_seated\":" + String(wr_snap ? "true" : "false") + ",";
  json += "\"belly_seated_stable\":" + String(stable_snap ? "true" : "false") + ",";
  json += "\"armed\":" + String(armed_snap ? "true" : "false") + ",";
  json += "\"armed_seconds\":" + String(armed_s) + ",";
  json += "\"max_safety_gap_ms\":" + String(max_gap_snap) + ",";
  json += "\"fault\":" + String(flt_snap ? "true" : "false");
  if (note != nullptr) {
    json += ",\"note\":\"" + String(note) + "\"";
  }
  json += "}";
  server.send(http_code, "application/json", json);
}

void handle_get_status() {
  send_status_json(200);
}

void handle_post_power() {
  if (!check_auth()) {
    server.send(401, "application/json", "{\"error\":\"unauthorized\"}");
    return;
  }
  if (!server.hasArg("on")) {
    server.send(400, "application/json", "{\"error\":\"missing on=0|1\"}");
    return;
  }

  String on_arg = server.arg("on");
  if (on_arg == "0") {
    disarm_dock(true);
    uint32_t t0 = millis();
    while ((millis() - t0) < 65) {
#ifdef HOST_UNIT_TEST
      safety_supervisor_step();
#endif
      portENTER_CRITICAL(&g_mux);
      bool done = g_ina_valid && (g_ina_valid_epoch == g_ina_inval_epoch) && (g_ina_flush_stage == 2);
      portEXIT_CRITICAL(&g_mux);
      if (done) break;
      delay(5);
    }
    send_status_json(200, "disarmed");
    return;
  }

  if (on_arg == "1") {
    portENTER_CRITICAL(&g_mux);
    bool already = g_armed;
    portEXIT_CRITICAL(&g_mux);
    if (already) {
      send_status_json(200, "already_armed");
      return;
    }

    const char* reject_note = nullptr;
    portENTER_CRITICAL(&g_mux);
    uint32_t now_ms = millis();
    bool flt = g_fault_latched || read_flt();
    bool ina_fresh = g_ina_present && g_ina_zeroed && g_ina_valid &&
                     (g_ina_valid_epoch == g_ina_inval_epoch) &&
                     (g_ina_flush_stage == 2) &&
                     ((now_ms - g_last_ina_ok_ms) <= INA_ARMED_STALE_MS);
    bool stable = g_clr_ok_prev && (g_release_epoch == g_seen_release_epoch) &&
                  read_clr_ok() &&
                  ((now_ms - g_clr_ok_since_ms) >= DEBOUNCE_STABLE_MS);
    if (flt) {
      reject_note = "efuse_fault_latched";
    } else if (!ina_fresh || g_last_vbus_v < VBUS_MIN_V || g_last_vbus_v > VBUS_MAX_V) {
      reject_note = "vbus_or_ina260_invalid";
    } else if (fabsf(g_last_idock_ma) >= CONTACT_DETECT_MA) {
      reject_note = "off_state_current_nonzero";
    } else if (g_last_vpad_v < VPAD_MIN_ARM_V || g_last_vpad_v > VPAD_MAX_ARM_V) {
      reject_note = "pad_voltage_out_of_range";
    } else if (!stable) {
      reject_note = "belly_switches_not_stable";
    } else {
      g_armed_since_ms = now_ms;
      g_saw_contact = false;
      g_low_load_active = false;
      g_low_load_since_ms = 0;
      g_armed = true;
      clock_latch_once_locked(1); // Single rising edge onto U6 Pin 1 CLK latches Q=HIGH iff NET_CLR_BUF==HIGH!
    }
    bool now_armed = g_armed;
    portEXIT_CRITICAL(&g_mux);

    if (reject_note != nullptr) {
      disarm_dock(false);
      send_status_json(409, reject_note);
      return;
    }
    send_status_json(now_armed ? 200 : 409, now_armed ? "armed" : "interlock_dropped_during_arm");
    return;
  }

  server.send(400, "application/json", "{\"error\":\"invalid on value\"}");
}

void handle_post_clear_fault() {
  if (!check_auth()) {
    server.send(401, "application/json", "{\"error\":\"unauthorized\"}");
    return;
  }
  portENTER_CRITICAL(&g_mux);
  uint32_t fault_ep_before = g_fault_epoch;
  portEXIT_CRITICAL(&g_mux);
  disarm_dock(true);
  delay(15);
  bool cleared = false;
  portENTER_CRITICAL(&g_mux);
  if (!read_flt() && g_fault_epoch == fault_ep_before) {
    g_fault_latched = false;
    cleared = true;
  }
  portEXIT_CRITICAL(&g_mux);
  send_status_json(cleared ? 200 : 409, cleared ? "fault_cleared" : "hardware_flt_still_low");
}

#ifdef DOCK_TEST_HOOKS
// Qualification-only endpoint for Bench Tests T11(a) [STWD100 timeout] & T11(b) [SN74LVC1G74 1 ms reseat]
void handle_post_test_freeze() {
  if (!check_auth()) {
    server.send(401, "application/json", "{\"error\":\"unauthorized\"}");
    return;
  }
  String p = server.hasArg("pulse") ? server.arg("pulse") : String("hi");
  if (p == "off") {
    portENTER_CRITICAL(&g_mux);
    g_test_freeze_active = false;
    portEXIT_CRITICAL(&g_mux);
    disarm_dock(true);
    send_status_json(200, "test_freeze_cleared");
    return;
  }
  int lvl = (p == "lo") ? 0 : 1;
  portENTER_CRITICAL(&g_mux);
  g_test_freeze_level = lvl;
  g_test_freeze_active = true;
  isr_gpio_write(PIN_ARM_D, 1);     // Frozen MCU with ARM_D stuck HIGH
  isr_gpio_write(PIN_ARM_CLK, 0);   // ARM_CLK frozen LOW (no edges!)
  isr_gpio_write(PIN_WDI, lvl);     // Freeze STWD100 WDI HI or LO -> trips WDO in 71-142 ms!
  portEXIT_CRITICAL(&g_mux);
#ifndef HOST_UNIT_TEST
  detachInterrupt(digitalPinToInterrupt(static_cast<uint8_t>(PIN_CLR_SENSE)));
  detachInterrupt(digitalPinToInterrupt(static_cast<uint8_t>(PIN_EFUSE_FLT_N)));
#endif
  send_status_json(200, lvl ? "test_frozen_hi" : "test_frozen_lo");
#ifndef HOST_UNIT_TEST
  delay(5);
  for (;;) {
    esp_task_wdt_reset();
    delay(10); // Reset-free pin-frozen hold for bench scope capture until power-cycle!
  }
#endif
}
#endif

// ---------------- Setup & Non-Blocking Priority-1 HTTP/Wi-Fi Loop -----------------------------------
void setup() {
  pinMode(static_cast<uint8_t>(PIN_ARM_D),   OUTPUT);
  pinMode(static_cast<uint8_t>(PIN_ARM_CLK), OUTPUT);
  pinMode(static_cast<uint8_t>(PIN_WDI),     OUTPUT);
  portENTER_CRITICAL(&g_mux);
  isr_gpio_write(PIN_WDI, 0);
  clock_latch_once_locked(0); // Force U6 SN74LVC1G74 Q = LOW immediately at boot
  portEXIT_CRITICAL(&g_mux);

  pinMode(static_cast<uint8_t>(PIN_CLR_SENSE),   INPUT);
  pinMode(static_cast<uint8_t>(PIN_SW_WL_SENSE), INPUT);
  pinMode(static_cast<uint8_t>(PIN_SW_WR_SENSE), INPUT);
  pinMode(static_cast<uint8_t>(PIN_EFUSE_FLT_N), INPUT);
  analogReadResolution(12);
  analogSetPinAttenuation(static_cast<uint8_t>(PIN_VPAD_ADC), ADC_11db);

  attachInterrupt(digitalPinToInterrupt(static_cast<uint8_t>(PIN_CLR_SENSE)),   interlock_clear_isr, FALLING);
  attachInterrupt(digitalPinToInterrupt(static_cast<uint8_t>(PIN_EFUSE_FLT_N)), fault_isr,           FALLING);

  Serial.begin(115200);
  Wire.begin(PIN_I2C_SDA, PIN_I2C_SCL);
  Wire.setClock(100000);
  Wire.setTimeOut(20);

  init_and_zero_ina260();

  WiFi.mode(WIFI_STA);
  WiFi.begin(DOCK_WIFI_SSID, DOCK_WIFI_PASS);
  uint32_t t0 = millis();
  while (WiFi.status() != WL_CONNECTED && (millis() - t0) < 15000) {
    delay(250);
  }

  const char* hdrs[] = {"X-Dock-Token"};
  server.collectHeaders(hdrs, 1);
  server.on("/status",      HTTP_GET,  handle_get_status);
  server.on("/power",       HTTP_POST, handle_post_power);
  server.on("/clear-fault", HTTP_POST, handle_post_clear_fault);
#ifdef DOCK_TEST_HOOKS
  server.on("/test/freeze", HTTP_POST, handle_post_test_freeze);
#endif
  server.begin();

#ifndef HOST_UNIT_TEST
#if ESP_IDF_VERSION >= ESP_IDF_VERSION_VAL(5, 0, 0)
  esp_task_wdt_config_t wdt_cfg = { .timeout_ms = 5000, .idle_core_mask = 0, .trigger_panic = true };
  if (esp_task_wdt_reconfigure(&wdt_cfg) != ESP_OK) {
    esp_task_wdt_init(&wdt_cfg);
  }
#else
  esp_task_wdt_init(5, true);
#endif
  esp_task_wdt_add(NULL);
  xTaskCreate(safety_supervisor_task, "dock_safety", 4096, nullptr, 3, &g_safety_task_handle);
#endif
}

void loop() {
  esp_task_wdt_reset();
  // Purely non-safety HTTP + Wi-Fi maintenance (priority 1).
  server.handleClient();

  static uint32_t last_wifi_check = 0;
  if ((millis() - last_wifi_check) > 10000) {
    last_wifi_check = millis();
    if (WiFi.status() != WL_CONNECTED) {
      WiFi.reconnect();
    }
  }
  delay(2);
}
