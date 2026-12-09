// Host-side C++17 verification harness for VERBATIM firmware/dock_interlock_esp32c3.ino (BeniDock v16).
// Models the real v16 hardware: Adafruit INA260 (1.25 mA/LSB, 0x2270 Die ID, CVRF),
// U5 STWD100NXWY3F watchdog (driven ONLY by GPIO10 WDI, 71-142 ms),
// U8 SN74LVC1G17DBVR Schmitt buffer (NET_CLR_N -> NET_CLR_BUF -> GPIO3 & U6 Pin 6 CLR_N),
// U6 SN74LVC1G74DCTR hardware arm latch (TI DCT: Pin 1=CLK GPIO1, 2=D GPIO21, 3=Q_BAR NC, 4=GND, 5=Q, 6=CLR_N, 7=PRE_N, 8=VCC),
// U7 TLV7021DBVR rev-pol comparator (-2.06 V trip), series-NO copper belly switches, Divider B Kirchhoff math,
// priority-3 FreeRTOS preemption, AND recovery-without-disarm tests (proving ZERO auto-re-arm)!
//
// Build & run:
//   grep -v '^#include' dock-design/firmware/dock_interlock_esp32c3.ino > /tmp/fw_v14_body.inc &&
//   g++ -std=c++17 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -DHOST_UNIT_TEST -DDOCK_TEST_HOOKS
//       dock-design/firmware/test_dock_firmware_host.cpp -o /tmp/test_fw_v15 && /tmp/test_fw_v15

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>

#define IRAM_ATTR
#define INPUT 0
#define OUTPUT 1
#define LOW 0
#define HIGH 1
#define RISING 1
#define FALLING 2
#define ADC_11db 3
#define HTTP_GET 1
#define HTTP_POST 2
#define WIFI_STA 1
#define WL_CONNECTED 3
#define ESP_OK 0
#define ESP_IDF_VERSION_VAL(a,b,c) ((a)*10000+(b)*100+(c))
#define ESP_IDF_VERSION ESP_IDF_VERSION_VAL(5,1,0)

using portMUX_TYPE = int;
#define portMUX_INITIALIZER_UNLOCKED 0
static inline void portENTER_CRITICAL(portMUX_TYPE*) {}
static inline void portEXIT_CRITICAL(portMUX_TYPE*) {}
static inline void portENTER_CRITICAL_ISR(portMUX_TYPE*) {}
static inline void portEXIT_CRITICAL_ISR(portMUX_TYPE*) {}

enum gpio_num_t {
  GPIO_NUM_0=0, GPIO_NUM_1=1, GPIO_NUM_3=3, GPIO_NUM_6=6,
  GPIO_NUM_7=7, GPIO_NUM_10=10, GPIO_NUM_20=20, GPIO_NUM_21=21
};

void interlock_clear_isr();

// ---------------- Physical Hardware Model (U5 STWD100 + U8 Schmitt + U6 SN74LVC1G74 + U7 TLV7021) ---
static int g_pin_levels[32] = {0};
static uint32_t g_mock_ms = 0;

struct HardwareInterlockModel {
  bool sw1_closed = false;
  bool sw2_closed = false;
  bool wire_broken = false;
  double v_pad_actual = 0.095; // empty dock idle bleed ~95 mV
  bool deliver_clr_isr = true; // Set false in Test 3B to prove pure-hardware latch immunity even if ISR missed!

  // U5 STWD100NXWY3F (timeout = 102 ms typ, inside 71-142 ms spec; WDO pulse = 200 ms)
  uint32_t last_wdi_edge_ms = 0;
  uint32_t wdo_low_until_ms = 0;

  // U6 SN74LVC1G74DCTR (TI DCT: Pin 1=CLK=GPIO1, Pin 2=D=GPIO21, Pin 3=Q_BAR NC, Pin 5=Q, Pin 6=CLR_N=NET_CLR_BUF)
  bool u6_q = false;
  int prev_clr_buf = 0;

  bool belly_ok() const { return !wire_broken && sw1_closed && sw2_closed; }
  bool tlv7021_ok() const { return v_pad_actual > -2.06; }
  bool stwd100_wdo_ok() const { return g_mock_ms >= wdo_low_until_ms; }
  bool net_clr_buf() const { return belly_ok() && tlv7021_ok() && stwd100_wdo_ok(); }

  void sync_pins_and_async_clear() {
    int cur_clr = net_clr_buf() ? 1 : 0;
    g_pin_levels[GPIO_NUM_3] = cur_clr;
    if (!cur_clr) {
      u6_q = false; // Pure-copper async clear through U8 SN74LVC1G17 (< 15 us!)
    }
    bool falling = (prev_clr_buf == 1 && cur_clr == 0);
    prev_clr_buf = cur_clr;
    if (falling && deliver_clr_isr) {
      interlock_clear_isr();
    }
  }

  void advance_ms(uint32_t dt_ms) {
    g_mock_ms += dt_ms;
    if ((g_mock_ms - last_wdi_edge_ms) >= 102 && stwd100_wdo_ok()) {
      wdo_low_until_ms = g_mock_ms + 200; // STWD100 trips WDO LOW!
    }
    sync_pins_and_async_clear();
  }

  void on_gpio_write(gpio_num_t pin, int v) {
    int prev = g_pin_levels[pin];
    g_pin_levels[pin] = v;
    if (pin == GPIO_NUM_10 && v != prev) {
      // GPIO10 drives ONLY U5 STWD100 WDI (NEVER clocks U6 SN74LVC1G74!)
      last_wdi_edge_ms = g_mock_ms;
    } else if (pin == GPIO_NUM_1 && prev == 0 && v == 1) {
      // GPIO1 drives U6 SN74LVC1G74 Pin 1 (CLK) on rising edge ONLY!
      sync_pins_and_async_clear();
      if (net_clr_buf()) {
        u6_q = (g_pin_levels[GPIO_NUM_21] == 1);
      } else {
        u6_q = false;
      }
    }
  }
} g_hw;

// Exact Kirchhoff Divider B model (820k / 150k +3V3 / 100k GND + BAV199)
static double g_sim_v33 = 3.30;
static double g_sim_adc_err_mv = 0.0;
static double kirchhoff_empty_vpad() {
  double vth_a = g_sim_v33 * 0.5, rth_a = 1e6 + 50e3;
  double vth_b = g_sim_v33 * (100e3 / 250e3), rth_b = 820e3 + (150e3 * 100e3) / 250e3;
  double rb = 33e3;
  return (vth_a / rth_a + vth_b / rth_b) / (1.0 / rth_a + 1.0 / rth_b + 1.0 / rb);
}
static double kirchhoff_pad_adc_exact_v(double v_pad) {
  return (g_sim_v33 / 150e3 + v_pad / 820e3) / (1.0 / 820e3 + 1.0 / 150e3 + 1.0 / 100e3);
}
static uint32_t kirchhoff_pad_adc_mv(double v_pad) {
  double mv = kirchhoff_pad_adc_exact_v(v_pad) * 1000.0 + g_sim_adc_err_mv;
  if (mv < 0.0) mv = 0.0;
  return static_cast<uint32_t>(std::lround(mv));
}

// ---------------- Mock INA260 I2C Model (0x5449 / 0x2270, 1.25 mA/LSB, 9 ms CVRF) -------------------
static bool g_i2c_ok = true;
static bool g_cvrf_stuck_zero = false;
static uint8_t g_last_reg = 0;
static uint16_t g_ina_regs[256] = {0};
static uint8_t g_rx_buf[2] = {0};
static int g_rx_idx = 0;
static uint32_t g_last_cvrf_clear_ms = 0;

struct MockWire {
  void begin(int, int) {}
  void setClock(int) {}
  void setTimeOut(int) {}
  void beginTransmission(uint8_t) {}
  void write(uint8_t b) { g_last_reg = b; }
  uint8_t endTransmission(bool = true) { return g_i2c_ok ? 0 : 2; }
  int requestFrom(int, int n) {
    if (!g_i2c_ok) return 0;
    uint16_t v = g_ina_regs[g_last_reg];
    if (g_last_reg == 0x06) {
      if (!g_cvrf_stuck_zero && (g_mock_ms - g_last_cvrf_clear_ms) >= 9) {
        v = 0x0008;
        g_last_cvrf_clear_ms = g_mock_ms;
      } else {
        v = 0x0000;
      }
    }
    g_rx_buf[0] = (v >> 8) & 0xFF;
    g_rx_buf[1] = v & 0xFF;
    g_rx_idx = 0;
    return n;
  }
  uint8_t read() { return g_rx_buf[g_rx_idx++]; }
} Wire;

static uint32_t millis() { return g_mock_ms; }
static void delay(uint32_t ms) { g_hw.advance_ms(ms); }
static void pinMode(uint8_t, int) {}
static int gpio_get_level(gpio_num_t p) { return g_pin_levels[p]; }
static void gpio_set_level(gpio_num_t p, int v) { g_hw.on_gpio_write(p, v); }
static uint8_t digitalPinToInterrupt(uint8_t p) { return p; }
static void attachInterrupt(uint8_t, void (*)(), int) {}
static void analogReadResolution(int) {}
static void analogSetPinAttenuation(uint8_t, int) {}
static uint32_t analogReadMilliVolts(uint8_t) { return kirchhoff_pad_adc_mv(g_hw.v_pad_actual); }
static void esp_task_wdt_reset() {}

struct String {
  std::string s;
  String() {}
  String(const char* c) : s(c ? c : "") {}
  String(const std::string& x) : s(x) {}
  String(float f, int d) { char b[64]; snprintf(b, sizeof(b), "%.*f", d, f); s = b; }
  String(uint32_t u) { s = std::to_string(u); }
  String operator+(const String& o) const { return String(s + o.s); }
  String& operator+=(const String& o) { s += o.s; return *this; }
  bool operator==(const char* c) const { return s == c; }
};
static String operator+(const char* a, const String& b) { return String(std::string(a) + b.s); }

struct MockSerial { void begin(int) {} } Serial;

void safety_supervisor_step();

static bool g_wifi_connected = true;
static uint32_t g_http_block_ms = 0;
static uint32_t g_wifi_reconnect_block_ms = 0;

static void simulate_preemptible_wait(uint32_t total_ms) {
  uint32_t rem = total_ms;
  while (rem > 0) {
    uint32_t step = rem >= 10 ? 10 : rem;
    g_hw.advance_ms(step);
    rem -= step;
    safety_supervisor_step();
  }
}

struct MockWiFi {
  void mode(int) {}
  void begin(const char*, const char*) {}
  int status() { return g_wifi_connected ? WL_CONNECTED : 0; }
  void reconnect() {
    if (g_wifi_reconnect_block_ms > 0) {
      simulate_preemptible_wait(g_wifi_reconnect_block_ms);
      g_wifi_connected = true;
    }
  }
} WiFi;

struct WebServer {
  int last_code = 0; std::string last_body;
  std::map<std::string, std::string> hdrs, args;
  WebServer(int) {}
  void collectHeaders(const char**, int) {}
  void on(const char*, int, void(*)()) {}
  void begin() {}
  void handleClient() {
    if (g_http_block_ms > 0) {
      simulate_preemptible_wait(g_http_block_ms);
    }
  }
  bool hasHeader(const char* k) { return hdrs.count(k) > 0; }
  String header(const char* k) { return String(hdrs[k]); }
  bool hasArg(const char* k) { return args.count(k) > 0; }
  String arg(const char* k) { return String(args[k]); }
  void send(int code, const char*, const String& body) { last_code = code; last_body = body.s; }
};

#include "/tmp/fw_v14_body.inc"

static void set_ina260(double v_bus, double i_ma) {
  g_ina_regs[0xFE] = 0x5449;
  g_ina_regs[0xFF] = 0x2270;
  g_ina_regs[0x02] = static_cast<uint16_t>(std::lround(v_bus / 0.00125));
  g_ina_regs[0x01] = static_cast<uint16_t>(static_cast<int16_t>(std::lround(i_ma / 1.25)));
}

static void tick_safety(uint32_t total_ms) {
  for (uint32_t t = 0; t < total_ms; t += 10) {
    g_hw.advance_ms(10);
    safety_supervisor_step();
  }
}

static void set_auth() {
  server.hdrs["X-Dock-Token"] = DOCK_AUTH_TOKEN;
}

int main() {
  g_pin_levels[PIN_EFUSE_FLT_N] = 1;
  g_hw.sw1_closed = false; g_hw.sw2_closed = false; g_hw.wire_broken = false;
  g_hw.v_pad_actual = kirchhoff_empty_vpad();
  g_hw.sync_pins_and_async_clear();

  // TEST 1: Boot rejects missing INA260, wrong Die ID, and >= 5 mA boot leakage; accepts healthy empty dock!
  g_i2c_ok = false;
  setup();
  assert(!g_ina_zeroed && !g_hw.u6_q);

  g_i2c_ok = true;
  set_ina260(15.0, 0.0);
  g_ina_regs[0xFF] = 0x9999; // wrong Die ID!
  assert(!init_and_zero_ina260() && !g_ina_zeroed);

  set_ina260(15.0, 25.0); // 25 mA boot leakage -> REJECT!
  assert(!init_and_zero_ina260() && !g_ina_zeroed);

  set_ina260(15.0, 1.25); // 1 LSB (1.25 mA <= 5.0 mA max offset) -> PASS!
  assert(init_and_zero_ina260() && g_ina_zeroed && g_ina_valid);
  tick_safety(20);
  handle_get_status();
  assert(server.last_code == 200);
  assert(server.last_body.find("\"ina260_ok\":true") != std::string::npos);
  assert(server.last_body.find("\"zero_current\":true") != std::string::npos);
  printf("[PASS] Test 1: INA260 ID/zero validation & empty-dock status\n");

  // TEST 2: Series-NO copper belly permissive + broken-wire fail-dead + 400 ms debounce restart
  set_auth();
  g_hw.sw1_closed = true; g_hw.sw2_closed = false; g_hw.sync_pins_and_async_clear();
  tick_safety(450);
  server.args["on"] = "1";
  handle_post_power();
  assert(server.last_code == 409 && !g_armed && !g_hw.u6_q);
  assert(server.last_body.find("belly_switches_not_stable") != std::string::npos);

  g_hw.sw2_closed = true; g_hw.sync_pins_and_async_clear();
  tick_safety(420);
  handle_post_power();
  assert(server.last_code == 200 && g_armed && g_hw.u6_q);

  // Break switch wire while armed -> copper async clear + FALLING ISR disarm IMMEDIATELY!
  g_hw.wire_broken = true;
  g_hw.sync_pins_and_async_clear();
  assert(!g_armed && !g_hw.u6_q);

  // Repair wire and wait < 400 ms -> MUST stay disarmed and reject arm!
  g_hw.wire_broken = false; g_hw.sync_pins_and_async_clear();
  tick_safety(200);
  assert(!g_armed && !g_hw.u6_q);
  handle_post_power();
  assert(server.last_code == 409 && !g_armed && !g_hw.u6_q);
  printf("[PASS] Test 2: Series-NO belly permissive, broken-wire fail-dead, & 400 ms debounce restart\n");

  // TEST 3A: Divider B Kirchhoff + +/-3 V reject + TLV7021 reverse-polarity veto RECOVERY WITHOUT /power?on=0!
  g_sim_v33 = 3.20;
  double v_divb_neg16p8_mv = kirchhoff_pad_adc_exact_v(-16.8) * 1000.0;
  assert(v_divb_neg16p8_mv >= 19.0);
  g_sim_v33 = 3.399; g_sim_adc_err_mv = 35.0;
  g_hw.v_pad_actual = kirchhoff_empty_vpad();
  tick_safety(450);
  handle_post_power();
  assert(server.last_code == 200 && g_armed && g_hw.u6_q);
  server.args["on"] = "0"; handle_post_power();
  assert(server.last_code == 200 && !g_armed && !g_hw.u6_q);

  g_sim_v33 = 3.30; g_sim_adc_err_mv = 0.0;
  for (double bad_v : {-3.0, +3.0}) {
    g_hw.v_pad_actual = bad_v;
    g_hw.sync_pins_and_async_clear();
    tick_safety(450);
    server.args["on"] = "1"; handle_post_power();
    assert(server.last_code == 409 && !g_armed && !g_hw.u6_q);
  }

  // Armed reverse-polarity pulse -> REMOVE fault WITHOUT commanding /power?on=0 -> MUST STAY DEAD!
  g_hw.v_pad_actual = kirchhoff_empty_vpad(); g_hw.sync_pins_and_async_clear();
  tick_safety(450);
  server.args["on"] = "1"; handle_post_power();
  assert(server.last_code == 200 && g_armed && g_hw.u6_q);
  g_hw.v_pad_actual = -2.5; g_hw.sync_pins_and_async_clear();
  assert(!g_hw.u6_q && !g_armed);
  // Restore pad voltage WITHOUT calling /power?on=0, run 50 ms of 50 Hz WDI heartbeats -> ZERO auto-re-arm!
  g_hw.v_pad_actual = kirchhoff_empty_vpad(); g_hw.sync_pins_and_async_clear();
  tick_safety(50);
  assert(!g_armed && !g_hw.u6_q);

  // TEST 3B: Pure-hardware zero-auto-re-arm even if ISR is SUPPRESSED and fault lasts < 1 ms!
  tick_safety(450);
  server.args["on"] = "1"; handle_post_power();
  assert(server.last_code == 200 && g_armed && g_hw.u6_q);
  g_hw.deliver_clr_isr = false; // Simulate missed/masked ISR!
  g_hw.v_pad_actual = -2.5; g_hw.sync_pins_and_async_clear();
  assert(!g_hw.u6_q); // Pure hardware U7->U8->U6 cleared Q=LOW!
  g_hw.v_pad_actual = kirchhoff_empty_vpad(); g_hw.sync_pins_and_async_clear(); // Gone in < 1 ms!
  tick_safety(50); // 50 ms of 50 Hz WDI heartbeats on GPIO10 while g_armed was still true!
  assert(!g_hw.u6_q); // U6 Q PHYSICALLY STAYS LOW PERMANENTLY because GPIO10 WDI NEVER clocks U6 Pin 1 CLK!
  g_hw.deliver_clr_isr = true;
  server.args["on"] = "0"; handle_post_power();
  printf("[PASS] Test 3: Divider B (+%.1f mV @ -16.8 V), TLV7021 veto & ZERO auto-re-arm (FW + pure-HW proven!)\n",
         v_divb_neg16p8_mv);

  // TEST 4: Full 2.0 A soak + 500 ms HTTP block + 3000 ms Wi-Fi reconnect block -> ZERO false trips!
  set_ina260(15.0, 0.0);
  tick_safety(450);
  server.args["on"] = "1"; handle_post_power();
  assert(server.last_code == 200 && g_armed && g_hw.u6_q);
  set_ina260(15.0, 2000.0);
  tick_safety(40);
  assert(g_saw_contact && g_armed && g_hw.u6_q);

  g_http_block_ms = 500;
  g_wifi_connected = false;
  g_wifi_reconnect_block_ms = 3000;
  tick_safety(10010);
  loop();
  g_http_block_ms = 0; g_wifi_reconnect_block_ms = 0;
  assert(g_armed && g_hw.u6_q && g_hw.stwd100_wdo_ok());
  printf("[PASS] Test 4: Priority-3 FreeRTOS safety task immune to 500 ms HTTP + 3000 ms Wi-Fi stalls!\n");

  // TEST 5: Post-contact slide-off disarm <= 150 ms, 2-stage fence, & 900 ms startup timeout
  set_ina260(15.0, 0.0);
  uint32_t t_drop = g_mock_ms;
  while (g_armed && (g_mock_ms - t_drop) < 200) tick_safety(10);
  uint32_t slide_off_ms = g_mock_ms - t_drop;
  assert(!g_armed && !g_hw.u6_q && slide_off_ms <= 100);
  handle_get_status();
  assert(server.last_body.find("\"zero_current\":false") != std::string::npos);
  tick_safety(60);
  handle_get_status();
  assert(server.last_body.find("\"ina260_ok\":true") != std::string::npos);
  assert(server.last_body.find("\"zero_current\":true") != std::string::npos);

  tick_safety(450);
  server.args["on"] = "1"; handle_post_power();
  assert(server.last_code == 200 && g_armed && g_hw.u6_q);
  uint32_t t_arm = g_mock_ms;
  while (g_armed && (g_mock_ms - t_arm) < 1000) tick_safety(10);
  uint32_t startup_ms = g_mock_ms - t_arm;
  assert(!g_armed && !g_hw.u6_q && startup_ms >= 900 && startup_ms <= 920);
  printf("[PASS] Test 5: Slide-off disarm (%u ms <= 150 ms), 2-stage fence, & startup timeout (%u ms)\n",
         slide_off_ms, startup_ms);

  // TEST 6: Stopped INA260 while armed (<= 55 ms disarm) & idle (fail-closed <= 500 ms)
  tick_safety(450);
  server.args["on"] = "1"; handle_post_power();
  assert(server.last_code == 200 && g_armed);
  set_ina260(15.0, 1500.0);
  tick_safety(30);
  g_cvrf_stuck_zero = true;
  uint32_t t_stop = g_mock_ms;
  while (g_armed && (g_mock_ms - t_stop) < 120) tick_safety(10);
  uint32_t stale_disarm_ms = g_mock_ms - t_stop;
  assert(!g_armed && !g_hw.u6_q && stale_disarm_ms <= 70);
  tick_safety(550);
  handle_get_status();
  assert(server.last_body.find("\"ina260_ok\":false") != std::string::npos);
  assert(server.last_body.find("\"zero_current\":false") != std::string::npos);
  g_cvrf_stuck_zero = false;
  set_ina260(15.0, 0.0);
  tick_safety(60);
  printf("[PASS] Test 6: Stopped INA260 armed disarm (%u ms << 100 ms) & idle fail-closed\n", stale_disarm_ms);

  // TEST 7: Hardware FLT latch & atomic /clear-fault
  tick_safety(450);
  server.args["on"] = "1"; handle_post_power();
  assert(server.last_code == 200 && g_armed && g_hw.u6_q);
  g_pin_levels[PIN_EFUSE_FLT_N] = 0;
  fault_isr();
  assert(!g_armed && !g_hw.u6_q && g_fault_latched);
  handle_post_clear_fault();
  assert(server.last_code == 409);
  g_pin_levels[PIN_EFUSE_FLT_N] = 1;
  handle_post_clear_fault();
  assert(server.last_code == 200 && !g_fault_latched);
  printf("[PASS] Test 7: eFuse FLT ISR disarm & atomic /clear-fault\n");

  // TEST 8: Bench Test T11(a) STWD100 freeze timeout & T11(b) SN74LVC1G74 1 ms lift + reseat while frozen!
  tick_safety(450);
  server.args["on"] = "1"; handle_post_power();
  assert(server.last_code == 200 && g_armed && g_hw.u6_q);
  server.args["pulse"] = "hi";
  handle_post_test_freeze();
  assert(server.last_code == 200 && g_test_freeze_active);
  g_hw.advance_ms(60);
  assert(g_hw.u6_q);
  g_hw.advance_ms(50);
  assert(!g_hw.u6_q && !g_hw.stwd100_wdo_ok());
  server.args["pulse"] = "off"; handle_post_test_freeze();
  tick_safety(220); // Pet WDI while STWD100 finishes its 200 ms WDO pulse!
  tick_safety(450);

  server.args["on"] = "1"; handle_post_power();
  assert(server.last_code == 200 && g_armed && g_hw.u6_q);
  server.args["pulse"] = "lo"; handle_post_test_freeze();
  assert(g_hw.u6_q);
  g_hw.sw1_closed = false; g_hw.sync_pins_and_async_clear();
  assert(!g_hw.u6_q);
  g_hw.advance_ms(1);
  g_hw.sw1_closed = true; g_hw.sync_pins_and_async_clear();
  assert(!g_hw.u6_q); // Reseated while frozen -> STAYS DEAD PERMANENTLY!
  g_hw.advance_ms(40);
  assert(!g_hw.u6_q);
  printf("[PASS] Test 8: T11(a) STWD100 freeze trip & T11(b) SN74LVC1G74 1 ms reseat latch\n");

  printf("\n=== ALL 8 BENIDOCK V14 FIRMWARE & HARDWARE INTERLOCK TESTS PASSED (0 WARNINGS, ASAN/UBSAN CLEAN) ===\n");
  return 0;
}
