// Beni Room Scanner — Frontend Controller

const $ = (id) => document.getElementById(id);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

const state = {
  wsState: null,
  wsVideo: null,
  connection: null,
  telemetry: null,
  video: { frames_decoded: 0 },
  scanActive: null,
  diagnostics: null,
  scansList: [],
  viewedScanId: null,
  viewedScan: null,
  selectedPanoIdx: 0,
  activeTab: "overview",
  selectedScanMode: "room_explorer",
  dismissedErrorKey: "",
  lastAutoRefreshKey: "",
  lastFpvBitmap: null,
  mapView: { zoom: 1.0, panX: 0, panY: 0 },
  lightboxFrames: [],
  lightboxIdx: -1,
  heldJoy: null,
  joyTimer: null,
  softapCreds: null,
  map3d: {
    scanId: null,
    loading: false,
    data: null,
    gl: null,
    progPts: null,
    progLines: null,
    vboPos: null,
    vboCol: null,
    vboGrid: null,
    gridCount: 0,
    vboCam: null,
    camCount: 0,
    ptCount: 0,
    yaw: 0.65,
    pitch: 0.52,
    dist: 6.2,
    target: [0, 0.9, 0],
    maxY: 2.8,
    ptSize: 3.5,
    autoSpin: true,
    rafId: 0,
    lastTs: 0,
    lastView: null,
  },
};

const FLOW_LABELS = {
  lan_sta: "Home Wi-Fi",
  softap: "Beni Hotspot",
  ble_bootstrap: "Beni Hotspot (BLE)",
  usb_ncm: "USB-C",
  simulator: "3D Simulator",
  auto: "Auto",
  disconnected: "Not Connected",
};

const STEP_ORDER = ["discover", "auth", "http", "ucp", "zenoh", "live"];

// ---------------------------------------------------------------- helpers

function esc(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function wsUrl(path) {
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  return `${proto}//${location.host}${path}`;
}

function toast(msg, kind = "") {
  const el = document.createElement("div");
  el.className = `toast ${kind}`;
  el.textContent = msg;
  $("toast-root").appendChild(el);
  setTimeout(() => el.remove(), 4200);
}

async function api(method, path, body = null) {
  const opts = { method, headers: {} };
  if (body !== null) {
    opts.headers["Content-Type"] = "application/json";
    opts.body = JSON.stringify(body);
  }
  const resp = await fetch(path, opts);
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) {
    const errMsg =
      data?.error?.message ||
      data?.detail ||
      `Request failed (${resp.status})`;
    const hint = data?.error?.hint ? ` — ${data.error.hint}` : "";
    if (data?.connection) applyConnection(data.connection);
    throw new Error(errMsg + hint);
  }
  return data;
}

// ---------------------------------------------------------------- WebSockets

function connectStateWs() {
  const ws = new WebSocket(wsUrl("/ws/state"));
  state.wsState = ws;
  ws.onmessage = (ev) => {
    try {
      const msg = JSON.parse(ev.data);
      if (msg.type === "state") {
        if (msg.connection) applyConnection(msg.connection);
        state.telemetry = msg.telemetry || null;
        state.video = msg.video || { frames_decoded: 0 };
        state.scanActive = msg.scan || null;
        updateTelemetryBar();
        updateScanLiveUi();
        if (!state.lastFpvBitmap) drawFpvFrame();
      }
    } catch (_) {
      // skip malformed frame
    }
  };
  ws.onclose = () => {
    $("conn-dot").className = "status-dot error";
    $("conn-flow-label").textContent = "SERVER OFFLINE";
    setTimeout(connectStateWs, 1200);
  };
}

let decodingFpv = false;
function connectVideoWs() {
  const ws = new WebSocket(wsUrl("/ws/video"));
  ws.binaryType = "blob";
  state.wsVideo = ws;
  ws.onmessage = async (ev) => {
    if (decodingFpv || !(ev.data instanceof Blob)) return;
    decodingFpv = true;
    try {
      const bmp = await createImageBitmap(ev.data);
      if (state.lastFpvBitmap) state.lastFpvBitmap.close();
      state.lastFpvBitmap = bmp;
      drawFpvFrame();
    } catch (_) {
      // ignore corrupt jpeg
    } finally {
      decodingFpv = false;
    }
  };
  ws.onclose = () => setTimeout(connectVideoWs, 1500);
}

// ---------------------------------------------------------------- FPV canvas + HUD

function drawFpvFrame() {
  const canvas = $("fpv-canvas");
  const ctx = canvas.getContext("2d");
  const connected = Boolean(state.connection?.connected);
  const hasRealFrames = connected && (state.video?.frames_decoded || 0) > 0;
  $("fpv-offline-overlay").classList.toggle("hidden", hasRealFrames);

  const badge = $("fpv-badge");
  if (hasRealFrames) {
    badge.textContent = "LIVE";
    badge.className = "badge badge-ok";
  } else if (connected) {
    badge.textContent = "STARTING";
    badge.className = "badge badge-warn";
  } else {
    badge.textContent = "OFFLINE";
    badge.className = "badge badge-muted";
  }

  const bmp = state.lastFpvBitmap;
  if (!bmp) return;

  if (canvas.width !== bmp.width || canvas.height !== bmp.height) {
    canvas.width = bmp.width;
    canvas.height = bmp.height;
  }
  ctx.drawImage(bmp, 0, 0, canvas.width, canvas.height);

  if (!$("chk-fpv-hud").checked || !state.telemetry) return;

  const w = canvas.width;
  const h = canvas.height;
  const t = state.telemetry;

  // Artificial horizon
  ctx.save();
  ctx.translate(w / 2, h / 2);
  ctx.rotate((-(t.roll_deg || 0) * Math.PI) / 180);
  const pitchPx = ((t.pitch_deg || 0) + (t.gimbal_pitch_deg || 0)) * 2.2;
  ctx.strokeStyle = "rgba(56, 189, 248, 0.45)";
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(-70, pitchPx);
  ctx.lineTo(-18, pitchPx);
  ctx.moveTo(18, pitchPx);
  ctx.lineTo(70, pitchPx);
  ctx.stroke();
  ctx.restore();

  // Center crosshair
  ctx.strokeStyle = "rgba(255,255,255,0.5)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(w / 2 - 8, h / 2);
  ctx.lineTo(w / 2 + 8, h / 2);
  ctx.moveTo(w / 2, h / 2 - 8);
  ctx.lineTo(w / 2, h / 2 + 8);
  ctx.stroke();

  // AI Target boxes
  const targets = t.targets || [];
  for (const tg of targets) {
    const bw = (tg.width || 0) * w;
    const bh = (tg.height || 0) * h;
    const bx = (tg.cx || 0) * w - bw / 2;
    const by = (tg.cy || 0) * h - bh / 2;
    const col = tg.label === "pet" ? "#4ade80" : "#fb923c";
    ctx.strokeStyle = col;
    ctx.lineWidth = 2;
    ctx.strokeRect(bx, by, bw, bh);
    const lbl = `${tg.label} #${tg.target_id} · ${tg.distance_m ?? "?"}m`;
    ctx.font = "600 12px monospace";
    const tw = ctx.measureText(lbl).width + 10;
    ctx.fillStyle = "rgba(8, 12, 20, 0.78)";
    ctx.fillRect(bx, Math.max(0, by - 20), tw, 18);
    ctx.fillStyle = col;
    ctx.fillText(lbl, bx + 5, Math.max(13, by - 7));
  }
}

// ---------------------------------------------------------------- connection state & modal

function applyConnection(c) {
  state.connection = c;
  const stage = c.stage || "disconnected";
  const flowLabel = FLOW_LABELS[c.flow] || (c.flow || "disconnected").toUpperCase();

  const dot = $("conn-dot");
  dot.className = "status-dot";
  if (c.connected && !c.degraded) {
    dot.classList.add("online");
  } else if (
    c.degraded ||
    c.link_op ||
    stage.startsWith("ble_") ||
    ["discovering", "probing_http", "ucp_handshaking", "zenoh_tunneling", "wifi_provisioning", "reconnecting", "joining_softap"].includes(stage)
  ) {
    dot.classList.add("busy");
  } else if (stage === "error") {
    dot.classList.add("error");
  } else {
    dot.classList.add("offline");
  }

  $("conn-flow-label").textContent = c.connected ? flowLabel.toUpperCase() : stage.toUpperCase().replace(/_/g, " ");
  $("conn-host-label").textContent = c.connected
    ? (c.host || (c.flow === "simulator" ? "in-process sim" : "linked"))
    : "Click to connect";

  // Modal stage line & stepper
  $("conn-stage-line").textContent = `Stage: ${stage}${c.stage_detail ? " — " + c.stage_detail : ""}`;
  updateStepper(c);

  // BLE button hold prompt (both top banner and inside modal)
  const needsButton = stage === "ble_awaiting_button_auth";
  const isSimBle = Boolean(c.simulator_ble);
  $("modal-button-callout").classList.toggle("hidden", !needsButton);
  $("btn-modal-sim-press").classList.toggle("hidden", !(needsButton && isSimBle));

  if (c.ble_credentials) {
    showSoftApCreds(c.ble_credentials);
  }

  if (!$("connect-modal").classList.contains("hidden")) {
    renderConnHistory(c.stage_history || []);
  }

  // Top contextual alert banner
  const banner = $("alert-banner");
  $("alert-pulse").classList.toggle("hidden", !needsButton);
  $("btn-banner-sim-press").classList.toggle("hidden", !(needsButton && isSimBle));

  if (needsButton) {
    banner.className = "alert-banner warn";
    $("alert-title").textContent = "Physical Button Hold Required on Beni";
    $("alert-msg").textContent = "Hold Beni's physical button for 3–5 seconds until it chimes to authorize pairing.";
    $("alert-hint").textContent = isSimBle
      ? "Simulator active: click “Simulate 5s Button Hold” on the right."
      : "Once paired, the MD-TS key is saved on this host for future reconnects.";
  } else if (stage === "reconnecting") {
    banner.className = "alert-banner warn";
    $("alert-title").textContent = `Reconnecting to Beni (attempt ${c.reconnect_attempt || 1})`;
    $("alert-msg").textContent = c.stage_detail || "Link interrupted — attempting automatic recovery…";
    $("alert-hint").textContent = "Motion axes zeroed for safety.";
  } else if (c.last_error) {
    const eKey = `${c.last_error.code}:${c.last_error.message}`;
    if (state.dismissedErrorKey !== eKey) {
      banner.className = "alert-banner error";
      $("alert-title").textContent = c.last_error.code || "Connection Error";
      $("alert-msg").textContent = c.last_error.message || "Could not connect to Beni.";
      $("alert-hint").textContent = c.last_error.hint ? `Hint: ${c.last_error.hint}` : "";
    } else {
      banner.classList.add("hidden");
    }
  } else {
    banner.classList.add("hidden");
  }
}

function updateStepper(c) {
  const stage = c.stage || "disconnected";
  let doneUpTo = -1;
  let activeIdx = -1;
  if (c.connected || stage === "connected" || stage === "degraded") {
    doneUpTo = 5;
  } else if (["discovering", "ble_connecting", "ble_fetching_wifi_info", "joining_softap", "wifi_provisioning"].includes(stage)) {
    activeIdx = 0;
  } else if (stage === "ble_awaiting_button_auth") {
    doneUpTo = 0;
    activeIdx = 1;
  } else if (stage === "probing_http") {
    doneUpTo = 1;
    activeIdx = 2;
  } else if (stage === "ucp_handshaking" || stage === "reconnecting") {
    doneUpTo = 2;
    activeIdx = 3;
  } else if (stage === "zenoh_tunneling" || stage === "security_handshaking") {
    doneUpTo = 3;
    activeIdx = 4;
  } else if (stage === "stream_starting") {
    doneUpTo = 4;
    activeIdx = 5;
  }

  $$("#conn-stepper .step").forEach((el) => {
    const idx = STEP_ORDER.indexOf(el.dataset.step);
    el.classList.remove("done", "active", "error");
    if (stage === "error") {
      if (idx === Math.max(0, activeIdx)) el.classList.add("error");
    } else if (idx <= doneUpTo) {
      el.classList.add("done");
    } else if (idx === activeIdx) {
      el.classList.add("active");
    }
  });
}

function renderConnHistory(items) {
  const ul = $("conn-stage-history");
  if (!items.length) {
    ul.innerHTML = `<li><span class="ev-ts">—</span><span class="ev-phase">idle</span><span>No connection events yet.</span></li>`;
    return;
  }
  ul.innerHTML = items
    .slice(-14)
    .reverse()
    .map((h) => {
      const ts = h.ts ? new Date(h.ts * 1000).toLocaleTimeString() : "—";
      return `<li><span class="ev-ts">${ts}</span><span class="ev-phase">${esc(h.stage)}</span><span>${esc(h.detail || "")}</span></li>`;
    })
    .join("");
}

function showSoftApCreds(creds) {
  if (!creds) return;
  if (!creds.password && state.softapCreds?.password && state.softapCreds.ssid === creds.ssid) {
    creds = state.softapCreds;
  } else if (creds.password) {
    state.softapCreds = creds;
  }
  const box = $("modal-creds-box");
  box.classList.remove("hidden");
  const pw = creds.password || (creds.password_set ? "•••••••• (fetch again to reveal)" : "—");
  box.innerHTML = `
    <div>
      <strong>Beni Hotspot:</strong> SSID <code>${esc(creds.ssid || "—")}</code> ·
      Password <code>${esc(pw)}</code> ·
      IP <code>${esc(creds.ap_ip || "192.168.7.1")}</code>
    </div>
    ${creds.password ? `<button type="button" class="btn btn-secondary btn-xs" id="btn-copy-softap">Copy Password</button>` : ""}
  `;
  const copyBtn = $("btn-copy-softap");
  if (copyBtn && creds.password) {
    copyBtn.onclick = () => {
      navigator.clipboard?.writeText(creds.password);
      toast("Hotspot password copied!", "ok");
    };
  }
}

function updateTelemetryBar() {
  const t = state.telemetry;
  $("t-battery").textContent = t ? `${t.battery_soc}%${t.charging ? " ⚡" : ""}` : "—";
  $("t-posture").textContent = t ? (t.posture_name || "—") : "—";
  $("t-obstacle").textContent = t && t.obstacle_cm > 0 ? `${t.obstacle_cm} cm` : (t ? "Clear" : "—");
  const yaw = state.scanActive?.pose?.yaw_deg ?? 0;
  $("t-heading").textContent = `${Math.round(yaw)}°`;
  $("t-video-frames").textContent = String(state.video?.frames_decoded || 0);
}

// ---------------------------------------------------------------- host diagnostics & discovery

async function loadDiagnostics() {
  try {
    const d = await api("GET", "/api/diagnostics");
    state.diagnostics = d;
    renderDiagnostics(d);
  } catch (err) {
    console.warn("diagnostics failed", err);
  }
}

function renderDiagnostics(d) {
  const chips = [];
  if (d.bluetooth?.available) {
    chips.push(`<span class="diag-chip ok">BT: ${esc(d.bluetooth.adapter)} ready</span>`);
  } else {
    chips.push(`<span class="diag-chip warn">BT: ${esc(d.bluetooth?.detail || "unavailable")}</span>`);
  }
  if (d.lan_ip) chips.push(`<span class="diag-chip">LAN: ${esc(d.lan_ip)}</span>`);
  if (d.tailscale_ip) chips.push(`<span class="diag-chip">Tailscale: ${esc(d.tailscale_ip)}</span>`);
  if (d.md_ts_identity?.client_id_hex) {
    const pairedTxt = d.md_ts_identity.has_paired_robot_key ? "paired" : "unpaired";
    chips.push(
      `<span class="diag-chip ${d.md_ts_identity.has_paired_robot_key ? "ok" : ""}">Key: ${esc(String(d.md_ts_identity.client_id_hex).slice(0, 10))} (${pairedTxt})</span>`
    );
  }
  if (!d.os_wifi_switch?.supported) {
    chips.push(`<span class="diag-chip warn">No auto Wi-Fi switch (no nmcli)</span>`);
    $("os-wifi-warning").textContent = d.os_wifi_switch?.note || "";
    $("os-wifi-warning").classList.remove("hidden");
  } else {
    $("os-wifi-warning").classList.add("hidden");
  }
  $("diag-chips").innerHTML = chips.join("");
}

async function runDiscovery() {
  const btn = $("btn-discover");
  btn.disabled = true;
  btn.textContent = "Scanning…";
  $("discovered-robots").innerHTML = `<div class="discovered-empty">Scanning Bluetooth advertisements &amp; local network…</div>`;
  try {
    const res = await api("POST", "/api/discovery/scan", {
      include_ble: true,
      include_lan: true,
      deep_lan_scan: $("chk-deep-lan").checked,
      timeout: 5.0,
    });
    if (res.diagnostics) renderDiagnostics(res.diagnostics);
    const robots = res.robots || [];
    if (!robots.length) {
      $("discovered-robots").innerHTML = `<div class="discovered-empty">No Beni robots answered yet. Make sure Beni is powered on, or try <strong>Deep LAN scan</strong> / <strong>3D Simulator</strong>.</div>`;
    } else {
      $("discovered-robots").innerHTML = robots
        .map((r, idx) => {
          const badge = r.requires_ble_bootstrap || r.flow === "ble_bootstrap" ? "BLE" : (r.flow || "NET").toUpperCase();
          const addr = r.requires_ble_bootstrap && r.ble_address ? r.ble_address : (r.host || r.ble_address || "—");
          const extra = r.rssi != null ? `RSSI ${r.rssi} dBm` : (r.interface || "");
          return `
            <button type="button" class="robot-found-card" data-found-idx="${idx}">
              <div class="robot-found-name">
                <span>${esc(r.name || "Beni Robot")}</span>
                <span class="badge badge-live">${esc(badge)}</span>
              </div>
              <div class="robot-found-meta">${esc(addr)} ${extra ? "· " + esc(extra) : ""}</div>
            </button>
          `;
        })
        .join("");
      $$(".robot-found-card").forEach((card) => {
        card.onclick = () => selectDiscoveredRobot(robots[Number(card.dataset.foundIdx)]);
      });
    }
  } catch (err) {
    toast(err.message, "err");
  } finally {
    btn.disabled = false;
    btn.textContent = "Scan Bluetooth & Wi-Fi";
  }
}

function selectDiscoveredRobot(r) {
  if (r.requires_ble_bootstrap || (r.flow === "ble_bootstrap" && r.ble_address)) {
    $("in-ble-addr").value = r.ble_address;
    setFlowTab("ble_home_wifi");
    toast(`Selected ${r.name || r.ble_address} — enter Home Wi-Fi or fetch hotspot password.`, "ok");
  } else if (r.flow === "simulator") {
    setFlowTab("simulator");
    connectFlow({ mode: "simulator" }, "Connected to 3D Simulator!");
  } else if (r.flow === "softap" || r.host === "192.168.7.1") {
    $("in-softap-host").value = r.host || "192.168.7.1";
    setFlowTab("softap");
    connectFlow({ flow: "softap", host: r.host || "192.168.7.1" }, `Connected to ${r.host}`);
  } else {
    $("in-lan-host").value = r.host || "";
    setFlowTab("lan_sta");
    connectFlow({ flow: "lan_sta", host: r.host || "" }, `Connected to ${r.host}`);
  }
}

async function connectFlow(payload, okMsg = "Connected to Beni!") {
  state.dismissedErrorKey = "";
  try {
    const res = await api("POST", "/api/connection", payload);
    if (res.connection) applyConnection(res.connection);
    if (res.ble_credentials) showSoftApCreds(res.ble_credentials);
    toast(okMsg, "ok");
    closeConnectModal();
  } catch (err) {
    toast(err.message, "err");
  }
}

// ---------------------------------------------------------------- scan live state & history

function updateScanLiveUi() {
  const s = state.scanActive;
  const running = Boolean(s?.running);
  const manualActive = Boolean(s?.manual_active);

  $("scan-live-box").classList.toggle("hidden", !running);
  $("scan-form").classList.toggle("hidden", running);
  $("fpv-scan-pill").classList.toggle("hidden", !running);

  const badge = $("scan-status-badge");
  if (running) {
    badge.textContent = (s.phase || "RUNNING").toUpperCase();
    badge.className = "badge badge-live";
    $("fpv-scan-pill-text").textContent = `${(s.phase || "SCANNING").toUpperCase()} · ${s.frames_captured || 0}F`;
    $("scan-live-phase").textContent = (s.phase || "scanning").replace(/_/g, " ");
    $("scan-live-pct").textContent = `${Math.round((s.progress || 0) * 100)}%`;
    $("scan-progress-bar").style.width = `${Math.round((s.progress || 0) * 100)}%`;
    $("scan-live-detail").textContent = s.phase_detail || "";
    $("scan-live-stations").textContent = `${s.stations_completed || 0}/${s.target_stations || 1}`;
    $("scan-live-frames").textContent = String(s.frames_captured || 0);
    $("scan-live-pose").textContent = `${(s.pose?.x_m ?? 0).toFixed(2)}m, ${(s.pose?.y_m ?? 0).toFixed(2)}m`;
  } else if (manualActive) {
    badge.textContent = "MANUAL LIVE";
    badge.className = "badge badge-ok";
  } else {
    badge.textContent = "IDLE";
    badge.className = "badge badge-muted";
  }

  // Live refresh viewed scan whenever a running scan captures a frame, stitches a pano, or finishes
  if (s?.scan_id) {
    const key = `${s.scan_id}:${s.status}:${s.frames_captured}:${s.panoramas_ready}:${s.stations_completed}`;
    if (key !== state.lastAutoRefreshKey) {
      state.lastAutoRefreshKey = key;
      if (running || state.viewedScanId === s.scan_id || !state.viewedScanId) {
        loadScanDetail(s.scan_id, { silent: true });
      }
      refreshScansList();
    } else if (running && state.viewedScanId === s.scan_id) {
      // Repaint live robot heading cone smoothly on the 2D map
      redrawActiveMap();
    }
  }
}

async function refreshScansList() {
  try {
    const res = await api("GET", "/api/scans");
    state.scansList = res.scans || [];
    $("scans-count").textContent = String(state.scansList.length);
    renderScansList();
    if (!state.viewedScanId && state.scansList.length > 0) {
      loadScanDetail(state.scansList[0].scan_id, { silent: true });
    }
  } catch (err) {
    console.warn("list scans failed", err);
  }
}

function renderScansList() {
  const root = $("scans-list");
  if (!state.scansList.length) {
    root.innerHTML = `<div class="empty-mini">No room scans saved yet.</div>`;
    return;
  }
  root.innerHTML = state.scansList
    .map((sc) => {
      const active = sc.scan_id === state.viewedScanId ? "active" : "";
      const thumbUrl = sc.cover_frame
        ? `/api/scans/${encodeURIComponent(sc.scan_id)}/frames/${encodeURIComponent(sc.cover_frame)}?thumb=1`
        : "";
      const thumbHtml = thumbUrl
        ? `<img class="scan-item-thumb" src="${thumbUrl}" alt="" loading="lazy" />`
        : `<div class="scan-item-thumb"></div>`;
      const when = sc.created_at ? new Date(sc.created_at).toLocaleString([], { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" }) : "";
      return `
        <div class="scan-item ${active}" data-scan-id="${esc(sc.scan_id)}">
          ${thumbHtml}
          <div>
            <div class="scan-item-title">${esc(sc.name)}</div>
            <div class="scan-item-meta">${sc.station_count}S · ${sc.frame_count}F · ${sc.panorama_count}P · ${esc(when)}</div>
          </div>
          <button type="button" class="btn btn-ghost btn-xs btn-del-scan" data-del-id="${esc(sc.scan_id)}" title="Delete scan">✕</button>
        </div>
      `;
    })
    .join("");

  $$(".scan-item").forEach((el) => {
    el.onclick = (ev) => {
      if (ev.target.closest(".btn-del-scan")) return;
      loadScanDetail(el.dataset.scanId);
    };
  });
  $$(".btn-del-scan").forEach((btn) => {
    btn.onclick = async (ev) => {
      ev.stopPropagation();
      const sid = btn.dataset.delId;
      try {
        await api("DELETE", `/api/scans/${encodeURIComponent(sid)}`);
        toast("Scan deleted", "ok");
        if (state.viewedScanId === sid) {
          state.viewedScanId = null;
          state.viewedScan = null;
          renderViewedScan();
        }
        refreshScansList();
      } catch (err) {
        toast(err.message, "err");
      }
    };
  });
}

async function loadScanDetail(scanId, { silent = false } = {}) {
  try {
    const manifest = await api("GET", `/api/scans/${encodeURIComponent(scanId)}`);
    const changedScan = state.viewedScanId !== scanId;
    state.viewedScanId = scanId;
    state.viewedScan = manifest;
    if (changedScan) {
      state.selectedPanoIdx = 0;
      state.mapView = { zoom: 1.0, panX: 0, panY: 0 };
      if (manifest.has_3d) {
        state.activeTab = "map3d";
        $$(".stage-tab").forEach((t) => t.classList.toggle("active", t.dataset.tab === "map3d"));
      }
    }
    renderScansList();
    renderViewedScan();
  } catch (err) {
    if (!silent) toast(err.message, "err");
  }
}

// ---------------------------------------------------------------- spatial explorer rendering

function renderViewedScan() {
  const m = state.viewedScan;
  const hasScan = Boolean(m);
  $("stage-empty").classList.toggle("hidden", hasScan);

  $$(".tab-pane").forEach((pane) => {
    const id = pane.id.replace("tab-", "");
    pane.classList.toggle("hidden", !hasScan || id !== state.activeTab);
  });

  if (!m) {
    $("viewer-title").textContent = "Spatial Scan Explorer";
    $("viewer-subtitle").textContent = "Connect Beni and start a scan — or select a saved scan — to inspect the 2D floorplan, 360° panoramas, and captured frames.";
    $("viewer-status-badge").classList.add("hidden");
    $("btn-download-ply")?.classList.add("hidden");
    $("btn-download-floorplan").classList.add("hidden");
    $("btn-export-zip").classList.add("hidden");
    ["kpi-stations", "kpi-frames", "kpi-panos", "kpi-hits", "kpi-dets"].forEach((id) => ($(id).textContent = "0"));
    stopMap3dLoop();
    return;
  }

  const stations = m.stations || [];
  const frames = m.frames || [];
  const panos = m.panoramas || [];
  const rays = m.obstacle_rays || [];
  const dets = m.detections || [];
  const hits = rays.filter((r) => r.hit).length;

  $("viewer-title").textContent = m.name || m.scan_id;
  const created = m.created_at ? new Date(m.created_at).toLocaleString() : "";
  const dimTxt =
    m.has_3d && m.model_3d?.room_dimensions_m
      ? ` · 3D ${m.model_3d.room_dimensions_m[0]}m × ${m.model_3d.room_dimensions_m[2]}m × ${m.model_3d.room_dimensions_m[1]}m (${(m.model_3d.total_voxel_points || m.model_3d.point_count || 0).toLocaleString()} pts)`
      : "";
  $("viewer-subtitle").textContent = `${m.mode.replace(/_/g, " ")} · ${m.robot_flow || "robot"} (${m.robot_host || ""})${dimTxt} · ${created}`;

  const stBadge = $("viewer-status-badge");
  stBadge.classList.remove("hidden");
  stBadge.textContent = (m.status || "completed").toUpperCase();
  stBadge.className =
    "badge " +
    (m.status === "running"
      ? "badge-live"
      : m.status === "completed"
      ? "badge-ok"
      : m.status === "error"
      ? "badge-err"
      : "badge-warn");

  const plyLink = $("btn-download-ply");
  if (plyLink) {
    const has3d = Boolean(m.has_3d);
    plyLink.href = m.model_3d?.ply_url || `/api/scans/${encodeURIComponent(m.scan_id)}/pointcloud.ply`;
    plyLink.download = `${m.scan_id}.ply`;
    plyLink.classList.toggle("hidden", !has3d);
  }

  const fpLink = $("btn-download-floorplan");
  fpLink.href = `/api/scans/${encodeURIComponent(m.scan_id)}/floorplan.png`;
  fpLink.download = `${m.scan_id}-floorplan.png`;
  fpLink.classList.toggle("hidden", frames.length === 0 && !m.has_3d);

  const zipLink = $("btn-export-zip");
  zipLink.href = `/api/scans/${encodeURIComponent(m.scan_id)}/export.zip`;
  zipLink.download = `${m.scan_id}.zip`;
  zipLink.classList.toggle("hidden", frames.length === 0);

  $("kpi-stations").textContent = String(stations.length);
  $("kpi-frames").textContent = String(frames.length);
  $("kpi-panos").textContent = String(panos.length);
  $("kpi-hits").textContent = String(hits);
  $("kpi-dets").textContent = String(dets.length);

  renderPanoramas(m);
  renderFramesStrip(m);
  renderGallery(m);
  renderScanEvents(m);
  if (state.activeTab === "map3d") {
    ensureMap3dLoaded(m);
  } else {
    stopMap3dLoop();
  }
  requestAnimationFrame(() => redrawActiveMap());
}

function renderPanoramas(m) {
  const panos = m.panoramas || [];
  if (state.selectedPanoIdx >= panos.length) state.selectedPanoIdx = Math.max(0, panos.length - 1);

  const pillsHtml = panos
    .map(
      (p, i) =>
        `<button type="button" class="pill-btn ${i === state.selectedPanoIdx ? "active" : ""}" data-pano-idx="${i}">${esc(p.station_id)}</button>`
    )
    .join("");
  $("overview-pano-stations").innerHTML = pillsHtml;
  $("pano-tab-stations").innerHTML = pillsHtml;

  $$("[data-pano-idx]").forEach((btn) => {
    btn.onclick = () => {
      state.selectedPanoIdx = Number(btn.dataset.panoIdx);
      renderPanoramas(state.viewedScan);
    };
  });

  const ovWrap = $("overview-pano-wrap");
  const tabWrap = $("pano-tab-viewport");
  const dlBtn = $("btn-download-pano");

  if (!panos.length) {
    if (m.has_3d && m.model_3d?.iso_preview_url) {
      const isoUrl = `${m.model_3d.iso_preview_url}?t=${encodeURIComponent(m.updated_at || "")}`;
      ovWrap.innerHTML = `<img src="${isoUrl}" alt="3D Room Map Preview" style="width:100%;height:100%;object-fit:contain;cursor:pointer;" id="overview-iso-img" />`;
      $("overview-iso-img")?.addEventListener("click", () => setStageTab("map3d"));
      $("overview-pano-sub").textContent = "3D Isometric Preview · Click to open Interactive 3D Map";
      tabWrap.innerHTML = `<div class="pano-placeholder">This scan is a full 3D reconstruction — open the <strong>3D Room Map</strong> tab to orbit interactively.</div>`;
    } else {
      const emptyMsg = `<div class="pano-placeholder">Panorama stitches automatically once a station completes its 360° sweep.</div>`;
      ovWrap.innerHTML = emptyMsg;
      tabWrap.innerHTML = emptyMsg;
    }
    $("pano-tab-meta").textContent = "";
    dlBtn.classList.add("hidden");
    return;
  }

  const p = panos[state.selectedPanoIdx];
  const url = `/api/scans/${encodeURIComponent(m.scan_id)}/panoramas/${encodeURIComponent(p.filename)}?t=${encodeURIComponent(m.updated_at || "")}`;
  const imgTag = `<img src="${url}" alt="360° panorama for ${esc(p.station_id)}" draggable="false" />`;
  ovWrap.innerHTML = imgTag;
  tabWrap.innerHTML = imgTag;
  $("overview-pano-sub").textContent = `${p.station_id} · ${p.width}×${p.height}px · ${p.frame_count} views · Drag to pan`;
  $("pano-tab-meta").textContent = `Station ${p.station_id} · Start heading ${p.start_yaw_deg}° · Step ${p.step_deg}° · ${p.frame_count} stitched frames (${p.width}×${p.height}px)`;
  dlBtn.href = url;
  dlBtn.download = `${m.scan_id}-${p.filename}`;
  dlBtn.classList.remove("hidden");
}

function makeFrameCardHtml(scanId, f, idx) {
  const thumb = `/api/scans/${encodeURIComponent(scanId)}/frames/${encodeURIComponent(f.filename)}?thumb=1`;
  const detBadge = (f.targets || []).length
    ? `<span class="badge badge-warn">${f.targets.length} det</span>`
    : "";
  const obs = f.obstacle_cm > 0 ? `${f.obstacle_cm}cm` : "clear";
  return `
    <div class="frame-card" data-frame-idx="${idx}">
      <img src="${thumb}" alt="Frame ${f.index}" loading="lazy" />
      <div class="frame-card-info">
        <div class="frame-card-top">
          <span>${esc(f.station_id)} · #${f.index}</span>
          ${detBadge}
        </div>
        <div class="frame-card-sub">${Math.round(f.yaw_deg)}° · ${obs} · ${esc(f.elevation || "level")}</div>
      </div>
    </div>
  `;
}

function renderFramesStrip(m) {
  const frames = m.frames || [];
  const root = $("overview-frames-strip");
  if (!frames.length) {
    root.innerHTML = `<div class="empty-mini">Frames will appear here as Beni captures the room.</div>`;
    return;
  }
  root.innerHTML = frames.map((f, i) => makeFrameCardHtml(m.scan_id, f, i)).join("");
  root.querySelectorAll(".frame-card").forEach((el) => {
    el.onclick = () => openLightbox(frames, Number(el.dataset.frameIdx));
  });
}

function renderGallery(m) {
  const frames = m.frames || [];
  const stSelect = $("filter-station");
  const curSt = stSelect.value || "all";
  const stIds = Array.from(new Set(frames.map((f) => f.station_id)));
  stSelect.innerHTML =
    `<option value="all">All Stations (${frames.length})</option>` +
    stIds.map((id) => `<option value="${esc(id)}">${esc(id)}</option>`).join("");
  stSelect.value = stIds.includes(curSt) ? curSt : "all";

  const elevVal = $("filter-elev").value || "all";
  const filtered = frames.filter((f) => {
    if (stSelect.value !== "all" && f.station_id !== stSelect.value) return false;
    if (elevVal !== "all" && (f.elevation || "level") !== elevVal) return false;
    return true;
  });

  const grid = $("gallery-grid");
  if (!filtered.length) {
    grid.innerHTML = `<div class="empty-mini">No frames match the current filter.</div>`;
    return;
  }
  grid.innerHTML = filtered.map((f, i) => makeFrameCardHtml(m.scan_id, f, i)).join("");
  grid.querySelectorAll(".frame-card").forEach((el) => {
    el.onclick = () => openLightbox(filtered, Number(el.dataset.frameIdx));
  });
}

function renderScanEvents(m) {
  const events = (m.events || []).slice().reverse();
  const ul = $("scan-events-list");
  if (!events.length) {
    ul.innerHTML = `<li><span class="ev-ts">—</span><span class="ev-phase">info</span><span>No events recorded.</span></li>`;
    return;
  }
  ul.innerHTML = events
    .map((e) => {
      const ts = e.ts ? new Date(e.ts * 1000).toLocaleTimeString() : "—";
      return `<li><span class="ev-ts">${ts}</span><span class="ev-phase">${esc(e.phase)}</span><span>${esc(e.message)}</span></li>`;
    })
    .join("");
}

// ---------------------------------------------------------------- Interactive 2D Spatial Map Canvas

const mapHitTargets = new WeakMap();

function redrawActiveMap() {
  if (!state.viewedScan) return;
  if (state.activeTab === "overview") {
    drawSpatialMap($("map-canvas-overview"), state.viewedScan, { interactiveZoom: false });
  } else if (state.activeTab === "map") {
    drawSpatialMap($("map-canvas-full"), state.viewedScan, { interactiveZoom: true });
  }
}

function drawSpatialMap(canvas, manifest, { interactiveZoom = false } = {}) {
  if (!canvas || !manifest) return;
  const rect = canvas.getBoundingClientRect();
  if (rect.width < 10 || rect.height < 10) return;

  const dpr = Math.min(2, window.devicePixelRatio || 1);
  canvas.width = Math.round(rect.width * dpr);
  canvas.height = Math.round(rect.height * dpr);
  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);

  const W = rect.width;
  const H = rect.height;

  ctx.fillStyle = "#070b13";
  ctx.fillRect(0, 0, W, H);

  const stations = manifest.stations || [];
  const frames = manifest.frames || [];
  const rays = manifest.obstacle_rays || [];
  const dets = manifest.detections || [];
  const livePose =
    state.scanActive?.running && state.scanActive?.scan_id === manifest.scan_id
      ? state.scanActive.pose
      : null;

  const xs = [0];
  const ys = [0];
  stations.forEach((s) => { xs.push(s.x_m); ys.push(s.y_m); });
  frames.forEach((f) => { xs.push(f.x_m); ys.push(f.y_m); });
  rays.forEach((r) => { xs.push(r.end_x_m); ys.push(r.end_y_m); });
  dets.forEach((d) => { xs.push(d.world_x_m); ys.push(d.world_y_m); });
  if (livePose) { xs.push(livePose.x_m); ys.push(livePose.y_m); }

  const minX = Math.min(...xs) - 1.0;
  const maxX = Math.max(...xs) + 1.0;
  const minY = Math.min(...ys) - 1.0;
  const maxY = Math.max(...ys) + 1.0;
  const spanX = Math.max(4.0, maxX - minX);
  const spanY = Math.max(4.0, maxY - minY);

  const pad = 34;
  const baseScale = Math.min((W - pad * 2) / spanX, (H - pad * 2) / spanY);
  const zoom = interactiveZoom ? state.mapView.zoom : 1.0;
  const panX = interactiveZoom ? state.mapView.panX : 0;
  const panY = interactiveZoom ? state.mapView.panY : 0;
  const pxPerM = baseScale * zoom;
  const cxW = 0.5 * (minX + maxX);
  const cyW = 0.5 * (minY + maxY);

  const toPx = (wx, wy) => [
    W * 0.5 + (wx - cxW) * pxPerM + panX,
    H * 0.5 - (wy - cyW) * pxPerM + panY,
  ];

  // 1m grid
  const gx0 = Math.floor(cxW - (W / 2 + Math.abs(panX)) / pxPerM) - 1;
  const gx1 = Math.ceil(cxW + (W / 2 + Math.abs(panX)) / pxPerM) + 1;
  const gy0 = Math.floor(cyW - (H / 2 + Math.abs(panY)) / pxPerM) - 1;
  const gy1 = Math.ceil(cyW + (H / 2 + Math.abs(panY)) / pxPerM) + 1;

  for (let gx = gx0; gx <= gx1; gx++) {
    const [sx] = toPx(gx, 0);
    ctx.strokeStyle = gx === 0 ? "rgba(56, 189, 248, 0.22)" : "rgba(148, 163, 184, 0.08)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(sx, 0);
    ctx.lineTo(sx, H);
    ctx.stroke();
  }
  for (let gy = gy0; gy <= gy1; gy++) {
    const [, sy] = toPx(0, gy);
    ctx.strokeStyle = gy === 0 ? "rgba(56, 189, 248, 0.22)" : "rgba(148, 163, 184, 0.08)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, sy);
    ctx.lineTo(W, sy);
    ctx.stroke();
  }

  const showRays = !interactiveZoom || $("layer-rays").checked;
  const showFov = !interactiveZoom || $("layer-fov").checked;
  const showDets = !interactiveZoom || $("layer-dets").checked;

  // Obstacle & free-space rays
  if (showRays) {
    for (const r of rays) {
      const [x0, y0] = toPx(r.origin_x_m, r.origin_y_m);
      const [x1, y1] = toPx(r.end_x_m, r.end_y_m);
      ctx.strokeStyle = r.hit ? "rgba(249, 115, 22, 0.28)" : "rgba(56, 189, 248, 0.14)";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(x0, y0);
      ctx.lineTo(x1, y1);
      ctx.stroke();
      if (r.hit) {
        ctx.fillStyle = "#f97316";
        ctx.beginPath();
        ctx.arc(x1, y1, 3.6, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  }

  // Camera FOV wedges (clickable)
  const hitList = [];
  if (showFov) {
    const fovHalf = (28 * Math.PI) / 180;
    const wedgeM = 0.85;
    frames.forEach((f, idx) => {
      if (f.elevation && f.elevation !== "level" && f.elevation !== "manual") return;
      const yaw = (f.yaw_deg * Math.PI) / 180;
      const [x0, y0] = toPx(f.x_m, f.y_m);
      const [x1, y1] = toPx(f.x_m + Math.cos(yaw - fovHalf) * wedgeM, f.y_m + Math.sin(yaw - fovHalf) * wedgeM);
      const [x2, y2] = toPx(f.x_m + Math.cos(yaw + fovHalf) * wedgeM, f.y_m + Math.sin(yaw + fovHalf) * wedgeM);
      const [xm, ym] = toPx(f.x_m + Math.cos(yaw) * (wedgeM * 0.62), f.y_m + Math.sin(yaw) * (wedgeM * 0.62));

      ctx.fillStyle = "rgba(45, 212, 191, 0.12)";
      ctx.strokeStyle = "rgba(45, 212, 191, 0.45)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(x0, y0);
      ctx.lineTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();

      hitList.push({ x: xm, y: ym, r: 16, frame: f, idx });
    });
  }
  mapHitTargets.set(canvas, hitList);

  // Station trajectory line
  if (stations.length >= 2) {
    ctx.strokeStyle = "rgba(96, 165, 250, 0.85)";
    ctx.lineWidth = 3;
    ctx.setLineDash([6, 4]);
    ctx.beginPath();
    stations.forEach((s, i) => {
      const [sx, sy] = toPx(s.x_m, s.y_m);
      if (i === 0) ctx.moveTo(sx, sy);
      else ctx.lineTo(sx, sy);
    });
    ctx.stroke();
    ctx.setLineDash([]);
  }

  // AI Detections
  if (showDets) {
    for (const d of dets) {
      const [dx, dy] = toPx(d.world_x_m, d.world_y_m);
      const col = d.label === "pet" ? "#4ade80" : "#fb923c";
      ctx.fillStyle = col;
      ctx.beginPath();
      ctx.arc(dx, dy, 6, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = "#fff";
      ctx.lineWidth = 1.5;
      ctx.stroke();
      ctx.font = "600 11px monospace";
      ctx.fillText(`${d.label} #${d.target_id}`, dx + 9, dy + 4);
    }
  }

  // Station markers
  stations.forEach((s) => {
    const [sx, sy] = toPx(s.x_m, s.y_m);
    ctx.fillStyle = "#0ea5e9";
    ctx.beginPath();
    ctx.arc(sx, sy, 12, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = "#e0f2fe";
    ctx.lineWidth = 2;
    ctx.stroke();
    ctx.fillStyle = "#ffffff";
    ctx.font = "700 10px monospace";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(s.station_id, sx, sy);
  });
  ctx.textAlign = "left";
  ctx.textBaseline = "alphabetic";

  // Live animated robot pose while scanning
  if (livePose) {
    const [rx, ry] = toPx(livePose.x_m, livePose.y_m);
    const rad = (-livePose.yaw_deg * Math.PI) / 180;
    ctx.save();
    ctx.translate(rx, ry);
    ctx.rotate(rad);
    ctx.fillStyle = "rgba(56, 189, 248, 0.25)";
    ctx.beginPath();
    ctx.moveTo(0, 0);
    ctx.arc(0, 0, 34, -0.5, 0.5);
    ctx.closePath();
    ctx.fill();
    ctx.fillStyle = "#34d399";
    ctx.beginPath();
    ctx.moveTo(12, 0);
    ctx.lineTo(-8, -7);
    ctx.lineTo(-5, 0);
    ctx.lineTo(-8, 7);
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  }

  // Metric scale bar
  const barPx = pxPerM;
  if (barPx >= 26 && barPx <= W * 0.45) {
    const x1 = W - 18;
    const x0 = x1 - barPx;
    const y = H - 16;
    ctx.strokeStyle = "#cbd5e1";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(x0, y);
    ctx.lineTo(x1, y);
    ctx.moveTo(x0, y - 4);
    ctx.lineTo(x0, y + 4);
    ctx.moveTo(x1, y - 4);
    ctx.lineTo(x1, y + 4);
    ctx.stroke();
    ctx.fillStyle = "#cbd5e1";
    ctx.font = "600 11px monospace";
    ctx.fillText("1.0 m", x0 + barPx / 2 - 16, y - 7);
  }
}

function bindMapInteractions(canvas, { allowPanZoom = false } = {}) {
  let dragging = false;
  let moved = false;
  let startX = 0;
  let startY = 0;

  canvas.addEventListener("mousedown", (e) => {
    if (!allowPanZoom) return;
    dragging = true;
    moved = false;
    startX = e.clientX;
    startY = e.clientY;
  });

  window.addEventListener("mousemove", (e) => {
    if (dragging && allowPanZoom) {
      const dx = e.clientX - startX;
      const dy = e.clientY - startY;
      if (Math.hypot(dx, dy) > 3) moved = true;
      state.mapView.panX += dx;
      state.mapView.panY += dy;
      startX = e.clientX;
      startY = e.clientY;
      redrawActiveMap();
    }
  });

  window.addEventListener("mouseup", () => {
    dragging = false;
  });

  if (allowPanZoom) {
    canvas.addEventListener(
      "wheel",
      (e) => {
        e.preventDefault();
        const factor = e.deltaY < 0 ? 1.12 : 0.89;
        state.mapView.zoom = Math.max(0.4, Math.min(5.0, state.mapView.zoom * factor));
        redrawActiveMap();
      },
      { passive: false }
    );
  }

  canvas.addEventListener("mousemove", (e) => {
    const hits = mapHitTargets.get(canvas) || [];
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    const hit = hits.find((h) => Math.hypot(h.x - mx, h.y - my) <= h.r);
    canvas.style.cursor = hit ? "pointer" : allowPanZoom ? "grab" : "default";
    const tip = $("map-hover-tip");
    if (canvas.id === "map-canvas-overview" && tip) {
      if (hit) {
        const f = hit.frame;
        tip.textContent = `${f.station_id} #${f.index} · ${Math.round(f.yaw_deg)}° · obs ${f.obstacle_cm || "clear"}cm`;
        tip.style.left = `${Math.min(rect.width - 180, mx + 12)}px`;
        tip.style.top = `${Math.max(8, my - 28)}px`;
        tip.classList.remove("hidden");
      } else {
        tip.classList.add("hidden");
      }
    }
  });

  canvas.addEventListener("click", (e) => {
    if (moved || !state.viewedScan) return;
    const hits = mapHitTargets.get(canvas) || [];
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    const hit = hits.find((h) => Math.hypot(h.x - mx, h.y - my) <= h.r);
    if (hit) {
      openLightbox(state.viewedScan.frames || [], hit.idx);
    }
  });
}

// Drag-to-pan for panorama viewports
function bindPanoDrag(el) {
  let down = false;
  let startX = 0;
  let startScroll = 0;
  el.addEventListener("mousedown", (e) => {
    down = true;
    startX = e.clientX;
    startScroll = el.scrollLeft;
  });
  window.addEventListener("mousemove", (e) => {
    if (!down) return;
    el.scrollLeft = startScroll - (e.clientX - startX);
  });
  window.addEventListener("mouseup", () => { down = false; });
}

// ---------------------------------------------------------------- Interactive 3D WebGL Point Cloud Viewer

function b64ToBytes(b64) {
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

function mat4Multiply(a, b) {
  const out = new Float32Array(16);
  for (let col = 0; col < 4; col++) {
    for (let row = 0; row < 4; row++) {
      out[col * 4 + row] =
        a[0 * 4 + row] * b[col * 4 + 0] +
        a[1 * 4 + row] * b[col * 4 + 1] +
        a[2 * 4 + row] * b[col * 4 + 2] +
        a[3 * 4 + row] * b[col * 4 + 3];
    }
  }
  return out;
}

function mat4Perspective(fovyRad, aspect, near, far) {
  const f = 1.0 / Math.tan(fovyRad / 2);
  const nf = 1 / (near - far);
  const out = new Float32Array(16);
  out[0] = f / aspect;
  out[5] = f;
  out[10] = (far + near) * nf;
  out[11] = -1;
  out[14] = 2 * far * near * nf;
  return out;
}

function mat4LookAt(eye, target, up) {
  let zx = eye[0] - target[0], zy = eye[1] - target[1], zz = eye[2] - target[2];
  let len = Math.hypot(zx, zy, zz) || 1;
  zx /= len; zy /= len; zz /= len;

  let xx = up[1] * zz - up[2] * zy;
  let xy = up[2] * zx - up[0] * zz;
  let xz = up[0] * zy - up[1] * zx;
  len = Math.hypot(xx, xy, xz) || 1;
  xx /= len; xy /= len; xz /= len;

  const yx = zy * xz - zz * xy;
  const yy = zz * xx - zx * xz;
  const yz = zx * xy - zy * xx;

  const out = new Float32Array(16);
  out[0] = xx; out[1] = yx; out[2] = zx; out[3] = 0;
  out[4] = xy; out[5] = yy; out[6] = zy; out[7] = 0;
  out[8] = xz; out[9] = yz; out[10] = zz; out[11] = 0;
  out[12] = -(xx * eye[0] + xy * eye[1] + xz * eye[2]);
  out[13] = -(yx * eye[0] + yy * eye[1] + yz * eye[2]);
  out[14] = -(zx * eye[0] + zy * eye[1] + zz * eye[2]);
  out[15] = 1;
  return out;
}

function compileGlShader(gl, type, src) {
  const sh = gl.createShader(type);
  gl.shaderSource(sh, src);
  gl.compileShader(sh);
  if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
    throw new Error(gl.getShaderInfoLog(sh) || "shader compile error");
  }
  return sh;
}

function initMap3dGl() {
  const m3 = state.map3d;
  if (m3.gl) return m3.gl;
  const canvas = $("map3d-canvas");
  if (!canvas) return null;
  const gl = canvas.getContext("webgl", { antialias: true, alpha: false, preserveDrawingBuffer: false });
  if (!gl) return null;

  const vsPts = `
    attribute vec3 aPos;
    attribute vec3 aCol;
    uniform mat4 uMvp;
    uniform float uPointSize;
    uniform float uMaxY;
    varying vec3 vCol;
    varying float vDiscard;
    void main() {
      vCol = aCol;
      vDiscard = aPos.y > uMaxY ? 1.0 : 0.0;
      vec4 p = uMvp * vec4(aPos, 1.0);
      gl_Position = p;
      gl_PointSize = clamp(uPointSize * (4.5 / max(0.8, p.w)), 1.5, 11.0);
    }
  `;
  const fsPts = `
    precision mediump float;
    varying vec3 vCol;
    varying float vDiscard;
    void main() {
      if (vDiscard > 0.5) discard;
      vec2 d = gl_PointCoord - vec2(0.5, 0.5);
      if (dot(d, d) > 0.25) discard;
      gl_FragColor = vec4(vCol, 1.0);
    }
  `;
  const progPts = gl.createProgram();
  gl.attachShader(progPts, compileGlShader(gl, gl.VERTEX_SHADER, vsPts));
  gl.attachShader(progPts, compileGlShader(gl, gl.FRAGMENT_SHADER, fsPts));
  gl.linkProgram(progPts);

  const vsLines = `
    attribute vec3 aPos;
    uniform mat4 uMvp;
    uniform float uPointSize;
    void main() {
      gl_Position = uMvp * vec4(aPos, 1.0);
      gl_PointSize = uPointSize;
    }
  `;
  const fsLines = `
    precision mediump float;
    uniform vec4 uColor;
    void main() { gl_FragColor = uColor; }
  `;
  const progLines = gl.createProgram();
  gl.attachShader(progLines, compileGlShader(gl, gl.VERTEX_SHADER, vsLines));
  gl.attachShader(progLines, compileGlShader(gl, gl.FRAGMENT_SHADER, fsLines));
  gl.linkProgram(progLines);

  // Build 1m floor grid (-6m..+6m) at Y=0
  const gridVerts = [];
  for (let i = -6; i <= 6; i++) {
    gridVerts.push(i, 0, -6, i, 0, 6);
    gridVerts.push(-6, 0, i, 6, 0, i);
  }
  const vboGrid = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, vboGrid);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(gridVerts), gl.STATIC_DRAW);

  m3.gl = gl;
  m3.progPts = progPts;
  m3.progLines = progLines;
  m3.vboPos = gl.createBuffer();
  m3.vboCol = gl.createBuffer();
  m3.vboGrid = vboGrid;
  m3.gridCount = gridVerts.length / 3;
  m3.vboCam = gl.createBuffer();
  return gl;
}

function uploadMap3dCloud(data) {
  const gl = initMap3dGl();
  if (!gl) return;
  const m3 = state.map3d;
  const xyzBytes = b64ToBytes(data.xyz_f32_b64);
  const rgbBytes = b64ToBytes(data.rgb_u8_b64);
  const xyz = new Float32Array(xyzBytes.buffer, xyzBytes.byteOffset, xyzBytes.byteLength / 4);
  const ptCount = Math.min(Math.floor(xyz.length / 3), Math.floor(rgbBytes.length / 3));

  gl.bindBuffer(gl.ARRAY_BUFFER, m3.vboPos);
  gl.bufferData(gl.ARRAY_BUFFER, xyz, gl.STATIC_DRAW);

  gl.bindBuffer(gl.ARRAY_BUFFER, m3.vboCol);
  gl.bufferData(gl.ARRAY_BUFFER, rgbBytes, gl.STATIC_DRAW);

  const cams = data.cameras || [];
  const camVerts = [];
  for (const c of cams) {
    if (Array.isArray(c.pos)) {
      camVerts.push(c.pos[0], c.pos[1], c.pos[2]);
    } else if (typeof c.x === "number") {
      camVerts.push(c.x, c.y, c.z);
    }
  }
  gl.bindBuffer(gl.ARRAY_BUFFER, m3.vboCam);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(camVerts), gl.STATIC_DRAW);
  m3.lastView = null; // New buffers can have identical bounds and point counts.
  m3.camCount = cams.length;
  m3.ptCount = ptCount;

  const bmin = data.bounds_min || [-3, 0, -3];
  const bmax = data.bounds_max || [3, 2.8, 3];
  const cx = 0.5 * (bmin[0] + bmax[0]);
  const cy = Math.max(0.5, 0.35 * (bmin[1] + bmax[1]));
  const cz = 0.5 * (bmin[2] + bmax[2]);
  const span = Math.max(2.5, Math.hypot(bmax[0] - bmin[0], bmax[2] - bmin[2]));
  m3.defaultTarget = [cx, cy, cz];
  m3.defaultDist = Math.min(12.0, Math.max(3.6, span * 0.95));
  m3.target = [...m3.defaultTarget];
  m3.dist = m3.defaultDist;
  m3.yaw = 0.65;
  m3.pitch = 0.52;

  const ceilSlider = $("range-3d-ceil");
  if (ceilSlider) {
    const hi = Math.max(2.4, Math.min(4.0, (bmax[1] || 3.0) + 0.2));
    ceilSlider.max = hi.toFixed(2);
    m3.maxY = Math.min(hi, Math.max(1.8, (bmax[1] || 2.8) - 0.15));
    ceilSlider.value = m3.maxY.toFixed(2);
  }
}

async function ensureMap3dLoaded(manifest) {
  const m3 = state.map3d;
  const emptyEl = $("map3d-empty");
  const subEl = $("map3d-sub");
  if (!manifest?.has_3d) {
    emptyEl?.classList.remove("hidden");
    if (subEl) subEl.textContent = "Run a multi-station 3D room scan to build a metric 3D point cloud.";
    stopMap3dLoop();
    return;
  }
  emptyEl?.classList.add("hidden");

  if (m3.scanId === manifest.scan_id && m3.data) {
    startMap3dLoop();
    return;
  }
  if (m3.loading) return;
  m3.loading = true;
  if (subEl) subEl.textContent = "Loading 3D point cloud…";
  try {
    const url = manifest.model_3d?.json_url || `/api/scans/${encodeURIComponent(manifest.scan_id)}/pointcloud.json`;
    const data = await api("GET", url);
    m3.scanId = manifest.scan_id;
    m3.data = data;
    uploadMap3dCloud(data);
    const dims = data.room_dimensions_m || manifest.model_3d?.room_dimensions_m || [0, 0, 0];
    if (subEl) {
      subEl.textContent = `${m3.ptCount.toLocaleString()} displayed 3D pts (${(data.total_voxel_points || m3.ptCount).toLocaleString()} full) · ${m3.camCount} posed views · ~${dims[0]}m × ${dims[2]}m × ${dims[1]}m · Drag to orbit · Shift-drag to pan · Scroll to zoom`;
    }
    startMap3dLoop();
  } catch (err) {
    if (subEl) subEl.textContent = `Could not load 3D map: ${err.message}`;
    emptyEl?.classList.remove("hidden");
  } finally {
    m3.loading = false;
  }
}

function renderMap3dFrame(ts) {
  const m3 = state.map3d;
  const gl = m3.gl;
  const canvas = $("map3d-canvas");
  if (!gl || !canvas || state.activeTab !== "map3d") {
    m3.rafId = 0;
    return;
  }
  const dt = m3.lastTs ? Math.min(0.05, (ts - m3.lastTs) / 1000) : 0;
  m3.lastTs = ts;
  if (m3.autoSpin) m3.yaw += dt * 0.24;

  const rect = canvas.getBoundingClientRect();
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const w = Math.max(10, Math.round(rect.width * dpr));
  const h = Math.max(10, Math.round(rect.height * dpr));
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
    m3.lastView = null;
  }

  // Keep checking layout and controls, but leave the composited canvas alone when idle.
  const viewKey = m3.autoSpin ? null : [
    w, h, dpr, m3.yaw, m3.pitch, m3.dist, ...m3.target, m3.maxY, m3.ptSize,
  ];
  if (viewKey && m3.lastView && viewKey.every((v, i) => v === m3.lastView[i])) {
    m3.rafId = requestAnimationFrame(renderMap3dFrame);
    return;
  }

  gl.viewport(0, 0, w, h);
  gl.clearColor(0.031, 0.047, 0.082, 1.0);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  gl.enable(gl.DEPTH_TEST);

  const cp = Math.cos(m3.pitch);
  const sp = Math.sin(m3.pitch);
  const eye = [
    m3.target[0] + m3.dist * cp * Math.sin(m3.yaw),
    m3.target[1] + m3.dist * sp,
    m3.target[2] + m3.dist * cp * Math.cos(m3.yaw),
  ];
  const proj = mat4Perspective((48 * Math.PI) / 180, w / h, 0.05, 80.0);
  const view = mat4LookAt(eye, m3.target, [0, 1, 0]);
  const mvp = mat4Multiply(proj, view);

  // 1. Floor grid & camera trajectory
  gl.useProgram(m3.progLines);
  gl.uniformMatrix4fv(gl.getUniformLocation(m3.progLines, "uMvp"), false, mvp);
  const aPosLine = gl.getAttribLocation(m3.progLines, "aPos");
  gl.enableVertexAttribArray(aPosLine);

  gl.bindBuffer(gl.ARRAY_BUFFER, m3.vboGrid);
  gl.vertexAttribPointer(aPosLine, 3, gl.FLOAT, false, 0, 0);
  gl.uniform4f(gl.getUniformLocation(m3.progLines, "uColor"), 0.22, 0.38, 0.56, 0.35);
  gl.uniform1f(gl.getUniformLocation(m3.progLines, "uPointSize"), 1.0);
  gl.drawArrays(gl.LINES, 0, m3.gridCount);

  if (m3.camCount > 0) {
    gl.bindBuffer(gl.ARRAY_BUFFER, m3.vboCam);
    gl.vertexAttribPointer(aPosLine, 3, gl.FLOAT, false, 0, 0);
    gl.uniform4f(gl.getUniformLocation(m3.progLines, "uColor"), 0.22, 0.78, 0.98, 1.0);
    gl.uniform1f(gl.getUniformLocation(m3.progLines, "uPointSize"), 6.5 * dpr);
    if (m3.camCount >= 2) gl.drawArrays(gl.LINE_STRIP, 0, m3.camCount);
    gl.drawArrays(gl.POINTS, 0, m3.camCount);
  }
  gl.disableVertexAttribArray(aPosLine);

  // 2. RGB 3D Point Cloud
  if (m3.ptCount > 0) {
    gl.useProgram(m3.progPts);
    gl.uniformMatrix4fv(gl.getUniformLocation(m3.progPts, "uMvp"), false, mvp);
    gl.uniform1f(gl.getUniformLocation(m3.progPts, "uPointSize"), m3.ptSize * dpr);
    gl.uniform1f(gl.getUniformLocation(m3.progPts, "uMaxY"), m3.maxY);

    const aPos = gl.getAttribLocation(m3.progPts, "aPos");
    const aCol = gl.getAttribLocation(m3.progPts, "aCol");
    gl.bindBuffer(gl.ARRAY_BUFFER, m3.vboPos);
    gl.enableVertexAttribArray(aPos);
    gl.vertexAttribPointer(aPos, 3, gl.FLOAT, false, 0, 0);

    gl.bindBuffer(gl.ARRAY_BUFFER, m3.vboCol);
    gl.enableVertexAttribArray(aCol);
    gl.vertexAttribPointer(aCol, 3, gl.UNSIGNED_BYTE, true, 0, 0);

    gl.drawArrays(gl.POINTS, 0, m3.ptCount);
    gl.disableVertexAttribArray(aPos);
    gl.disableVertexAttribArray(aCol);
  }

  m3.lastView = viewKey;
  m3.rafId = requestAnimationFrame(renderMap3dFrame);
}

function startMap3dLoop() {
  const m3 = state.map3d;
  if (!m3.rafId) {
    m3.lastView = null;
    m3.lastTs = 0;
    m3.rafId = requestAnimationFrame(renderMap3dFrame);
  }
}

function stopMap3dLoop() {
  const m3 = state.map3d;
  if (m3.rafId) {
    cancelAnimationFrame(m3.rafId);
    m3.rafId = 0;
  }
}

function bindMap3dControls() {
  const canvas = $("map3d-canvas");
  if (!canvas) return;
  const m3 = state.map3d;
  let dragging = false;
  let panMode = false;
  let lastX = 0, lastY = 0;

  canvas.addEventListener("contextmenu", (e) => e.preventDefault());
  canvas.addEventListener("mousedown", (e) => {
    dragging = true;
    panMode = e.button === 2 || e.shiftKey;
    lastX = e.clientX;
    lastY = e.clientY;
    m3.autoSpin = false;
    const chk = $("toggle-3d-spin");
    if (chk) chk.checked = false;
    canvas.style.cursor = "grabbing";
  });
  window.addEventListener("mousemove", (e) => {
    if (!dragging) return;
    const dx = e.clientX - lastX;
    const dy = e.clientY - lastY;
    lastX = e.clientX;
    lastY = e.clientY;
    if (panMode) {
      const scale = m3.dist * 0.0018;
      const rightX = Math.cos(m3.yaw), rightZ = -Math.sin(m3.yaw);
      m3.target[0] -= dx * scale * rightX;
      m3.target[2] -= dx * scale * rightZ;
      m3.target[1] += dy * scale;
    } else {
      m3.yaw -= dx * 0.007;
      m3.pitch = Math.max(-1.35, Math.min(1.52, m3.pitch + dy * 0.006));
    }
  });
  window.addEventListener("mouseup", () => {
    dragging = false;
    canvas.style.cursor = "grab";
  });
  canvas.addEventListener(
    "wheel",
    (e) => {
      e.preventDefault();
      const factor = e.deltaY > 0 ? 1.1 : 0.91;
      m3.dist = Math.max(0.8, Math.min(18.0, m3.dist * factor));
    },
    { passive: false }
  );

  // Touch orbit & pinch zoom
  let pinchDist = 0;
  canvas.addEventListener("touchstart", (e) => {
    m3.autoSpin = false;
    const chk = $("toggle-3d-spin");
    if (chk) chk.checked = false;
    if (e.touches.length === 1) {
      dragging = true;
      lastX = e.touches[0].clientX;
      lastY = e.touches[0].clientY;
    } else if (e.touches.length === 2) {
      dragging = false;
      pinchDist = Math.hypot(
        e.touches[0].clientX - e.touches[1].clientX,
        e.touches[0].clientY - e.touches[1].clientY
      );
    }
  }, { passive: true });
  canvas.addEventListener("touchmove", (e) => {
    if (e.touches.length === 1 && dragging) {
      const dx = e.touches[0].clientX - lastX;
      const dy = e.touches[0].clientY - lastY;
      lastX = e.touches[0].clientX;
      lastY = e.touches[0].clientY;
      m3.yaw -= dx * 0.008;
      m3.pitch = Math.max(-1.35, Math.min(1.52, m3.pitch + dy * 0.007));
    } else if (e.touches.length === 2) {
      const nd = Math.hypot(
        e.touches[0].clientX - e.touches[1].clientX,
        e.touches[0].clientY - e.touches[1].clientY
      );
      if (pinchDist > 0) m3.dist = Math.max(0.8, Math.min(18.0, m3.dist * (pinchDist / nd)));
      pinchDist = nd;
    }
  }, { passive: true });
  canvas.addEventListener("touchend", () => { dragging = false; pinchDist = 0; });

  $("btn-3d-iso")?.addEventListener("click", () => {
    m3.target = [...(m3.defaultTarget || [0, 0.9, 0])];
    m3.dist = m3.defaultDist || 6.2;
    m3.yaw = 0.65;
    m3.pitch = 0.52;
  });
  $("btn-3d-top")?.addEventListener("click", () => {
    m3.target = [...(m3.defaultTarget || [0, 0.5, 0])];
    m3.dist = (m3.defaultDist || 6.2) * 1.1;
    m3.yaw = 0.0;
    m3.pitch = 1.50;
    m3.autoSpin = false;
    const chk = $("toggle-3d-spin");
    if (chk) chk.checked = false;
  });
  $("btn-3d-eye")?.addEventListener("click", () => {
    m3.target = [...(m3.defaultTarget || [0, 0.9, 0])];
    m3.target[1] = 1.0;
    m3.dist = 2.4;
    m3.pitch = 0.05;
  });
  $("toggle-3d-spin")?.addEventListener("change", (e) => {
    m3.autoSpin = Boolean(e.target.checked);
  });
  $("range-3d-ceil")?.addEventListener("input", (e) => {
    m3.maxY = parseFloat(e.target.value) || 2.8;
  });
  $("range-3d-pt")?.addEventListener("input", (e) => {
    m3.ptSize = parseFloat(e.target.value) || 3.5;
  });
}

// ---------------------------------------------------------------- Frame Lightbox

function openLightbox(frames, idx) {
  if (!frames.length || !state.viewedScan) return;
  state.lightboxFrames = frames;
  state.lightboxIdx = Math.max(0, Math.min(frames.length - 1, idx));
  renderLightbox();
  $("lightbox-modal").classList.remove("hidden");
}

function renderLightbox() {
  const f = state.lightboxFrames[state.lightboxIdx];
  const scanId = state.viewedScan?.scan_id;
  if (!f || !scanId) return;
  const url = `/api/scans/${encodeURIComponent(scanId)}/frames/${encodeURIComponent(f.filename)}`;
  $("lb-title").textContent = `${f.station_id} · Frame #${f.index}`;
  $("lb-sub").textContent = `(${state.lightboxIdx + 1} / ${state.lightboxFrames.length})`;
  $("lb-download").href = url;
  $("lb-download").download = `${scanId}-${f.filename}`;

  const img = $("lb-img");
  img.onload = () => drawLightboxDetections(f);
  img.src = url;

  const obs = f.obstacle_cm > 0 ? `${f.obstacle_cm} cm` : "Clear";
  $("lb-meta").innerHTML = `
    <span>Pose: (${f.x_m.toFixed(2)}m, ${f.y_m.toFixed(2)}m)</span>
    <span>Heading: ${f.yaw_deg}°</span>
    <span>Obstacle: ${obs}</span>
    <span>Gimbal: ${f.gimbal_pitch_deg}°</span>
    <span>Posture: ${esc(f.posture)}</span>
    <span>Battery: ${f.battery_soc}%</span>
    <span>Detections: ${(f.targets || []).length}</span>
  `;
}

function drawLightboxDetections(f) {
  const img = $("lb-img");
  const canvas = $("lb-overlay");
  const rect = img.getBoundingClientRect();
  canvas.width = rect.width;
  canvas.height = rect.height;
  canvas.style.left = `${img.offsetLeft}px`;
  canvas.style.top = `${img.offsetTop}px`;
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  for (const tg of f.targets || []) {
    const bw = (tg.width || 0) * canvas.width;
    const bh = (tg.height || 0) * canvas.height;
    const bx = (tg.cx || 0) * canvas.width - bw / 2;
    const by = (tg.cy || 0) * canvas.height - bh / 2;
    const col = tg.label === "pet" ? "#4ade80" : "#fb923c";
    ctx.strokeStyle = col;
    ctx.lineWidth = 2;
    ctx.strokeRect(bx, by, bw, bh);
    ctx.fillStyle = "rgba(8, 12, 20, 0.8)";
    const lbl = `${tg.label} #${tg.target_id} (${tg.distance_m}m)`;
    ctx.font = "600 12px monospace";
    ctx.fillRect(bx, Math.max(0, by - 20), ctx.measureText(lbl).width + 10, 18);
    ctx.fillStyle = col;
    ctx.fillText(lbl, bx + 5, Math.max(13, by - 7));
  }
}

function closeLightbox() {
  $("lightbox-modal").classList.add("hidden");
}

// ---------------------------------------------------------------- Manual Joy (Dead-man Safe)

function sendJoy(lx, ly, rx, ry) {
  if (state.wsState && state.wsState.readyState === WebSocket.OPEN) {
    state.wsState.send(JSON.stringify({ type: "joy", lx, ly, rx, ry }));
  }
}

function startJoyHold(lx, ly, rx, ry) {
  stopJoyHold();
  state.heldJoy = [lx, ly, rx, ry];
  sendJoy(lx, ly, rx, ry);
  state.joyTimer = setInterval(() => {
    if (state.heldJoy) sendJoy(...state.heldJoy);
  }, 70);
}

function stopJoyHold() {
  if (state.joyTimer) {
    clearInterval(state.joyTimer);
    state.joyTimer = null;
  }
  if (state.heldJoy) {
    state.heldJoy = null;
    sendJoy(0, 0, 0, 0);
  }
}

// ---------------------------------------------------------------- Modal & Tabs Helpers

function openConnectModal() {
  $("connect-modal").classList.remove("hidden");
  loadDiagnostics();
  if (state.connection?.stage_history) renderConnHistory(state.connection.stage_history);
}

function closeConnectModal() {
  $("connect-modal").classList.add("hidden");
}

function setFlowTab(flow) {
  $$("#flow-tabs .flow-tab").forEach((t) => t.classList.toggle("active", t.dataset.flow === flow));
  $$(".flow-pane").forEach((p) => p.classList.toggle("hidden", p.dataset.pane !== flow));
}

function setStageTab(tab) {
  state.activeTab = tab;
  $$(".stage-tab").forEach((t) => t.classList.toggle("active", t.dataset.tab === tab));
  renderViewedScan();
}

function setScanMode(mode) {
  state.selectedScanMode = mode;
  $$("#scan-mode-cards .mode-card").forEach((c) => c.classList.toggle("active", c.dataset.mode === mode));
  $("scan-explorer-fields").classList.toggle("hidden", mode !== "room_explorer");
  $("scan-sweep-fields").classList.toggle("hidden", mode === "manual");
  $("btn-start-scan").textContent =
    mode === "manual"
      ? "Start Guided Manual Session"
      : mode === "panorama_360"
      ? "Start 360° Panorama Scan"
      : "Start Autonomous Room Scan";
}

// ---------------------------------------------------------------- Wire Events

function handleVisibilityChange() {
  if (document.hidden) stopJoyHold();
  else state.map3d.lastView = null;
}

function initEvents() {
  // Connection modal
  ["btn-open-connect", "btn-connect-cta", "btn-fpv-connect", "btn-empty-connect", "btn-banner-open-conn"].forEach(
    (id) => $(id).addEventListener("click", openConnectModal)
  );
  ["btn-close-connect", "btn-modal-done"].forEach((id) => $(id).addEventListener("click", closeConnectModal));
  $("connect-modal").addEventListener("click", (e) => {
    if (e.target === $("connect-modal")) closeConnectModal();
  });

  $$("#flow-tabs .flow-tab").forEach((t) => t.addEventListener("click", () => setFlowTab(t.dataset.flow)));

  $("btn-discover").addEventListener("click", runDiscovery);

  $("btn-connect-lan").addEventListener("click", () => {
    connectFlow(
      {
        flow: "lan_sta",
        host: $("in-lan-host").value.trim(),
        bind_interface: $("in-lan-iface").value.trim(),
      },
      "Connected over Home Wi-Fi!"
    );
  });

  $("btn-connect-auto").addEventListener("click", () => {
    connectFlow({ flow: "auto" }, "Connected automatically!");
  });

  $("btn-connect-ble-wifi").addEventListener("click", async () => {
    const ssid = $("in-ble-ssid").value.trim();
    if (!ssid) {
      toast("Enter your Home Wi-Fi name (SSID) first.", "warn");
      return;
    }
    state.dismissedErrorKey = "";
    try {
      const res = await api("POST", "/api/connection/ble-wifi", {
        ssid,
        password: $("in-ble-pass").value,
        ble_address: $("in-ble-addr").value.trim(),
        country_code: ($("in-ble-country").value.trim() || "US").toUpperCase(),
        switch_os_wifi: true,
        wait_for_button_sec: 45,
      });
      if (res.softap_credentials) showSoftApCreds(res.softap_credentials);
      if (res.connection) applyConnection(res.connection);
      if (res.manual_wifi_required) {
        toast(res.message || "Fetched hotspot credentials — join manually to finish.", "warn");
      } else {
        toast(`Beni joined '${ssid}' and connected!`, "ok");
        closeConnectModal();
      }
    } catch (err) {
      toast(err.message, "err");
    }
  });

  const doBleFetch = async () => {
    state.dismissedErrorKey = "";
    try {
      const res = await api("POST", "/api/connection/ble-bootstrap", {
        ble_address: $("in-ble-addr").value.trim(),
        country_code: ($("in-ble-country").value.trim() || "US").toUpperCase(),
        wait_for_button_sec: 45,
      });
      if (res.credentials) showSoftApCreds(res.credentials);
      toast("Fetched Beni hotspot credentials over Bluetooth!", "ok");
    } catch (err) {
      toast(err.message, "err");
    }
  };
  $("btn-ble-fetch-only").addEventListener("click", doBleFetch);
  $("btn-softap-ble-fetch").addEventListener("click", doBleFetch);

  $("btn-connect-softap").addEventListener("click", () => {
    connectFlow(
      {
        flow: "softap",
        host: $("in-softap-host").value.trim() || "192.168.7.1",
        bind_interface: $("in-softap-iface").value.trim(),
      },
      "Connected to Beni Hotspot!"
    );
  });

  $("btn-connect-usb").addEventListener("click", () => {
    connectFlow({ flow: "usb_ncm", host: "192.168.123.1" }, "Connected over USB-C!");
  });

  const startSim = () => connectFlow({ mode: "simulator" }, "Connected to 3D Simulator!");
  $("btn-connect-sim").addEventListener("click", startSim);
  $("btn-fpv-sim").addEventListener("click", startSim);
  $("btn-empty-sim").addEventListener("click", startSim);

  $("btn-sim-test-pairing").addEventListener("click", async () => {
    try {
      await api("POST", "/api/sim/pairing-button", { reset: true, require_button: true });
      toast("Simulator button-gate enabled — starting simulated BLE pairing…", "warn");
      api("POST", "/api/connection/ble-bootstrap", {
        use_simulator_ble: true,
        wait_for_button_sec: 45,
      })
        .then((res) => {
          if (res.credentials) showSoftApCreds(res.credentials);
          toast("Simulated BLE pairing authorized!", "ok");
        })
        .catch((err) => toast(err.message, "err"));
    } catch (err) {
      toast(err.message, "err");
    }
  });

  const pressSimButton = async () => {
    try {
      await api("POST", "/api/sim/pairing-button", { reset: false });
      toast("Simulated 5s physical button hold!", "ok");
    } catch (err) {
      toast(err.message, "err");
    }
  };
  $("btn-banner-sim-press").addEventListener("click", pressSimButton);
  $("btn-modal-sim-press").addEventListener("click", pressSimButton);

  $("btn-disconnect").addEventListener("click", async () => {
    try {
      const res = await api("POST", "/api/connection/disconnect", {});
      if (res.connection) applyConnection(res.connection);
      toast("Disconnected.", "ok");
    } catch (err) {
      toast(err.message, "err");
    }
  });

  $("btn-banner-retry").addEventListener("click", async () => {
    state.dismissedErrorKey = "";
    try {
      const res = await api("POST", "/api/connection/retry", {});
      if (res.connection) applyConnection(res.connection);
      toast("Reconnected!", "ok");
    } catch (err) {
      toast(err.message, "err");
    }
  });

  $("btn-banner-dismiss").addEventListener("click", () => {
    if (state.connection?.last_error) {
      state.dismissedErrorKey = `${state.connection.last_error.code}:${state.connection.last_error.message}`;
    }
    $("alert-banner").classList.add("hidden");
  });

  // Quick robot controls
  $("btn-stand").addEventListener("click", async () => {
    try {
      await api("POST", "/api/robot/stand", {});
      toast("Stand command sent", "ok");
    } catch (err) {
      toast(err.message, "err");
    }
  });

  $("btn-sit").addEventListener("click", async () => {
    try {
      await api("POST", "/api/robot/sit", {});
      toast("Sit command sent", "ok");
    } catch (err) {
      toast(err.message, "err");
    }
  });

  $("btn-stop-motion").addEventListener("click", async () => {
    stopJoyHold();
    try {
      await api("POST", "/api/robot/stop", {});
      toast("All motion stopped", "ok");
    } catch (err) {
      toast(err.message, "err");
    }
  });

  $("btn-dpad-stop").addEventListener("click", () => $("btn-stop-motion").click());

  $("btn-estop").addEventListener("click", async () => {
    stopJoyHold();
    try {
      await api("POST", "/api/robot/estop", {});
      toast("EMERGENCY STOP TRIGGERED", "err");
    } catch (err) {
      toast(err.message, "err");
    }
  });

  $("btn-snap-one").addEventListener("click", async () => {
    try {
      const res = await api("POST", "/api/scans/capture", { label: "manual" });
      toast(`Captured frame #${res.frame.index}`, "ok");
      if (res.active?.scan_id) loadScanDetail(res.active.scan_id);
      refreshScansList();
    } catch (err) {
      toast(err.message, "err");
    }
  });

  $("btn-sweep-here").addEventListener("click", async () => {
    try {
      await api("POST", "/api/scans/sweep-here", {
        steps_per_360: Number($("scan-steps-360").value),
        multi_elevation: $("scan-multi-elev").checked,
      });
      toast("Started 360° sweep at current position!", "ok");
    } catch (err) {
      toast(err.message, "err");
    }
  });

  // Virtual D-pad hold
  $$(".dpad-btn[data-joy]").forEach((btn) => {
    const [lx, ly, rx, ry] = btn.dataset.joy.split(",").map(Number);
    const down = (e) => {
      e.preventDefault();
      btn.classList.add("active");
      startJoyHold(lx, ly, rx, ry);
    };
    const up = () => {
      btn.classList.remove("active");
      stopJoyHold();
    };
    btn.addEventListener("pointerdown", down);
    btn.addEventListener("pointerup", up);
    btn.addEventListener("pointerleave", up);
    btn.addEventListener("pointercancel", up);
  });

  $$("[data-nudge]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const [lx, ly, rx, ry] = btn.dataset.nudge.split(",").map(Number);
      try {
        await api("POST", "/api/robot/nudge", { lx, ly, rx, ry, duration_sec: 0.45 });
      } catch (err) {
        toast(err.message, "err");
      }
    });
  });

  window.addEventListener("blur", stopJoyHold);
  document.addEventListener("visibilitychange", handleVisibilityChange);

  // Keyboard shortcuts
  window.addEventListener("keydown", (e) => {
    if (!$("lightbox-modal").classList.contains("hidden")) {
      if (e.key === "Escape") closeLightbox();
      if (e.key === "ArrowLeft" && state.lightboxIdx > 0) { state.lightboxIdx--; renderLightbox(); }
      if (e.key === "ArrowRight" && state.lightboxIdx < state.lightboxFrames.length - 1) { state.lightboxIdx++; renderLightbox(); }
      return;
    }
    if (e.key === "Escape" && state.scanActive?.running) {
      api("POST", "/api/scans/stop", {}).catch(() => {});
      toast("Stopping scan…", "warn");
    }
  });

  // Scan form
  $$("#scan-mode-cards .mode-card").forEach((c) => c.addEventListener("click", () => setScanMode(c.dataset.mode)));

  $("scan-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!state.connection?.connected) {
      toast("Connect Beni (or launch the 3D Simulator) before starting a scan.", "warn");
      openConnectModal();
      return;
    }
    try {
      const res = await api("POST", "/api/scans/start", {
        name: $("scan-name").value.trim(),
        mode: state.selectedScanMode,
        stations: Number($("scan-stations").value) || 3,
        steps_per_360: Number($("scan-steps-360").value) || 12,
        step_distance_m: Number($("scan-step-dist").value) || 1.2,
        clearance_cm: Number($("scan-clearance").value) || 45,
        multi_elevation: $("scan-multi-elev").checked,
        auto_stand: $("scan-auto-stand").checked,
        sit_on_complete: $("scan-sit-done").checked,
      });
      toast(`Started: ${res.scan.name}`, "ok");
      state.viewedScanId = res.scan.scan_id;
      state.viewedScan = res.scan;
      renderViewedScan();
      refreshScansList();
    } catch (err) {
      toast(err.message, "err");
    }
  });

  $("btn-stop-scan").addEventListener("click", async () => {
    try {
      await api("POST", "/api/scans/stop", {});
      toast("Scan stopped — all captured frames preserved.", "warn");
      refreshScansList();
    } catch (err) {
      toast(err.message, "err");
    }
  });

  $("btn-refresh-scans").addEventListener("click", refreshScansList);

  // Stage tabs
  $$(".stage-tab").forEach((t) => t.addEventListener("click", () => setStageTab(t.dataset.tab)));
  $("btn-goto-gallery").addEventListener("click", () => setStageTab("gallery"));

  // Map layer toggles & interactions
  ["layer-rays", "layer-fov", "layer-dets"].forEach((id) => $(id).addEventListener("change", redrawActiveMap));
  $("btn-map-reset").addEventListener("click", () => {
    state.mapView = { zoom: 1.0, panX: 0, panY: 0 };
    redrawActiveMap();
  });
  bindMapInteractions($("map-canvas-overview"), { allowPanZoom: false });
  bindMapInteractions($("map-canvas-full"), { allowPanZoom: true });
  bindMap3dControls();
  bindPanoDrag($("overview-pano-wrap"));
  bindPanoDrag($("pano-tab-viewport"));
  window.addEventListener("resize", () => redrawActiveMap());

  // Gallery filters
  $("filter-station").addEventListener("change", () => state.viewedScan && renderGallery(state.viewedScan));
  $("filter-elev").addEventListener("change", () => state.viewedScan && renderGallery(state.viewedScan));

  // Lightbox
  $("lb-close").addEventListener("click", closeLightbox);
  $("lightbox-modal").addEventListener("click", (e) => {
    if (e.target === $("lightbox-modal")) closeLightbox();
  });
  $("lb-prev").addEventListener("click", () => {
    if (state.lightboxIdx > 0) { state.lightboxIdx--; renderLightbox(); }
  });
  $("lb-next").addEventListener("click", () => {
    if (state.lightboxIdx < state.lightboxFrames.length - 1) { state.lightboxIdx++; renderLightbox(); }
  });
}

// ---------------------------------------------------------------- Boot

initEvents();
setScanMode("room_explorer");
connectStateWs();
connectVideoWs();
loadDiagnostics();
refreshScansList();
