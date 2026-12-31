import { render as renderTimeTravel } from "./panels/timetravel.js";
import { render as renderJail } from "./panels/jail.js";
import { render as renderIc } from "./panels/ic_graph.js";
import { render as renderWargame } from "./panels/wargame.js";
import { render as renderContagion } from "./panels/contagion.js";
import { render as renderReceipts } from "./panels/receipts.js";
import { mount as mountV5 } from "./panels/v5.js";

const SCRUB_START = Date.UTC(2020, 0, 1);
const SCRUB_END = Date.UTC(2021, 11, 31, 23, 59);
const state = {
  asOf: "2020-03-11T21:00:00Z",
  snapshotHash: null,
  activePanel: "timetravel",
  socket: null,
  debounceTimer: null,
};
const RENDERERS = {
  timetravel: renderTimeTravel,
  jail: renderJail,
  ic: renderIc,
  wargame: renderWargame,
  contagion: renderContagion,
  receipts: renderReceipts,
};

const $ = (id) => document.getElementById(id);
const asOfEl = $("as-of");
const hashEl = $("snap-hash");
const certEl = $("cert-badge");
const scrubEl = $("scrub");
const scrubLabel = $("scrub-label");
const auditBtn = $("audit-btn");
const auditStatus = $("audit-status");
const eventStatus = $("event-status");

function formatAsOf(ms) {
  return new Date(ms).toISOString().replace(".000Z", "Z");
}

function scrubValueToAsOf(value) {
  const fraction = Number(value) / Number(scrubEl.max);
  const ms = SCRUB_START + fraction * (SCRUB_END - SCRUB_START);
  const rounded = Math.round(ms / 60000) * 60000;
  return formatAsOf(rounded);
}

function asOfToScrubValue(asOf) {
  const fraction = (Date.parse(asOf) - SCRUB_START) / (SCRUB_END - SCRUB_START);
  return Math.round(Math.max(0, Math.min(1, fraction)) * Number(scrubEl.max));
}

function showHeader(msg) {
  const hash = msg.snapshot_hash || "";
  state.snapshotHash = hash;
  asOfEl.textContent = msg.as_of || "—";
  hashEl.textContent = hash ? `${hash.slice(0, 12)}…` : "…";
  hashEl.title = hash;
}

function send(payload) {
  if (state.socket && state.socket.readyState === WebSocket.OPEN) {
    state.socket.send(JSON.stringify(payload));
  }
}

function setStatus(text) {
  if (eventStatus) eventStatus.textContent = text;
}

function scheduleScrub() {
  const asOf = scrubValueToAsOf(scrubEl.value);
  state.asOf = asOf;
  scrubLabel.textContent = asOf;
  if (state.debounceTimer) clearTimeout(state.debounceTimer);
  state.debounceTimer = setTimeout(() => {
    send({ type: "scrub", as_of: state.asOf });
  }, 150);
}

function activateTab(panel) {
  state.activePanel = panel;
  document.querySelectorAll(".tab").forEach((tab) => {
    tab.classList.toggle("active", tab.dataset.panel === panel);
  });
  document.querySelectorAll("main > section.panel").forEach((section) => {
    section.classList.toggle("active", section.id === `panel-${panel}`);
  });
  window.dispatchEvent(new Event("resize"));
}

function handleLeakage(data) {
  const violation = data.first_violation;
  if (auditStatus) {
    auditStatus.className = data.verdict === "ZERO_LEAKAGE_DETECTED" ? "green" : "red";
    auditStatus.textContent = violation
      ? `${data.verdict} · ${violation.first_bad_key} · diff ${violation.max_abs_diff}`
      : `${data.verdict} · cert ${String(data.cert_hash).slice(0, 12)}…`;
  }
  if (certEl) {
    certEl.textContent = data.verdict === "ZERO_LEAKAGE_DETECTED" ? "CERT ✔" : "CERT ✘";
    certEl.className = data.verdict === "ZERO_LEAKAGE_DETECTED" ? "cert ok" : "cert bad";
  }
}

function handlePanel(msg) {
  if (msg.snapshot_hash && msg.snapshot_hash !== state.snapshotHash) return;
  if (msg.panel === "leakage") {
    handleLeakage(msg.data || {});
    return;
  }
  const el = $(`panel-${msg.panel}`);
  const render = RENDERERS[msg.panel];
  if (!el || !render) return;
  render(el, msg.data || {});
  setStatus(`${msg.panel} updated ${String(msg.as_of || "").slice(0, 19)}`);
}

function handleMessage(event) {
  const msg = JSON.parse(event.data);
  if (msg.type === "snapshot") {
    showHeader(msg);
    return;
  }
  if (msg.type === "panel") {
    handlePanel(msg);
    return;
  }
  if (msg.type === "error") {
    if (auditStatus) auditStatus.textContent = msg.detail || "error";
    setStatus(msg.detail || "error");
  }
}

function connect() {
  const scheme = window.location.protocol === "https:" ? "wss" : "ws";
  const socket = new WebSocket(`${scheme}://${window.location.host}/ws/cockpit`);
  state.socket = socket;
  socket.addEventListener("open", () => {
    setStatus("connected");
    send({ type: "scrub", as_of: state.asOf });
  });
  socket.addEventListener("message", handleMessage);
  socket.addEventListener("close", () => {
    setStatus("reconnecting");
    setTimeout(connect, 1000);
  });
}

function wireControls() {
  document.querySelectorAll(".tab").forEach((tab) => {
    tab.addEventListener("click", () => activateTab(tab.dataset.panel));
  });
  scrubEl.addEventListener("input", scheduleScrub);
  if (auditBtn) {
    auditBtn.addEventListener("click", () => {
      auditStatus.className = "";
      auditStatus.textContent = "auditing…";
      send({
        type: "run_audit",
        builtin: "naive_adjclose_momentum",
        as_of_end: state.asOf,
        n_probes: 24,
      });
    });
  }
  const jailBtn = $("jail-btn");
  if (jailBtn) {
    jailBtn.addEventListener("click", () => {
      setStatus("running jail…");
      send({
        type: "run_jail",
        text: ($("jail-text") || {}).value || "",
        family: ($("jail-family") || {}).value || "cockpit",
        as_of: state.asOf,
        n_probes: 2,
        n_boot: 100,
      });
    });
  }
  const wgRun = $("wg-run-btn");
  if (wgRun) {
    wgRun.addEventListener("click", () => {
      setStatus("running war-game…");
      send({
        type: "run_wargame",
        as_of: state.asOf,
        horizon: 10,
        n_paths: 300,
        seed: 42,
      });
    });
  }
  const wgKiller = $("wg-killer-btn");
  if (wgKiller) {
    wgKiller.addEventListener("click", () => {
      setStatus("solving killer shock…");
      send({
        type: "run_killer",
        as_of: state.asOf,
        loss: Number(($("wg-loss") || {}).value || 0.15),
      });
    });
  }
  const contagionBtn = $("contagion-btn");
  if (contagionBtn) {
    contagionBtn.addEventListener("click", () => {
      setStatus("computing spillover…");
      send({ type: "run_contagion", as_of: state.asOf, window: 60 });
    });
  }
  const icBtn = $("ic-btn");
  if (icBtn) {
    icBtn.addEventListener("click", () => {
      setStatus("running IC debate…");
      send({
        type: "run_ic",
        ticker: ($("ic-ticker") || {}).value || "BTC-USD",
        as_of: state.asOf,
        horizon_days: 20,
      });
    });
  }
  const receiptsBtn = $("receipts-btn");
  if (receiptsBtn) {
    receiptsBtn.addEventListener("click", () => {
      setStatus("loading book…");
      send({ type: "run_paper", as_of: state.asOf });
    });
  }
}

scrubEl.value = String(asOfToScrubValue(state.asOf));
scrubLabel.textContent = state.asOf;
window.__AQ = state;
wireControls();
mountV5();
connect();
