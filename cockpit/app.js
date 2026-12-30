import { render as renderTimeTravel } from "./panels/timetravel.js";

const SCRUB_START = Date.UTC(2020, 0, 1);
const SCRUB_END = Date.UTC(2021, 11, 31, 23, 59);
const state = {
  asOf: "2020-03-11T21:00:00Z",
  snapshotHash: null,
  socket: null,
  debounceTimer: null,
};

const $ = (id) => document.getElementById(id);
const asOfEl = $("as-of");
const hashEl = $("snap-hash");
const certEl = $("cert-badge");
const scrubEl = $("scrub");
const scrubLabel = $("scrub-label");
const auditBtn = $("audit-btn");
const auditStatus = $("audit-status");
const timePanel = $("panel-timetravel");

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

function scheduleScrub() {
  const asOf = scrubValueToAsOf(scrubEl.value);
  state.asOf = asOf;
  scrubLabel.textContent = asOf;
  if (state.debounceTimer) clearTimeout(state.debounceTimer);
  state.debounceTimer = setTimeout(() => {
    send({ type: "scrub", as_of: state.asOf });
  }, 150);
}

function handlePanel(msg) {
  if (msg.snapshot_hash !== state.snapshotHash) return;
  if (msg.panel === "timetravel") {
    renderTimeTravel(timePanel, msg.data);
    return;
  }
  if (msg.panel === "leakage") {
    const data = msg.data || {};
    const violation = data.first_violation;
    auditStatus.className = data.verdict === "ZERO_LEAKAGE_DETECTED" ? "green" : "red";
    auditStatus.textContent = violation
      ? `${data.verdict} · ${violation.first_bad_key} · diff ${violation.max_abs_diff}`
      : `${data.verdict} · cert ${String(data.cert_hash).slice(0, 12)}…`;
    certEl.textContent = data.verdict === "ZERO_LEAKAGE_DETECTED" ? "CERT ✔" : "CERT ✘";
    certEl.className = data.verdict === "ZERO_LEAKAGE_DETECTED" ? "cert ok" : "cert bad";
  }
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
    auditStatus.textContent = msg.detail || "error";
  }
}

function connect() {
  const scheme = window.location.protocol === "https:" ? "wss" : "ws";
  const socket = new WebSocket(`${scheme}://${window.location.host}/ws/cockpit`);
  state.socket = socket;
  socket.addEventListener("open", () => send({ type: "scrub", as_of: state.asOf }));
  socket.addEventListener("message", handleMessage);
  socket.addEventListener("close", () => {
    setTimeout(connect, 1000);
  });
}

scrubEl.addEventListener("input", scheduleScrub);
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

scrubEl.value = String(asOfToScrubValue(state.asOf));
scrubLabel.textContent = state.asOf;
window.__AQ = state;
connect();
