// Self-contained Overfit Jail panel: gate table, verdict and structured autopsy.

function ensureStyle(el) {
  if (el.querySelector("style[data-jail]")) return;
  const style = document.createElement("style");
  style.dataset.jail = "1";
  style.textContent = `
    .jail-wrap { font: 13px/1.4 ui-monospace, monospace; color: #cbd5e1; padding: 12px; }
    .jail-head { display: flex; gap: 12px; align-items: baseline; margin-bottom: 10px; }
    .jail-verdict { padding: 2px 8px; border-radius: 4px; font-weight: 700; }
    .jail-verdict.PROMOTED { background: #064e3b; color: #6ee7b7; }
    .jail-verdict.JAILED { background: #7f1d1d; color: #fca5a5; }
    .jail-cause { color: #f59e0b; font-weight: 700; }
    .jail-table { width: 100%; border-collapse: collapse; margin-top: 10px; }
    .jail-table th, .jail-table td { border-bottom: 1px solid #1e293b; padding: 4px 6px;
      text-align: left; vertical-align: top; }
    .jail-table th { color: #8ea3bd; font-weight: 600; }
    .jail-pass { color: #34d399; } .jail-fail { color: #f87171; font-weight: 700; }
    .jail-num { text-align: right; font-variant-numeric: tabular-nums; }
  `;
  el.appendChild(style);
}

function gateRows(data) {
  if (Array.isArray(data.gates)) return data.gates;
  if (data.report && Array.isArray(data.report.gates)) return data.report.gates;
  if (data.autopsy && Array.isArray(data.autopsy.findings)) {
    return data.autopsy.findings.map((f) => ({
      gate: f.gate, passed: f.passed, value: f.value,
      threshold: f.threshold, detail: f.detail,
    }));
  }
  return [];
}

function fmt(value) {
  const n = Number(value);
  if (!Number.isFinite(n)) return String(value);
  return Math.abs(n) >= 1000 || (Math.abs(n) > 0 && Math.abs(n) < 1e-3)
    ? n.toExponential(3) : n.toFixed(4);
}

function renderTable(gates) {
  const table = document.createElement("table");
  table.className = "jail-table";
  const head = document.createElement("tr");
  ["gate", "status", "value", "threshold", "detail"].forEach((label) => {
    const th = document.createElement("th");
    th.textContent = label;
    head.appendChild(th);
  });
  table.appendChild(head);
  gates.forEach((g) => {
    const row = document.createElement("tr");
    const cells = [g.gate, g.passed ? "PASS" : "FAIL", fmt(g.value), fmt(g.threshold), g.detail];
    cells.forEach((text, idx) => {
      const td = document.createElement("td");
      td.textContent = text == null ? "" : String(text);
      if (idx === 1) td.className = g.passed ? "jail-pass" : "jail-fail";
      if (idx === 2 || idx === 3) td.className = "jail-num";
      row.appendChild(td);
    });
    table.appendChild(row);
  });
  return table;
}

function renderBars(el, gates) {
  if (typeof echarts === "undefined" || !gates.length) return;
  const box = document.createElement("div");
  box.style.cssText = "height:140px;margin-top:12px;";
  el.querySelector(".jail-wrap").appendChild(box);
  const chart = echarts.init(box, null, { renderer: "canvas" });
  box.__echartsInstance = chart;
  chart.setOption({
    backgroundColor: "transparent",
    animation: false,
    grid: { left: 40, right: 12, top: 16, bottom: 24 },
    xAxis: { type: "category", data: gates.map((g) => g.gate),
      axisLabel: { color: "#8ea3bd" }, axisLine: { lineStyle: { color: "#334155" } } },
    yAxis: { type: "value", axisLabel: { color: "#8ea3bd" },
      splitLine: { lineStyle: { color: "#131d2c" } } },
    series: [{
      type: "bar", data: gates.map((g) => ({
        value: Number(g.value) || 0,
        itemStyle: { color: g.passed ? "#34d399" : "#f87171" },
      })),
    }],
  });
}

export function renderJailPanel(el, data) {
  if (!el) return;
  ensureStyle(el);
  const wrap = document.createElement("div");
  wrap.className = "jail-wrap";
  const verdict = data.verdict || (data.report && data.report.verdict) || "UNKNOWN";
  const cause = (data.autopsy && data.autopsy.primary_cause)
    || (data.report && data.report.autopsy && data.report.autopsy.primary_cause)
    || "NONE";
  const head = document.createElement("div");
  head.className = "jail-head";
  const title = document.createElement("strong");
  title.textContent = `Overfit Jail${data.family ? " · " + data.family : ""}`;
  const badge = document.createElement("span");
  badge.className = `jail-verdict ${verdict}`;
  badge.textContent = verdict;
  const causeEl = document.createElement("span");
  causeEl.className = "jail-cause";
  causeEl.textContent = `primary cause: ${cause}`;
  head.append(title, badge, causeEl);
  wrap.appendChild(head);
  const gates = gateRows(data);
  wrap.appendChild(renderTable(gates));
  el.innerHTML = "";
  el.appendChild(wrap);
  renderBars(el, gates);
}

export function render(el, data) {
  return renderJailPanel(el, data);
}

window.addEventListener("resize", () => {
  document.querySelectorAll(".jail-wrap > div").forEach((node) => {
    if (node.__echartsInstance) node.__echartsInstance.resize();
  });
});
