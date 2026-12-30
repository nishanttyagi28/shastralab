// Self-contained Promotion Receipts, Paper Book & Kill-Switch panel.
function ensureStyle(el) {
  if (el.querySelector("style[data-receipts]")) return;
  const style = document.createElement("style");
  style.dataset.receipts = "1";
  style.textContent = `
    .rcpt { font: 13px/1.4 ui-monospace, monospace; color: #cbd5e1; padding: 12px; }
    .rcpt-row { display: flex; gap: 12px; align-items: baseline; margin: 8px 0 6px; }
    .rcpt-badge { padding: 2px 8px; border-radius: 4px; font-weight: 700; }
    .rcpt-badge.APPROVED, .rcpt-badge.ACTIVE { background: #064e3b; color: #6ee7b7; }
    .rcpt-badge.PROPOSED { background: #78350f; color: #fcd34d; }
    .rcpt-badge.REVOKED, .rcpt-badge.HALTED { background: #7f1d1d; color: #fca5a5; }
    .rcpt-hash { color: #38bdf8; font-weight: 600; }
    .rcpt-table { width: 100%; border-collapse: collapse; margin: 4px 0 10px; }
    .rcpt-table th, .rcpt-table td { border-bottom: 1px solid #1e293b; padding: 3px 6px;
      text-align: left; vertical-align: top; }
    .rcpt-table th { color: #8ea3bd; font-weight: 600; }
    .rcpt-muted { color: #8ea3bd; }
  `;
  el.appendChild(style);
}
const fmt = (v, d = 4) => (Number.isFinite(Number(v)) ? Number(v).toFixed(d) : String(v ?? ""));
const short = (h) => (h ? String(h).slice(0, 16) : "");
function rowEl(tag, text, cls) {
  const node = document.createElement(tag);
  if (text != null) node.textContent = text;
  if (cls) node.className = cls;
  return node;
}
function table(headers, rows) {
  const tbl = rowEl("table", null, "rcpt-table");
  const head = document.createElement("tr");
  headers.forEach((h) => head.appendChild(rowEl("th", h)));
  tbl.appendChild(head);
  rows.forEach((cells) => {
    const tr = document.createElement("tr");
    cells.forEach((cell) => {
      const td = rowEl("td", cell == null ? "" : String(cell));
      tr.appendChild(td);
    });
    tbl.appendChild(tr);
  });
  return tbl;
}
function badge(status) {
  const el = rowEl("span", status || "UNKNOWN", `rcpt-badge ${status || ""}`);
  return el;
}
function receiptRows(receipts) {
  return receipts.map((r) => {
    const c = r.components || r.body || {};
    const parts = [
      `git ${short(c.git_sha)}`, `snap ${short(c.snapshot_hash)}`,
      `ast ${short(c.ast_sha256)}`, `cert ${short(c.cert_hash)}`,
      `DSR ${fmt(c.dsr)}`, `PBO ${fmt(c.pbo)}`, `RCp ${fmt(c.rc_p)}`,
      `eval ${c.agenteval_passed ? "PASS" : "FAIL"}`,
      `surv ${fmt(c.wargame_survival_at_limit, 3)}`,
      `w ${short(c.target_weights_sha256)}`,
    ];
    return [
      short(r.receipt_hash || r.hash), r.kind || "promotion", r.status || "PROPOSED",
      r.approved_by || "—", r.ledger_seq ?? "—", parts.join(" · "),
    ];
  });
}
function bookBlock(book) {
  const frag = document.createDocumentFragment();
  const head = rowEl("div", null, "rcpt-row");
  head.appendChild(rowEl("strong", "Paper Book"));
  head.appendChild(badge(book.status || "ACTIVE"));
  const metrics = `NAV ${fmt(book.nav)} · gross ${fmt(book.gross)}`
    + (book.as_of ? ` · as_of ${book.as_of}` : "");
  head.appendChild(rowEl("span", metrics, "rcpt-muted"));
  frag.appendChild(head);
  const positions = book.positions || [];
  if (positions.length) {
    frag.appendChild(table(
      ["ticker", "qty", "avg_price", "as_of"],
      positions.map((p) => [p.ticker, fmt(p.qty), fmt(p.avg_price), p.as_of || ""]),
    ));
  }
  const orders = book.orders || [];
  if (orders.length) {
    frag.appendChild(table(
      ["order", "ticker", "weight", "status", "fill_price", "cost_bps", "decided"],
      orders.slice(0, 10).map((o) => [
        short(o.order_id), o.ticker, fmt(o.target_weight, 3), o.status,
        o.fill_price == null ? "—" : fmt(o.fill_price),
        o.cost_bps == null ? "—" : o.cost_bps, o.decided_known_at || "",
      ]),
    ));
  }
  return frag;
}
function navPoints(data, book) {
  const rows = data.nav_series || data.nav || book.nav_series || [];
  if (!Array.isArray(rows)) return [];
  return rows.map((r) => (Array.isArray(r) ? [r[0], Number(r[1])] : [r.as_of, Number(r.nav)]));
}
function navChart(el, points) {
  const box = document.createElement("div");
  box.style.cssText = "height:150px;margin-top:8px;";
  el.appendChild(box);
  if (typeof echarts === "undefined" || !points.length) return;
  const chart = echarts.init(box, null, { renderer: "canvas" });
  box.__echartsInstance = chart;
  chart.setOption({
    backgroundColor: "transparent", animation: false, tooltip: { trigger: "axis" },
    grid: { left: 58, right: 18, top: 20, bottom: 28 },
    xAxis: { type: "category", data: points.map((p) => p[0]),
      axisLabel: { color: "#8ea3bd" }, axisLine: { lineStyle: { color: "#334155" } } },
    yAxis: { type: "value", scale: true, axisLabel: { color: "#8ea3bd" },
      splitLine: { lineStyle: { color: "#131d2c" } } },
    series: [{ name: "NAV", type: "line", showSymbol: false,
      lineStyle: { color: "#38bdf8", width: 1.6 }, data: points.map((p) => p[1]) }],
  });
}
export function render(el, data) {
  if (!el) return;
  const payload = data || {};
  const book = payload.book || payload;
  const receipts = payload.receipts || (payload.receipt_hash ? [payload] : []);
  const kills = payload.kill_events || book.kill_events || [];
  ensureStyle(el);
  const wrap = rowEl("div", null, "rcpt");
  const head = rowEl("div", null, "rcpt-row");
  head.appendChild(rowEl("strong", "Promotion Receipts"));
  wrap.appendChild(head);
  wrap.appendChild(receipts.length
    ? table(["receipt", "kind", "status", "approved_by", "ledger", "components"],
      receiptRows(receipts))
    : rowEl("div", "No receipts.", "rcpt-muted"));
  wrap.appendChild(bookBlock(book));
  const killHead = rowEl("div", null, "rcpt-row");
  killHead.appendChild(rowEl("strong", "Kill-Switch"));
  wrap.appendChild(killHead);
  wrap.appendChild(kills.length
    ? table(["as_of", "rule", "value", "threshold", "action"],
      kills.map((e) => [e.as_of, e.rule, fmt(e.value), fmt(e.threshold), e.action]))
    : rowEl("div", "No kill-switch events.", "rcpt-muted"));
  el.innerHTML = "";
  el.appendChild(wrap);
  navChart(el, navPoints(payload, book));
}
window.addEventListener("resize", () => {
  document.querySelectorAll(".rcpt-wrap > div").forEach((node) => {
    if (node.__echartsInstance) node.__echartsInstance.resize();
  });
});
