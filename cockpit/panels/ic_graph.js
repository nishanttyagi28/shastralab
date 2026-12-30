// Self-contained IC debate graph + calibration leaderboard panel.
function ensureStyle(el) {
  if (el.querySelector("style[data-ic]")) return;
  const style = document.createElement("style");
  style.dataset.ic = "1";
  style.textContent = `.ic-wrap{font:13px/1.4 ui-monospace,monospace;color:#cbd5e1;padding:12px}
.ic-head{display:flex;gap:14px;align-items:baseline;margin-bottom:8px}
.ic-pooled{color:#f59e0b;font-weight:700}.ic-grid{display:grid;grid-template-columns:1.4fr 1fr;gap:12px}
.ic-chart{height:320px;background:#0b1220;border:1px solid #1e293b}
.ic-leader{height:180px;background:#0b1220;border:1px solid #1e293b}
.ic-claims{max-height:220px;overflow:auto;border:1px solid #1e293b;padding:6px}
.ic-claim{padding:4px 6px;border-bottom:1px solid #131d2c;cursor:pointer}
.ic-claim:hover{background:#111c2e}.ic-ok{color:#34d399}.ic-bad{color:#f87171;font-weight:700}
.ic-detail{margin-top:10px;border:1px solid #1e293b;padding:8px;white-space:pre-wrap;background:#0b1220;min-height:48px}`;
  el.appendChild(style);
}
const asDebate = (d) => (!d ? {} : d.debate || d.result || d.ic || d);
const asCal = (d) => (!d ? null : d.calibration || d.calibration_report
  || (d.agents || d.leaderboard ? d : null));
const fmt = (v, n = 4) => (Number.isFinite(Number(v)) ? Number(v).toFixed(n) : "—");
function buildGraphData(debate) {
  const g = debate.graph || {};
  if (Array.isArray(g.nodes) && g.nodes.length) return { nodes: g.nodes, edges: g.edges || [] };
  const nodes = Object.keys(debate.weights || debate.probs || {}).map((agent) => ({
    id: agent, name: agent, category: "agent", symbolSize: 44,
    value: (debate.probs || {})[agent] || 0.5,
  }));
  const edges = [];
  (debate.claims || []).forEach((c) => {
    nodes.push({ id: c.claim_id, name: String(c.claim_id || "").slice(0, 8),
      category: "claim", text: c.text, verified: c.verified, agent: c.agent,
      round: c.round, symbolSize: 16 });
    edges.push({ source: c.agent, target: c.claim_id, relation: "claim" });
    if (c.target_claim_id) {
      edges.push({ source: c.claim_id, target: c.target_claim_id, relation: "attacks" });
    }
  });
  return { nodes, edges };
}
function renderGraph(box, debate) {
  if (typeof echarts === "undefined") return null;
  const { nodes, edges } = buildGraphData(debate);
  const chart = echarts.init(box, null, { renderer: "canvas" });
  box.__echartsInstance = chart;
  const agents = new Set(nodes.filter((n) => n.category === "agent").map((n) => n.id));
  chart.setOption({
    backgroundColor: "transparent", animation: false,
    tooltip: { formatter: (p) => (p.data && (p.data.text || p.data.name)) || "" },
    series: [{
      type: "graph", layout: "force", roam: true,
      categories: [{ name: "agent" }, { name: "claim" }],
      data: nodes.map((n) => ({
        ...n, symbolSize: n.symbolSize || (agents.has(n.id) ? 44 : 16),
        itemStyle: { color: agents.has(n.id) ? "#f59e0b"
          : (n.verified === false ? "#ef4444" : "#38bdf8") },
      })),
      links: edges.map((e) => ({
        source: e.source, target: e.target,
        lineStyle: { color: e.relation === "attacks" ? "#ef4444" : "#334155", width: 1.5 },
      })),
      force: { repulsion: 120, edgeLength: 70 },
      label: { show: true, color: "#cbd5e1", fontSize: 10 },
    }],
  });
  return chart;
}
function showDetail(detail, claim) {
  const ev = claim.evidence || {};
  const lines = [
    `[${claim.agent} R${claim.round}] ${claim.stance} `
      + (claim.verified === false ? "REJECTED" : "VERIFIED"),
    claim.text || "",
  ];
  if (claim.reject_reason) lines.push(`reason: ${claim.reject_reason}`);
  if (ev.kind === "sql") {
    lines.push(`SQL ${ev.sql_sha256 || ""}`, ev.sql || "");
    lines.push(`result: ${JSON.stringify(ev.result || [])}`);
  } else if (ev.kind === "doc") {
    lines.push(`doc ${ev.chunk_id || ""} [${ev.start}, ${ev.end}) `
      + `sha256=${ev.span_sha256 || ""}`);
    if (ev.text) lines.push(`span: ${ev.text}`);
  }
  detail.textContent = lines.join("\n");
  detail.className = "ic-detail" + (claim.verified === false ? " ic-bad" : "");
}
function renderClaims(box, debate, detail, chart) {
  const list = document.createElement("div");
  list.className = "ic-claims";
  (debate.claims || []).forEach((claim) => {
    const row = document.createElement("div");
    row.className = "ic-claim";
    const mark = document.createElement("span");
    mark.className = claim.verified === false ? "ic-bad" : "ic-ok";
    mark.textContent = claim.verified === false ? "✘ " : "✔ ";
    const text = document.createElement("span");
    text.textContent = `[${claim.agent} R${claim.round}] ${claim.text}`;
    row.append(mark, text);
    row.addEventListener("click", () => showDetail(detail, claim));
    list.appendChild(row);
  });
  box.appendChild(list);
  if (chart) {
    chart.on("click", (params) => {
      const hit = (debate.claims || []).find((c) => c.claim_id === ((params.data || {}).id));
      if (hit) showDetail(detail, hit);
    });
  }
}
function renderLeaderboard(box, cal) {
  if (!cal || typeof echarts === "undefined") return;
  const rows = Array.isArray(cal.leaderboard) ? cal.leaderboard
    : Object.entries(cal.agents || {}).map(([agent, m]) => ({ agent, ...m }));
  if (!rows.length) return;
  const chart = echarts.init(box, null, { renderer: "canvas" });
  box.__echartsInstance = chart;
  chart.setOption({
    backgroundColor: "transparent", animation: false,
    grid: { left: 90, right: 20, top: 20, bottom: 24 },
    xAxis: { type: "value", axisLabel: { color: "#8ea3bd" },
      splitLine: { lineStyle: { color: "#131d2c" } } },
    yAxis: { type: "category", data: rows.map((r) => r.agent),
      axisLabel: { color: "#8ea3bd" } },
    tooltip: { trigger: "axis" },
    series: [{ type: "bar", name: "Brier", data: rows.map((r) => Number(r.brier) || 0),
      itemStyle: { color: "#38bdf8" } }],
  });
}
export function renderIcGraphPanel(el, data) {
  if (!el) return;
  ensureStyle(el);
  const debate = asDebate(data);
  const cal = asCal(data);
  const wrap = document.createElement("div");
  wrap.className = "ic-wrap";
  const head = document.createElement("div");
  head.className = "ic-head";
  const title = document.createElement("strong");
  title.textContent = `IC Debate${debate.ticker ? " · " + debate.ticker : ""}`;
  const pooled = document.createElement("span");
  pooled.className = "ic-pooled";
  pooled.textContent = `pooled p=${fmt(debate.pooled_prob || debate.pooled_p)}`;
  const dis = document.createElement("span");
  dis.textContent = `dissent: ${(debate.dissent || []).join(", ") || "none"}`;
  head.append(title, pooled, dis);
  wrap.appendChild(head);
  const grid = document.createElement("div");
  grid.className = "ic-grid";
  const graphBox = document.createElement("div");
  graphBox.className = "ic-chart";
  const right = document.createElement("div");
  const leader = document.createElement("div");
  leader.className = "ic-leader";
  const detail = document.createElement("div");
  detail.className = "ic-detail";
  detail.textContent = "click a claim to inspect its SQL hash or filing span";
  right.append(leader, detail);
  grid.append(graphBox, right);
  wrap.appendChild(grid);
  const chart = renderGraph(graphBox, debate);
  renderLeaderboard(leader, cal);
  const claimsRow = document.createElement("div");
  wrap.appendChild(claimsRow);
  renderClaims(claimsRow, debate, detail, chart);
  el.innerHTML = "";
  el.appendChild(wrap);
}
export function render(el, data) {
  return renderIcGraphPanel(el, data);
}
window.addEventListener("resize", () => {
  document.querySelectorAll(".ic-chart, .ic-leader").forEach((node) => {
    if (node.__echartsInstance) node.__echartsInstance.resize();
  });
});
