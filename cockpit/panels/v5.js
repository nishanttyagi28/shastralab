let weightChart = null;
let regimeChart = null;
let equityChart = null;

function table(headers, rows) {
  const t = document.createElement("table");
  t.className = "v5-table";
  const thead = document.createElement("thead");
  const headRow = document.createElement("tr");
  headers.forEach((header) => {
    const th = document.createElement("th");
    th.textContent = header;
    headRow.appendChild(th);
  });
  thead.appendChild(headRow);
  t.appendChild(thead);
  const tbody = document.createElement("tbody");
  rows.forEach((row) => {
    const tr = document.createElement("tr");
    row.forEach((cell) => {
      const td = document.createElement("td");
      td.textContent = String(cell);
      tr.appendChild(td);
    });
    tbody.appendChild(tr);
  });
  t.appendChild(tbody);
  return t;
}

function weightOption(weights) {
  const tickers = Object.keys(weights);
  return {
    backgroundColor: "transparent",
    animation: false,
    tooltip: { trigger: "axis" },
    grid: { left: 90, right: 24, top: 16, bottom: 28 },
    xAxis: {
      type: "value",
      axisLabel: { color: "#8ea3bd" },
      splitLine: { lineStyle: { color: "#131d2c" } },
    },
    yAxis: {
      type: "category",
      data: tickers,
      axisLabel: { color: "#8ea3bd" },
    },
    series: [{
      name: "weight",
      type: "bar",
      data: tickers.map((t) => ({
        value: Number(weights[t]),
        itemStyle: { color: Number(weights[t]) >= 0 ? "#22c55e" : "#ef4444" },
      })),
    }],
  };
}

function regimeOption(regimeProbs) {
  const names = Object.keys(regimeProbs);
  return {
    backgroundColor: "transparent",
    animation: false,
    tooltip: { trigger: "axis" },
    grid: { left: 60, right: 24, top: 28, bottom: 28 },
    xAxis: {
      type: "category",
      data: names,
      axisLabel: { color: "#8ea3bd" },
      axisLine: { lineStyle: { color: "#334155" } },
    },
    yAxis: {
      type: "value",
      min: 0,
      max: 1,
      axisLabel: { color: "#8ea3bd" },
      splitLine: { lineStyle: { color: "#131d2c" } },
    },
    series: [{
      name: "regime probability",
      type: "line",
      data: names.map((name) => Number(regimeProbs[name])),
      lineStyle: { color: "#f59e0b", width: 1.6 },
      itemStyle: { color: "#f59e0b" },
    }],
  };
}

function equityOption(equity) {
  return {
    backgroundColor: "transparent",
    animation: false,
    tooltip: { trigger: "axis" },
    grid: { left: 64, right: 24, top: 24, bottom: 28 },
    xAxis: {
      type: "category",
      data: equity.map((point) => point[0]),
      axisLabel: { color: "#8ea3bd" },
      axisLine: { lineStyle: { color: "#334155" } },
    },
    yAxis: {
      type: "value",
      scale: true,
      axisLabel: { color: "#8ea3bd" },
      splitLine: { lineStyle: { color: "#131d2c" } },
    },
    series: [{
      name: "equity",
      type: "line",
      showSymbol: false,
      data: equity.map((point) => Number(point[1])),
      lineStyle: { color: "#38bdf8", width: 1.6 },
      itemStyle: { color: "#38bdf8" },
    }],
  };
}

function runsBox(panel) {
  let box = panel.querySelector("#v5-runs");
  if (!box) {
    box = document.createElement("div");
    box.id = "v5-runs";
    panel.appendChild(box);
  }
  return box;
}

async function loadRuns(panel) {
  const box = runsBox(panel);
  try {
    const resp = await fetch("/api/v5/paper/runs?limit=10");
    if (!resp.ok) {
      box.textContent = "no scheduled runs";
      return;
    }
    const runs = await resp.json();
    if (!Array.isArray(runs) || runs.length === 0) {
      box.textContent = "no scheduled runs";
      return;
    }
    const rows = runs.map(({ run_hash, receipt }) => [
      receipt.as_of,
      receipt.status,
      Number(receipt.nav).toFixed(4),
      receipt.n_fills,
      String(run_hash).slice(0, 12),
    ]);
    box.replaceChildren(table(["As of", "Status", "NAV", "Fills", "Run"], rows));
  } catch (err) {
    box.textContent = "no scheduled runs";
  }
}

export function render(el, data) {
  const chartEl = el.querySelector("#v5-chart");
  const body = el.querySelector("#v5-body");
  if (chartEl) {
    if (!weightChart) weightChart = echarts.init(chartEl, null, { renderer: "canvas" });
    weightChart.setOption(weightOption(data.target_weights || {}), true);
  }
  if (!body) return;
  if (regimeChart) {
    regimeChart.dispose();
    regimeChart = null;
  }
  body.replaceChildren();
  const summary = document.createElement("div");
  const parts = [
    `gross ${Number(data.gross).toFixed(4)}`,
    `net ${Number(data.net).toFixed(4)}`,
    `turnover ${Number(data.turnover).toFixed(4)}`,
    `ex-ante vol ${Number(data.ex_ante_vol).toFixed(4)}`,
  ];
  if (data.turnover_relaxed) parts.push("turnover relaxed");
  summary.textContent = parts.join(" · ");
  body.appendChild(summary);

  const regimeEl = document.createElement("div");
  regimeEl.className = "chart small";
  body.appendChild(regimeEl);
  regimeChart = echarts.init(regimeEl, null, { renderer: "canvas" });
  regimeChart.setOption(regimeOption(data.regime_probs || {}), true);

  const sectors = data.sectors || {};
  const weights = data.target_weights || {};
  const weightRows = Object.keys(weights).sort().map((ticker) => [
    ticker, sectors[ticker] || "", Number(weights[ticker]).toFixed(4),
  ]);
  body.appendChild(table(["Ticker", "Sector", "Weight"], weightRows));

  const exposures = data.exposures || {};
  const exposureRows = Object.keys(exposures).sort().map((name) => [
    name, Number(exposures[name]).toExponential(1),
  ]);
  body.appendChild(table(["Factor", "Exposure"], exposureRows));
}

export function mount() {
  const panel = document.getElementById("panel-v5");
  if (panel) loadRuns(panel);
  const button = document.getElementById("v5-run-btn");
  const backtestButton = document.getElementById("v5-bt-btn");
  if (backtestButton) {
    backtestButton.addEventListener("click", async () => {
      const status = document.getElementById("v5-status");
      const date = (document.getElementById("v5-date") || {}).value || "2021-12-31";
      const risk = Number((document.getElementById("v5-risk") || {}).value || 1.0);
      const cap = Number((document.getElementById("v5-cap") || {}).value || 0.25);
      const turnover = Number((document.getElementById("v5-turnover") || {}).value || 0.5);
      if (status) {
        status.className = "";
        status.textContent = "backtesting…";
      }
      try {
        const resp = await fetch("/api/v5/backtest/event", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            as_of: `${date}T23:59:59Z`,
            spec: {
              rebalance_every: 21,
              optimizer: {
                risk_aversion: risk,
                max_weight: cap,
                max_turnover: turnover,
              },
            },
          }),
        });
        const data = await resp.json();
        if (resp.status !== 200) {
          const detail = data && data.detail !== undefined ? data.detail : resp.statusText;
          if (status) {
            status.className = "red";
            status.textContent = typeof detail === "string" ? detail : JSON.stringify(detail);
          }
          return;
        }
        const chartEl = document.getElementById("v5-equity");
        if (chartEl) {
          if (!equityChart) {
            equityChart = echarts.init(chartEl, null, { renderer: "canvas" });
          }
          equityChart.setOption(equityOption(data.equity || []), true);
        }
        const m = data.metrics || {};
        if (status) {
          status.className = "green";
          status.textContent =
            `sharpe ${Number(m.sharpe).toFixed(3)} · ` +
            `max drawdown ${Number(m.max_drawdown).toFixed(3)} · ` +
            `fills ${data.n_fills} · partial fills ${data.n_partial}`;
        }
      } catch (err) {
        if (status) {
          status.className = "red";
          status.textContent = String(err);
        }
      }
    });
  }
  if (!button) return;
  button.addEventListener("click", async () => {
    const status = document.getElementById("v5-status");
    const date = (document.getElementById("v5-date") || {}).value || "2021-12-31";
    const risk = Number((document.getElementById("v5-risk") || {}).value || 1.0);
    const cap = Number((document.getElementById("v5-cap") || {}).value || 0.25);
    const turnover = Number((document.getElementById("v5-turnover") || {}).value || 0.5);
    if (status) {
      status.className = "";
      status.textContent = "optimizing…";
    }
    try {
      const resp = await fetch("/api/v5/portfolio/optimize", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          as_of: `${date}T23:59:59Z`,
          spec: {
            optimizer: {
              risk_aversion: risk,
              max_weight: cap,
              max_turnover: turnover,
            },
          },
          prev_weights: {},
        }),
      });
      const data = await resp.json();
      if (resp.status !== 200) {
        const detail = data && data.detail !== undefined ? data.detail : resp.statusText;
        if (status) {
          status.className = "red";
          status.textContent = typeof detail === "string" ? detail : JSON.stringify(detail);
        }
        return;
      }
      if (status) {
        status.className = "green";
        status.textContent = `optimized as of ${data.as_of}`;
      }
      if (panel) render(panel, data);
      if (panel) runsBox(panel);
    } catch (err) {
      if (status) {
        status.className = "red";
        status.textContent = String(err);
      }
    }
  });
}

window.addEventListener("resize", () => {
  if (weightChart) weightChart.resize();
  if (regimeChart) regimeChart.resize();
  if (equityChart) equityChart.resize();
});
