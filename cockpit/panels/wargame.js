let chart = null;
let killerChart = null;

function ensure(el) {
  if (!el.querySelector("#wargame-chart")) {
    const box = document.createElement("div");
    box.id = "wargame-chart";
    box.className = "chart";
    el.appendChild(box);
  }
  if (!el.querySelector("#wargame-killer")) {
    const box = document.createElement("div");
    box.id = "wargame-killer";
    box.className = "chart small";
    el.appendChild(box);
  }
  if (!chart) chart = echarts.init(el.querySelector("#wargame-chart"), null, { renderer: "canvas" });
  if (!killerChart) {
    killerChart = echarts.init(el.querySelector("#wargame-killer"), null, { renderer: "canvas" });
  }
}

function axis(extra) {
  return Object.assign({
    axisLine: { lineStyle: { color: "#334155" } },
    axisLabel: { color: "#8ea3bd" },
    splitLine: { lineStyle: { color: "#131d2c" } },
  }, extra);
}

function scenariosOption(data) {
  const rows = data.scenarios || [];
  const names = rows.map((r) => r.name || r.scenario || "");
  const survival = rows.map((r) => Number((100 * (r.survival ?? 0)).toFixed(2)));
  const cvar = rows.map((r) => Number((100 * (r.cvar95 ?? 0)).toFixed(2)));
  const ciLow = rows.map((r) => Number((100 * ((r.survival_ci || [0, 0])[0])).toFixed(2)));
  const ciHigh = rows.map((r) => Number((100 * ((r.survival_ci || [0, 0])[1])).toFixed(2)));
  return {
    backgroundColor: "transparent", animation: false,
    tooltip: { trigger: "axis" },
    legend: { top: 0, textStyle: { color: "#8ea3bd" } },
    grid: { left: 56, right: 56, top: 34, bottom: 62 },
    xAxis: axis({ type: "category", data: names, axisLabel: { color: "#8ea3bd", rotate: 18 } }),
    yAxis: [
      axis({ type: "value", name: "survival %", min: 0, max: 100 }),
      axis({ type: "value", name: "CVaR95 %" }),
    ],
    series: [
      {
        name: "survival", type: "bar", data: survival,
        itemStyle: { color: "#22c55e" },
        markLine: { silent: true, symbol: "none", data: [] },
      },
      {
        name: "CI low", type: "scatter", symbolSize: 6,
        itemStyle: { color: "#f59e0b" }, data: ciLow,
      },
      {
        name: "CI high", type: "scatter", symbolSize: 6,
        itemStyle: { color: "#f59e0b" }, data: ciHigh,
      },
      {
        name: "CVaR95", type: "line", yAxisIndex: 1, smooth: false,
        lineStyle: { color: "#ef4444" }, data: cvar,
      },
    ],
  };
}

function killerOption(data) {
  const vector = data.killer?.vector || data.killer || [];
  const tickers = vector.map((v) => v.ticker || "");
  const shocks = vector.map((v) => Number((100 * (v.shock ?? 0)).toFixed(2)));
  return {
    backgroundColor: "transparent", animation: false,
    tooltip: { trigger: "axis" },
    grid: { left: 54, right: 18, top: 22, bottom: 48 },
    xAxis: axis({ type: "category", data: tickers, axisLabel: { color: "#8ea3bd", rotate: 30 } }),
    yAxis: axis({ type: "value", name: "shock %" }),
    series: [{
      name: "killer shock", type: "bar", data: shocks,
      itemStyle: { color: "#ef4444" },
    }],
  };
}

export function render(el, data) {
  ensure(el);
  chart.setOption(scenariosOption(data || {}), true);
  killerChart.setOption(killerOption(data || {}), true);
}

window.addEventListener("resize", () => {
  if (chart) chart.resize();
  if (killerChart) killerChart.resize();
});
