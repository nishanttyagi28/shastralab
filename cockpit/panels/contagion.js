let chart = null;
let lineChart = null;

function ensure(el) {
  if (!el.querySelector("#contagion-matrix")) {
    const box = document.createElement("div");
    box.id = "contagion-matrix";
    box.className = "chart";
    el.appendChild(box);
  }
  if (!el.querySelector("#contagion-line")) {
    const box = document.createElement("div");
    box.id = "contagion-line";
    box.className = "chart small";
    el.appendChild(box);
  }
  if (!chart) chart = echarts.init(el.querySelector("#contagion-matrix"), null, { renderer: "canvas" });
  if (!lineChart) {
    lineChart = echarts.init(el.querySelector("#contagion-line"), null, { renderer: "canvas" });
  }
}

function axis(extra) {
  return Object.assign({
    axisLine: { lineStyle: { color: "#334155" } },
    axisLabel: { color: "#8ea3bd" },
    splitLine: { lineStyle: { color: "#131d2c" } },
  }, extra);
}

function matrixOption(data) {
  const tickers = data.tickers || [];
  const matrix = data.matrix || [];
  const cells = [];
  let minVal = 0;
  let maxVal = 1;
  matrix.forEach((row, i) => {
    row.forEach((value, j) => {
      const v = Number(value);
      if (Number.isFinite(v)) {
        minVal = Math.min(minVal, v);
        maxVal = Math.max(maxVal, v);
        cells.push([j, i, Number((100 * v).toFixed(2))]);
      }
    });
  });
  return {
    backgroundColor: "transparent", animation: false,
    tooltip: { position: "top" },
    grid: { left: 80, right: 20, top: 20, bottom: 56 },
    xAxis: axis({ type: "category", data: tickers, splitArea: { show: true } }),
    yAxis: axis({ type: "category", data: tickers, splitArea: { show: true } }),
    visualMap: {
      min: Number((100 * minVal).toFixed(2)), max: Number((100 * maxVal).toFixed(2)),
      calculable: true, orient: "horizontal", left: "center", bottom: 0,
      textStyle: { color: "#8ea3bd" },
      inRange: { color: ["#0f172a", "#0ea5e9", "#f59e0b"] },
    },
    series: [{
      name: "GFEVD", type: "heatmap", data: cells,
      label: { show: tickers.length <= 8, color: "#e2e8f0", fontSize: 10 },
      emphasis: { itemStyle: { shadowBlur: 8, shadowColor: "rgba(0,0,0,0.5)" } },
    }],
  };
}

function lineOption(data) {
  const rows = data.rolling || data.history || [];
  const x = rows.map((r) => r.close_utc || r.ts || r.date || "");
  const total = rows.map((r) => Number((r.total ?? 0).toFixed(2)));
  return {
    backgroundColor: "transparent", animation: false,
    tooltip: { trigger: "axis" },
    grid: { left: 54, right: 18, top: 24, bottom: 32 },
    xAxis: axis({ type: "category", data: x, axisLabel: { color: "#8ea3bd", show: false } }),
    yAxis: axis({ type: "value", name: "total %" }),
    series: [{
      name: "total spillover", type: "line", showSymbol: false,
      lineStyle: { color: "#38bdf8", width: 1.4 }, data: total,
    }],
  };
}

export function render(el, data) {
  ensure(el);
  const payload = data || {};
  chart.setOption(matrixOption(payload), true);
  lineChart.setOption(lineOption(payload), true);
}

window.addEventListener("resize", () => {
  if (chart) chart.resize();
  if (lineChart) lineChart.resize();
});
