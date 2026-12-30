let priceChart = null;
let macroChart = null;

function hatchPattern() {
  const canvas = document.createElement("canvas");
  canvas.width = 12;
  canvas.height = 12;
  const ctx = canvas.getContext("2d");
  ctx.strokeStyle = "rgba(245, 158, 11, 0.65)";
  ctx.lineWidth = 1.5;
  for (let i = -12; i < 24; i += 6) {
    ctx.beginPath();
    ctx.moveTo(i, 12);
    ctx.lineTo(i + 12, 0);
    ctx.stroke();
  }
  return canvas;
}

function ensureCharts(el) {
  if (!priceChart) priceChart = echarts.init(el.querySelector("#price-chart"), null, { renderer: "canvas" });
  if (!macroChart) macroChart = echarts.init(el.querySelector("#macro-chart"), null, { renderer: "canvas" });
}

function axisStyle(extra) {
  return Object.assign({
    axisLine: { lineStyle: { color: "#334155" } },
    axisLabel: { color: "#8ea3bd" },
    splitLine: { lineStyle: { color: "#131d2c" } },
  }, extra);
}

function priceOption(data) {
  const asOfDate = String(data.as_of).slice(0, 10);
  const bars = data.bars || [];
  const axisEnd = data.axis_end || asOfDate;
  const end = asOfDate <= axisEnd ? axisEnd : asOfDate;
  const firstDate = bars.length && bars[0].points.length ? bars[0].points[0][0] : "2020-01-01";
  const series = bars.map((b) => ({
    name: b.ticker, type: "line", showSymbol: false, connectNulls: false,
    lineStyle: { width: 1.2 }, data: b.points,
  }));
  series.push({
    name: "NOT YET KNOWN", type: "line", data: [],
    markArea: {
      silent: true,
      itemStyle: { color: { image: hatchPattern(), repeat: "repeat" }, opacity: 0.9 },
      label: {
        show: true, position: "insideTop", color: "#f59e0b", fontWeight: "bold",
        fontSize: 13, formatter: "∅ NOT YET KNOWN",
      },
      data: [[{ xAxis: asOfDate }, { xAxis: end }]],
    },
  });
  return {
    backgroundColor: "transparent", animation: false, tooltip: { trigger: "axis" },
    legend: { top: 0, textStyle: { color: "#8ea3bd" }, type: "scroll" },
    grid: { left: 58, right: 18, top: 34, bottom: 34 },
    xAxis: axisStyle({ type: "time", min: firstDate, max: end }),
    yAxis: axisStyle({ type: "value", scale: true }),
    series,
  };
}

function macroOption(data) {
  const macro = data.macro || { series: "PAYEMS", points: [] };
  const asOf = data.as_of;
  const asOfDate = String(asOf).slice(0, 10);
  const series = [{
    name: macro.series || "PAYEMS", type: "line", showSymbol: false,
    lineStyle: { width: 1.6, color: "#38bdf8" }, data: macro.points || [],
    markLine: {
      silent: true, symbol: "none",
      lineStyle: { color: "#f59e0b", type: "dashed", width: 1 },
      label: { color: "#f59e0b", formatter: `as of ${asOfDate}` },
      data: [{ xAxis: asOfDate }],
    },
  }];
  const rev = macro.revisions;
  if (rev && rev.vintages && rev.vintages.length) {
    const known = rev.vintages.filter((v) => v.known_at <= asOf);
    const later = rev.vintages.filter((v) => v.known_at > asOf);
    if (known.length && later.length) {
      const revised = later[later.length - 1].value;
      series.push({
        name: "revised later", type: "scatter", symbol: "diamond", symbolSize: 11,
        itemStyle: { color: "#f59e0b" }, data: [[rev.obs_date, revised]],
        markLine: {
          silent: true, symbol: "none",
          lineStyle: { color: "#f59e0b", type: "dotted", width: 1.4 },
          label: { color: "#f59e0b", formatter: `revised later ${revised}` },
          data: [{ yAxis: revised }],
        },
      });
    }
  }
  return {
    backgroundColor: "transparent", animation: false, tooltip: { trigger: "axis" },
    legend: { top: 0, textStyle: { color: "#8ea3bd" } },
    grid: { left: 70, right: 18, top: 28, bottom: 28 },
    xAxis: axisStyle({ type: "time" }),
    yAxis: axisStyle({ type: "value", scale: true }),
    series,
  };
}

export function render(el, data) {
  ensureCharts(el);
  priceChart.setOption(priceOption(data), true);
  macroChart.setOption(macroOption(data), true);
}

window.addEventListener("resize", () => {
  if (priceChart) priceChart.resize();
  if (macroChart) macroChart.resize();
});
