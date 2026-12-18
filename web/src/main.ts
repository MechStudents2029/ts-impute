import demoData from "./data/demo_windows.json";
import weightsPm25Json from "./data/weights_pm25.json";
import weightsTempJson from "./data/weights_temp.json";
import { ImputeChart, METHODS, type MethodId } from "./chart";
import {
  computeGapMetrics,
  cubicSpline,
  decodeWeights,
  forwardFill,
  learnedMlp,
  linearInterpolation,
  seasonalKalman,
  type ExportedWeightsJson,
  type SeasonalKalmanParams,
} from "./imputers";

type SeriesKey = "TEMP" | "pm2.5";

interface WindowEntry {
  id: string;
  series: SeriesKey;
  title: string;
  subtitle: string;
  unit: string;
  start_idx: number;
  start_iso: string;
  start_hour: number;
  values: number[];
  default_gap_start: number;
  default_gap_len: number;
}

const windows = demoData.windows as WindowEntry[];
const kalmanParams = demoData.kalman_params as Record<SeriesKey, SeasonalKalmanParams>;
const weightsBySeries = {
  TEMP: decodeWeights(weightsTempJson as ExportedWeightsJson),
  "pm2.5": decodeWeights(weightsPm25Json as ExportedWeightsJson),
};

const GAP_PRESETS = [1, 6, 24, 48, 72];

let currentSeries: SeriesKey = "TEMP";
let currentWindow: WindowEntry = windows[0]!;
let gapStart = currentWindow.default_gap_start;
let gapLen = currentWindow.default_gap_len;
let showBand = true;
let showTruth = true;
const visibleMethods: Record<MethodId, boolean> = {
  forward_fill: true,
  linear: true,
  cubic_spline: true,
  seasonal_kalman: true,
  learned_mlp: true,
};

// DOM elements
const seriesPickerEl = document.getElementById("series-picker")!;
const windowPickerEl = document.getElementById("window-picker")!;
const gapPresetsEl = document.getElementById("gap-presets")!;
const gapStartInput = document.getElementById("gap-start") as HTMLInputElement;
const gapLenInput = document.getElementById("gap-len") as HTMLInputElement;
const gapStartValEl = document.getElementById("gap-start-val")!;
const gapLenValEl = document.getElementById("gap-len-val")!;
const methodTogglesEl = document.getElementById("method-toggles")!;
const toggleBandEl = document.getElementById("toggle-band") as HTMLInputElement;
const toggleTruthEl = document.getElementById("toggle-truth") as HTMLInputElement;
const timingBadgeEl = document.getElementById("timing-badge")!;
const gapSummaryEl = document.getElementById("gap-summary")!;
const liveMetricsBody = document.querySelector("#live-metrics-table tbody")!;
const heldoutBody = document.querySelector("#heldout-table tbody")!;
const benchSeriesLabel = document.getElementById("bench-series-label")!;

const chart = new ImputeChart(
  document.getElementById("chart-canvas") as HTMLCanvasElement,
  document.getElementById("chart-tooltip")!,
  (newStart, newLen) => {
    gapStart = newStart;
    gapLen = newLen;
    syncSliders();
    recomputeAndRender();
  },
);

function renderSeriesPicker(): void {
  seriesPickerEl.innerHTML = "";
  const items: Array<{ key: SeriesKey; label: string }> = [
    { key: "TEMP", label: "TEMP (°C)" },
    { key: "pm2.5", label: "PM2.5 (µg/m³)" },
  ];
  for (const item of items) {
    const btn = document.createElement("button");
    btn.className = `pill${currentSeries === item.key ? " active" : ""}`;
    btn.textContent = item.label;
    btn.addEventListener("click", () => {
      if (currentSeries === item.key) return;
      currentSeries = item.key;
      currentWindow = windows.find((w) => w.series === currentSeries)!;
      gapStart = currentWindow.default_gap_start;
      gapLen = currentWindow.default_gap_len;
      renderSeriesPicker();
      renderWindowPicker();
      renderHeldoutTable();
      syncSliders();
      recomputeAndRender();
    });
    seriesPickerEl.appendChild(btn);
  }
}

function renderWindowPicker(): void {
  windowPickerEl.innerHTML = "";
  for (const win of windows.filter((w) => w.series === currentSeries)) {
    const btn = document.createElement("button");
    btn.className = `pill${currentWindow.id === win.id ? " active" : ""}`;
    btn.innerHTML = `${win.title}<span class="pill-sub">${win.subtitle}</span>`;
    btn.addEventListener("click", () => {
      currentWindow = win;
      gapStart = win.default_gap_start;
      gapLen = win.default_gap_len;
      renderWindowPicker();
      syncSliders();
      recomputeAndRender();
    });
    windowPickerEl.appendChild(btn);
  }
}

function renderPresets(): void {
  gapPresetsEl.innerHTML = "";
  for (const L of GAP_PRESETS) {
    const btn = document.createElement("button");
    btn.className = `pill${gapLen === L ? " active" : ""}`;
    btn.textContent = `${L} h`;
    btn.addEventListener("click", () => {
      const center = gapStart + Math.floor(gapLen / 2);
      const n = currentWindow.values.length;
      gapLen = L;
      gapStart = Math.max(1, Math.min(n - 1 - gapLen, center - Math.floor(L / 2)));
      syncSliders();
      recomputeAndRender();
    });
    gapPresetsEl.appendChild(btn);
  }
}

function renderMethodToggles(): void {
  methodTogglesEl.innerHTML = "";
  for (const m of METHODS) {
    const pill = document.createElement("button");
    pill.className = `method-pill${visibleMethods[m.id] ? "" : " off"}`;
    pill.innerHTML = `<span class="swatch" style="background:${m.color}"></span>${m.label}`;
    pill.addEventListener("click", () => {
      visibleMethods[m.id] = !visibleMethods[m.id];
      renderMethodToggles();
      recomputeAndRender();
    });
    methodTogglesEl.appendChild(pill);
  }
}

function syncSliders(): void {
  const n = currentWindow.values.length;
  gapLen = Math.max(1, Math.min(96, gapLen));
  gapStart = Math.max(1, Math.min(n - 1 - gapLen, gapStart));
  gapStartInput.max = String(n - 1 - gapLen);
  gapStartInput.value = String(gapStart);
  gapLenInput.value = String(gapLen);
  gapStartValEl.textContent = `h=${gapStart}`;
  gapLenValEl.textContent = `${gapLen} h`;
  renderPresets();
}

function renderHeldoutTable(): void {
  benchSeriesLabel.textContent = currentSeries === "TEMP" ? "TEMP (°C)" : "PM2.5 (µg/m³)";
  const rows = demoData.heldout_summary.filter((r) => r.series === currentSeries);
  const methodOrder = [
    { key: "linear", label: "Linear" },
    { key: "seasonal_naive_24h", label: "Seasonal naive (24 h)" },
    { key: "kalman_seasonal_24h", label: "Seasonal Kalman (24 h)" },
    { key: "learned_mlp", label: "Learned MLP" },
  ];
  const gaps = [1, 6, 24, 72];

  const lookup = new Map<string, number>();
  for (const r of rows) {
    lookup.set(`${r.method}:${r.gap_len}`, r.mae);
  }
  const bestByGap = new Map<number, number>();
  for (const g of gaps) {
    const vals = methodOrder.map((m) => lookup.get(`${m.key}:${g}`) ?? Infinity);
    bestByGap.set(g, Math.min(...vals));
  }

  heldoutBody.innerHTML = "";
  for (const m of methodOrder) {
    const tr = document.createElement("tr");
    let cells = `<td>${m.label}</td>`;
    for (const g of gaps) {
      const v = lookup.get(`${m.key}:${g}`);
      const isBest = v !== undefined && Math.abs(v - bestByGap.get(g)!) < 1e-6;
      cells += `<td class="num${isBest ? " best" : ""}">${v !== undefined ? v.toFixed(2) : "—"}</td>`;
    }
    tr.innerHTML = cells;
    heldoutBody.appendChild(tr);
  }
}

function recomputeAndRender(): void {
  const truth = Float64Array.from(currentWindow.values);
  const n = truth.length;
  const masked = truth.slice();
  const mask = new Array<boolean>(n).fill(false);
  for (let i = gapStart; i < gapStart + gapLen; i++) {
    masked[i] = Number.NaN;
    mask[i] = true;
  }

  const t0 = performance.now();
  const ff = forwardFill(masked);
  const lin = linearInterpolation(masked);
  const spl = cubicSpline(masked);
  const kal = seasonalKalman(masked, kalmanParams[currentSeries]);
  const mlp = learnedMlp(masked, weightsBySeries[currentSeries], currentWindow.start_hour);
  const elapsed = performance.now() - t0;

  const predictions: Record<MethodId, Float64Array> = {
    forward_fill: ff,
    linear: lin,
    cubic_spline: spl,
    seasonal_kalman: kal.mean,
    learned_mlp: mlp,
  };

  timingBadgeEl.textContent = `5 methods computed in ${elapsed.toFixed(1)} ms`;
  gapSummaryEl.textContent = `${currentWindow.title} · erased hours ${gapStart}–${gapStart + gapLen - 1} (${gapLen} h) · unit: ${currentWindow.unit}`;

  const metrics = METHODS.map((m) => ({
    meta: m,
    ...computeGapMetrics(truth, predictions[m.id], mask),
  }));
  const bestMae = Math.min(...metrics.map((r) => r.mae));
  const bestRmse = Math.min(...metrics.map((r) => r.rmse));

  liveMetricsBody.innerHTML = "";
  for (const row of metrics) {
    const tr = document.createElement("tr");
    const maeBest = Math.abs(row.mae - bestMae) < 1e-9;
    const rmseBest = Math.abs(row.rmse - bestRmse) < 1e-9;
    tr.innerHTML = `
      <td><div class="method-cell"><span class="swatch" style="background:${row.meta.color}"></span>${row.meta.label}</div></td>
      <td class="num${maeBest ? " best" : ""}">${row.mae.toFixed(2)}</td>
      <td class="num${rmseBest ? " best" : ""}">${row.rmse.toFixed(2)}</td>
    `;
    liveMetricsBody.appendChild(tr);
  }

  chart.setState({
    values: truth,
    startIso: currentWindow.start_iso,
    unit: currentWindow.unit,
    gapStart,
    gapLen,
    predictions,
    kalmanStd: kal.std,
    visibleMethods: { ...visibleMethods },
    showBand,
    showTruth,
  });
}

gapStartInput.addEventListener("input", () => {
  gapStart = Number(gapStartInput.value);
  syncSliders();
  recomputeAndRender();
});

gapLenInput.addEventListener("input", () => {
  gapLen = Number(gapLenInput.value);
  syncSliders();
  recomputeAndRender();
});

toggleBandEl.addEventListener("change", () => {
  showBand = toggleBandEl.checked;
  recomputeAndRender();
});

toggleTruthEl.addEventListener("change", () => {
  showTruth = toggleTruthEl.checked;
  recomputeAndRender();
});

renderSeriesPicker();
renderWindowPicker();
renderMethodToggles();
renderHeldoutTable();
syncSliders();
recomputeAndRender();
