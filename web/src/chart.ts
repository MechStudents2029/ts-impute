export type MethodId =
  | "forward_fill"
  | "linear"
  | "cubic_spline"
  | "seasonal_kalman"
  | "learned_mlp";

export interface MethodMeta {
  id: MethodId;
  label: string;
  color: string;
  dash?: number[];
}

export const METHODS: MethodMeta[] = [
  { id: "forward_fill", label: "Forward fill", color: "#94a3b8", dash: [4, 4] },
  { id: "linear", label: "Linear", color: "#f59e0b" },
  { id: "cubic_spline", label: "Cubic spline", color: "#ec4899" },
  { id: "seasonal_kalman", label: "Seasonal Kalman", color: "#2563eb" },
  { id: "learned_mlp", label: "Learned MLP", color: "#10b981" },
];

export interface ChartState {
  values: Float64Array;
  startIso: string;
  unit: string;
  gapStart: number;
  gapLen: number;
  predictions: Record<MethodId, Float64Array>;
  kalmanStd: Float64Array;
  visibleMethods: Record<MethodId, boolean>;
  showBand: boolean;
  showTruth: boolean;
}

interface PlotArea {
  left: number;
  right: number;
  top: number;
  bottom: number;
  width: number;
  height: number;
  yMin: number;
  yMax: number;
}

function formatHourLabel(startIso: string, offsetHours: number): string {
  const base = new Date(startIso + "Z");
  const dt = new Date(base.getTime() + offsetHours * 3600_000);
  const mon = dt.toLocaleString("en-US", { month: "short", timeZone: "UTC" });
  const day = dt.getUTCDate();
  const hr = String(dt.getUTCHours()).padStart(2, "0");
  return `${mon} ${day}, ${hr}:00`;
}

function formatDayTick(startIso: string, offsetHours: number): string {
  const base = new Date(startIso + "Z");
  const dt = new Date(base.getTime() + offsetHours * 3600_000);
  const mon = dt.toLocaleString("en-US", { month: "short", timeZone: "UTC" });
  const day = dt.getUTCDate();
  return `${mon} ${day}`;
}

export class ImputeChart {
  private canvas: HTMLCanvasElement;
  private tooltip: HTMLElement;
  private onGapChange: (start: number, len: number) => void;
  private state: ChartState | null = null;
  private area: PlotArea | null = null;

  private isDragging = false;
  private dragAnchorIdx = 0;
  private hoverIdx: number | null = null;

  constructor(
    canvas: HTMLCanvasElement,
    tooltip: HTMLElement,
    onGapChange: (start: number, len: number) => void,
  ) {
    this.canvas = canvas;
    this.tooltip = tooltip;
    this.onGapChange = onGapChange;

    this.bindEvents();
    const ro = new ResizeObserver(() => this.draw());
    ro.observe(canvas.parentElement!);
  }

  setState(state: ChartState): void {
    this.state = state;
    this.draw();
  }

  private xToIndex(clientX: number): number {
    if (!this.state || !this.area) return 0;
    const rect = this.canvas.getBoundingClientRect();
    const x = clientX - rect.left;
    const n = this.state.values.length;
    const frac = (x - this.area.left) / this.area.width;
    return Math.max(0, Math.min(n - 1, Math.round(frac * (n - 1))));
  }

  private indexToX(idx: number): number {
    const a = this.area!;
    const n = this.state!.values.length;
    return a.left + (idx / (n - 1)) * a.width;
  }

  private valueToY(v: number): number {
    const a = this.area!;
    return a.bottom - ((v - a.yMin) / (a.yMax - a.yMin)) * a.height;
  }

  private bindEvents(): void {
    this.canvas.addEventListener("pointerdown", (e) => {
      if (!this.state) return;
      this.canvas.setPointerCapture(e.pointerId);
      this.isDragging = true;
      const idx = this.xToIndex(e.clientX);
      const clamped = Math.max(1, Math.min(this.state.values.length - 2, idx));
      this.dragAnchorIdx = clamped;
      this.onGapChange(clamped, 1);
    });

    this.canvas.addEventListener("pointermove", (e) => {
      if (!this.state || !this.area) return;
      const idx = this.xToIndex(e.clientX);
      this.hoverIdx = idx;

      if (this.isDragging) {
        const n = this.state.values.length;
        const clamped = Math.max(1, Math.min(n - 2, idx));
        const start = Math.min(this.dragAnchorIdx, clamped);
        const end = Math.max(this.dragAnchorIdx, clamped);
        const len = Math.max(1, Math.min(96, end - start + 1));
        const safeStart = Math.max(1, Math.min(n - 1 - len, start));
        this.onGapChange(safeStart, len);
      } else {
        this.draw();
      }
      this.updateTooltip(e.clientX, e.clientY, idx);
    });

    const endDrag = (e: PointerEvent) => {
      if (!this.isDragging) return;
      this.isDragging = false;
      if (this.canvas.hasPointerCapture(e.pointerId)) {
        this.canvas.releasePointerCapture(e.pointerId);
      }
    };
    this.canvas.addEventListener("pointerup", endDrag);
    this.canvas.addEventListener("pointercancel", endDrag);

    this.canvas.addEventListener("pointerleave", () => {
      this.hoverIdx = null;
      this.tooltip.hidden = true;
      this.draw();
    });
  }

  private updateTooltip(clientX: number, clientY: number, idx: number): void {
    if (!this.state) return;
    const { values, gapStart, gapLen, predictions, unit, visibleMethods, startIso } = this.state;
    const inGap = idx >= gapStart && idx < gapStart + gapLen;
    const truth = values[idx]!;
    const label = formatHourLabel(startIso, idx);

    let html = `<div class="tt-title">h=${idx} · ${label}${inGap ? " (erased)" : ""}</div>`;
    html += `<div class="tt-row"><span>True</span><span>${truth.toFixed(1)} ${unit}</span></div>`;

    if (inGap) {
      for (const m of METHODS) {
        if (!visibleMethods[m.id]) continue;
        const pred = predictions[m.id][idx]!;
        const err = pred - truth;
        const sign = err >= 0 ? "+" : "";
        html += `<div class="tt-row"><span style="color:${m.color}">${m.label}</span><span>${pred.toFixed(1)} (${sign}${err.toFixed(1)})</span></div>`;
      }
    }

    this.tooltip.innerHTML = html;
    this.tooltip.hidden = false;

    const stageRect = this.canvas.parentElement!.getBoundingClientRect();
    const relX = clientX - stageRect.left;
    const relY = clientY - stageRect.top;
    const ttW = this.tooltip.offsetWidth || 200;
    const ttH = this.tooltip.offsetHeight || 100;

    const left = relX + 14 + ttW > stageRect.width ? Math.max(8, relX - ttW - 14) : relX + 14;
    const top = Math.max(8, Math.min(stageRect.height - ttH - 8, relY - 16));
    this.tooltip.style.left = `${left}px`;
    this.tooltip.style.top = `${top}px`;
  }

  draw(): void {
    if (!this.state) return;
    const dpr = window.devicePixelRatio || 1;
    const rect = this.canvas.getBoundingClientRect();
    const w = Math.max(300, Math.floor(rect.width));
    const h = Math.max(220, Math.floor(rect.height));

    if (this.canvas.width !== Math.floor(w * dpr) || this.canvas.height !== Math.floor(h * dpr)) {
      this.canvas.width = Math.floor(w * dpr);
      this.canvas.height = Math.floor(h * dpr);
    }

    const ctx = this.canvas.getContext("2d")!;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    const {
      values,
      gapStart,
      gapLen,
      predictions,
      kalmanStd,
      visibleMethods,
      showBand,
      showTruth,
      unit,
      startIso,
    } = this.state;
    const n = values.length;
    const gapEnd = gapStart + gapLen;

    // Compute Y bounds from data + visible predictions (clamping extreme spline overshoot softly)
    let dataMin = Infinity;
    let dataMax = -Infinity;
    for (let i = 0; i < n; i++) {
      const v = values[i]!;
      if (v < dataMin) dataMin = v;
      if (v > dataMax) dataMax = v;
    }
    const dataSpan = Math.max(dataMax - dataMin, 1);
    let yMin = dataMin;
    let yMax = dataMax;

    for (const m of METHODS) {
      if (!visibleMethods[m.id]) continue;
      const arr = predictions[m.id];
      for (let i = gapStart; i < gapEnd; i++) {
        const v = arr[i]!;
        if (v < yMin) yMin = Math.max(dataMin - dataSpan * 0.6, v);
        if (v > yMax) yMax = Math.min(dataMax + dataSpan * 0.6, v);
      }
    }
    if (showBand && visibleMethods.seasonal_kalman) {
      const km = predictions.seasonal_kalman;
      for (let i = gapStart; i < gapEnd; i++) {
        const lo = km[i]! - 1.96 * kalmanStd[i]!;
        const hi = km[i]! + 1.96 * kalmanStd[i]!;
        if (lo < yMin) yMin = Math.max(dataMin - dataSpan * 0.5, lo);
        if (hi > yMax) yMax = Math.min(dataMax + dataSpan * 0.5, hi);
      }
    }

    const pad = Math.max((yMax - yMin) * 0.08, 1);
    yMin -= pad;
    yMax += pad;

    const area: PlotArea = {
      left: 54,
      right: w - 16,
      top: 16,
      bottom: h - 32,
      width: w - 70,
      height: h - 48,
      yMin,
      yMax,
    };
    this.area = area;

    // Gridlines & Y ticks
    ctx.strokeStyle = "#f1f5f9";
    ctx.lineWidth = 1;
    ctx.fillStyle = "#64748b";
    ctx.font = "11px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";

    const yTicks = 5;
    for (let i = 0; i <= yTicks; i++) {
      const frac = i / yTicks;
      const val = yMin + frac * (yMax - yMin);
      const py = this.valueToY(val);
      ctx.beginPath();
      ctx.moveTo(area.left, py);
      ctx.lineTo(area.right, py);
      ctx.stroke();
      ctx.fillText(`${Math.round(val)}`, area.left - 8, py);
    }

    // Unit label top-left
    ctx.textAlign = "left";
    ctx.textBaseline = "top";
    ctx.fillStyle = "#94a3b8";
    ctx.fillText(unit, 8, 6);

    // X ticks every 24h
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (let hr = 0; hr < n; hr += 24) {
      const px = this.indexToX(hr);
      ctx.strokeStyle = "#f1f5f9";
      ctx.beginPath();
      ctx.moveTo(px, area.top);
      ctx.lineTo(px, area.bottom);
      ctx.stroke();
      if (hr % 48 === 0 || w > 680) {
        ctx.fillStyle = "#64748b";
        ctx.fillText(formatDayTick(startIso, hr), px, area.bottom + 8);
      }
    }

    // Shaded erased gap region
    const gx0 = this.indexToX(Math.max(0, gapStart - 0.5));
    const gx1 = this.indexToX(Math.min(n - 1, gapEnd - 0.5));
    ctx.fillStyle = "rgba(37, 99, 235, 0.065)";
    ctx.fillRect(gx0, area.top, gx1 - gx0, area.height);
    ctx.strokeStyle = "rgba(37, 99, 235, 0.35)";
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(gx0, area.top);
    ctx.lineTo(gx0, area.bottom);
    ctx.moveTo(gx1, area.top);
    ctx.lineTo(gx1, area.bottom);
    ctx.stroke();
    ctx.setLineDash([]);

    // Clip to plot area for curves
    ctx.save();
    ctx.beginPath();
    ctx.rect(area.left, area.top, area.width, area.height);
    ctx.clip();

    // Kalman 95% uncertainty band
    if (showBand && visibleMethods.seasonal_kalman) {
      const km = predictions.seasonal_kalman;
      const startDraw = Math.max(0, gapStart - 1);
      const endDraw = Math.min(n - 1, gapEnd);
      ctx.fillStyle = "rgba(37, 99, 235, 0.14)";
      ctx.beginPath();
      for (let i = startDraw; i <= endDraw; i++) {
        const x = this.indexToX(i);
        const y = this.valueToY(km[i]! + 1.96 * kalmanStd[i]!);
        if (i === startDraw) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      for (let i = endDraw; i >= startDraw; i--) {
        const x = this.indexToX(i);
        const y = this.valueToY(km[i]! - 1.96 * kalmanStd[i]!);
        ctx.lineTo(x, y);
      }
      ctx.closePath();
      ctx.fill();
    }

    // Ground truth inside gap (dashed)
    if (showTruth) {
      const startDraw = Math.max(0, gapStart - 1);
      const endDraw = Math.min(n - 1, gapEnd);
      ctx.strokeStyle = "#334155";
      ctx.lineWidth = 1.6;
      ctx.setLineDash([5, 4]);
      ctx.beginPath();
      for (let i = startDraw; i <= endDraw; i++) {
        const x = this.indexToX(i);
        const y = this.valueToY(values[i]!);
        if (i === startDraw) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // Observed series (left and right of gap)
    ctx.strokeStyle = "#0f172a";
    ctx.lineWidth = 2;
    if (gapStart > 0) {
      ctx.beginPath();
      for (let i = 0; i < gapStart; i++) {
        const x = this.indexToX(i);
        const y = this.valueToY(values[i]!);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
    }
    if (gapEnd < n) {
      ctx.beginPath();
      for (let i = gapEnd; i < n; i++) {
        const x = this.indexToX(i);
        const y = this.valueToY(values[i]!);
        if (i === gapEnd) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
    }

    // Imputer curves across the gap
    const drawStart = Math.max(0, gapStart - 1);
    const drawEnd = Math.min(n - 1, gapEnd);
    for (const m of METHODS) {
      if (!visibleMethods[m.id]) continue;
      const pred = predictions[m.id];
      ctx.strokeStyle = m.color;
      ctx.lineWidth = m.id === "learned_mlp" || m.id === "seasonal_kalman" ? 2.4 : 1.9;
      ctx.setLineDash(m.dash ?? []);
      ctx.beginPath();
      for (let i = drawStart; i <= drawEnd; i++) {
        const x = this.indexToX(i);
        const y = this.valueToY(pred[i]!);
        if (i === drawStart) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
    }
    ctx.setLineDash([]);

    // Hover crosshair
    if (this.hoverIdx !== null) {
      const hx = this.indexToX(this.hoverIdx);
      ctx.strokeStyle = "rgba(15, 23, 42, 0.25)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(hx, area.top);
      ctx.lineTo(hx, area.bottom);
      ctx.stroke();
    }

    ctx.restore();

    // Axes frame
    ctx.strokeStyle = "#cbd5e1";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(area.left, area.top);
    ctx.lineTo(area.left, area.bottom);
    ctx.lineTo(area.right, area.bottom);
    ctx.stroke();
  }
}
