import { describe, expect, it } from "vitest";
import demoData from "../src/data/demo_windows.json";
import parityFixtures from "../src/data/parity_fixtures.json";
import weightsPm25Json from "../src/data/weights_pm25.json";
import weightsTempJson from "../src/data/weights_temp.json";
import {
  computeGapMetrics,
  cubicSpline,
  decodeWeights,
  forwardFill,
  learnedMlp,
  linearInterpolation,
  mae,
  rmse,
  seasonalKalman,
  type ExportedWeightsJson,
  type SeasonalKalmanParams,
} from "../src/imputers";

const weightsBySeries = {
  TEMP: decodeWeights(weightsTempJson as ExportedWeightsJson),
  "pm2.5": decodeWeights(weightsPm25Json as ExportedWeightsJson),
};

const kalmanBySeries = demoData.kalman_params as Record<"TEMP" | "pm2.5", SeasonalKalmanParams>;

function maxAbsDiff(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let worst = 0;
  for (let i = 0; i < a.length; i++) {
    const d = Math.abs(a[i]! - b[i]!);
    if (d > worst) worst = d;
  }
  return worst;
}

describe("Python <-> TypeScript numerical parity on golden fixtures", () => {
  for (const fx of parityFixtures.cases) {
    const win = demoData.windows.find((w) => w.id === fx.window_id)!;
    const series = fx.series as "TEMP" | "pm2.5";

    it(`matches Python outputs for ${fx.window_id} (gap ${fx.gap_start}..${fx.gap_start + fx.gap_len}, L=${fx.gap_len}h)`, () => {
      const truth = Float64Array.from(win.values);
      const masked = truth.slice();
      const mask = new Array<boolean>(truth.length).fill(false);
      for (let i = fx.gap_start; i < fx.gap_start + fx.gap_len; i++) {
        masked[i] = Number.NaN;
        mask[i] = true;
      }

      const sliceGap = (arr: Float64Array) =>
        Array.from(arr.subarray(fx.gap_start, fx.gap_start + fx.gap_len));

      const ff = forwardFill(masked);
      const lin = linearInterpolation(masked);
      const spl = cubicSpline(masked);
      const kal = seasonalKalman(masked, kalmanBySeries[series]);
      const mlp = learnedMlp(masked, weightsBySeries[series], win.start_hour);

      expect(maxAbsDiff(sliceGap(ff), fx.outputs.forward_fill)).toBeLessThan(1e-12);
      expect(maxAbsDiff(sliceGap(lin), fx.outputs.linear)).toBeLessThan(1e-12);
      expect(maxAbsDiff(sliceGap(spl), fx.outputs.cubic_spline)).toBeLessThan(1e-10);
      expect(maxAbsDiff(sliceGap(kal.mean), fx.outputs.seasonal_kalman)).toBeLessThan(1e-7);
      expect(maxAbsDiff(sliceGap(kal.std), fx.seasonal_kalman_std)).toBeLessThan(1e-7);
      expect(maxAbsDiff(sliceGap(mlp), fx.outputs.learned_mlp)).toBeLessThan(1e-11);

      // Verify observed points are untouched
      for (let i = 0; i < truth.length; i++) {
        if (!mask[i]) {
          expect(ff[i]).toBe(truth[i]);
          expect(lin[i]).toBe(truth[i]);
          expect(spl[i]).toBe(truth[i]);
          expect(kal.mean[i]).toBe(truth[i]);
          expect(kal.std[i]).toBe(0);
          expect(mlp[i]).toBe(truth[i]);
        }
      }

      // Verify MAE / RMSE parity
      const preds = {
        forward_fill: ff,
        linear: lin,
        cubic_spline: spl,
        seasonal_kalman: kal.mean,
        learned_mlp: mlp,
      } as const;
      for (const [name, pred] of Object.entries(preds)) {
        const m = computeGapMetrics(truth, pred, mask);
        const expected = fx.metrics[name as keyof typeof fx.metrics];
        expect(Math.abs(m.mae - expected.mae)).toBeLessThan(1e-7);
        expect(Math.abs(m.rmse - expected.rmse)).toBeLessThan(1e-7);
      }
    });
  }
});

describe("Imputer edge cases & boundary behavior", () => {
  it("handles leading and trailing gaps cleanly across all methods", () => {
    const win = demoData.windows[0]!;
    const masked = Float64Array.from(win.values);
    for (let i = 0; i < 6; i++) masked[i] = Number.NaN;
    for (let i = masked.length - 6; i < masked.length; i++) masked[i] = Number.NaN;

    for (const out of [
      forwardFill(masked),
      linearInterpolation(masked),
      cubicSpline(masked),
      seasonalKalman(masked, kalmanBySeries.TEMP).mean,
      learnedMlp(masked, weightsBySeries.TEMP, win.start_hour),
    ]) {
      expect(out.length).toBe(masked.length);
      for (let i = 0; i < out.length; i++) {
        expect(Number.isFinite(out[i]!)).toBe(true);
      }
    }
  });

  it("returns exact input when there are no missing points", () => {
    const win = demoData.windows[0]!;
    const clean = Float64Array.from(win.values);
    expect(maxAbsDiff(forwardFill(clean), clean)).toBe(0);
    expect(maxAbsDiff(linearInterpolation(clean), clean)).toBe(0);
    expect(maxAbsDiff(cubicSpline(clean), clean)).toBe(0);
    const kal = seasonalKalman(clean, kalmanBySeries.TEMP);
    expect(maxAbsDiff(kal.mean, clean)).toBe(0);
    expect(maxAbsDiff(kal.std, new Float64Array(clean.length))).toBe(0);
    expect(maxAbsDiff(learnedMlp(clean, weightsBySeries.TEMP, win.start_hour), clean)).toBe(0);
  });

  it("computes MAE and RMSE accurately and rejects empty masks", () => {
    const y = [1, 2, 3, 4];
    const yhat = [1, 5, 3, 0];
    const mask = [false, true, false, true];
    expect(mae(y, yhat, mask)).toBeCloseTo(3.5, 12);
    expect(rmse(y, yhat, mask)).toBeCloseTo(Math.sqrt(12.5), 12);
    expect(() => mae(y, yhat, [false, false, false, false])).toThrow("no points to score");
  });

  it("handles 1h, 6h, 24h, and 72h gap lengths on both TEMP and PM2.5", () => {
    for (const series of ["TEMP", "pm2.5"] as const) {
      const win = demoData.windows.find((w) => w.series === series)!;
      for (const gapLen of [1, 6, 24, 72]) {
        const masked = Float64Array.from(win.values);
        const start = 80;
        for (let i = start; i < start + gapLen; i++) masked[i] = Number.NaN;
        const kal = seasonalKalman(masked, kalmanBySeries[series]);
        const mlp = learnedMlp(masked, weightsBySeries[series], win.start_hour);
        for (let i = start; i < start + gapLen; i++) {
          expect(Number.isFinite(kal.mean[i]!)).toBe(true);
          expect(kal.std[i]!).toBeGreaterThanOrEqual(0);
          expect(Number.isFinite(mlp[i]!)).toBe(true);
        }
      }
    }
  });
});
