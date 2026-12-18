/**
 * Natural cubic spline from scratch using the Thomas algorithm,
 * matching src/ts_impute/spline.py.
 */

import { forwardFill } from "./baselines";

export function solveTridiagonal(
  lower: Float64Array,
  diag: Float64Array,
  upper: Float64Array,
  rhs: Float64Array,
): Float64Array {
  const m = diag.length;
  if (m === 0) return new Float64Array(0);
  const cp = new Float64Array(Math.max(m - 1, 0));
  const dp = new Float64Array(m);

  let denom = diag[0]!;
  if (m > 1) cp[0] = upper[0]! / denom;
  dp[0] = rhs[0]! / denom;

  for (let i = 1; i < m; i++) {
    denom = diag[i]! - lower[i - 1]! * cp[i - 1]!;
    if (i < m - 1) {
      cp[i] = upper[i]! / denom;
    }
    dp[i] = (rhs[i]! - lower[i - 1]! * dp[i - 1]!) / denom;
  }

  const x = new Float64Array(m);
  x[m - 1] = dp[m - 1]!;
  for (let i = m - 2; i >= 0; i--) {
    x[i] = dp[i]! - cp[i]! * x[i + 1]!;
  }
  return x;
}

export function cubicSpline(x: ArrayLike<number>): Float64Array {
  const n = x.length;
  const obsT: number[] = [];
  const obsY: number[] = [];
  for (let i = 0; i < n; i++) {
    const v = x[i]!;
    if (!Number.isNaN(v)) {
      obsT.push(i);
      obsY.push(v);
    }
  }
  if (obsT.length === 0) {
    throw new Error("series has no observed values");
  }
  if (obsT.length < 2) {
    return forwardFill(x);
  }

  const knots = obsT.length;
  const segs = knots - 1;
  const M = new Float64Array(knots);

  if (segs >= 2) {
    const h = new Float64Array(segs);
    const slope = new Float64Array(segs);
    for (let i = 0; i < segs; i++) {
      h[i] = obsT[i + 1]! - obsT[i]!;
      slope[i] = (obsY[i + 1]! - obsY[i]!) / h[i]!;
    }
    const inner = segs - 1;
    const rhs = new Float64Array(inner);
    const diag = new Float64Array(inner);
    const off = new Float64Array(Math.max(inner - 1, 0));
    for (let i = 0; i < inner; i++) {
      rhs[i] = 6.0 * (slope[i + 1]! - slope[i]!);
      diag[i] = 2.0 * (h[i]! + h[i + 1]!);
      if (i < inner - 1) {
        off[i] = h[i + 1]!;
      }
    }
    const solved = solveTridiagonal(off, diag, off, rhs);
    for (let i = 0; i < inner; i++) {
      M[i + 1] = solved[i]!;
    }
  }

  const out = new Float64Array(n);
  let ptr = 0;
  for (let t = 0; t < n; t++) {
    const v = x[t]!;
    if (!Number.isNaN(v)) {
      out[t] = v;
      continue;
    }
    if (t < obsT[0]!) {
      out[t] = obsY[0]!;
      continue;
    }
    if (t > obsT[knots - 1]!) {
      out[t] = obsY[knots - 1]!;
      continue;
    }
    while (ptr + 1 < knots - 1 && obsT[ptr + 1]! <= t) {
      ptr++;
    }
    const x0 = obsT[ptr]!;
    const x1 = obsT[ptr + 1]!;
    const y0 = obsY[ptr]!;
    const y1 = obsY[ptr + 1]!;
    const hi = x1 - x0;
    const left = x1 - t;
    const right = t - x0;
    out[t] =
      (M[ptr]! * left * left * left) / (6.0 * hi) +
      (M[ptr + 1]! * right * right * right) / (6.0 * hi) +
      (y0 / hi - (M[ptr]! * hi) / 6.0) * left +
      (y1 / hi - (M[ptr + 1]! * hi) / 6.0) * right;
  }
  return out;
}
