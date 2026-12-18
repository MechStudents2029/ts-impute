/**
 * Baseline imputers matching src/ts_impute/methods.py.
 * Missing values are represented by NaN. Observed values are never modified.
 */

function assertHasObserved(x: ArrayLike<number>): number {
  let firstObs = -1;
  for (let i = 0; i < x.length; i++) {
    if (!Number.isNaN(x[i]!)) {
      firstObs = i;
      break;
    }
  }
  if (firstObs === -1) {
    throw new Error("series has no observed values");
  }
  return firstObs;
}

/** Carry the last observation forward (leading NaNs are back-filled). */
export function forwardFill(x: ArrayLike<number>): Float64Array {
  const n = x.length;
  const firstObs = assertHasObserved(x);
  const out = new Float64Array(n);
  let last = x[firstObs]!;
  for (let i = 0; i < firstObs; i++) {
    out[i] = last;
  }
  for (let i = firstObs; i < n; i++) {
    const v = x[i]!;
    if (!Number.isNaN(v)) {
      last = v;
    }
    out[i] = last;
  }
  return out;
}

/**
 * Straight line between the observations on either side of each gap.
 * Edges are filled with the nearest observation (matches numpy.interp).
 */
export function linearInterpolation(x: ArrayLike<number>): Float64Array {
  const n = x.length;
  assertHasObserved(x);
  const obsIdx: number[] = [];
  const obsVal: number[] = [];
  for (let i = 0; i < n; i++) {
    const v = x[i]!;
    if (!Number.isNaN(v)) {
      obsIdx.push(i);
      obsVal.push(v);
    }
  }
  const out = new Float64Array(n);
  const k = obsIdx.length;
  let ptr = 0;
  for (let i = 0; i < n; i++) {
    const v = x[i]!;
    if (!Number.isNaN(v)) {
      out[i] = v;
      continue;
    }
    if (i <= obsIdx[0]!) {
      out[i] = obsVal[0]!;
    } else if (i >= obsIdx[k - 1]!) {
      out[i] = obsVal[k - 1]!;
    } else {
      while (ptr + 1 < k && obsIdx[ptr + 1]! < i) {
        ptr++;
      }
      const x0 = obsIdx[ptr]!;
      const x1 = obsIdx[ptr + 1]!;
      const y0 = obsVal[ptr]!;
      const y1 = obsVal[ptr + 1]!;
      out[i] = y0 + ((i - x0) / (x1 - x0)) * (y1 - y0);
    }
  }
  return out;
}
