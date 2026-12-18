export interface GapMetrics {
  mae: number;
  rmse: number;
}

export function mae(
  truth: ArrayLike<number>,
  pred: ArrayLike<number>,
  mask?: ArrayLike<boolean>,
): number {
  let sum = 0;
  let count = 0;
  for (let i = 0; i < truth.length; i++) {
    if (mask && !mask[i]) continue;
    sum += Math.abs(truth[i]! - pred[i]!);
    count++;
  }
  if (count === 0) {
    throw new Error("no points to score");
  }
  return sum / count;
}

export function rmse(
  truth: ArrayLike<number>,
  pred: ArrayLike<number>,
  mask?: ArrayLike<boolean>,
): number {
  let sumSq = 0;
  let count = 0;
  for (let i = 0; i < truth.length; i++) {
    if (mask && !mask[i]) continue;
    const d = truth[i]! - pred[i]!;
    sumSq += d * d;
    count++;
  }
  if (count === 0) {
    throw new Error("no points to score");
  }
  return Math.sqrt(sumSq / count);
}

export function computeGapMetrics(
  truth: ArrayLike<number>,
  pred: ArrayLike<number>,
  mask: ArrayLike<boolean>,
): GapMetrics {
  return {
    mae: mae(truth, pred, mask),
    rmse: rmse(truth, pred, mask),
  };
}
