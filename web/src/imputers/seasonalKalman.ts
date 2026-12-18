/**
 * Seasonal level state-space model, Kalman filter, and Rauch-Tung-Striebel
 * smoother from scratch, matching src/ts_impute/kalman.py.
 */

export interface SeasonalKalmanParams {
  q_level: number;
  q_season: number;
  h: number;
  period: number;
  harmonics: number;
  p0_scale: number;
}

export interface StateSpaceModel {
  m: number;
  T: Float64Array; // m x m row-major
  Z: Float64Array; // m
  Q: Float64Array; // m x m row-major
  H: number;
}

export interface KalmanResult {
  mean: Float64Array;
  std: Float64Array;
}

export function seasonalLevelModel(params: SeasonalKalmanParams): StateSpaceModel {
  const { q_level, q_season, h, period, harmonics } = params;
  const m = 1 + 2 * harmonics;
  const T = new Float64Array(m * m);
  const Z = new Float64Array(m);
  const Q = new Float64Array(m * m);

  T[0] = 1.0;
  Z[0] = 1.0;
  Q[0] = q_level;

  for (let j = 1; j <= harmonics; j++) {
    const lam = (2.0 * Math.PI * j) / period;
    const c = Math.cos(lam);
    const s = Math.sin(lam);
    const i = 2 * j - 1;
    T[i * m + i] = c;
    T[i * m + (i + 1)] = s;
    T[(i + 1) * m + i] = -s;
    T[(i + 1) * m + (i + 1)] = c;
    Z[i] = 1.0;
    Q[i * m + i] = q_season;
    Q[(i + 1) * m + (i + 1)] = q_season;
  }

  return { m, T, Z, Q, H: h };
}

/** Solve A X = B where A is m x m and B is m x m (row-major). Returns X (m x m). */
function solveMatrixSystem(A: Float64Array, B: Float64Array, m: number): Float64Array {
  const M = new Float64Array(m * m);
  const R = new Float64Array(m * m);
  M.set(A);
  R.set(B);

  for (let col = 0; col < m; col++) {
    let pivotRow = col;
    let maxAbs = Math.abs(M[col * m + col]!);
    for (let r = col + 1; r < m; r++) {
      const v = Math.abs(M[r * m + col]!);
      if (v > maxAbs) {
        maxAbs = v;
        pivotRow = r;
      }
    }
    if (pivotRow !== col) {
      for (let c = 0; c < m; c++) {
        const tmpM = M[col * m + c]!;
        M[col * m + c] = M[pivotRow * m + c]!;
        M[pivotRow * m + c] = tmpM;

        const tmpR = R[col * m + c]!;
        R[col * m + c] = R[pivotRow * m + c]!;
        R[pivotRow * m + c] = tmpR;
      }
    }
    const piv = M[col * m + col]!;
    for (let r = col + 1; r < m; r++) {
      const factor = M[r * m + col]! / piv;
      M[r * m + col] = 0;
      for (let c = col + 1; c < m; c++) {
        M[r * m + c] = M[r * m + c]! - factor * M[col * m + c]!;
      }
      for (let c = 0; c < m; c++) {
        R[r * m + c] = R[r * m + c]! - factor * R[col * m + c]!;
      }
    }
  }

  const X = new Float64Array(m * m);
  for (let r = m - 1; r >= 0; r--) {
    const piv = M[r * m + r]!;
    for (let c = 0; c < m; c++) {
      let sum = R[r * m + c]!;
      for (let k = r + 1; k < m; k++) {
        sum -= M[r * m + k]! * X[k * m + c]!;
      }
      X[r * m + c] = sum / piv;
    }
  }
  return X;
}

function matMul(A: Float64Array, B: Float64Array, m: number): Float64Array {
  const C = new Float64Array(m * m);
  for (let i = 0; i < m; i++) {
    for (let k = 0; k < m; k++) {
      const aik = A[i * m + k]!;
      if (aik === 0) continue;
      for (let j = 0; j < m; j++) {
        C[i * m + j] = C[i * m + j]! + aik * B[k * m + j]!;
      }
    }
  }
  return C;
}

function matMulRightTranspose(A: Float64Array, B: Float64Array, m: number): Float64Array {
  const C = new Float64Array(m * m);
  for (let i = 0; i < m; i++) {
    for (let j = 0; j < m; j++) {
      let sum = 0;
      for (let k = 0; k < m; k++) {
        sum += A[i * m + k]! * B[j * m + k]!;
      }
      C[i * m + j] = sum;
    }
  }
  return C;
}

/**
 * Standardize observed values of x, run seasonal_level Kalman filter + RTS
 * smoother with pre-fitted variances, and map smoothed mean & std back to
 * original units. Observed positions retain their exact values with std = 0.
 */
export function seasonalKalman(
  x: ArrayLike<number>,
  params: SeasonalKalmanParams,
): KalmanResult {
  const n = x.length;
  let obsCount = 0;
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const v = x[i]!;
    if (!Number.isNaN(v)) {
      sum += v;
      obsCount++;
    }
  }
  if (obsCount < 2) {
    throw new Error("need at least two observed values");
  }
  const mu = sum / obsCount;
  let varSum = 0;
  for (let i = 0; i < n; i++) {
    const v = x[i]!;
    if (!Number.isNaN(v)) {
      const d = v - mu;
      varSum += d * d;
    }
  }
  const rawSd = Math.sqrt(varSum / obsCount);
  const sd = rawSd > 0 ? rawSd : 1.0;

  const z = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const v = x[i]!;
    z[i] = Number.isNaN(v) ? Number.NaN : (v - mu) / sd;
  }

  const model = seasonalLevelModel(params);
  const { m, T, Z, Q, H } = model;

  const aPred = new Array<Float64Array>(n);
  const PPred = new Array<Float64Array>(n);
  const aFilt = new Array<Float64Array>(n);
  const PFilt = new Array<Float64Array>(n);

  let a: Float64Array = new Float64Array(m);
  let P: Float64Array = new Float64Array(m * m);
  for (let i = 0; i < m; i++) {
    P[i * m + i] = params.p0_scale;
  }

  const PZ = new Float64Array(m);
  const K = new Float64Array(m);

  // Forward Kalman filter
  for (let t = 0; t < n; t++) {
    aPred[t] = new Float64Array(a);
    PPred[t] = new Float64Array(P);

    const yt = z[t]!;
    if (!Number.isNaN(yt)) {
      let F = H;
      let Za = 0;
      for (let i = 0; i < m; i++) {
        let pzi = 0;
        for (let j = 0; j < m; j++) {
          pzi += P[i * m + j]! * Z[j]!;
        }
        PZ[i] = pzi;
        F += Z[i]! * pzi;
        Za += Z[i]! * a[i]!;
      }
      const v = yt - Za;
      for (let i = 0; i < m; i++) {
        K[i] = PZ[i]! / F;
        a[i] = a[i]! + K[i]! * v;
      }
      const Pnext = new Float64Array(m * m);
      for (let i = 0; i < m; i++) {
        for (let j = 0; j < m; j++) {
          Pnext[i * m + j] = P[i * m + j]! - K[i]! * PZ[j]!;
        }
      }
      // Symmetrize
      for (let i = 0; i < m; i++) {
        for (let j = i; j < m; j++) {
          const sym = 0.5 * (Pnext[i * m + j]! + Pnext[j * m + i]!);
          Pnext[i * m + j] = sym;
          Pnext[j * m + i] = sym;
        }
      }
      P = Pnext;
    }

    aFilt[t] = new Float64Array(a);
    PFilt[t] = new Float64Array(P);

    // Predict next state
    const aNew = new Float64Array(m);
    for (let i = 0; i < m; i++) {
      let s = 0;
      for (let j = 0; j < m; j++) {
        s += T[i * m + j]! * a[j]!;
      }
      aNew[i] = s;
    }
    const TP = matMul(T, P, m);
    const TPTT = matMulRightTranspose(TP, T, m);
    for (let i = 0; i < m * m; i++) {
      TPTT[i] = TPTT[i]! + Q[i]!;
    }
    a = aNew;
    P = TPTT;
  }

  // Backward RTS smoother
  const aSmooth = new Array<Float64Array>(n);
  const PSmooth = new Array<Float64Array>(n);
  aSmooth[n - 1] = new Float64Array(aFilt[n - 1]!);
  PSmooth[n - 1] = new Float64Array(PFilt[n - 1]!);

  for (let t = n - 2; t >= 0; t--) {
    const Pf = PFilt[t]!;
    const Pp = PPred[t + 1]!;
    const TPf = matMul(T, Pf, m);
    const JT = solveMatrixSystem(Pp, TPf, m);
    // J = JT^T
    const J = new Float64Array(m * m);
    for (let i = 0; i < m; i++) {
      for (let j = 0; j < m; j++) {
        J[i * m + j] = JT[j * m + i]!;
      }
    }

    const diffA = new Float64Array(m);
    const aSNext = aSmooth[t + 1]!;
    const aPNext = aPred[t + 1]!;
    for (let i = 0; i < m; i++) {
      diffA[i] = aSNext[i]! - aPNext[i]!;
    }
    const aSt = new Float64Array(aFilt[t]!);
    for (let i = 0; i < m; i++) {
      let s = 0;
      for (let j = 0; j < m; j++) {
        s += J[i * m + j]! * diffA[j]!;
      }
      aSt[i] = aSt[i]! + s;
    }
    aSmooth[t] = aSt;

    const diffP = new Float64Array(m * m);
    const PSNext = PSmooth[t + 1]!;
    for (let i = 0; i < m * m; i++) {
      diffP[i] = PSNext[i]! - Pp[i]!;
    }
    const Jdiff = matMul(J, diffP, m);
    const JdiffJT = matMulRightTranspose(Jdiff, J, m);
    const PSt = new Float64Array(m * m);
    for (let i = 0; i < m; i++) {
      for (let j = i; j < m; j++) {
        const val =
          0.5 *
          (Pf[i * m + j]! + JdiffJT[i * m + j]! + Pf[j * m + i]! + JdiffJT[j * m + i]!);
        PSt[i * m + j] = val;
        PSt[j * m + i] = val;
      }
    }
    PSmooth[t] = PSt;
  }

  const outMean = new Float64Array(n);
  const outStd = new Float64Array(n);
  for (let t = 0; t < n; t++) {
    const v = x[t]!;
    if (!Number.isNaN(v)) {
      outMean[t] = v;
      outStd[t] = 0;
      continue;
    }
    const aSt = aSmooth[t]!;
    const PSt = PSmooth[t]!;
    let meanZ = 0;
    let varZ = 0;
    for (let i = 0; i < m; i++) {
      const zi = Z[i]!;
      if (zi === 0) continue;
      meanZ += zi * aSt[i]!;
      for (let j = 0; j < m; j++) {
        const zj = Z[j]!;
        if (zj === 0) continue;
        varZ += zi * PSt[i * m + j]! * zj;
      }
    }
    outMean[t] = meanZ * sd + mu;
    outStd[t] = Math.sqrt(Math.max(varZ, 0.0)) * sd;
  }

  return { mean: outMean, std: outStd };
}
