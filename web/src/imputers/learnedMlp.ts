/**
 * Masked-window MLP imputer forward pass in pure TypeScript,
 * matching src/ts_impute/learned.py exactly.
 */

import { linearInterpolation } from "./baselines";

export interface ExportedWeightsJson {
  series: string;
  window: number;
  hidden: number;
  n_params: number;
  dtype: string;
  endian: string;
  shapes: Record<"W1" | "b1" | "W2" | "b2" | "W3" | "b3", number[]>;
  tensors_b64: Record<"W1" | "b1" | "W2" | "b2" | "W3" | "b3", string>;
}

export interface DecodedMlpWeights {
  series: string;
  window: number;
  hidden: number;
  nParams: number;
  W1: Float64Array; // (dIn, hidden)
  b1: Float64Array; // (hidden,)
  W2: Float64Array; // (hidden, hidden)
  b2: Float64Array; // (hidden,)
  W3: Float64Array; // (hidden, window)
  b3: Float64Array; // (window,)
}

function decodeBase64ToFloat64(b64: string): Float64Array {
  let bytes: Uint8Array;
  if (typeof globalThis.atob === "function") {
    const bin = globalThis.atob(b64);
    bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) {
      bytes[i] = bin.charCodeAt(i);
    }
  } else {
    const buf = Buffer.from(b64, "base64");
    bytes = new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
  }
  const f32 = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
  const out = new Float64Array(f32.length);
  for (let i = 0; i < f32.length; i++) {
    out[i] = f32[i]!;
  }
  return out;
}

export function decodeWeights(json: ExportedWeightsJson): DecodedMlpWeights {
  return {
    series: json.series,
    window: json.window,
    hidden: json.hidden,
    nParams: json.n_params,
    W1: decodeBase64ToFloat64(json.tensors_b64.W1),
    b1: decodeBase64ToFloat64(json.tensors_b64.b1),
    W2: decodeBase64ToFloat64(json.tensors_b64.W2),
    b2: decodeBase64ToFloat64(json.tensors_b64.b2),
    W3: decodeBase64ToFloat64(json.tensors_b64.W3),
    b3: decodeBase64ToFloat64(json.tensors_b64.b3),
  };
}

/** Brownian-bridge scale sqrt(d1*d2/(d1+d2)) for a 1-D boolean observed mask. */
export function bridgeScale1D(obs: Uint8Array): Float64Array {
  const W = obs.length;
  const left = new Int32Array(W);
  const right = new Int32Array(W);

  let last = -1;
  for (let i = 0; i < W; i++) {
    if (obs[i] === 1) last = i;
    left[i] = last;
  }

  let next = W + W;
  for (let i = W - 1; i >= 0; i--) {
    if (obs[i] === 1) next = i;
    right[i] = next;
  }

  const s = new Float64Array(W);
  for (let i = 0; i < W; i++) {
    if (obs[i] === 1) continue;
    const hasL = left[i]! >= 0;
    const hasR = right[i]! < W;
    const d1 = i - left[i]!;
    const d2 = right[i]! - i;
    if (hasL && hasR) {
      s[i] = Math.sqrt((d1 * d2) / (d1 + d2));
    } else if (hasL) {
      s[i] = Math.sqrt(d1);
    } else if (hasR) {
      s[i] = Math.sqrt(d2);
    }
  }
  return s;
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function forwardSingleWindow(
  u: Float64Array,
  weights: DecodedMlpWeights,
): Float64Array {
  const { window: W, hidden: H, W1, b1, W2, b2, W3, b3 } = weights;
  const dIn = 3 * W + 6;

  // h1 = tanh(u @ W1 + b1)
  const h1 = new Float64Array(H);
  for (let j = 0; j < H; j++) {
    let acc = b1[j]!;
    for (let i = 0; i < dIn; i++) {
      const ui = u[i]!;
      if (ui !== 0) {
        acc += ui * W1[i * H + j]!;
      }
    }
    h1[j] = Math.tanh(acc);
  }

  // h2 = tanh(h1 @ W2 + b2)
  const h2 = new Float64Array(H);
  for (let j = 0; j < H; j++) {
    let acc = b2[j]!;
    for (let i = 0; i < H; i++) {
      acc += h1[i]! * W2[i * H + j]!;
    }
    h2[j] = Math.tanh(acc);
  }

  // r = h2 @ W3 + b3
  const r = new Float64Array(W);
  for (let j = 0; j < W; j++) {
    let acc = b3[j]!;
    for (let i = 0; i < H; i++) {
      acc += h2[i]! * W3[i * W + j]!;
    }
    r[j] = acc;
  }
  return r;
}

/**
 * Tile the series with overlapping windows (stride W // 8), run the trained
 * masked-window MLP on each usable window, and blend predictions with Hann
 * weights. Observed values are returned unchanged.
 */
export function learnedMlp(
  x: ArrayLike<number>,
  weights: DecodedMlpWeights,
  hour0 = 0,
): Float64Array {
  const n = x.length;
  const W = weights.window;
  const base = linearInterpolation(x);

  let allObs = true;
  for (let i = 0; i < n; i++) {
    if (Number.isNaN(x[i]!)) {
      allObs = false;
      break;
    }
  }
  if (n < W || allObs) {
    return base;
  }

  const stride = Math.max(1, Math.floor(W / 8));
  const starts: number[] = [];
  for (let s = 0; s <= n - W; s += stride) {
    starts.push(s);
  }
  if (starts[starts.length - 1] !== n - W) {
    starts.push(n - W);
  }

  const hann = new Float64Array(W);
  for (let i = 0; i < W; i++) {
    const s = Math.sin((Math.PI * (i + 0.5)) / W);
    hann[i] = s * s;
  }

  const num = new Float64Array(n);
  const den = new Float64Array(n);
  const minObs = Math.floor(W / 4);
  const dIn = 3 * W + 6;
  const sdFloor = 1e-3;
  const clip = 10.0;

  const win = new Float64Array(W);
  const obs = new Uint8Array(W);
  const u = new Float64Array(dIn);

  for (const start of starts) {
    let obsCnt = 0;
    let hasNan = false;
    for (let i = 0; i < W; i++) {
      const v = x[start + i]!;
      win[i] = v;
      if (Number.isNaN(v)) {
        obs[i] = 0;
        hasNan = true;
      } else {
        obs[i] = 1;
        obsCnt++;
      }
    }
    if (!hasNan || obsCnt < minObs) continue;

    // Standardise by observed points inside the window
    let sum = 0;
    for (let i = 0; i < W; i++) {
      if (obs[i] === 1) sum += win[i]!;
    }
    const mu = sum / obsCnt;
    let varSum = 0;
    for (let i = 0; i < W; i++) {
      if (obs[i] === 1) {
        const d = win[i]! - mu;
        varSum += d * d;
      }
    }
    const sd = Math.max(Math.sqrt(varSum / obsCnt), sdFloor);

    const lin = linearInterpolation(win);
    const scale = bridgeScale1D(obs);

    for (let i = 0; i < W; i++) {
      u[i] = obs[i] === 1 ? clamp((win[i]! - mu) / sd, -clip, clip) : 0.0;
      u[W + i] = obs[i]!;
      u[2 * W + i] = clamp((lin[i]! - mu) / sd, -clip, clip);
    }

    const hStart = ((hour0 + start) % 24 + 24) % 24;
    for (let k = 1; k <= 3; k++) {
      const ang = (2.0 * Math.PI * k * hStart) / 24.0;
      u[3 * W + (k - 1)] = Math.sin(ang);
      u[3 * W + 3 + (k - 1)] = Math.cos(ang);
    }

    const r = forwardSingleWindow(u, weights);
    for (let i = 0; i < W; i++) {
      if (obs[i] === 0) {
        const pred = lin[i]! + sd * scale[i]! * r[i]!;
        const wi = hann[i]!;
        num[start + i] = num[start + i]! + wi * pred;
        den[start + i] = den[start + i]! + wi;
      }
    }
  }

  const out = base.slice();
  for (let i = 0; i < n; i++) {
    const v = x[i]!;
    if (!Number.isNaN(v)) {
      out[i] = v;
    } else if (den[i]! > 0) {
      out[i] = num[i]! / den[i]!;
    }
  }
  return out;
}
