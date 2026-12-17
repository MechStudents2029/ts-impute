"""A small learned imputer: a masked-window MLP written from scratch in NumPy.

The model looks at a window of ``W`` consecutive hours (default one week),
sees which points are observed, and predicts a *correction to linear
interpolation* at every position of the window. It is trained
self-supervised: hide random contiguous gaps in the training years, ask the
network to reconstruct them, and penalise the squared error on the hidden
points only.

Per window (values standardised by the window's own observed mean ``mu`` and
standard deviation ``sd``, so one network handles calm and polluted weeks):

    inputs  u = [ z * m,  m,  l,  hour features ]          (3W + 6)
              z = (x - mu) / sd   (0 where missing), m = observed mask,
              l = (linear interpolation of the window - mu) / sd,
              hour features = sin/cos(2 pi k h0 / 24), k = 1..3,
              h0 = hour of day of the first point of the window
    h1 = tanh(u W1 + b1)
    h2 = tanh(h1 W2 + b2)
    r  = h2 W3 + b3                                          (W outputs)
    x_hat = lin + sd * s * r

    loss = sum_t g_t (s_t r_t - (x_t - lin_t) / sd)^2 / sum_t g_t

where ``g_t = 1/L`` at the points of an artificially hidden gap of length L
and 0 elsewhere (each window counts equally whatever its gap length).

``s_t = sqrt(d1 d2 / (d1 + d2))`` is the Brownian-bridge scale of a missing
point at distance d1 / d2 from the nearest observation on each side (0 at
observed points): under a random walk it is proportional to the standard
deviation of the linear-interpolation error, so it bakes in "corrections
are zero at observed points and largest mid-gap" and lets ``r`` be O(1).

Gradients are derived by hand (``WindowMLP.backward``) and checked against
central finite differences in the tests. Optimiser: Adam with a cosine learning-rate decay.

At inference the series is tiled with overlapping windows (stride ``W/8``);
each missing point gets the Hann-weighted average of the predictions of all
windows that contain it, so points near a window edge (little context on
one side) count less. Windows with fewer than ``W/4`` observed points are
skipped; any missing point not covered by a usable window falls back to
linear interpolation. Observed values are copied through unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .methods import _check, linear_interpolation

N_HOUR_FEATURES = 6


def hour_features(h0):
    """sin/cos of the first three daily harmonics of hour-of-day ``h0``."""
    h0 = np.asarray(h0, dtype=float)[..., None]
    k = np.arange(1, 4)
    ang = 2.0 * np.pi * k * h0 / 24.0
    return np.concatenate([np.sin(ang), np.cos(ang)], axis=-1)


def _local_linear(xw):
    """Linear interpolation inside one window (edges: nearest observation)."""
    obs = ~np.isnan(xw)
    t = np.arange(xw.shape[0], dtype=float)
    out = xw.copy()
    out[~obs] = np.interp(t[~obs], t[obs], xw[obs])
    return out


def bridge_scale(m):
    """Brownian-bridge scale sqrt(d1 d2 / (d1 + d2)) for each point.

    ``m`` is a boolean (B, W) observed mask. d1 (d2) is the distance to the
    nearest observed point on the left (right). Observed points get 0. If
    one side has no observation inside the window the point is an
    extrapolation and the scale is sqrt(distance to the other side), the
    random-walk standard deviation. This is the shape of the error of
    linear interpolation under a random walk, so the network only has to
    learn a correction of order one.
    """
    m = np.asarray(m, dtype=bool)
    B, W = m.shape
    t = np.broadcast_to(np.arange(W), (B, W))
    left = np.maximum.accumulate(np.where(m, t, -1), axis=1)
    right = np.minimum.accumulate(np.where(m, t, W + W)[:, ::-1], axis=1)[:, ::-1]
    d1 = (t - left).astype(float)
    d2 = (right - t).astype(float)
    has_l, has_r = left >= 0, right < W
    s = np.zeros((B, W))
    both = has_l & has_r & ~m
    s[both] = np.sqrt(d1[both] * d2[both] / (d1[both] + d2[both]))
    only_l = has_l & ~has_r & ~m
    s[only_l] = np.sqrt(d1[only_l])
    only_r = ~has_l & has_r & ~m
    s[only_r] = np.sqrt(d2[only_r])
    return s


def make_inputs(windows, h0, sd_floor=1e-3, clip=10.0):
    """Build network inputs from a batch of windows (NaN = missing).

    Returns (U, lin, mu, sd, S): U is (B, 3W + 6); lin is the window-local
    linear interpolation in original units; mu, sd are (B, 1); S is the
    bridge scale (B, W) that multiplies the network output.
    """
    windows = np.asarray(windows, dtype=float)
    B, W = windows.shape
    m = ~np.isnan(windows)
    cnt = m.sum(axis=1, keepdims=True)
    if (cnt < 2).any():
        raise ValueError("every window needs at least two observed points")
    xz = np.where(m, windows, 0.0)
    mu = xz.sum(axis=1, keepdims=True) / cnt
    var = (np.where(m, windows - mu, 0.0) ** 2).sum(axis=1, keepdims=True) / cnt
    sd = np.maximum(np.sqrt(var), sd_floor)
    lin = np.stack([_local_linear(w) for w in windows])
    z = np.clip(np.where(m, (windows - mu) / sd, 0.0), -clip, clip)
    lz = np.clip((lin - mu) / sd, -clip, clip)
    U = np.concatenate([z, m.astype(float), lz, hour_features(h0)], axis=1)
    return U, lin, mu, sd, bridge_scale(m)


# --------------------------------------------------------------------------
# Network with hand-written backprop
# --------------------------------------------------------------------------

@dataclass
class WindowMLP:
    """Two tanh hidden layers, linear output of size ``window``."""

    window: int = 168
    hidden: int = 256
    seed: int = 0
    out_scale: float = 0.01
    params: dict = field(default_factory=dict)

    def __post_init__(self):
        if not self.params:
            rng = np.random.default_rng(self.seed)
            d_in = 3 * self.window + N_HOUR_FEATURES

            def glorot(a, b):
                return rng.normal(0.0, np.sqrt(2.0 / (a + b)), size=(a, b))

            self.params = {
                "W1": glorot(d_in, self.hidden), "b1": np.zeros(self.hidden),
                "W2": glorot(self.hidden, self.hidden), "b2": np.zeros(self.hidden),
                # small last layer: an untrained model is ~ linear interpolation
                "W3": self.out_scale * glorot(self.hidden, self.window),
                "b3": np.zeros(self.window),
            }

    @property
    def n_params(self):
        return int(sum(p.size for p in self.params.values()))

    def forward(self, U):
        p = self.params
        h1 = np.tanh(U @ p["W1"] + p["b1"])
        h2 = np.tanh(h1 @ p["W2"] + p["b2"])
        r = h2 @ p["W3"] + p["b3"]
        return r, (U, h1, h2)

    def backward(self, cache, dr):
        """Gradients of a scalar loss given dLoss/dr (same shape as r)."""
        U, h1, h2 = cache
        p = self.params
        g = {"W3": h2.T @ dr, "b3": dr.sum(axis=0)}
        da2 = (dr @ p["W3"].T) * (1.0 - h2 ** 2)    # tanh' = 1 - tanh^2
        g["W2"] = h1.T @ da2
        g["b2"] = da2.sum(axis=0)
        da1 = (da2 @ p["W2"].T) * (1.0 - h1 ** 2)
        g["W1"] = U.T @ da1
        g["b1"] = da1.sum(axis=0)
        return g


def masked_mse(r, target, g):
    """Weighted mean squared error sum g (r - target)^2 / sum g, and its
    gradient with respect to r. ``g`` is 0 outside the hidden points."""
    n = max(float(g.sum()), 1e-12)
    diff = r - target
    return float((g * diff ** 2).sum() / n), 2.0 * g * diff / n


def loss_and_grad(net, U, S, target, g):
    """Masked MSE of the scaled correction S * r and its parameter gradients."""
    r, cache = net.forward(U)
    loss, dp = masked_mse(S * r, target, g)
    return loss, net.backward(cache, S * dp)


# --------------------------------------------------------------------------
# Self-supervised training data
# --------------------------------------------------------------------------

def _targets(x_windows_true, lin, sd, g):
    return np.where(g > 0, (np.nan_to_num(x_windows_true) - lin) / sd, 0.0)


def _valid_starts(x, window):
    obs = ~np.isnan(x)
    c = np.concatenate([[0], np.cumsum(obs)])
    cnt = c[window:] - c[:-window]
    return np.flatnonzero(cnt >= window // 2)


# --------------------------------------------------------------------------
# Imputer
# --------------------------------------------------------------------------

class LearnedImputer:
    """Masked-window MLP imputer. ``fit`` on a training series, then call.

    Parameters
    ----------
    window : hours per window (default 168 = one week)
    hidden : width of both hidden layers
    steps, batch, lr : Adam training budget
    max_gap : longest gap sampled during training (hours)
    val_frac : last fraction of the training series used for model
        selection (best validation loss checkpoint); never trained on
    seed : controls initialisation and every random draw in training
    """

    def __init__(self, window=168, hidden=256, steps=6000, batch=128,
                 lr=1e-3, max_gap=96, val_frac=1 / 3, val_windows=2048,
                 eval_every=250, weight_decay=1e-5, seed=0):
        self.window, self.hidden = window, hidden
        self.steps, self.batch, self.lr = steps, batch, lr
        self.max_gap, self.val_frac = max_gap, val_frac
        self.val_windows, self.eval_every = val_windows, eval_every
        self.weight_decay, self.seed = weight_decay, seed
        self.net = None
        self.history = []

    # -- training ---------------------------------------------------------
    def _batch(self, x, pool, n, rng, hour0):
        W = self.window
        wins_true, wins, gs, h0s = [], [], [], []
        while len(wins) < n:
            s = int(pool[rng.integers(pool.size)])
            xw = x[s:s + W]
            L = int(np.clip(np.round(np.exp(rng.uniform(0.0, np.log(self.max_gap)))),
                            1, self.max_gap))
            a = int(rng.integers(0, W - L + 1))
            if np.isnan(xw[a:a + L]).any():
                continue
            xm = xw.copy()
            xm[a:a + L] = np.nan
            if (~np.isnan(xm)).sum() < W // 4:
                continue
            gw = np.zeros(W)
            # weight 1/L: every window counts equally, so the many points of
            # long gaps do not drown out the short-gap examples
            gw[a:a + L] = 1.0 / L
            wins_true.append(xw)
            wins.append(xm)
            gs.append(gw)
            h0s.append((hour0 + s) % 24)
        wins_true, wins, g = np.stack(wins_true), np.stack(wins), np.stack(gs)
        U, lin, mu, sd, S = make_inputs(wins, np.array(h0s))
        target = _targets(wins_true, lin, sd, g)
        return U, S, target, g

    def fit(self, x, hour0=0, verbose=False):
        """Train on series ``x`` (NaN = missing). ``hour0`` is the hour of
        day of ``x[0]``. The last ``val_frac`` of ``x`` is held out for
        checkpoint selection."""
        x, _ = _check(x)
        W = self.window
        rng = np.random.default_rng(self.seed)
        n_val = int(round(self.val_frac * x.size))
        x_tr, x_va = x[: x.size - n_val], x[x.size - n_val:]
        pool_tr = _valid_starts(x_tr, W)
        if pool_tr.size == 0:
            raise ValueError("training series too short or too sparse")
        val = None
        if n_val >= W:
            pool_va = _valid_starts(x_va, W)
            vrng = np.random.default_rng(self.seed + 10_000)
            val = self._batch(x_va, pool_va, self.val_windows, vrng,
                              hour0 + x_tr.size)

        self.net = net = WindowMLP(W, self.hidden, seed=self.seed)
        m = {k: np.zeros_like(v) for k, v in net.params.items()}
        v = {k: np.zeros_like(v) for k, v in net.params.items()}
        b1, b2, eps = 0.9, 0.999, 1e-8
        best = (np.inf, None, 0)
        self.history = []
        for step in range(1, self.steps + 1):
            U, S, target, g = self._batch(x_tr, pool_tr, self.batch, rng, hour0)
            loss, grads = loss_and_grad(net, U, S, target, g)
            lr = self.lr * 0.5 * (1.0 + np.cos(np.pi * (step - 1) / self.steps))
            for k, p in net.params.items():
                gk = grads[k] + (self.weight_decay * p if k.startswith("W") else 0.0)
                m[k] = b1 * m[k] + (1 - b1) * gk
                v[k] = b2 * v[k] + (1 - b2) * gk * gk
                mh = m[k] / (1 - b1 ** step)
                vh = v[k] / (1 - b2 ** step)
                p -= lr * mh / (np.sqrt(vh) + eps)
            if step % self.eval_every == 0 or step == self.steps:
                rec = {"step": step, "train_loss": loss}
                if val is not None:
                    r, _ = net.forward(val[0])
                    vl, _ = masked_mse(val[1] * r, val[2], val[3])
                    rec["val_loss"] = vl
                    if vl < best[0]:
                        best = (vl, {k: p.copy() for k, p in net.params.items()}, step)
                self.history.append(rec)
                if verbose:
                    print(rec, flush=True)
        if best[1] is not None:
            net.params = best[1]
            self.best_step = best[2]
        else:
            self.best_step = self.steps
        return self

    # -- inference --------------------------------------------------------
    def __call__(self, x, hour0=0):
        if self.net is None:
            raise RuntimeError("call fit() first")
        x, obs = _check(x)
        W, n = self.window, x.size
        base = linear_interpolation(x)
        if n < W or obs.all():
            return base
        stride = max(1, W // 8)
        starts = list(range(0, n - W + 1, stride))
        if starts[-1] != n - W:
            starts.append(n - W)
        starts = np.array(starts)
        idx = starts[:, None] + np.arange(W)
        wins = x[idx]
        keep = (~np.isnan(wins)).sum(axis=1) >= W // 4
        keep &= np.isnan(wins).any(axis=1)
        starts, idx, wins = starts[keep], idx[keep], wins[keep]
        if starts.size == 0:
            return base
        U, lin, mu, sd, S = make_inputs(wins, (hour0 + starts) % 24)
        r, _ = self.net.forward(U)
        pred = lin + sd * S * r
        w = np.sin(np.pi * (np.arange(W) + 0.5) / W) ** 2
        wmat = np.where(np.isnan(wins), w, 0.0)
        num = np.zeros(n)
        den = np.zeros(n)
        np.add.at(num, idx.ravel(), (wmat * pred).ravel())
        np.add.at(den, idx.ravel(), wmat.ravel())
        out = base.copy()
        fill = (~obs) & (den > 0)
        out[fill] = num[fill] / den[fill]
        out[obs] = x[obs]
        return out

    # -- persistence ------------------------------------------------------
    def save(self, path):
        np.savez_compressed(path, window=self.window, hidden=self.hidden,
                            **{k: v.astype(np.float32) for k, v in self.net.params.items()})

    @classmethod
    def load(cls, path):
        z = np.load(path)
        imp = cls(window=int(z["window"]), hidden=int(z["hidden"]))
        params = {k: z[k].astype(float) for k in ("W1", "b1", "W2", "b2", "W3", "b3")}
        imp.net = WindowMLP(imp.window, imp.hidden, params=params)
        return imp
