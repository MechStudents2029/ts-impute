"""Linear-Gaussian state-space models, Kalman filter and RTS smoother.

Written from scratch in NumPy. The model is

    y_t     = Z a_t + eps_t,      eps_t ~ N(0, H)        (observation)
    a_{t+1} = T a_t + eta_t,      eta_t ~ N(0, Q)        (transition)
    a_0     ~ N(a0, P0)

with a scalar observation y_t that may be missing (NaN). A missing
observation carries no information about a_t, so the filter simply skips the
update step there: the filtered moments equal the predicted ones and the
predicted variance keeps growing by Q until the next observation arrives.
The Rauch-Tung-Striebel (RTS) backward pass then propagates the information
from the observation *after* the gap back into it.

Noise variances are fitted by maximising the prediction-error
decomposition of the Gaussian log-likelihood, which only has terms for
observed time steps, so values hidden by the benchmark never enter the fit.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

LOG_2PI = np.log(2.0 * np.pi)


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------

@dataclass
class StateSpaceModel:
    """System matrices of a time-invariant model with scalar observations."""

    T: np.ndarray  # (m, m) transition
    Z: np.ndarray  # (m,)   observation row
    Q: np.ndarray  # (m, m) state noise covariance
    H: float       # observation noise variance

    @property
    def m(self):
        return self.T.shape[0]


def local_level(q_level, h):
    """Random walk plus noise: mu_{t+1} = mu_t + eta, y_t = mu_t + eps."""
    return StateSpaceModel(np.eye(1), np.ones(1), np.array([[q_level]]), float(h))


def local_linear_trend(q_level, q_slope, h):
    """Level and slope both random walks; state (mu, nu).

    mu_{t+1} = mu_t + nu_t + xi,  nu_{t+1} = nu_t + zeta,  y_t = mu_t + eps.
    With q_level = 0 the smoothed mean is a cubic smoothing spline.
    """
    T = np.array([[1.0, 1.0], [0.0, 1.0]])
    return StateSpaceModel(T, np.array([1.0, 0.0]),
                           np.diag([q_level, q_slope]), float(h))


def seasonal_level(q_level, q_season, h, period=24, harmonics=3):
    """Local level plus a trigonometric seasonal of the given period.

    The seasonal is a sum of `harmonics` stochastic cycles with frequencies
    lambda_j = 2 pi j / period; each is a 2-D state rotated by lambda_j per
    step, perturbed by N(0, q_season I). State dimension 1 + 2 * harmonics.
    """
    m = 1 + 2 * harmonics
    T = np.zeros((m, m))
    T[0, 0] = 1.0
    Z = np.zeros(m)
    Z[0] = 1.0
    for j in range(1, harmonics + 1):
        lam = 2.0 * np.pi * j / period
        c, s = np.cos(lam), np.sin(lam)
        i = 2 * j - 1
        T[i:i + 2, i:i + 2] = [[c, s], [-s, c]]
        Z[i] = 1.0
    Q = np.diag([q_level] + [q_season] * (2 * harmonics))
    return StateSpaceModel(T, Z, Q, float(h))


# --------------------------------------------------------------------------
# Filter and smoother
# --------------------------------------------------------------------------

@dataclass
class FilterResult:
    a_pred: np.ndarray   # (n, m)    E[a_t | y_0..y_{t-1}]
    P_pred: np.ndarray   # (n, m, m) Var[a_t | y_0..y_{t-1}]
    a_filt: np.ndarray   # (n, m)    E[a_t | y_0..y_t]
    P_filt: np.ndarray   # (n, m, m) Var[a_t | y_0..y_t]
    loglik: float        # sum of log N(v_t; 0, F_t) over observed t (after burn-in)


def kalman_filter(y, model, a0=None, P0=None, burn_in=0):
    """Kalman filter that skips the update step where y is NaN.

    `burn_in` drops the first `burn_in` *observed* terms from the
    log-likelihood (used with a large P0 as an approximate diffuse prior).
    """
    y = np.asarray(y, dtype=float)
    n, m = y.shape[0], model.m
    T, Z, Q, H = model.T, model.Z, model.Q, model.H
    a = np.zeros(m) if a0 is None else np.asarray(a0, dtype=float).copy()
    P = np.eye(m) * 1e6 if P0 is None else np.asarray(P0, dtype=float).copy()
    a_pred = np.empty((n, m))
    P_pred = np.empty((n, m, m))
    a_filt = np.empty((n, m))
    P_filt = np.empty((n, m, m))
    TT = T.T
    ll = 0.0
    seen = 0
    for t in range(n):
        a_pred[t] = a
        P_pred[t] = P
        yt = y[t]
        if yt == yt:  # observed (NaN != NaN)
            PZ = P @ Z
            F = Z @ PZ + H
            v = yt - Z @ a
            K = PZ / F
            a = a + K * v
            P = P - np.outer(K, PZ)
            P = 0.5 * (P + P.T)
            if seen >= burn_in:
                ll -= 0.5 * (LOG_2PI + np.log(F) + v * v / F)
            seen += 1
        # missing: no update, filtered = predicted
        a_filt[t] = a
        P_filt[t] = P
        a = T @ a
        P = T @ P @ TT + Q
    return FilterResult(a_pred, P_pred, a_filt, P_filt, float(ll))


def rts_smoother(fr, model):
    """Rauch-Tung-Striebel smoother. Returns (a_smooth, P_smooth)."""
    n, m = fr.a_filt.shape
    T = model.T
    a_s = np.empty((n, m))
    P_s = np.empty((n, m, m))
    a_s[-1] = fr.a_filt[-1]
    P_s[-1] = fr.P_filt[-1]
    for t in range(n - 2, -1, -1):
        Pf = fr.P_filt[t]
        Pp = fr.P_pred[t + 1]
        # J = Pf T' Pp^{-1}  (solve, never invert)
        J = np.linalg.solve(Pp, T @ Pf).T
        a_s[t] = fr.a_filt[t] + J @ (a_s[t + 1] - fr.a_pred[t + 1])
        Ps = Pf + J @ (P_s[t + 1] - Pp) @ J.T
        P_s[t] = 0.5 * (Ps + Ps.T)
    return a_s, P_s


def _filter_loglik_fast(y, model, P0_scale, burn_in):
    """Log-likelihood only (no storage). Same recursion as kalman_filter."""
    T, Z, Q, H = model.T, model.Z, model.Q, model.H
    m = model.m
    a = np.zeros(m)
    P = np.eye(m) * P0_scale
    TT = T.T
    ll = 0.0
    seen = 0
    if m == 1:  # scalar fast path, pure floats
        t_ = float(T[0, 0]); q = float(Q[0, 0]); a_ = 0.0; p = float(P0_scale)
        for yt in y:
            if yt == yt:
                F = p + H
                v = yt - a_
                k = p / F
                a_ += k * v
                p -= k * p
                if seen >= burn_in:
                    ll -= 0.5 * (LOG_2PI + np.log(F) + v * v / F)
                seen += 1
            a_ = t_ * a_
            p = t_ * t_ * p + q
        return ll
    for yt in y:
        if yt == yt:
            PZ = P @ Z
            F = Z @ PZ + H
            v = yt - Z @ a
            K = PZ / F
            a = a + K * v
            P = P - np.outer(K, PZ)
            if seen >= burn_in:
                ll -= 0.5 * (LOG_2PI + np.log(F) + v * v / F)
            seen += 1
        a = T @ a
        P = T @ P @ TT + Q
    return ll


# --------------------------------------------------------------------------
# Maximum likelihood fit
# --------------------------------------------------------------------------

def nelder_mead(f, x0, step=1.0, max_iter=300, tol=1e-6):
    """Minimise f with the Nelder-Mead simplex method (standard coefficients).

    Small and derivative-free, which suits a likelihood with 2-3 parameters.
    """
    x0 = np.asarray(x0, dtype=float)
    k = x0.size
    simplex = np.vstack([x0] + [x0 + step * np.eye(k)[i] for i in range(k)])
    fs = np.array([f(s) for s in simplex])
    for _ in range(max_iter):
        order = np.argsort(fs)
        simplex, fs = simplex[order], fs[order]
        if abs(fs[-1] - fs[0]) <= tol * (1.0 + abs(fs[0])):
            break
        centroid = simplex[:-1].mean(axis=0)
        xr = centroid + (centroid - simplex[-1])
        fr = f(xr)
        if fr < fs[0]:
            xe = centroid + 2.0 * (centroid - simplex[-1])
            fe = f(xe)
            simplex[-1], fs[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < fs[-2]:
            simplex[-1], fs[-1] = xr, fr
        else:
            if fr < fs[-1]:
                xc = centroid + 0.5 * (xr - centroid)   # outside contraction
            else:
                xc = centroid + 0.5 * (simplex[-1] - centroid)  # inside
            fc = f(xc)
            if fc < min(fr, fs[-1]):
                simplex[-1], fs[-1] = xc, fc
            else:  # shrink towards the best point
                simplex[1:] = simplex[0] + 0.5 * (simplex[1:] - simplex[0])
                fs[1:] = [f(s) for s in simplex[1:]]
    i = int(np.argmin(fs))
    return simplex[i], float(fs[i])


MODELS = {
    "local_level": (local_level, 2),
    "local_linear_trend": (local_linear_trend, 3),
    "seasonal_level": (seasonal_level, 3),
}

_VAR_FLOOR = 1e-10


def fit(y, kind="local_level", P0_scale=1e4, burn_in=None, max_iter=300,
        fit_window=None, tol=1e-6, **model_kw):
    """Fit noise variances of a model by maximum likelihood.

    Parameters are optimised on a log scale. `y` is used as is (callers
    standardise it). Only observed entries contribute. `fit_window` limits
    the fit to the last `fit_window` time steps (speed).
    Returns (model, loglik, log_params).
    """
    build, k = MODELS[kind]
    y = np.asarray(y, dtype=float)
    if fit_window is not None and y.shape[0] > fit_window:
        y = y[-fit_window:]
    if burn_in is None:
        burn_in = build(*([1.0] * k), **model_kw).m

    def nll(theta):
        if np.any(np.abs(theta) > 30):
            return 1e300
        var = np.exp(theta) + _VAR_FLOOR
        ll = _filter_loglik_fast(y, build(*var, **model_kw), P0_scale, burn_in)
        return -ll if np.isfinite(ll) else 1e300

    theta0 = np.log(np.full(k, 0.1))
    theta, f = nelder_mead(nll, theta0, step=1.5, max_iter=max_iter, tol=tol)
    return build(*(np.exp(theta) + _VAR_FLOOR), **model_kw), -f, theta


# --------------------------------------------------------------------------
# Imputer
# --------------------------------------------------------------------------

def kalman_smooth(x, kind="local_level", log=False, fit_window=8760,
                  return_model=False, **model_kw):
    """Fit a state-space model to the observed part of x and smooth.

    Returns (mean, std) of the smoothed signal Z a_t for every t, on the
    original scale. With `log=True` the model is fitted to log1p(x) and the
    returned mean is expm1 of the smoothed log-mean (the posterior *median*
    on the original scale, always > -1); std is then on the log scale.
    """
    x = np.asarray(x, dtype=float)
    if x.ndim != 1:
        raise ValueError("expected a 1-D series")
    obs = ~np.isnan(x)
    if obs.sum() < 2:
        raise ValueError("need at least two observed values")
    y = x.copy()
    if log:
        if np.nanmin(y) <= -1:
            raise ValueError("log=True needs x > -1")
        y = np.log1p(y)
    mu, sd = y[obs].mean(), y[obs].std()
    sd = sd if sd > 0 else 1.0
    z = (y - mu) / sd
    model, _, _ = fit(z, kind, fit_window=fit_window, **model_kw)
    fr = kalman_filter(z, model, P0=np.eye(model.m) * 1e4)
    a_s, P_s = rts_smoother(fr, model)
    mean_z = a_s @ model.Z
    var_z = np.einsum("i,tij,j->t", model.Z, P_s, model.Z)
    mean = mean_z * sd + mu
    std = np.sqrt(np.maximum(var_z, 0.0)) * sd
    if log:
        mean = np.expm1(mean)
    if return_model:
        return mean, std, model
    return mean, std


def _make_imputer(kind, log=False, **kw):
    def imputer(x):
        x = np.asarray(x, dtype=float)
        obs = ~np.isnan(x)
        mean, _ = kalman_smooth(x, kind, log=log, **kw)
        out = x.copy()
        out[~obs] = mean[~obs]
        return out

    suffix = " on log1p(x)" if log else ""
    imputer.__name__ = f"kalman_{kind}{'_log' if log else ''}"
    imputer.__doc__ = f"Kalman/RTS smoothing imputer, {kind} model{suffix}."
    imputer.positive_only = log  # needs x >= 0 (log1p)
    return imputer


kalman_local_level = _make_imputer("local_level")
kalman_local_linear_trend = _make_imputer("local_linear_trend")
kalman_seasonal = _make_imputer("seasonal_level")
kalman_local_level_log = _make_imputer("local_level", log=True)


KALMAN_METHODS = {
    "kalman_local_level": kalman_local_level,
    "kalman_local_linear_trend": kalman_local_linear_trend,
    "kalman_seasonal_24h": kalman_seasonal,
    "kalman_local_level_log": kalman_local_level_log,
}
