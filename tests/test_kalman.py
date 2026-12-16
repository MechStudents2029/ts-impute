"""Kalman filter / RTS smoother checks against closed forms and brute force.

The brute-force reference builds the joint Gaussian of all states and
observations explicitly and conditions on the observed entries with dense
linear algebra. The filter and smoother must reproduce its means,
variances and log-likelihood exactly (up to round-off), with and without
missing values.
"""

import numpy as np
import pytest

from ts_impute.kalman import (
    KALMAN_METHODS,
    _filter_loglik_fast,
    fit,
    kalman_filter,
    kalman_local_level,
    kalman_local_level_log,
    kalman_seasonal,
    kalman_smooth,
    local_level,
    local_linear_trend,
    nelder_mead,
    rts_smoother,
    seasonal_level,
)
from ts_impute.methods import linear_interpolation


def dense_posterior(y, model, a0, P0):
    """Exact p(a_t | observed y) and log p(observed y) by dense algebra."""
    n, m = y.shape[0], model.m
    T, Z, Q, H = model.T, model.Z, model.Q, model.H
    means = [np.asarray(a0, float)]
    covs = [np.asarray(P0, float)]
    for _ in range(n - 1):
        means.append(T @ means[-1])
        covs.append(T @ covs[-1] @ T.T + Q)
    mu = np.concatenate(means)
    S = np.zeros((n * m, n * m))
    for t in range(n):
        S[t*m:(t+1)*m, t*m:(t+1)*m] = covs[t]
        A = np.eye(m)
        for s in range(t + 1, n):  # Cov(a_s, a_t) = T^{s-t} P_t
            A = T @ A
            S[s*m:(s+1)*m, t*m:(t+1)*m] = A @ covs[t]
            S[t*m:(t+1)*m, s*m:(s+1)*m] = (A @ covs[t]).T
    G = np.kron(np.eye(n), Z[None, :])          # y = G a + eps
    obs = ~np.isnan(y)
    Go = G[obs]
    Syy = Go @ S @ Go.T + H * np.eye(obs.sum())
    Say = S @ Go.T
    r = y[obs] - Go @ mu
    W = np.linalg.solve(Syy, r)
    post_mu = mu + Say @ W
    post_S = S - Say @ np.linalg.solve(Syy, Say.T)
    _, logdet = np.linalg.slogdet(Syy)
    ll = -0.5 * (obs.sum() * np.log(2 * np.pi) + logdet + r @ W)
    pm = post_mu.reshape(n, m)
    pv = np.array([post_S[t*m:(t+1)*m, t*m:(t+1)*m] for t in range(n)])
    return pm, pv, ll


MODELS = [
    ("local_level", local_level(0.3, 1.2)),
    ("local_linear_trend", local_linear_trend(0.2, 0.05, 0.8)),
    ("seasonal_level", seasonal_level(0.1, 0.02, 0.5, period=6, harmonics=2)),
]


def _series(n=40, seed=0, missing=True):
    rng = np.random.default_rng(seed)
    y = rng.normal(size=n).cumsum()
    if missing:
        y[[3, 4, 5, 6, 17, 30, 31]] = np.nan
    return y


@pytest.mark.parametrize("missing", [False, True])
@pytest.mark.parametrize("name,model", MODELS)
def test_smoother_and_loglik_match_dense_posterior(name, model, missing):
    y = _series(missing=missing)
    a0 = np.full(model.m, 0.5)
    P0 = np.eye(model.m) * 2.0
    fr = kalman_filter(y, model, a0, P0)
    a_s, P_s = rts_smoother(fr, model)
    pm, pv, ll = dense_posterior(y, model, a0, P0)
    np.testing.assert_allclose(a_s, pm, atol=1e-8)
    np.testing.assert_allclose(P_s, pv, atol=1e-8)
    assert fr.loglik == pytest.approx(ll, rel=1e-10)


@pytest.mark.parametrize("name,model", MODELS)
def test_last_filtered_state_equals_smoothed(name, model):
    y = _series()
    fr = kalman_filter(y, model)
    a_s, P_s = rts_smoother(fr, model)
    np.testing.assert_array_equal(a_s[-1], fr.a_filt[-1])
    np.testing.assert_array_equal(P_s[-1], fr.P_filt[-1])


def test_local_level_reaches_closed_form_steady_state():
    # Predicted variance P solves P = P h / (P + h) + q
    #   =>  P^2 - q P - q h = 0  =>  P = (q + sqrt(q^2 + 4 q h)) / 2.
    q, h = 0.7, 2.5
    fr = kalman_filter(np.zeros(200), local_level(q, h))
    p_bar = (q + np.sqrt(q * q + 4 * q * h)) / 2
    assert fr.P_pred[-1, 0, 0] == pytest.approx(p_bar, rel=1e-12)
    # steady-state gain K = P / (P + h)
    k = fr.P_pred[-1, 0, 0] / (fr.P_pred[-1, 0, 0] + h)
    assert k == pytest.approx(p_bar / (p_bar + h), rel=1e-12)


def test_missing_steps_skip_update_and_variance_grows_by_q():
    q, h = 0.4, 1.0
    y = np.ones(30)
    y[10:20] = np.nan
    fr = kalman_filter(y, local_level(q, h))
    # no update: filtered == predicted on missing steps
    np.testing.assert_array_equal(fr.a_filt[10:20], fr.a_pred[10:20])
    np.testing.assert_array_equal(fr.P_filt[10:20], fr.P_pred[10:20])
    # variance grows by exactly q per missing step
    np.testing.assert_allclose(np.diff(fr.P_pred[10:21, 0, 0]), q, rtol=1e-12)
    # and the first observation after the gap shrinks it again
    assert fr.P_filt[20, 0, 0] < fr.P_pred[20, 0, 0]


def test_smoothed_variance_inside_gap_is_a_bridge():
    # Local level in a gap: smoothed variance peaks mid-gap, symmetric.
    y = np.zeros(61)
    y[20:41] = np.nan
    fr = kalman_filter(y, local_level(0.5, 0.5), P0=np.eye(1) * 1e4)
    _, P_s = rts_smoother(fr, local_level(0.5, 0.5))
    v = P_s[:, 0, 0]
    assert np.argmax(v[20:41]) == 10
    np.testing.assert_allclose(v[20:30], v[40:30:-1], rtol=1e-6)


@pytest.mark.parametrize("name,model", MODELS)
def test_smoother_never_less_certain_than_filter(name, model):
    y = _series(n=80, seed=3)
    fr = kalman_filter(y, model)
    _, P_s = rts_smoother(fr, model)
    for t in range(len(y)):
        # P_filt - P_smooth is positive semi-definite
        eig = np.linalg.eigvalsh(fr.P_filt[t] - P_s[t])
        assert eig.min() > -1e-8 * max(1.0, np.abs(fr.P_filt[t]).max())


@pytest.mark.parametrize("name,model", MODELS)
def test_fast_loglik_matches_full_filter(name, model):
    y = _series(n=120, seed=5)
    fr = kalman_filter(y, model, P0=np.eye(model.m) * 1e4, burn_in=model.m)
    fast = _filter_loglik_fast(y, model, 1e4, model.m)
    assert fast == pytest.approx(fr.loglik, rel=1e-9)


def test_nelder_mead_minimises_rosenbrock():
    f = lambda p: (1 - p[0]) ** 2 + 100 * (p[1] - p[0] ** 2) ** 2
    x, fx = nelder_mead(f, [-1.2, 1.0], step=0.5, max_iter=2000, tol=1e-14)
    np.testing.assert_allclose(x, [1.0, 1.0], atol=1e-3)
    assert fx < 1e-6


def test_mle_recovers_local_level_variances():
    rng = np.random.default_rng(42)
    q, h, n = 0.5, 1.0, 4000
    level = np.cumsum(rng.normal(scale=np.sqrt(q), size=n))
    y = level + rng.normal(scale=np.sqrt(h), size=n)
    y[rng.random(n) < 0.1] = np.nan  # 10% missing, still identifiable
    model, ll, theta = fit(y, "local_level")
    assert model.Q[0, 0] == pytest.approx(q, rel=0.25)
    assert model.H == pytest.approx(h, rel=0.15)


def test_mle_is_a_local_maximum_finite_differences():
    rng = np.random.default_rng(7)
    n = 1500
    y = np.cumsum(rng.normal(scale=0.3, size=n)) + rng.normal(size=n)
    model, ll, theta = fit(y, "local_level", max_iter=2000, tol=1e-13)

    def loglik(th):
        var = np.exp(th) + 1e-10
        return _filter_loglik_fast(y, local_level(*var), 1e4, 1)

    assert loglik(theta) == pytest.approx(ll, rel=1e-12)
    eps = 1e-3
    for i in range(theta.size):
        e = np.zeros_like(theta)
        e[i] = eps
        up, down = loglik(theta + e), loglik(theta - e)
        assert up <= ll + 1e-6 and down <= ll + 1e-6
        # central-difference gradient ~ 0 at the optimum
        assert abs(up - down) / (2 * eps) < 0.5


@pytest.mark.parametrize("name", list(KALMAN_METHODS))
def test_imputers_keep_observed_and_fill_everything(name):
    rng = np.random.default_rng(0)
    x = np.abs(rng.normal(size=300).cumsum()) + 1.0
    y = x.copy()
    holes = rng.random(300) < 0.2
    holes[[0, -1]] = False
    y[holes] = np.nan
    out = KALMAN_METHODS[name](y)
    assert not np.isnan(out).any()
    np.testing.assert_array_equal(out[~holes], y[~holes])
    assert np.isnan(y[holes]).all()


def test_no_leakage_hidden_values_do_not_change_the_fill():
    # Two series that differ only where values are hidden must give
    # bit-identical imputations: the fit sees observed data only.
    rng = np.random.default_rng(1)
    a = rng.normal(size=500).cumsum()
    b = a.copy()
    b[100:150] += 1000.0
    a[100:150] = np.nan
    b[100:150] = np.nan
    np.testing.assert_array_equal(kalman_local_level(a), kalman_local_level(b))


def test_seasonal_model_beats_linear_on_daily_cycle():
    rng = np.random.default_rng(2)
    t = np.arange(24 * 30)
    x = 10 * np.sin(2 * np.pi * t / 24) + 0.01 * t + rng.normal(scale=0.3, size=t.size)
    y = x.copy()
    y[400:448] = np.nan  # two full days
    gap = np.isnan(y)
    err_kf = np.abs(kalman_seasonal(y)[gap] - x[gap]).mean()
    err_lin = np.abs(linear_interpolation(y)[gap] - x[gap]).mean()
    assert err_kf < 1.0 < err_lin


def test_local_level_without_noise_is_linear_interpolation():
    # H -> 0: the smoothed random-walk bridge is the straight line.
    y = np.array([0.0, 1.0, np.nan, np.nan, np.nan, 5.0, 4.0])
    model = local_level(1.0, 1e-12)
    fr = kalman_filter(y, model, P0=np.eye(1) * 1e6)
    a_s, _ = rts_smoother(fr, model)
    np.testing.assert_allclose(a_s[:, 0], [0, 1, 2, 3, 4, 5, 4], atol=1e-6)


def test_log_variant_fills_are_nonnegative():
    rng = np.random.default_rng(3)
    x = np.exp(rng.normal(size=600).cumsum() * 0.2)  # positive, skewed
    x[50:60] = 0.0
    y = x.copy()
    y[rng.random(600) < 0.2] = np.nan
    y[55:120] = np.nan
    assert kalman_local_level_log(y).min() >= 0.0


def test_kalman_smooth_std_is_largest_mid_gap():
    rng = np.random.default_rng(4)
    y = rng.normal(size=400).cumsum()
    y[200:240] = np.nan
    _, std = kalman_smooth(y, "local_level")
    assert std[220] > std[199] and std[220] > std[240]
    assert np.argmax(std[200:240]) in (19, 20)


# --- Limits that connect the smoother to familiar estimators --------------

def test_local_level_without_state_noise_is_the_sample_mean():
    # q -> 0: the level is one constant seen through noise, so with a
    # diffuse prior the smoothed level everywhere is the mean of the
    # observed values (the "mean" baseline is a degenerate Kalman model).
    rng = np.random.default_rng(10)
    y = 3.0 + rng.normal(size=200)
    y[rng.random(200) < 0.3] = np.nan
    model = local_level(1e-14, 1.0)
    fr = kalman_filter(y, model, P0=np.eye(1) * 1e8)
    a_s, _ = rts_smoother(fr, model)
    np.testing.assert_allclose(a_s[:, 0], np.nanmean(y), atol=1e-6)


def test_local_linear_trend_without_state_noise_is_least_squares_line():
    # q_level, q_slope -> 0: a fixed line seen through noise, so the
    # smoothed level is the ordinary least-squares fit on observed points,
    # evaluated at every t (including inside gaps).
    rng = np.random.default_rng(11)
    t = np.arange(150, dtype=float)
    y = 2.0 - 0.05 * t + rng.normal(size=t.size)
    y[40:70] = np.nan
    obs = ~np.isnan(y)
    slope, intercept = np.polyfit(t[obs], y[obs], 1)
    model = local_linear_trend(1e-14, 1e-14, 1.0)
    fr = kalman_filter(y, model, P0=np.eye(2) * 1e8)
    a_s, _ = rts_smoother(fr, model)
    np.testing.assert_allclose(a_s[:, 0], intercept + slope * t, atol=1e-4)
    np.testing.assert_allclose(a_s[:, 1], slope, atol=1e-6)


def test_seasonal_transition_is_a_rotation_with_period_24():
    # Each harmonic block rotates by 2 pi j / 24, so T is orthogonal and
    # T^24 = I: without seasonal noise the daily pattern repeats exactly
    # and never decays, which is what lets it bridge multi-day gaps.
    T = seasonal_level(1.0, 1.0, 1.0).T
    S = T[1:, 1:]
    np.testing.assert_allclose(S @ S.T, np.eye(6), atol=1e-12)
    np.testing.assert_allclose(np.linalg.matrix_power(S, 24), np.eye(6), atol=1e-12)
    assert not np.allclose(np.linalg.matrix_power(S, 12), np.eye(6))
