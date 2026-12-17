import numpy as np
import pytest

from ts_impute.heldout import TRAIN_END, VAL_START, evaluate, split
from ts_impute.learned import (
    LearnedImputer,
    WindowMLP,
    bridge_scale,
    hour_features,
    loss_and_grad,
    make_inputs,
)
from ts_impute.masking import mask_gaps
from ts_impute.methods import linear_interpolation
from ts_impute.metrics import mae


def _daily(n=24 * 120, seed=0, noise=0.1):
    """Strong 24 h cycle + slow random walk + noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    return (np.sin(2 * np.pi * t / 24) + 0.3 * np.sin(4 * np.pi * t / 24)
            + 0.02 * rng.normal(size=n).cumsum() + noise * rng.normal(size=n))


def _tiny(**kw):
    cfg = dict(window=48, hidden=24, steps=300, batch=32, lr=3e-3,
               max_gap=24, val_windows=64, eval_every=100, seed=0)
    cfg.update(kw)
    return LearnedImputer(**cfg)


# -- backprop ---------------------------------------------------------------

def test_gradient_matches_central_finite_differences():
    rng = np.random.default_rng(1)
    W, B = 10, 7
    net = WindowMLP(window=W, hidden=6, seed=3, out_scale=1.0)
    U = rng.normal(size=(B, 3 * W + 6))
    S = rng.uniform(0.0, 2.0, size=(B, W))
    target = rng.normal(size=(B, W))
    g = (rng.random((B, W)) < 0.4) * rng.uniform(0.1, 1.0, size=(B, W))
    _, grads = loss_and_grad(net, U, S, target, g)
    eps = 1e-6
    for name, p in net.params.items():
        num = np.zeros_like(p)
        it = np.nditer(p, flags=["multi_index"])
        for _ in it:
            i = it.multi_index
            old = p[i]
            p[i] = old + eps
            lp, _ = loss_and_grad(net, U, S, target, g)
            p[i] = old - eps
            lm, _ = loss_and_grad(net, U, S, target, g)
            p[i] = old
            num[i] = (lp - lm) / (2 * eps)
        err = np.abs(num - grads[name]).max() / max(1e-8, np.abs(num).max())
        assert err < 1e-6, (name, err)


def test_loss_ignores_points_outside_the_hidden_mask():
    rng = np.random.default_rng(0)
    net = WindowMLP(window=8, hidden=4, seed=0, out_scale=1.0)
    U = rng.normal(size=(3, 30))
    S = np.ones((3, 8))
    g = np.zeros((3, 8))
    g[:, 2:4] = 0.5
    t1 = rng.normal(size=(3, 8))
    t2 = t1.copy()
    t2[:, [0, 1, 5, 7]] += 1e3
    l1, g1 = loss_and_grad(net, U, S, t1, g)
    l2, g2 = loss_and_grad(net, U, S, t2, g)
    assert l1 == l2
    for k in g1:
        np.testing.assert_array_equal(g1[k], g2[k])


# -- features -----------------------------------------------------------------

def test_bridge_scale_closed_form():
    m = np.array([[1, 0, 0, 0, 1, 0, 0]], dtype=bool)
    s = bridge_scale(m)[0]
    # gap of length 3 between t=0 and t=4: sqrt(d1 d2 / (d1 + d2))
    np.testing.assert_allclose(s[1:4], np.sqrt([1 * 3 / 4, 2 * 2 / 4, 3 * 1 / 4]))
    # no observation to the right: random-walk sqrt(distance)
    np.testing.assert_allclose(s[5:], np.sqrt([1, 2]))
    assert s[0] == s[4] == 0.0


def test_inputs_are_scale_and_shift_invariant():
    rng = np.random.default_rng(0)
    w = rng.normal(size=(2, 24))
    w[:, 5:9] = np.nan
    U1, lin1, mu1, sd1, S1 = make_inputs(w, np.array([0, 5]))
    U2, lin2, mu2, sd2, S2 = make_inputs(50.0 + 7.0 * w, np.array([0, 5]))
    np.testing.assert_allclose(U1, U2, atol=1e-12)
    np.testing.assert_array_equal(S1, S2)
    np.testing.assert_allclose(sd2, 7.0 * sd1)
    assert U1.shape == (2, 3 * 24 + 6)


def test_hour_features_are_24h_periodic():
    np.testing.assert_allclose(hour_features(3), hour_features(27), atol=1e-12)


# -- imputer contract -----------------------------------------------------------

@pytest.fixture(scope="module")
def trained():
    x = _daily()
    return x, _tiny().fit(x)


def test_observed_values_untouched_shape_and_no_nans(trained):
    x, imp = trained
    y = _daily(n=24 * 30, seed=5)
    rng = np.random.default_rng(0)
    holes = rng.random(y.size) < 0.2
    holes[30:100] = True  # one long gap too
    z = y.copy()
    z[holes] = np.nan
    out = imp(z)
    assert out.shape == z.shape
    assert not np.isnan(out).any()
    np.testing.assert_array_equal(out[~holes], y[~holes])
    assert np.isnan(z[holes]).all()  # input not mutated


def test_beats_linear_on_daily_cycle_gaps(trained):
    x, imp = trained
    y = _daily(n=24 * 40, seed=9)
    masked, gap, _ = mask_gaps(y, 12, 10, np.random.default_rng(0))
    assert mae(y, imp(masked), gap) < 0.7 * mae(y, linear_interpolation(masked), gap)


def test_falls_back_to_linear_where_no_window_is_usable(trained):
    _, imp = trained
    short = np.array([1.0, np.nan, 3.0])  # shorter than the window
    np.testing.assert_array_equal(imp(short), linear_interpolation(short))
    y = _daily(n=24 * 10, seed=2)
    y[:] = np.nan
    y[[0, 239]] = [0.0, 1.0]  # every window has < W/4 observed points
    np.testing.assert_array_equal(imp(y), linear_interpolation(y))


def test_same_seed_same_model_different_seed_different_model():
    x = _daily(n=24 * 40)
    a = _tiny(steps=60, seed=4).fit(x)
    b = _tiny(steps=60, seed=4).fit(x)
    c = _tiny(steps=60, seed=5).fit(x)
    for k in a.net.params:
        np.testing.assert_array_equal(a.net.params[k], b.net.params[k])
    assert not np.array_equal(a.net.params["W1"], c.net.params["W1"])
    y = x.copy()
    y[100:130] = np.nan
    np.testing.assert_array_equal(a(y), b(y))


def test_save_load_roundtrip(trained, tmp_path):
    _, imp = trained
    imp.save(tmp_path / "m.npz")
    back = LearnedImputer.load(tmp_path / "m.npz")
    y = _daily(n=24 * 20, seed=3)
    y[50:80] = np.nan
    # weights are stored as float32
    np.testing.assert_allclose(back(y), imp(y), atol=1e-4)


def test_unfitted_imputer_raises():
    with pytest.raises(RuntimeError):
        LearnedImputer()(np.array([1.0, np.nan, 2.0]))


# -- no leakage -------------------------------------------------------------------

def test_split_is_disjoint_and_in_time_order():
    x = np.arange(43824, dtype=float)
    tr, te = split(x)
    assert tr.size == TRAIN_END == 26304 and te.size == 43824 - 26304
    assert tr.max() < te.min()
    assert TRAIN_END % 24 == 0  # test years start at midnight
    assert VAL_START == 2 * 365 * 24 and TRAIN_END - VAL_START == 366 * 24


def test_training_never_reads_the_validation_segment():
    # One evaluation at the very end => the returned weights are the final
    # weights, so they can depend on the validation part only through
    # checkpoint selection, which is switched off here.
    x = _daily(n=24 * 60)
    kw = dict(steps=50, eval_every=50, val_frac=0.25)
    a = _tiny(**kw).fit(x)
    y = x.copy()
    y[-int(round(0.25 * y.size)):] += 1e3
    b = _tiny(**kw).fit(y)
    for k in a.net.params:
        np.testing.assert_array_equal(a.net.params[k], b.net.params[k])
    assert a.history[-1]["val_loss"] != b.history[-1]["val_loss"]


def test_model_trained_on_train_years_ignores_test_years():
    x = _daily(n=24 * 60)
    end = 24 * 40
    a = _tiny(steps=40).fit(split(x, end)[0])
    y = x.copy()
    y[end:] = -y[end:] * 9.0
    b = _tiny(steps=40).fit(split(y, end)[0])
    for k in a.net.params:
        np.testing.assert_array_equal(a.net.params[k], b.net.params[k])


def test_heldout_evaluate_scores_only_hidden_points():
    x = np.linspace(0.0, 10.0, 3000)
    rows = evaluate(x, {"linear": linear_interpolation}, gap_lengths=(1, 6),
                    seeds=range(2), n_gaps=5)
    assert [r["n_points"] for r in rows] == [10, 60]
    assert all(r["mae"] < 1e-9 for r in rows)
