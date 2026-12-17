"""Limits of the learned imputer that follow from its parametrisation.

x_hat = lin + sd * s * r with s the Brownian-bridge scale, so:
  * a network whose output layer is zero is exactly linear interpolation
    inside a window, and close to it on a long series (edge windows),
  * whatever the weights, the correction cannot move a point that is next
    to an observation by more than sd * sqrt(1/2) * max|r|.
These are the properties docs/learned-imputer.md relies on.
"""

import numpy as np

from ts_impute.learned import LearnedImputer, WindowMLP, bridge_scale
from ts_impute.methods import linear_interpolation


def _with_net(net):
    imp = LearnedImputer(window=net.window, hidden=net.hidden)
    imp.net = net
    return imp


def _holey(n=600, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    x = 10 + 3 * np.sin(2 * np.pi * t / 24) + rng.normal(size=n).cumsum() * 0.2
    y = x.copy()
    y[rng.random(n) < 0.15] = np.nan
    y[200:230] = np.nan  # shorter than the windows used below
    return y


def test_zero_output_layer_is_exactly_linear_interpolation_inside_a_window():
    net = WindowMLP(window=48, hidden=16, seed=1)
    net.params["W3"][:] = 0.0
    net.params["b3"][:] = 0.0
    y = _holey(n=48)
    y[[0, -1]] = [1.0, 2.0]  # every gap is bracketed inside the one window
    np.testing.assert_allclose(_with_net(net)(y), linear_interpolation(y),
                               rtol=0, atol=1e-12)


def test_zero_output_layer_differs_from_linear_only_via_edge_windows():
    # On a long series some windows cut a gap at their edge; inside such a
    # window the gap has an observation on one side only and the local
    # baseline is flat. The Hann taper gives those positions little weight,
    # so the result stays close to, but not exactly, linear interpolation.
    net = WindowMLP(window=96, hidden=16, seed=1)
    net.params["W3"][:] = 0.0
    net.params["b3"][:] = 0.0
    y = _holey()
    lin = linear_interpolation(y)
    out = _with_net(net)(y)
    holes = np.isnan(y)
    np.testing.assert_array_equal(out[~holes], y[~holes])
    assert np.abs(out - lin)[holes].mean() < 0.02 * np.nanstd(y)


def test_correction_next_to_an_observation_is_bounded():
    net = WindowMLP(window=48, hidden=16, seed=2, out_scale=1.0)
    net.params["b3"][:] = 5.0  # a large, constant push everywhere
    y = np.full(48, 4.0)
    y[::2] = np.arange(24.0)    # every missing point has both neighbours observed
    y[1::2] = np.nan
    m = ~np.isnan(y)[None, :]
    s = bridge_scale(m)[0]
    np.testing.assert_allclose(s[1:-1:2], np.sqrt(0.5))  # d1 = d2 = 1
    out = _with_net(net)(y)
    sd = np.nanstd(y)
    # |r_t| <= |b3_t| + sum_j |W3_jt| because tanh outputs lie in (-1, 1)
    bound = sd * np.sqrt(0.5) * (5.0 + np.abs(net.params["W3"]).sum(axis=0).max())
    lin = linear_interpolation(y)
    assert np.all(np.abs(out - lin)[~m[0]] <= bound + 1e-9)
    np.testing.assert_array_equal(out[m[0]], y[m[0]])
