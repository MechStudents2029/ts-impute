"""Artificial gap masking for benchmarking imputers on real series."""

from __future__ import annotations

import numpy as np


def mask_gaps(x, gap_len, n_gaps, rng, context=1):
    """Hide `n_gaps` contiguous gaps of length `gap_len` inside observed data.

    A gap starting at s covers [s, s + gap_len). It is only placed where the
    whole window [s - context, s + gap_len + context) is observed in `x`, and
    windows never overlap, so every artificial gap is bounded by at least
    `context` real observations on each side that stay visible.

    Returns
    -------
    x_masked : copy of x with the gaps set to NaN
    gap_mask : bool array, True exactly at the artificially hidden points
    starts   : sorted array of gap start indices
    """
    x = np.asarray(x, dtype=float)
    if gap_len < 1 or n_gaps < 1 or context < 0:
        raise ValueError("gap_len and n_gaps must be >= 1, context >= 0")
    obs = ~np.isnan(x)
    w = gap_len + 2 * context
    if w > x.shape[0]:
        raise ValueError("series too short for this gap length")
    # window [j, j+w) fully observed  <=>  cumulative count of observed == w
    c = np.concatenate([[0], np.cumsum(obs)])
    full = (c[w:] - c[:-w]) == w  # index j = window start
    candidates = np.flatnonzero(full)
    used = np.zeros(x.shape[0], dtype=bool)
    starts = []
    for j in rng.permutation(candidates):
        if used[j : j + w].any():
            continue
        used[j : j + w] = True
        starts.append(j + context)
        if len(starts) == n_gaps:
            break
    if len(starts) < n_gaps:
        raise ValueError(
            f"could only place {len(starts)} of {n_gaps} gaps of length {gap_len}"
        )
    starts = np.sort(np.array(starts))
    gap_mask = np.zeros(x.shape[0], dtype=bool)
    for s in starts:
        gap_mask[s : s + gap_len] = True
    x_masked = x.copy()
    x_masked[gap_mask] = np.nan
    return x_masked, gap_mask, starts
