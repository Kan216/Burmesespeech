"""Monotonic alignment search (MAS), as used by Glow-TTS.

Given a log-likelihood matrix between mel frames (T) and phonemes (N), find the
single monotonic path that starts at (0, 0), ends at (T-1, N-1), and assigns
every frame to exactly one phoneme. Each phoneme gets >= 1 frame. The per-phoneme
frame counts are the durations, so training needs no external aligner.
"""

from __future__ import annotations

import numpy as np


def maximum_path(log_prob: np.ndarray) -> np.ndarray:
    """Return a binary alignment A[T, N] that maximises the summed log-prob.

    Requires T >= N. Raises ValueError otherwise.
    """
    lp = np.asarray(log_prob, dtype=np.float64)
    t_len, n_len = lp.shape
    if t_len < n_len:
        raise ValueError(f"need at least one frame per phoneme (T={t_len} < N={n_len})")

    neg_inf = -np.inf
    q = np.full((t_len, n_len), neg_inf)
    came_from_prev = np.zeros((t_len, n_len), dtype=bool)  # True: came from (t-1, n-1)

    q[0, 0] = lp[0, 0]
    for t in range(1, t_len):
        stay = q[t - 1, 1:]
        advance = q[t - 1, :-1]
        best_is_advance = advance > stay
        q[t, 1:] = np.where(best_is_advance, advance, stay) + lp[t, 1:]
        came_from_prev[t, 1:] = best_is_advance
        q[t, 0] = q[t - 1, 0] + lp[t, 0]

    alignment = np.zeros((t_len, n_len), dtype=np.float32)
    n = n_len - 1
    for t in range(t_len - 1, -1, -1):
        alignment[t, n] = 1.0
        if t > 0 and n > 0 and came_from_prev[t, n]:
            n -= 1
    return alignment


def beta_binomial_prior(t_len: int, n_len: int, scaling: float = 1.0) -> np.ndarray:
    """Log prior [T, N] that favours a near-diagonal path (FastPitch / RAD-TTS).

    Row t is a beta-binomial over phonemes 0..N-1 with a = scaling * (t + 1)
    and b = scaling * (T - t), so early frames prefer early phonemes. Added to
    the MAS scores it keeps a fresh model from collapsing onto a few phonemes.
    """
    from scipy.special import betaln, gammaln

    k = np.arange(n_len)[None, :]
    t = np.arange(1, t_len + 1)[:, None]
    a = scaling * t
    b = scaling * (t_len + 1 - t)
    n = n_len - 1
    log_comb = gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)
    return log_comb + betaln(k + a, n - k + b) - betaln(a, b)


def durations_from_alignment(alignment: np.ndarray) -> np.ndarray:
    """Frames per phoneme, shape [N]."""
    return alignment.sum(axis=0).astype(np.int64)
