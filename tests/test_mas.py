import numpy as np
import pytest

from burmese_tts.mas import durations_from_alignment, maximum_path


def _is_valid_path(a: np.ndarray) -> bool:
    t, n = a.shape
    if a.sum() != t or not np.all(a.sum(axis=1) == 1):
        return False
    if a[0, 0] != 1 or a[-1, -1] != 1:
        return False
    cols = a.argmax(axis=1)
    steps = np.diff(cols)
    return bool(np.all((steps == 0) | (steps == 1)))


def test_recovers_planted_alignment():
    true_durs = [3, 1, 4, 2]
    t = sum(true_durs)
    lp = np.full((t, len(true_durs)), -10.0)
    start = 0
    for n, d in enumerate(true_durs):
        lp[start : start + d, n] = 0.0
        start += d
    a = maximum_path(lp)
    assert _is_valid_path(a)
    assert durations_from_alignment(a).tolist() == true_durs


def test_random_inputs_are_monotonic_and_cover_all_phonemes():
    rng = np.random.default_rng(3)
    for _ in range(20):
        n = int(rng.integers(1, 12))
        t = int(rng.integers(n, 60))
        a = maximum_path(rng.standard_normal((t, n)))
        assert _is_valid_path(a)
        assert (durations_from_alignment(a) >= 1).all()


def test_rejects_fewer_frames_than_phonemes():
    with pytest.raises(ValueError):
        maximum_path(np.zeros((2, 5)))


def test_beta_binomial_prior_follows_diagonal():
    import numpy as np

    from burmese_tts.mas import beta_binomial_prior, maximum_path

    prior = beta_binomial_prior(40, 10)
    assert prior.shape == (40, 10)
    assert prior[0].argmax() == 0 and prior[-1].argmax() == 9
    # with a flat likelihood, the prior alone gives near-even durations
    d = maximum_path(prior).sum(0)
    assert d.min() >= 2 and d.max() <= 7
