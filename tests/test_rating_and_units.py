"""Unit conversion and rating-curve fitting on synthetic data."""
import numpy as np
import pytest

from tambogrande_flood.config import mmd_to_m3s
from tambogrande_flood.rating import fit_rating, metrics, rating_q


def test_mm_per_day_to_m3s():
    # 1 mm/day over 86.4 km2 = 86.4e3 m3 per 86400 s = 1 m3/s
    assert mmd_to_m3s(1.0, 86.4) == pytest.approx(1.0)
    assert mmd_to_m3s(15.87, 6641.4) == pytest.approx(15.87 * 6641.4 / 86.4)
    assert np.allclose(mmd_to_m3s(np.array([0.0, 2.0]), 43.2), [0.0, 1.0])


def test_rating_fit_recovers_synthetic_parameters():
    rng = np.random.default_rng(1)
    a, b, h0 = 55.0, 1.7, 1.2
    h = rng.uniform(1.6, 7.0, 200)
    q = rating_q(h, a, b, h0)
    for power in (0.0, 1.0):
        fit = fit_rating(h, q, weight_power=power)
        assert fit["h0"] == pytest.approx(h0, abs=0.02)
        assert fit["b"] == pytest.approx(b, abs=0.02)
        assert fit["a"] == pytest.approx(a, rel=0.03)
    noisy = q * rng.lognormal(0, 0.05, q.size)
    fit = fit_rating(h, noisy)
    assert metrics(noisy, rating_q(h, fit["a"], fit["b"], fit["h0"]))["r2"] > 0.98


def test_rating_q_undefined_below_h0():
    assert np.isnan(rating_q(1.0, 10.0, 2.0, 1.2))
