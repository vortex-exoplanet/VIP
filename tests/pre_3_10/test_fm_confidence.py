"""Regression tests for confidence interval edges and weighted fit."""
import numpy as np
import pytest
from vip_hci.fm import confidence


@pytest.mark.parametrize("npar", [1, 2])
def test_interval_edges(npar):
    # 100 samples in bins 1 to 5: 5, 15, 60, 15, 5
    x = np.repeat([0.5, 1.5, 2.5, 3.5, 4.5], [5, 15, 60, 15, 5]).astype(float)
    x[0], x[-1] = 0, 5
    lab = ["a", "b"][:npar]
    val, ci = confidence(
        np.array([x] * npar).T, cfd=80, bins=5, verbose=False, labels=lab
    )
    np.testing.assert_allclose(val["a"], 2.5)
    np.testing.assert_allclose(ci["a"], [-1.5, 1.5])


@pytest.mark.parametrize("npar", [1, 2])
def test_weighted_gaussian_fit(npar):
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(0, 1, 5000), rng.normal(10, 1, 5000)])
    w = np.repeat([1.0, 0.0], 5000)
    mu, sig = confidence(
        np.array([x] * npar).T,
        weights=w,
        gaussian_fit=True,
        bins=50,
        verbose=False,
        labels=["a", "b"][:npar],
    )
    np.testing.assert_allclose(mu, x[:5000].mean())
    np.testing.assert_allclose(sig, x[:5000].std())
