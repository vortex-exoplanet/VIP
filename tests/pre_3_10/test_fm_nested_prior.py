"""Regression test for nested_negfc_sampling prior bounds below w."""
import numpy as np
from vip_hci.fm import nested_negfc_sampling
from vip_hci.fm import negfc_nested


def _gauss(n, fwhm, y, x, amp=1.0):
    yy, xx = np.mgrid[:n, :n]
    sig = fwhm / 2.3548
    return amp * np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / 2 / sig ** 2)


def _norm_gauss(n, fwhm):
    """Gaussian with a flux of 1 within a 1-FWHM diameter aperture."""
    from photutils.aperture import CircularAperture, aperture_photometry
    p = _gauss(n, fwhm, n // 2, n // 2)
    ap = CircularAperture((n // 2, n // 2), fwhm / 2)
    return p / aperture_photometry(p, ap)["aperture_sum"][0]


def _adi_cube(
    n_fr=16, n=61, r=18, theta=60, flux=300.0, rot=80, seed=0, noise=1.0
):
    rng = np.random.default_rng(seed)
    angs = np.linspace(0, rot, n_fr)
    peak = _norm_gauss(41, 4).max()
    cube = rng.normal(0, noise, (n_fr, n, n))
    for i, a in enumerate(angs):
        t = np.deg2rad(theta - a)
        cube[i] += _gauss(
            n, 4, n // 2 + r * np.sin(t), n // 2 + r * np.cos(t), flux * peak
        )
    return cube, angs


def test_prior_with_default_widths(monkeypatch):
    # flux smaller than the default half width of the prior (200)
    prior = {}
    monkeypatch.setattr(
        negfc_nested.nestle,
        "sample",
        lambda like, trans, **k: prior.update(f=trans),
    )
    cube, angs = _adi_cube(flux=100.0)
    nested_negfc_sampling(
        (18, 60, 100.0),
        cube,
        angs,
        _norm_gauss(21, 4),
        4,
        ncomp=1,
        verbose=False,
    )
    x = np.random.default_rng(0).uniform(0, 1, (200, 3))
    par = np.array([prior["f"](xi) for xi in x])
    assert np.isfinite(par).all()
    assert par[:, 2].min() >= 0 and par[:, 2].max() <= 300
