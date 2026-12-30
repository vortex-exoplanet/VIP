"""Regression test for mcmc_negfc_sampling default flux bounds (force_rPA)."""
import numpy as np
from vip_hci.fm import mcmc_negfc_sampling
from vip_hci.fm import negfc_mcmc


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


def test_default_flux_bounds(monkeypatch):
    seen = []

    class Sampler(negfc_mcmc.emcee.EnsembleSampler):
        def __init__(self, *args, **kwargs):
            seen.append(kwargs["args"][0])
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(negfc_mcmc.emcee, "EnsembleSampler", Sampler)
    cube, angs = _adi_cube()
    chain = mcmc_negfc_sampling(
        cube,
        angs,
        _norm_gauss(21, 4),
        (18, 60, 300.0),
        ncomp=1,
        force_rPA=True,
        nwalkers=6,
        niteration_min=2,
        niteration_limit=3,
        conv_test="gb",
    )
    assert seen[0] == [(0, 1500.0)]
    np.testing.assert_allclose(chain[:, 0, 0], 300, rtol=0.2)
