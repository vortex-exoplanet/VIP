"""Regression test for weights propagation in speckle_noise_uncertainty."""
import numpy as np
import pytest
from vip_hci.fm import cube_inject_companions, speckle_noise_uncertainty
from vip_hci.fm import negfc_speckle_noise as sn
from vip_hci.psfsub import pca_annulus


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


@pytest.mark.parametrize("ndim", [3, 4])
def test_companion_follows_the_weights(monkeypatch, ndim):
    empty, angs = _adi_cube(flux=0, n_fr=12, n=51)
    weights = np.linspace(0.5, 1.5, 12)
    psf, flux, par = _norm_gauss(21, 4), 300.0 * weights, (15.0, 60.0, 300.0)
    if ndim == 4:
        empty = np.array([empty] * 2)
        psf = np.array([psf] * 2)
        flux = np.array([flux] * 2)
        par = (15.0, 60.0, 300.0, 300.0)
    cube = cube_inject_companions(empty, psf, angs, flux, 15.0, theta=60)
    seen = []

    def inject(array, *args, **kwargs):
        seen.append((array, kwargs["flevel"]))
        return cube_inject_companions(array, *args, **kwargs)

    monkeypatch.setattr(sn, "cube_inject_companions", inject)
    monkeypatch.setattr(sn, "confidence", lambda *a, **k: (0, 0))
    speckle_noise_uncertainty(
        cube,
        par,
        np.arange(120, 420, 60.0),
        angs,
        pca_annulus,
        psf,
        4.0,
        1.5,
        algo_options=dict(ncomp=1, annulus_width=6),
        weights=weights,
        bins=2,
        verbose=False,
        simplex_options=dict(maxiter=2),
    )
    np.testing.assert_allclose(seen[0][0], empty, atol=1e-6)
    np.testing.assert_allclose(seen[0][1], flux)
