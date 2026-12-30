"""Regression tests for annular NEGFC cropping."""
import numpy as np
import pytest
from vip_hci.fm import negfc_fmerit as nf
from vip_hci.psfsub import pca, pca_annular, pca_annulus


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


@pytest.mark.parametrize("algo", [pca_annulus, pca_annular, pca])
def test_companion_removed_before_noise_estimate(algo):
    cube, angs = _adi_cube()
    empty, _ = _adi_cube(flux=0)
    psf = _norm_gauss(21, 4)
    args = (angs, 2, 8, 1.5, 4, 18, 60)
    _, sigma = nf.get_mu_and_sigma(
        cube, *args, f_guess=300.0, psfn=psf, algo=algo, delta_rot=0.5
    )
    _, ref = nf.get_mu_and_sigma(
        empty, *args, f_guess=1e-9, psfn=psf, algo=algo, delta_rot=0.5
    )
    np.testing.assert_allclose(sigma, ref, rtol=0.1)
