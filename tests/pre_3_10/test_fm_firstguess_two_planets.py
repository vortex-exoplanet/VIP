"""Regression test for multi-planet mu_sigma and printed (X, Y)."""
import numpy as np
from vip_hci.fm import firstguess
from vip_hci.fm import negfc_simplex as ns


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


def test_noise_estimated_at_the_radius_of_each_planet(monkeypatch, capsys):
    radii = []
    orig = ns.get_mu_and_sigma
    monkeypatch.setattr(
        ns,
        "get_mu_and_sigma",
        lambda *a, **k: (radii.append(a[6]), orig(*a, **k))[1],
    )
    cube, angs = _adi_cube()
    firstguess(
        cube,
        angs,
        _norm_gauss(21, 4),
        [(39, 46), (20, 30)],
        ncomp=2,
        fwhm=4,
        annulus_width=6,
        mu_sigma=True,
        simplex=False,
        f_range=np.array([100.0, 300.0]),
        imlib="vip-fft",
        interpolation="lanczos4",
    )
    np.testing.assert_allclose(radii, [np.hypot(9, 16), 10])
    assert "(X,Y)=(20.00, 30.00)" in capsys.readouterr().out
