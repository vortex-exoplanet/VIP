"""Regression tests for transmission handling in contrast_curve."""
import numpy as np
from vip_hci.metrics import contrast_curve
from vip_hci.psfsub import median_sub


def _gauss(n, fwhm, y, x, amp=1.0):
    yy, xx = np.mgrid[:n, :n]
    sig = fwhm / 2.3548
    return amp * np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / 2 / sig ** 2)


def _run(cube, psf, algo, **kwargs):
    return contrast_curve(
        cube,
        np.linspace(0, 60, cube.shape[-3]),
        psf,
        4.0,
        0.01,
        1e4,
        algo,
        plot=False,
        verbose=False,
        **kwargs,
    )["throughput"]


def test_transmission_without_interpolation():
    cube = np.random.default_rng(0).normal(0, 1, (8, 81, 81))
    psf = _gauss(21, 4, 10, 10)
    trans = np.array([[0, 200.0], [0.5, 0.5]])
    kw = dict(noise_sep=None, interp_order=None, imlib="opencv")
    res = _run(cube, psf, median_sub, transmission=trans, **kw)
    ref = 0.5 * _run(cube, psf, median_sub, **kw)
    np.testing.assert_allclose(res, ref)


def test_transmission_per_channel_covering_the_field():
    cube = np.random.default_rng(0).normal(0, 1, (2, 8, 81, 81))
    psf = np.array([_gauss(21, 4, 10, 10)] * 2)

    def algo(cube, angle_list, verbose=False):
        return cube[:, 0].mean(axis=0)

    trans = np.array([[0, 200.0], [0.4, 0.4], [0.6, 0.6]])
    res = _run(cube, psf, algo, transmission=trans)
    ref = 0.5 * _run(cube, psf, algo)
    np.testing.assert_allclose(res, ref)
