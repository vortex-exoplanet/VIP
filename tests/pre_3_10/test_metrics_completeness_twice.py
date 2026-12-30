"""Regression test for repeated completeness_curve calls."""
import numpy as np
from vip_hci.metrics import completeness_curve
from vip_hci.psfsub import median_sub


def _gauss(n, fwhm, y, x, amp=1.0):
    yy, xx = np.mgrid[:n, :n]
    sig = fwhm / 2.3548
    return amp * np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / 2 / sig ** 2)


def test_two_successive_calls():
    cube = np.random.default_rng(0).normal(0, 1, (10, 61, 61))
    kw = dict(
        an_dist=[14],
        ini_contrast=[12.0],
        n_fc=5,
        completeness=0.8,
        plot=False,
        verbose=False,
    )
    angs = np.linspace(0, 90, 10)
    psf = _gauss(21, 4, 10, 10)
    res = [
        completeness_curve(cube, angs, psf, 4.0, median_sub, **kw)[1]
        for _ in range(2)
    ]
    np.testing.assert_allclose(res[0], res[1])
