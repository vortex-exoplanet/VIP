"""Regression test for 4D throughput with nbranch > 1."""
import numpy as np
from vip_hci.metrics import throughput


def _gauss(n, fwhm, y, x, amp=1.0):
    yy, xx = np.mgrid[:n, :n]
    sig = fwhm / 2.3548
    return amp * np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / 2 / sig ** 2)


def test_4d_throughput_same_in_all_branches():
    cube = np.random.default_rng(0).normal(0, 1, (2, 8, 81, 81))
    psf = np.array([_gauss(21, 4, 10, 10)] * 2)

    def algo(cube, angle_list, verbose=False):
        return cube[:, 0].mean(axis=0)  # no PSF subtraction: throughput = 1

    thr = throughput(
        cube,
        np.zeros(8),
        psf,
        4.0,
        algo,
        nbranch=2,
        noise_sep=None,
        verbose=False,
    )[0]
    np.testing.assert_allclose(thr, 1, atol=0.05)
