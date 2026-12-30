"""Regression test for Student-t correction using wedge width."""
import numpy as np
from scipy import stats
from vip_hci.metrics import contrast_curve
from vip_hci.psfsub import median_sub


def _gauss(n, fwhm, y, x, amp=1.0):
    yy, xx = np.mgrid[:n, :n]
    sig = fwhm / 2.3548
    return amp * np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / 2 / sig ** 2)


def test_student_correction_counts_elements_in_wedge():
    cube = np.random.default_rng(0).normal(0, 1, (12, 81, 81))
    res = contrast_curve(
        cube,
        np.linspace(0, 60, 12),
        _gauss(21, 4, 10, 10),
        4.0,
        0.01,
        1e4,
        median_sub,
        wedge=(-45, 45),
        plot=False,
        verbose=False,
        imlib="opencv",
    )
    n = np.floor(res["distance"][20] / 4 * np.pi / 2)
    ref = stats.t.ppf(stats.norm.cdf(5), n - 1) * np.sqrt(1 + 1 / n)
    np.testing.assert_allclose(res["sigma corr"][20], ref)
