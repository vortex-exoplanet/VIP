"""Regression test for throughput preserving the requested scaling."""
import numpy as np
from vip_hci.metrics import throughput
from vip_hci.psfsub import pca


def _gauss(n, fwhm, y, x, amp=1.0):
    yy, xx = np.mgrid[:n, :n]
    sig = fwhm / 2.3548
    return amp * np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / 2 / sig ** 2)


def test_throughput_uses_requested_scaling_with_companions():
    cube = np.random.default_rng(0).normal(0, 1, (12, 81, 81))
    seen = []

    def algo(cube, angle_list, verbose=False, scaling=None):
        seen.append(scaling)
        return pca(
            cube,
            angle_list,
            ncomp=2,
            scaling=scaling,
            imlib="opencv",
            verbose=False,
        )

    throughput(
        cube,
        np.linspace(0, 60, 12),
        _gauss(21, 4, 10, 10),
        4.0,
        algo,
        noise_sep=None,
        verbose=False,
        scaling="temp-standard",
    )
    # one run without scaling (noise level for the injected flux),
    # all others with it
    assert seen.count(None) == 1
    assert seen[-1] == "temp-standard"
