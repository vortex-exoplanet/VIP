"""Regression tests for FFT rotation at odd multiples of 45 degrees."""
import numpy as np
import pytest
from vip_hci.preproc import frame_rotate


def _gauss(n, fwhm, y, x, amp=1.0):
    yy, xx = np.mgrid[:n, :n]
    sig = fwhm / 2.3548
    return amp * np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / 2 / sig ** 2)


@pytest.mark.parametrize("n", [60, 61])
@pytest.mark.parametrize(
    "angle", [-225, -135, -45, 45, 135, 225, 315, 200.3]
)
def test_vip_fft_rotation_matches_analytic(n, angle):
    c, r, t0 = n // 2, 15.0, np.deg2rad(20)
    t = t0 - np.deg2rad(angle)
    im = _gauss(n, 5, c + r * np.sin(t0), c + r * np.cos(t0))
    ref = _gauss(n, 5, c + r * np.sin(t), c + r * np.cos(t))
    np.testing.assert_allclose(frame_rotate(im, angle), ref, atol=1e-3)
