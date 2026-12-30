"""Regression tests for frame_rotate custom center with padding."""
import numpy as np
import pytest
from vip_hci.preproc import frame_rotate


def _gauss(n, fwhm, y, x, amp=1.0):
    yy, xx = np.mgrid[:n, :n]
    sig = fwhm / 2.3548
    return amp * np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / 2 / sig ** 2)


@pytest.mark.parametrize("imlib", ["opencv", "skimage"])
def test_custom_center_with_edge_blend(imlib):
    im = _gauss(61, 5, 33, 40)
    ref = frame_rotate(im, 30, imlib=imlib, cxy=(27, 28))
    res = frame_rotate(im, 30, imlib=imlib, cxy=(27, 28), edge_blend="interp")
    np.testing.assert_allclose(res[15:45, 15:50], ref[15:45, 15:50], atol=0.02)


def test_true_center_with_fft():
    im = _gauss(61, 5, 33, 40)
    np.testing.assert_allclose(
        frame_rotate(im, 30, cxy=(30, 30)), frame_rotate(im, 30)
    )
