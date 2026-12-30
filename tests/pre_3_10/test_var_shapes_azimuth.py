"""Regression tests for negative start azimuths and mask_roi(mode='ind')."""
import numpy as np
from vip_hci.var import get_annulus_segments
from vip_hci.var.shapes import get_annular_wedge, mask_roi


def test_wedge_across_zero():
    im = np.ones((61, 61))
    ref = get_annular_wedge(im, 10, 5, wedge=(270, 450), mode="mask")
    res = get_annular_wedge(im, 10, 5, wedge=(-90, 90), mode="mask")
    np.testing.assert_array_equal(res, ref)


def test_negative_theta_init():
    im = np.ones((61, 61))
    ref = get_annulus_segments(im, 10, 5, mode="mask")[0]
    res = get_annulus_segments(im, 10, 5, 1, -30, mode="mask")[0]
    np.testing.assert_array_equal(res, ref)


def test_mask_roi_indices():
    im = np.ones((61, 61))
    mask = mask_roi(im, (40, 35), mode="bool")
    res = mask_roi(im, (40, 35), mode="ind")
    np.testing.assert_array_equal(res, np.where(mask))
