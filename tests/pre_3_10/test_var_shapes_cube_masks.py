"""Regression tests for mask_circle and mask_ellipse on 3D/4D cubes."""
import numpy as np
import pytest
from vip_hci.var import mask_circle
from vip_hci.var.shapes import mask_ellipse


@pytest.mark.parametrize("mode", ["in", "out"])
def test_cube_masks_match_frame_masks(mode):
    fr = np.random.default_rng(0).normal(5, 1, (31, 31))
    circ = mask_circle(fr, 4, cy=8, cx=20, mode=mode)
    ell = mask_ellipse(fr, 10, 3, 20, mode=mode)
    for cube in (np.array([fr, fr]), np.array([[fr], [fr]])):
        got_c = mask_circle(cube, 4, cy=8, cx=20, mode=mode)
        got_e = mask_ellipse(cube, 10, 3, 20, mode=mode)
        np.testing.assert_array_equal(got_c.reshape(2, 31, 31)[1], circ)
        np.testing.assert_array_equal(got_e.reshape(2, 31, 31)[1], ell)
