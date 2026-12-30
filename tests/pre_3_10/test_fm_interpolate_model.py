"""Regression tests for find_nearest and interpolate_model."""
import numpy as np
import pytest
from vip_hci.fm import find_nearest
from vip_hci.fm.negfd_interp import interpolate_model


def test_find_nearest_single_candidate():
    assert find_nearest([1.0, 2.0, 3.0], 2.5, constraint="ceil") == 2
    res = find_nearest(
        [1.0, 2.0, 3.0], 1.5, constraint="floor", output="value"
    )
    assert res == 1
    with pytest.raises(ValueError, match="No indices match"):
        find_nearest([1.0, 2.0, 3.0], 5, constraint="ceil")


@pytest.mark.parametrize("order", [-1, 1])
@pytest.mark.parametrize("val", [1.0, 1.5, 2.0, 2.7, 3.5, 4.0])
def test_interpolate_model(val, order):
    grid = [np.array([1.0, 2.0, 3.0, 4.0]), np.array([10.0, 20.0])]
    models = np.array(
        [[np.full((3, 3), a * b) for b in grid[1]] for a in grid[0]]
    )
    res = interpolate_model((val, 10.0), grid, models, interp_order=order)
    if order == 1:
        ref = val * 10
    else:
        lo = min(int(val), 3)
        ref = 10 * (lo + np.log(val / lo) / np.log((lo + 1) / lo))
    np.testing.assert_allclose(res, ref)
