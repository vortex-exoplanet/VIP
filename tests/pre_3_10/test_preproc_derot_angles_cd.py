"""Regression tests for compute_derot_angles_cd wrap-around and skew."""
import numpy as np
import pytest
from astropy.io import fits
from vip_hci.preproc import compute_derot_angles_cd


@pytest.mark.parametrize("theta", [-170, -50, 0, 10, 50, 170])
def test_angles_from_cd_matrix(tmp_path, theta):
    t = np.deg2rad(theta)
    head = fits.Header()
    head["CD1_1"], head["CD1_2"] = -np.cos(t), -np.sin(t)
    head["CD2_1"], head["CD2_2"] = -np.sin(t), np.cos(t)
    fits.writeto(tmp_path / "im000.fits", np.zeros((5, 5)), head)
    rot = compute_derot_angles_cd("im", inpath=str(tmp_path) + "/")
    np.testing.assert_allclose(rot, np.mod(-theta, 360), atol=1e-6)


def test_skew(tmp_path):
    head = fits.Header()
    t, t2 = np.deg2rad(20), np.deg2rad(25)
    head["CD1_1"], head["CD1_2"] = -np.cos(t), -np.sin(t)
    head["CD2_1"], head["CD2_2"] = -np.sin(t2), np.cos(t2)
    fits.writeto(tmp_path / "im000.fits", np.zeros((5, 5)), head)
    with pytest.raises(ValueError):
        compute_derot_angles_cd("im", inpath=str(tmp_path) + "/")
    rot, rot2 = compute_derot_angles_cd(
        "im", inpath=str(tmp_path) + "/", skew=True
    )
    np.testing.assert_allclose((rot[0], rot2[0]), (340, 335), atol=1e-6)
