"""Regression tests for Radon center position and shift direction."""
import numpy as np
from vip_hci.preproc import cube_recenter_radon, frame_center_radon


def _gauss(n, fwhm, y, x, amp=1.0):
    yy, xx = np.mgrid[:n, :n]
    sig = fwhm / 2.3548
    return amp * np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / 2 / sig ** 2)


def _star(dy, dx, n=101):
    c = n // 2
    im = np.zeros((n, n))
    for a in np.deg2rad([45, 135, 225, 315]):
        for r in range(12, 40):
            im += _gauss(
                n, 3, c + dy + r * np.sin(a), c + dx + r * np.cos(a)
            )
    return im


KW = dict(
    satspots_cfg="x",
    hsize_ini=1.5,
    step_ini=0.25,
    imlib="ndimage-fourier",
    verbose=False,
)


def test_frame_center_radon_returns_star_position():
    cen = frame_center_radon(_star(0.6, -0.4), plot=False, nproc=2, **KW)
    np.testing.assert_allclose(cen, (50.6, 49.6), atol=0.1)


def test_cube_recenter_radon_centers_the_star():
    rec, sy, sx, _ = cube_recenter_radon(
        np.array([_star(0.6, -0.4)]), full_output=True, nproc=2, **KW
    )
    np.testing.assert_allclose((sy[0], sx[0]), (-0.6, 0.4), atol=0.1)
    err = np.abs(rec[0] - _star(0, 0))[20:80, 20:80].max()
    assert err < 0.1 * _star(0, 0).max()
