"""
Tests for the ADI PACO classes (FastPACO, FullPACO) on small synthetic
datasets (no download required).

"""
import numpy as np
import pytest

from vip_hci.fm import cube_inject_companions
from vip_hci.invprob import paco as P
from vip_hci.invprob.utils_paco import trajectory


def gaussian_psf(fwhm, size=21):
    yy, xx = np.indices((size, size)) - size // 2
    sd = fwhm / 2.355
    return np.exp(-(xx**2 + yy**2) / (2 * sd**2)) / (2 * np.pi * sd**2)


FWHM = 3.0
ANGLES = np.linspace(0, 80, 30)


def make_cube(size=41, flux=0.0, rad=10, theta=40, seed=0):
    """White noise ADI cube with an optional injected companion, and the
    companion's (y, x) position."""
    rng = np.random.default_rng(seed)
    shape = (len(ANGLES),) + ((size, size) if np.isscalar(size) else size)
    cube = rng.normal(size=shape)
    if flux:
        cube = cube_inject_companions(cube, gaussian_psf(FWHM), ANGLES,
                                      flevel=flux, rad_dists=[rad],
                                      theta=theta, verbose=False)
    cy, cx = shape[1] // 2, shape[2] // 2
    yx = np.array((cy + rad * np.sin(np.deg2rad(theta)),
                   cx + rad * np.cos(np.deg2rad(theta))))
    return cube, yx


def make_paco(cls, cube, **kwargs):
    return cls(cube, ANGLES, gaussian_psf(FWHM), fwhm=FWHM, pixscale=1.0,
               **kwargs)


@pytest.mark.parametrize("cls", [P.FastPACO, P.FullPACO])
def test_white_noise_calibration(cls):
    """Under H0 the S/N is centred, with a standard deviation <~ 1 (the
    shrinkage makes PACO slightly conservative)."""
    cube, _ = make_cube(seed=3)
    snr, flux = make_paco(cls, cube).run(nproc=1)
    vals = snr[np.isfinite(snr)]
    assert vals.size > 0.5 * snr.size
    assert abs(np.mean(vals)) < 0.15
    assert 0.6 < np.std(vals) < 1.15


@pytest.mark.parametrize("cls", [P.FastPACO, P.FullPACO])
def test_detection_and_flux(cls):
    flux = 25.0
    cube, yx = make_cube(flux=flux)
    paco = make_paco(cls, cube)
    snr, _ = paco.run(nproc=1)
    xy = paco.pixel_threshold_detection(snr, threshold=5)
    assert len(xy) >= 1
    assert np.hypot(*(xy[0] - yx[::-1])) < 1.5   # (x, y) convention

    ests, stds, norm, src = paco.flux_estimate(xy[:1], eps=1e-3,
                                               full_output=True)
    assert norm == 1.0
    assert abs(ests[0] - flux) < 4 * stds[0]
    assert np.hypot(*(src[0].yx - yx)) < 0.5


def test_fast_matches_parallel_and_cpu_alias():
    cube, _ = make_cube(flux=25.0)
    snr1, _ = make_paco(P.FastPACO, cube).run(nproc=1)
    with pytest.warns(DeprecationWarning):
        snr2, _ = make_paco(P.FastPACO, cube).run(cpu=2)
    assert np.allclose(snr1, snr2, equal_nan=True)


def test_full_parallel_matches_serial():
    cube, _ = make_cube(size=31, rad=8)
    snr1, _ = make_paco(P.FullPACO, cube).run(nproc=1)
    snr2, _ = make_paco(P.FullPACO, cube).run(nproc=2)
    assert np.allclose(snr1, snr2, equal_nan=True)


@pytest.mark.parametrize("size", [40, 41, (36, 45)])
def test_frame_geometry(size):
    """Even, odd and non-square frames: the peak is at the companion."""
    cube, yx = make_cube(size=size, flux=30.0, rad=9)
    snr, _ = make_paco(P.FastPACO, cube).run()
    assert snr.shape == cube.shape[1:]
    peak = np.unravel_index(np.nanargmax(snr), snr.shape)
    assert np.hypot(*(np.array(peak) - yx)) < 1.5


def test_rescaling():
    cube, _ = make_cube(size=31, rad=8)
    paco = make_paco(P.FastPACO, cube, rescaling_factor=2)
    k = paco.patch_area_pixels
    snr, _ = paco.run()
    assert snr.shape == paco.cube.shape[1:] and snr.shape[0] in (62, 63)
    assert paco.pixscale == 0.5 and paco.fwhm == 2 * FWHM
    assert paco.patch_area_pixels > k
    # A second run does not rescale again
    assert paco.run()[0].shape == snr.shape


def test_legacy_functions():
    rng = np.random.default_rng(1)
    r = rng.normal(size=(20, 13))
    m = r.mean(0)
    assert np.allclose(P.sample_covariance(r, m, 20),
                       np.cov(r, rowvar=False, bias=True))
    m2, Cinv = P.compute_statistics_at_pixel(r)
    assert np.allclose(m2, m) and Cinv.shape == (13, 13)

    size = 41
    grid = np.meshgrid(np.arange(size), np.arange(size))
    xy = P.get_rotated_pixel_coords(*grid, (30, 25), ANGLES)
    ref = trajectory((30, 25), ANGLES, [1.0], (20, 20))[0]
    assert np.allclose(xy, ref[:, ::-1])

    cube, _ = make_cube()
    paco = make_paco(P.FastPACO, cube)
    patch = paco.get_patch((20, 20))
    assert patch.shape == (len(ANGLES), paco.patch_area_pixels)
    assert np.all(np.isnan(paco.get_patch((0, 0))))
