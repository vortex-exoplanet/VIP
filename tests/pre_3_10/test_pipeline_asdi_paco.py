"""
Tests for PACO ASDI and the shared PACO building blocks, on small synthetic
datasets (no download required).

"""
import numpy as np
import pytest

from vip_hci.fm import cube_inject_companions
from vip_hci.invprob.paco_asdi import PACOASDI
from vip_hci.invprob.paco_asdi import estimate_spectrum
from vip_hci.invprob.utils_paco import disk_offsets
from vip_hci.invprob.utils_paco import learn_background
from vip_hci.invprob.utils_paco import shrinkage_factor
from vip_hci.invprob.utils_paco import trajectory


def gaussian_psf(fwhm, size=21):
    yy, xx = np.indices((size, size)) - size // 2
    sd = fwhm / 2.355
    return np.exp(-(xx**2 + yy**2) / (2 * sd**2)) / (2 * np.pi * sd**2)


@pytest.fixture(scope="module")
def asdi_dataset():
    """White noise ASDI cube with one injected companion."""
    rng = np.random.default_rng(0)
    n_ch, n_fr, size, fwhm = 4, 16, 41, 3.0
    wl = np.linspace(1.0, 1.3, n_ch)
    angles = np.linspace(0, 60, n_fr)
    flux = np.linspace(20, 40, n_ch)
    psf = np.array([gaussian_psf(fwhm * w) for w in wl])
    cube = rng.normal(size=(n_ch, n_fr, size, size))
    rad, theta = 11, 30
    for ch in range(n_ch):
        cube[ch] = cube_inject_companions(cube[ch], psf[ch], angles,
                                          flevel=flux[ch], rad_dists=[rad],
                                          theta=theta, verbose=False)
    c = size // 2
    yx = (c + rad * np.sin(np.deg2rad(theta)),
          c + rad * np.cos(np.deg2rad(theta)))
    return dict(cube=cube, angles=angles, psf=psf, wl=wl, flux=flux,
                fwhm=fwhm, yx=np.array(yx))


def test_shrinkage_factor_matches_paper():
    rng = np.random.default_rng(1)
    S = np.cov(rng.normal(size=(30, 8)), rowvar=False)
    T = 30
    d2 = np.sum(np.diag(S)**2)
    expected = ((np.trace(S @ S) + np.trace(S)**2 - 2 * d2) /
                ((T + 1) * (np.trace(S @ S) - d2)))
    assert np.isclose(shrinkage_factor(S, T), np.clip(expected, 0, 1))


def test_learn_background_plain_paco():
    """robust=False reproduces Eqs. 7-12 of Flasseur et al. (2018)."""
    rng = np.random.default_rng(2)
    T, K = 40, len(disk_offsets(3))
    r = rng.normal(size=(T, K)) * np.linspace(1, 2, K)
    m, Cinv, sigma2, ok = learn_background(r[None, None], robust=False)
    m_ref = r.mean(0)
    S = (r - m_ref).T @ (r - m_ref) / T
    rho = shrinkage_factor(S, T)
    C = (1 - rho) * S + rho * np.diag(np.diag(S))
    assert ok[0] and np.allclose(sigma2, 1)
    assert np.allclose(m[0, 0], m_ref)
    assert np.allclose(Cinv[0], np.linalg.inv(C), rtol=1e-6)


def test_learn_background_robust_converges():
    """The float32, early-stopped fixed point of Alg. 1 of Flasseur et al.
    (2020) matches a tightly converged float64 reference."""
    rng = np.random.default_rng(3)
    P, L, T, K = 5, 2, 30, len(disk_offsets(2))
    scale = rng.uniform(0.5, 3.0, size=(P, L, T, 1))
    r = 100 + rng.normal(size=(P, L, T, K)) * scale
    r[0, 1, 4, 2] = np.nan   # an invalid patch
    out = learn_background(r.astype(np.float32), robust=True)
    ref = learn_background(r, robust=True, tol=1e-9, max_iter=500,
                           dtype=np.float64)
    assert np.all(out[3]) and np.isinf(out[2][0, 1, 4])
    assert np.allclose(out[0], ref[0], rtol=1e-5)
    assert np.allclose(out[1], ref[1], rtol=1e-2)
    fin = np.isfinite(ref[2])
    assert np.allclose(out[2][fin], ref[2][fin], rtol=1e-2)


def test_constant_pixels_are_missing(asdi_dataset):
    """A zeroed centre is treated as missing data, in every channel."""
    ds = asdi_dataset
    cube = ds["cube"].copy()
    yy, xx = np.indices(cube.shape[-2:]) - cube.shape[-1] // 2
    cube[..., np.hypot(yy, xx) < 4] = 0
    pa = PACOASDI(cube, ds["angles"], ds["psf"], fwhm=ds["fwhm"],
                  scale_list=ds["wl"].max() / ds["wl"])
    p = pa.pad
    inner = pa._padded[..., p:-p, p:-p]
    r = np.hypot(yy, xx)
    for ch, z in enumerate(pa.zooms):
        assert np.all(np.isnan(inner[ch][:, r < 4 * z]))
        assert np.all(np.isfinite(inner[ch][:, (r > 4 * z + 4) & (r < 12)]))
    snr, _ = pa.run(radius_robust=15, step_robust=5, radius_local=8,
                    step_local=3)
    far = np.hypot(*(np.indices(snr.shape) - ds["yx"][:, None, None])) > 8
    assert 0.6 < np.nanstd(snr[far]) < 1.4


def test_trajectory_matches_injection():
    """Source positions follow vip_hci.fm.cube_inject_companions."""
    size, angles = 41, np.linspace(0, 90, 6)
    psf = gaussian_psf(2.0)
    cube = cube_inject_companions(np.zeros((len(angles), size, size)), psf,
                                  angles, flevel=1, rad_dists=[12], theta=30,
                                  verbose=False)
    c = size // 2
    yx0 = (c + 12 * np.sin(np.deg2rad(30)), c + 12 * np.cos(np.deg2rad(30)))
    traj = trajectory(yx0, angles, [1.0], (c, c))[0]
    for frame, yx in zip(cube, traj):
        peak = np.unravel_index(np.argmax(frame), frame.shape)
        assert np.allclose(peak, np.rint(yx), atol=1)


def test_spectrum_unregularized_is_ml():
    rng = np.random.default_rng(3)
    L = 5
    x, v = rng.normal(size=L) + 5, rng.uniform(1, 2, L)
    sigma = np.eye(L) + 0.2
    alpha, cov, mu = estimate_spectrum(x, v, sigma, smooth=False)
    assert mu == 0
    assert np.allclose(alpha, np.sqrt(v) * x)
    assert np.allclose(cov, np.sqrt(np.outer(v, v)) * sigma)


def test_asdi_detection_and_characterization(asdi_dataset):
    ds = asdi_dataset
    pa = PACOASDI(ds["cube"], ds["angles"], ds["psf"], fwhm=ds["fwhm"],
                  scale_list=ds["wl"].max() / ds["wl"])
    snr, flux = pa.run(radius_robust=15, step_robust=5, radius_local=8,
                       step_local=3)
    assert snr.shape == ds["cube"].shape[-2:]

    # Detection at the injected position, calibrated S/N elsewhere
    det = pa.detect(threshold=5)
    assert len(det) >= 1 and np.allclose(det[0], ds["yx"], atol=1.5)
    far = np.hypot(*(np.indices(snr.shape) - ds["yx"][:, None, None])) > 8
    assert 0.6 < np.nanstd(snr[far]) < 1.4

    # Unbiased integrated flux and accurate astrometry
    src = pa.characterize([det[0]], smooth=False)[0]
    assert np.allclose(src.yx, ds["yx"], atol=0.3)
    assert abs(src.flux_int - ds["flux"].sum()) < 5 * src.flux_int_std
    assert np.all(np.isfinite(src.yx_std))


def test_adi_cube_is_single_channel(asdi_dataset):
    ds = asdi_dataset
    pa = PACOASDI(ds["cube"][-1], ds["angles"], ds["psf"][-1],
                  fwhm=ds["fwhm"], robust=False)
    snr, _ = pa.run(radius_robust=15, step_robust=5, radius_local=8,
                    step_local=3)
    assert pa.snr_spectral.shape == (1,) + snr.shape
    det = pa.detect(threshold=5)
    assert len(det) >= 1 and np.allclose(det[0], ds["yx"], atol=1.5)
