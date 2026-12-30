"""Regression tests for contrast_curve companion spacing and inner_rad."""
import numpy as np
import pytest
from vip_hci.metrics import contrast_curve, throughput
from vip_hci.metrics import contrcurve as cc
from vip_hci.psfsub import median_sub


def _gauss(n, fwhm, y, x, amp=1.0):
    yy, xx = np.mgrid[:n, :n]
    sig = fwhm / 2.3548
    return amp * np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / 2 / sig ** 2)


def _data():
    rng = np.random.default_rng(0)
    return (
        rng.normal(0, 1, (12, 81, 81)),
        np.linspace(0, 60, 12),
        _gauss(21, 4, 10, 10),
    )


@pytest.mark.parametrize("func", ["contrast_curve", "throughput"])
def test_companions_separated_by_fc_rad_sep_fwhm(func, monkeypatch):
    cube, angs, psf = _data()
    patterns = []
    orig_inject = cc.cube_inject_companions

    def algo(cube, angle_list, verbose=False):
        patterns.append([])
        return median_sub(cube, angle_list, imlib="opencv", verbose=False)

    def spy(*args, **kwargs):
        patterns[-1].append(kwargs["rad_dists"][0])
        return orig_inject(*args, **kwargs)

    monkeypatch.setattr(cc, "cube_inject_companions", spy)
    if func == "contrast_curve":
        contrast_curve(
            cube, angs, psf, 4.0, 0.01, 1e4, algo, plot=False, verbose=False
        )
    else:
        throughput(cube, angs, psf, 4.0, algo, noise_sep=1, verbose=False)
    seps = np.concatenate([np.diff(p) for p in patterns if len(p) > 1])
    assert seps.min() >= 3 * 4 - 1e-6


def test_inner_rad_in_fwhm():
    cube, angs, psf = _data()
    res = contrast_curve(
        cube,
        angs,
        psf,
        4.0,
        0.01,
        1e4,
        median_sub,
        inner_rad=3,
        plot=False,
        verbose=False,
        imlib="opencv",
    )
    assert res["distance"][0] == 12
