"""Regression test for sample standard deviation in noise_per_annulus."""
import numpy as np
from vip_hci.metrics import noise_per_annulus


def test_noise_is_unbiased_at_small_separation():
    rng = np.random.default_rng(1)
    var_in, var_out = [], []
    for _ in range(300):
        noise, _, _ = noise_per_annulus(rng.normal(0, 1, (61, 61)), 1, 4.0)
        var_in.append(noise[0] ** 2)
        var_out.append(noise[16] ** 2)
    # 6 apertures at 1 FWHM vs 31 at 5 FWHM: same expected variance
    np.testing.assert_allclose(np.mean(var_in) / np.mean(var_out), 1, atol=0.1)
