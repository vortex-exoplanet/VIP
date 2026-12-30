"""Regression test for mask_rdi forwarding in NEGFC get_values_optimize."""
import numpy as np
from vip_hci.fm import negfc_fmerit as nf
from vip_hci.psfsub import pca


def test_mask_rdi_reaches_pca(monkeypatch):
    seen = []

    def spy(**kwargs):
        seen.append(kwargs["mask_rdi"])
        return pca(**kwargs)

    monkeypatch.setattr(nf, "pca", spy)
    rng = np.random.default_rng(0)
    mask = np.ones((41, 41))
    mask[15:25, 15:25] = 0
    nf.get_values_optimize(
        rng.normal(0, 1, (8, 41, 41)),
        np.arange(8.0),
        1,
        6,
        1,
        4,
        10,
        60,
        cube_ref=rng.normal(0, 1, (8, 41, 41)),
        algo=spy,
        algo_options={"mask_rdi": mask},
    )
    assert seen[0] is mask
