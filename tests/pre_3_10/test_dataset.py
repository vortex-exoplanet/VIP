"""
Tests for HCIDataset.
"""

__author__ = "Ralf Farkas"

import os
import sys

sys.path.append(".../tests")
from tests.helpers import aarc, np

from vip_hci.objects.dataset import Dataset


def test_saveable_dataset(tmp_path):
    """
    Test the HCIDataset.save() and .load() methods
    """
    # build HCIDataset
    cube = np.zeros((5, 10, 10))
    angles = np.linspace(1, 2, 5)
    fwhm = 4  # test non-numpy type saving/loading

    ds = Dataset(cube=cube, angles=angles, fwhm=fwhm)

    # save
    fn = tmp_path / 'test'
    ds.save(fn)

    # restore
    ds2 = Dataset.load(fn)

    # compare
    aarc(ds2.cube, cube)
    aarc(ds2.angles, angles)
    assert ds2.fwhm == fwhm


def test_saveable_dataset_full_roundtrip(tmp_path):
    """
    Round-trip of all saved attribute types (arrays, scalars, None, lists of
    tuples), with a file that must be loadable without pickle.
    """
    cube = np.random.rand(5, 10, 10)
    angles = np.linspace(1, 2, 5)
    ds = Dataset(cube=cube, angles=angles, fwhm=4.2, px_scale=0.0125)
    ds.injections_yx = [(1.5, 2.5), (3.0, 4.0)]

    fn = tmp_path / 'test_full'
    ds.save(fn)

    # the saved file must not contain any object (pickled) array
    with np.load(str(fn) + ".npz", allow_pickle=False) as data:
        for k in data.files:
            assert not data[k].dtype.hasobject

    ds2 = Dataset.load(fn)
    aarc(ds2.cube, cube)
    aarc(ds2.angles, angles)
    assert ds2.fwhm == 4.2 and isinstance(ds2.fwhm, float)
    assert ds2.px_scale == 0.0125
    assert ds2.psf is None and ds2.cuberef is None
    assert ds2.injections_yx == [(1.5, 2.5), (3.0, 4.0)]


def test_saveable_load_refuses_pickle(tmp_path):
    """
    Regression test for GitHub issue #744 (CWE-502): loading a crafted file
    containing a pickled object must not execute any code.
    """
    import pytest

    marker = tmp_path / "pwned.txt"

    class Gadget:
        def __reduce__(self):
            return (open, (str(marker), "w"))

    fn = tmp_path / "evil.npz"
    np.savez(fn, _vip_object=np.array([Gadget()], dtype=object))

    with pytest.raises(ValueError, match="allow_pickle"):
        Dataset.load(fn)
    assert not marker.exists()

    # pickled payload hidden in a regular attribute
    np.savez(fn, _vip_object=np.array("Dataset"),
             _vip_version=np.array("0"),
             cube=np.array([Gadget()], dtype=object))
    with pytest.raises(ValueError, match="allow_pickle"):
        Dataset.load(fn)
    assert not marker.exists()


def test_saveable_load_legacy_file(tmp_path):
    """
    Files written by VIP <= 2.1.2 (pickled None attributes) are refused by
    default, but can be loaded explicitly with allow_pickle=True.
    """
    import pytest

    cube = np.zeros((5, 10, 10))
    fn = tmp_path / "legacy.npz"
    np.savez_compressed(fn, _vip_version="2.1.2", _vip_object="Dataset",
                        cube=cube, fwhm=4, _item_fwhm=True,
                        psf=None, _item_psf=True)

    with pytest.raises(ValueError, match="allow_pickle"):
        Dataset.load(fn)

    ds = Dataset.load(fn, allow_pickle=True)
    aarc(ds.cube, cube)
    assert ds.fwhm == 4
    assert ds.psf is None
