"""
Implementation of the PACO ASDI algorithm for VIP, based on [FLA20]_.

PACO ASDI extends PACO [FLA18]_ to angular and spectral differential imaging
(4D cubes). Its four steps (Fig. 1 of [FLA20]_) map onto ``PACOASDI``:

1. Local background model with spatial covariances and patch-specific
   scaling factors, learned jointly from all channels (Alg. 1-2):
   ``compute_statistics``.
2. Single-channel detection maps S/N_l (Eqs. 6-11): ``compute_detection_maps``.
3. Combination of the channels with locally learned spectral correlations
   and a prior spectrum: wGLRT and wwS/N (Eqs. 16-20, App. D):
   ``estimate_spectral_covariance`` and ``combine``.
4. Characterization of detected sources: unbiased background re-estimation,
   sub-pixel astrometry, regularized spectrum with SURE (Sect. 4):
   ``characterize``.

``run`` chains steps 1-3. A 3D ADI cube is processed as a single channel,
which is how ``vip_hci.invprob.paco`` implements ADI PACO.

Memory use is bounded by ``PACOASDI.memory_budget``: the per-pixel
statistics are never stored for the whole field, only the terms of the fast
algorithm (float32) and, for the exact computations, the statistics of the
pixels in use.

Notation follows Table 1 of [FLA20]_. Shared building blocks live in
``vip_hci.invprob.utils_paco``.

Deviations from [FLA18]_ and [FLA20]_
-------------------------------------
- Pixels constant over all frames (e.g. a zeroed centre) are treated as
  missing data, like NaNs.
- The fixed point of Alg. 1 (scaling factors) starts from the non-robust
  model and stops on an estimate of the remaining error; its products are
  computed in float32.
- The default learning areas of the spectral covariances grow with the
  number of channels (at least 2 L FWHM^2 pixels instead of 300), and the
  masking threshold of their second step is applied in units of the robust
  standard deviation of the first-step map.
- In the characterization, the background mean is profiled out of the
  likelihood instead of being alternated on (its fixed point), the spectral
  covariance is learned once per source from exact, profiled S/N values
  rather than at each iteration, and the alternation is accelerated (secant
  steps, coarse position search at the first iteration only).
- The default Cramer-Rao bounds on the position include the
  self-subtraction and the spectral correlations; Eq. 25 is available as an
  option. All bounds are lower bounds: in simulations the actual errors are
  ~1.3-2 times larger, mostly due to the learned scaling factors.

.. [FLA20]
   | Flasseur et al. 2020
   | **PACO ASDI: an algorithm for exoplanet detection and characterization in
     direct imaging with integral field spectrographs**
   | *Astronomy & Astrophysics, Volume 637, p. 9*
   | `https://ui.adsabs.harvard.edu/abs/2020A%26A...637A...9F/abstract
     <https://ui.adsabs.harvard.edu/abs/2020A%26A...637A...9F/abstract>`_

"""

__author__ = "Evert Nasedkin"
__all__ = ["PACOASDI",
           "SourceEstimate",
           "local_spectral_covariances",
           "combine_spectral_snr",
           "estimate_spectrum"]

from dataclasses import dataclass
from typing import Dict
from typing import List
from typing import Optional
from typing import Sequence
from typing import Tuple
from typing import Union

import numpy as np
from scipy import ndimage
from scipy.optimize import minimize_scalar

from multiprocessing import cpu_count

from ..config.utils_conf import iterable
from ..config.utils_conf import pool_map
from ..preproc.rescaling import frame_rescaling
from ..var.coords import frame_center
from .utils_paco import PSFSampler
from .utils_paco import bilinear_weights
from .utils_paco import disk_offsets
from .utils_paco import extract_patches
from .utils_paco import find_local_maxima
from .utils_paco import frame_positions
from .utils_paco import learn_background
from .utils_paco import sample_map
from .utils_paco import trajectory
from .utils_paco import trajectory_jacobian

# Read by forked worker processes, so the data is not pickled for each task.
_SHARED: Dict = {}


def _precompute_worker(start: int, stop: int):
    return _SHARED["model"]._precompute(start, stop)


def _exact_worker(flat: np.ndarray):
    return _SHARED["model"]._exact_values(flat)


def _characterize_worker(task: Tuple):
    return _SHARED["model"]._characterize_one(*task)


def _nproc(nproc: Optional[int]) -> int:
    """Number of processes; None means half of the available CPUs."""
    return max(1, cpu_count() // 2) if nproc is None else max(1, int(nproc))


def _run_shared(model, nproc: int, worker, tasks: List, *args) -> List:
    """pool_map over ``tasks`` with ``model`` shared through fork."""
    _SHARED["model"] = model
    try:
        return pool_map(nproc, worker, iterable(tasks), *args, verbose=False)
    finally:
        _SHARED.clear()


@dataclass
class SourceEstimate:
    """
    Characterization of a point source by ``PACOASDI.characterize``.

    Attributes
    ----------
    yx : numpy.ndarray
        (y, x) sub-pixel position in the derotated frame.
    yx_std : numpy.ndarray
        Cramer-Rao standard deviations on (y, x) (NaN if not computed).
    snr : float
        wwS/N at ``yx``, using the estimated spectrum as prior.
    flux_int : float
        Spectrally integrated flux (sum of the spectrum), in PSF units.
    flux_int_std : float
        Standard deviation on ``flux_int``.
    spectrum : numpy.ndarray
        (L,) estimated flux per channel (regularized if ``smooth=True``).
    spectrum_cov : numpy.ndarray
        (L, L) covariance of ``spectrum`` (Eq. 29 if not regularized).
    spectrum_ml : numpy.ndarray
        (L,) unregularized maximum likelihood fluxes (Eq. 28).
    spectrum_ml_cov : numpy.ndarray
        (L, L) covariance of ``spectrum_ml`` (Eq. 29).
    mu : float
        Smoothing weight selected by SURE (0 without regularization).
    kappa : numpy.ndarray
        (L,) fraction of the source flux absorbed by the background mean
        (self-subtraction); accounted for in the fluxes and uncertainties.
    n_iter : int
        Number of alternating iterations performed.
    """
    yx: np.ndarray
    yx_std: np.ndarray
    snr: float
    flux_int: float
    flux_int_std: float
    spectrum: np.ndarray
    spectrum_cov: np.ndarray
    spectrum_ml: np.ndarray
    spectrum_ml_cov: np.ndarray
    mu: float
    kappa: np.ndarray
    n_iter: int

    @classmethod
    def invalid(cls, yx: np.ndarray, L: int, n_iter: int) -> "SourceEstimate":
        """Estimate for a position without usable data."""
        nan, nan2 = np.full(L, np.nan), np.full((L, L), np.nan)
        return cls(yx=yx, yx_std=np.full(2, np.nan), snr=np.nan,
                   flux_int=np.nan, flux_int_std=np.nan, spectrum=nan,
                   spectrum_cov=nan2, spectrum_ml=nan, spectrum_ml_cov=nan2,
                   mu=np.nan, kappa=nan, n_iter=n_iter)


class _StatsCache:
    """
    Background statistics (m, C^-1, sigma^2) of the pixels visited so far,
    for one source model, learned on demand. Rows are found through a dense
    pixel index; the storage grows geometrically.
    """

    def __init__(self, model: "PACOASDI", source=None) -> None:
        self.model, self.source = model, source
        L, T, K = model.n_channels, model.n_frames, model.n_pix_patch
        self.index = np.full(model.ny * model.nx, -1, dtype=np.intp)
        self.m = np.empty((0, L, K))
        self.Cinv = np.empty((0, K, K))
        self.s2 = np.empty((0, L, T))
        self.size = 0

    def rows(self, pixels: np.ndarray) -> np.ndarray:
        """Rows of the (..., 2) in-frame ``pixels``, learning missing ones."""
        flat = pixels[..., 0] * self.model.nx + pixels[..., 1]
        rows = self.index[flat]
        if np.any(rows < 0):
            self._learn(np.unique(flat[rows < 0]))
            rows = self.index[flat]
        return rows

    def _learn(self, flat: np.ndarray) -> None:
        model = self.model
        need = self.size + len(flat)
        if need > len(self.m):
            cap = max(need, 2 * len(self.m))
            for name in ("m", "Cinv", "s2"):
                old = getattr(self, name)
                new = np.empty((cap,) + old.shape[1:])
                new[:self.size] = old[:self.size]
                setattr(self, name, new)
        for i in range(0, len(flat), model._stats_batch):
            f = flat[i:i + model._stats_batch]
            pix = np.column_stack(np.unravel_index(f, (model.ny, model.nx)))
            m, Cinv, s2, ok = model.pixel_statistics(pix, self.source,
                                                     raw_mean=True)
            sl = slice(self.size, self.size + len(f))
            self.m[sl], self.Cinv[sl] = m, Cinv
            self.s2[sl] = np.where(ok[:, None, None], s2, np.inf)
            self.index[f] = np.arange(sl.start, sl.stop)
            self.size = sl.stop


class PACOASDI:
    """
    PACO ASDI [FLA20]_: detection and characterization of point sources in
    ASDI (or ADI) data, based on local learning of patch covariances.

    Parameters
    ----------
    cube : numpy.ndarray
        4D ASDI cube (n_channels, n_frames, y, x), or 3D ADI cube
        (n_frames, y, x). Frames must be centred on the star, with the
        pre-processing already applied. NaNs mark missing data. float32
        cubes are kept in float32.
    angles : numpy.ndarray
        Derotation angles of the frames, in degrees (VIP convention).
    psf : numpy.ndarray
        Off-axis PSF per channel (n_channels, y, x), or one 2D PSF for all
        channels. Must be centred. Fluxes are returned in units of this PSF:
        if it is the unsaturated star (scaled with ``dit_psf``, ``dit_science``
        and ``nd_transmission``), fluxes are contrasts.
    fwhm : float
        FWHM of the PSF in pixels, at the reference (shortest) wavelength.
    scale_list : numpy.ndarray, optional
        Spectral scaling factors aligning the speckles, as used by the other
        VIP ASDI routines (e.g. ``wavelengths.max() / wavelengths``). Only
        ratios matter: channels are shrunk onto the shortest wavelength, so
        the full field of view is kept. Required for 4D cubes.
    patch_radius : float, optional
        Radius of the patches in pixels. Defaults to ``floor(fwhm)``, so that
        patches span ~2 FWHM, as recommended in [FLA18]_ (K = 49 pixels for a
        4.5 px FWHM).
    dit_psf, dit_science : float, optional
        Integration times of the PSF and science frames. The PSF is scaled by
        ``dit_science / dit_psf / nd_transmission``.
    nd_transmission : float or numpy.ndarray, optional
        Transmission of the neutral density used for the PSF (per channel if
        an array).
    robust : bool, optional
        If True (default), estimate patch-specific scaling factors (Alg. 1 of
        [FLA20]_). If False, use the plain PACO statistics of [FLA18]_.
    aligned : bool, optional
        Set to True if ``cube`` and ``psf`` are already speckle-aligned (on
        the shortest wavelength, NaN outside the measured area).
    subpixel_psf : bool, optional
        In the exact computations (``characterize``, exact maps), shift the
        PSF model to the sub-pixel source position in each frame. If False,
        the PSF is centred on the nearest pixel, as in the fast maps.
    imlib, interpolation : str, optional
        Library and interpolation for the spectral rescaling. See
        ``vip_hci.preproc.frame_rescaling``.
    nproc : int or None, optional
        Number of processes for the spectral rescaling. If None, half of the
        available CPUs.
    verbose : bool, optional
        Print progress information.

    Attributes
    ----------
    memory_budget : int
        Approximate working memory, in bytes, of the batched computations
        (per process). Larger values trade memory for speed.
    """

    memory_budget = 64 * 2**20

    def __init__(self,
                 cube: np.ndarray,
                 angles: np.ndarray,
                 psf: np.ndarray,
                 fwhm: float,
                 scale_list: Optional[np.ndarray] = None,
                 patch_radius: Optional[float] = None,
                 dit_psf: float = 1.0,
                 dit_science: float = 1.0,
                 nd_transmission=1.0,
                 robust: bool = True,
                 aligned: bool = False,
                 subpixel_psf: bool = True,
                 imlib: str = "vip-fft",
                 interpolation: str = "lanczos4",
                 nproc: Optional[int] = 1,
                 verbose: bool = False) -> None:

        cube = np.asarray(cube)
        if not np.issubdtype(cube.dtype, np.floating):
            cube = cube.astype(float)
        if cube.ndim == 3:
            cube = cube[None]
        if cube.ndim != 4:
            raise ValueError("`cube` must be a 3D (ADI) or 4D (ASDI) array.")
        self.n_channels, self.n_frames, self.ny, self.nx = cube.shape
        self.angles = np.asarray(angles, dtype=float).ravel()
        if self.angles.size != self.n_frames:
            raise ValueError("`angles` must have one entry per frame.")

        if scale_list is None:
            if self.n_channels > 1:
                raise ValueError("`scale_list` is required for 4D cubes.")
            scale_list = np.ones(1)
        scale_list = np.asarray(scale_list, dtype=float).ravel()
        if scale_list.size != self.n_channels:
            raise ValueError("`scale_list` must have one entry per channel.")
        # Shrink every channel onto the shortest wavelength: zoom <= 1
        self.zooms = scale_list / scale_list.max()

        psf = np.asarray(psf, dtype=float)
        if psf.ndim == 2:
            psf = np.repeat(psf[None], self.n_channels, axis=0)
        if psf.shape[0] != self.n_channels:
            raise ValueError("`psf` must be 2D or have one frame per channel.")
        nd = np.broadcast_to(np.asarray(nd_transmission, dtype=float),
                             (self.n_channels,))
        psf = psf * (dit_science / dit_psf / nd)[:, None, None]

        self.center = np.array(frame_center(cube[0, 0]), dtype=float)
        self.fwhm = fwhm
        self.patch_radius = (np.floor(fwhm) if patch_radius is None
                             else patch_radius)
        self.offsets = disk_offsets(self.patch_radius)
        self.n_pix_patch = len(self.offsets)
        self.pad = int(np.max(np.abs(self.offsets)))
        self.robust = robust
        self.subpixel_psf = subpixel_psf
        self.verbose = verbose

        if not aligned:
            psf = self._align_psf(psf, imlib, interpolation)
        self._padded = self._pad(cube, aligned, imlib, interpolation,
                                 _nproc(nproc))
        self.psf = PSFSampler(psf, self.offsets)
        self._bg_cache = None

        # Detection stage products
        self._a_maps = None
        self._b_maps = None
        self.snr_spectral = None
        self.flux_spectral = None
        self.var_spectral = None
        self._sigma_tiles = None
        self._sigma_step = None
        self.snr = None
        self.flux = None
        self.std = None
        self.wglrt = None
        self.glrt_plus = None

        if verbose:
            print("---------------------- ")
            print("Summary of PACO ASDI setup:")
            print(f"Cube shape (L, T, y, x) = {cube.shape}")
            print(f"Patch radius = {self.patch_radius} px, "
                  f"K = {self.n_pix_patch} pixels")
            print(f"Zoom factors: {np.round(self.zooms, 4)}")
            print(f"Robust scaling factors: {self.robust}")
            print("---------------------- ")

    # ------------------------------------------------------------- setup ---
    @property
    def _stats_batch(self) -> int:
        """Pixels per call of ``learn_background`` within the budget."""
        L, T, K = self.n_channels, self.n_frames, self.n_pix_patch
        # float32 residual arrays (utils_paco.learn_background), float64 K x K
        per_pixel = 4 * 6 * L * T * K + 8 * 6 * K * K
        return int(max(1, self.memory_budget // per_pixel))

    def _pad(self, cube: np.ndarray, aligned: bool, imlib: str,
             interpolation: str, nproc: int) -> np.ndarray:
        """
        NaN-padded copy of the cube, with each channel shrunk onto the
        shortest wavelength (Sect. 2) unless ``aligned``. The aligned frames
        are written in place, so a single copy of the data is made.
        """
        p = self.pad
        padded = np.full(cube.shape[:2] + (self.ny + 2 * p, self.nx + 2 * p),
                         np.nan, dtype=cube.dtype)
        inner = padded[..., p:p + self.ny, p:p + self.nx]
        yy, xx = np.indices((self.ny, self.nx), dtype=float)
        for ch, z in enumerate(self.zooms):
            # Pixels constant over all frames (e.g. a zeroed or masked
            # centre) carry no data: as zeros, they would bias the
            # statistics of every patch overlapping them
            const = np.all(cube[ch] == cube[ch][:1], axis=0)
            if aligned or z == 1:
                inner[ch] = cube[ch]
                inner[ch][:, const] = np.nan
                continue
            res = pool_map(nproc, frame_rescaling,
                           iterable([np.array(f, dtype=float)
                                     for f in cube[ch]]),
                           None, z, imlib, interpolation, verbose=False)
            for t, frame in enumerate(res):
                inner[ch, t] = frame
            # Pixels whose source lies outside the detector carry no data
            sy = (yy - self.center[0]) / z + self.center[0]
            sx = (xx - self.center[1]) / z + self.center[1]
            missing = ((sy < 1) | (sy > self.ny - 2) |
                       (sx < 1) | (sx > self.nx - 2))
            if const.any():
                # Constant pixels, mapped through the zoom and dilated by
                # the reach of the interpolation kernel
                src = ndimage.map_coordinates(const.astype(float), [sy, sx],
                                              order=1, cval=0.0) > 0
                missing |= ndimage.binary_dilation(src, iterations=2)
            inner[ch][:, missing] = np.nan
        return padded

    def _align_psf(self, psf: np.ndarray, imlib: str,
                   interpolation: str) -> np.ndarray:
        out = psf.copy()
        for ch, z in enumerate(self.zooms):
            if z != 1:
                out[ch] = frame_rescaling(psf[ch].copy(), None, z, imlib,
                                          interpolation)
        return out

    def _pixels(self, start: int, stop: int) -> np.ndarray:
        """(y, x) of the pixels with flat indices in [start, stop)."""
        return np.column_stack(np.unravel_index(np.arange(start, stop),
                                                (self.ny, self.nx)))

    # ------------------------------------------------ step 1: statistics ---
    def pixel_statistics(self, pixels: np.ndarray,
                         source: Optional[Tuple[np.ndarray, np.ndarray]] = None,
                         raw_mean: bool = False
                         ) -> Tuple[np.ndarray, ...]:
        """
        Background statistics at a set of pixels (Alg. 1 of [FLA20]_).

        Parameters
        ----------
        pixels : numpy.ndarray
            (P, 2) integer (y, x) pixel positions.
        source : tuple, optional
            (yx0, fluxes): sky position and (L,) fluxes of a source whose
            model is subtracted from the patches before learning, to remove
            its bias on the statistics (Sect. 4 of [FLA20]_, Eq. 13 of
            [FLA18]_).
        raw_mean : bool, optional
            Return the weighted mean of the unsubtracted patches (see below).

        Returns
        -------
        m, Cinv, sigma2, ok
            See ``vip_hci.invprob.utils_paco.learn_background``. If
            ``raw_mean``, ``m`` is the mean of the patches before source
            subtraction, with the learned weights 1 / sigma2.
        """
        pixels = np.asarray(pixels, dtype=int).reshape(-1, 2)
        raw = extract_patches(self._padded, pixels, self.offsets, self.pad)
        subtract = source is not None and np.any(source[1])
        if not subtract:
            return learn_background(raw, robust=self.robust)

        yx0, alpha = source
        patches = raw.astype(float)
        traj = trajectory(yx0, self.angles, self.zooms, self.center)
        shifts = traj[None] - pixels[:, None, None]             # (P, L, T, 2)
        near = (np.all(np.abs(shifts) <= self.psf.reach, axis=-1) &
                (np.asarray(alpha) != 0)[:, None])
        if near.any():
            ch = np.broadcast_to(np.arange(self.n_channels)[:, None],
                                 near.shape)[near]
            patches[near] -= (np.asarray(alpha)[ch, None] *
                              self.psf.sample(ch, shifts[near]))
        m, Cinv, sigma2, ok = learn_background(patches, robust=self.robust)
        if raw_mean:
            w = 1 / sigma2  # zero for invalid patches
            raw = np.where(np.isfinite(sigma2)[..., None], raw, 0.0)
            with np.errstate(invalid="ignore", divide="ignore"):
                m = (np.einsum("plt,pltk->plk", w, raw) /
                     w.sum(axis=2)[..., None])
        return m, Cinv, sigma2, ok

    def _precompute(self, start: int, stop: int
                    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Terms of the fast algorithm (Alg. 2 of [FLA18]_, per channel), for a
        PSF centred on each pixel n of flat index in [start, stop):
        A[n, l, t] = h^T C^-1 h / sigma^2, B[n, l, t] = h^T C^-1 (r - m) / sigma^2.
        """
        patches = extract_patches(self._padded, self._pixels(start, stop),
                                  self.offsets, self.pad)
        m, Cinv, sigma2, ok = learn_background(patches, robust=self.robust)
        L = self.n_channels
        h0 = self.psf.sample(np.arange(L), np.zeros((L, 2)))   # (L, K)
        w = np.einsum("pkj,lj->plk", Cinv, h0)
        c = np.einsum("plk,lk->pl", w, h0)
        # w.(r - m) without a (P, L, T, K) temporary
        d = (np.einsum("plk,pltk->plt", w, patches) -
             np.einsum("plk,plk->pl", w, m)[..., None])
        good = np.isfinite(sigma2) & np.isfinite(d) & ok[:, None, None]
        with np.errstate(invalid="ignore", divide="ignore"):
            A = np.where(good, c[..., None] / sigma2, np.nan)
            B = np.where(good, d / sigma2, np.nan)
        return A.astype(np.float32), B.astype(np.float32)

    def compute_statistics(self, nproc: Optional[int] = 1) -> None:
        """
        Learn the background model at every pixel and store the terms of the
        fast algorithm, 2 x (L, T, y, x) float32 maps. The statistics
        themselves are discarded once used.

        Parameters
        ----------
        nproc : int or None, optional
            Number of processes. If None, half of the available CPUs.
        """
        if self.verbose:
            print("Learning the background statistics...")
        nproc = _nproc(nproc)
        L, T, n = self.n_channels, self.n_frames, self.ny * self.nx
        batch = max(1, self._stats_batch // max(1, nproc))
        starts = list(range(0, n, batch))
        A = np.full((L, T, n), np.nan, dtype=np.float32)
        B = np.full_like(A, np.nan)

        def store(start, res):
            sl = slice(start, start + len(res[0]))
            A[..., sl] = np.moveaxis(res[0], 0, -1)
            B[..., sl] = np.moveaxis(res[1], 0, -1)

        if nproc == 1:
            for s in starts:
                store(s, self._precompute(s, min(s + batch, n)))
        else:
            # Groups of tasks bound the results held before being stored
            group = 4 * nproc
            for g in range(0, len(starts), group):
                chunk = starts[g:g + group]
                stops = [min(s + batch, n) for s in chunk]
                res = _run_shared(self, nproc, _precompute_worker, chunk,
                                  iterable(stops))
                for s, r in zip(chunk, res):
                    store(s, r)
        shape = (L, T, self.ny, self.nx)
        self._a_maps, self._b_maps = A.reshape(shape), B.reshape(shape)

    # -------------------------------------------- step 2: S/N per channel ---
    def compute_detection_maps(self, exact: bool = False,
                               nproc: Optional[int] = 1) -> np.ndarray:
        """
        Single-channel detection maps S/N_l (Eq. 10 of [FLA20]_), flux
        (Eq. 6) and variance (Eq. 11) maps.

        Parameters
        ----------
        exact : bool, optional
            If False (default), interpolate the precomputed terms along the
            source trajectories (fast algorithm, Alg. 2 of [FLA18]_). If True,
            learn the statistics at the nearest pixel of each frame position
            (Alg. 1 of [FLA18]_): several times slower, but without the
            smoothing of the interpolation. The field is processed in radial
            bands, so that only the statistics of one band are held in memory.
        nproc : int or None, optional
            Number of processes (exact mode only). If None, half of the
            available CPUs.

        Returns
        -------
        snr_spectral : numpy.ndarray
            (L, y, x) S/N maps. Also stored, with ``flux_spectral`` and
            ``var_spectral``.
        """
        if exact:
            a, b = self._exact_maps(_nproc(nproc))
        else:
            a, b = self._fast_maps()
        # A position is kept only if every channel has data
        invalid = np.any(~(a > 0), axis=0)
        a[:, invalid] = np.nan
        shape = (self.n_channels, self.ny, self.nx)
        with np.errstate(invalid="ignore", divide="ignore"):
            self.var_spectral = (1 / a).reshape(shape)
            self.flux_spectral = (b / a).reshape(shape)
            self.snr_spectral = (b / np.sqrt(a)).reshape(shape)
        return self.snr_spectral

    def _fast_maps(self) -> Tuple[np.ndarray, np.ndarray]:
        if self._a_maps is None:
            self.compute_statistics()
        grid = np.indices((self.ny, self.nx)).reshape(2, -1).T.astype(float)
        a = np.zeros((self.n_channels, len(grid)))
        b = np.zeros_like(a)
        for t, ang in enumerate(self.angles):
            rot = frame_positions(grid, ang, 1.0, self.center) - self.center
            for ch, z in enumerate(self.zooms):
                # Same interpolation weights for both terms
                wts = bilinear_weights((self.center + z * rot).T,
                                       (self.ny, self.nx))
                at = sample_map(self._a_maps[ch, t], weights=wts)
                bt = sample_map(self._b_maps[ch, t], weights=wts)
                good = np.isfinite(at) & np.isfinite(bt)
                a[ch] += np.where(good, at, 0.0)
                b[ch] += np.where(good, bt, 0.0)
        return a, b

    def _exact_values(self, flat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Exact a_l, b_l (L, n) at the pixels of flat indices ``flat``."""
        yx = np.column_stack(np.unravel_index(flat, (self.ny, self.nx)))
        a, b, _ = self._exact_terms(yx.astype(float), _StatsCache(self))
        return a.T, b.T

    def _exact_maps(self, nproc: int) -> Tuple[np.ndarray, np.ndarray]:
        L, T, K = self.n_channels, self.n_frames, self.n_pix_patch
        yy, xx = np.indices((self.ny, self.nx))
        ring = np.floor(np.hypot(yy - self.center[0], xx - self.center[1])
                        ).astype(int).ravel()
        # Bands of whole rings, sized so that the statistics of the pixels
        # they visit (the band and its edges, in every channel), with the
        # growth margin of the cache, fit half of the budget
        stat_bytes = 8 * (K * K + L * K + L * T)
        cap = max(1, self.memory_budget // (4 * max(1, nproc) * stat_bytes *
                                            (L + 2)))
        order = np.argsort(ring, kind="stable")
        counts = np.bincount(ring)
        bands, start, size = [], 0, 0
        for c in counts:
            if size and size + c > cap:
                bands.append(order[start:start + size])
                start, size = start + size, 0
            size += c
        bands.append(order[start:start + size])

        if nproc == 1:
            res = [self._exact_values(f) for f in bands]
        else:
            res = _run_shared(self, nproc, _exact_worker, bands)
        a = np.empty((L, self.ny * self.nx))
        b = np.empty_like(a)
        for f, (af, bf) in zip(bands, res):
            a[:, f], b[:, f] = af, bf
        return a, b

    # ------------------------------------- step 3: spectral combination ---
    def estimate_spectral_covariance(self,
                                     radius: float = 40.0,
                                     step: int = 8,
                                     robust: bool = True,
                                     exclude: Optional[np.ndarray] = None,
                                     nproc: Optional[int] = 1) -> np.ndarray:
        """
        Local spectral covariances of the S/N_l maps (Sect. 3.2.2 and App. D
        of [FLA20]_). See ``local_spectral_covariances``.
        """
        if self.snr_spectral is None:
            self.compute_detection_maps()
        fallback = None
        if self._sigma_tiles is not None:
            fallback = (self._sigma_tiles, self._sigma_step)
        tiles = local_spectral_covariances(self.snr_spectral, radius, step,
                                           robust=robust, exclude=exclude,
                                           fallback=fallback,
                                           nproc=_nproc(nproc))
        self._sigma_tiles, self._sigma_step = tiles, step
        return tiles

    def combine(self, prior: Optional[np.ndarray] = None
                ) -> Dict[str, np.ndarray]:
        """
        Combine the S/N_l maps with the current spectral covariances: wGLRT
        (Eq. 16), wwS/N and integrated flux (Eqs. 18-20), and GLRT+ (Eq. 13).
        Updates ``snr`` (wwS/N), ``flux``, ``std``, ``wglrt`` and
        ``glrt_plus``.

        Parameters
        ----------
        prior : numpy.ndarray, optional
            (L,) prior spectrum gamma of the sources; flat by default.

        Returns
        -------
        maps : dict
            See ``combine_spectral_snr``.
        """
        if self._sigma_tiles is None:
            self.estimate_spectral_covariance()
        maps = combine_spectral_snr(self.snr_spectral, self.var_spectral,
                                    self._sigma_tiles, self._sigma_step,
                                    prior)
        self.snr, self.flux, self.std = (maps["wwsnr"], maps["flux_int"],
                                         maps["flux_int_std"])
        self.wglrt, self.glrt_plus = maps["wglrt"], maps["glrt_plus"]
        return maps

    def run(self,
            prior: Optional[np.ndarray] = None,
            nproc: Optional[int] = 1,
            two_step: bool = True,
            threshold: float = 5.0,
            radius_robust: float = 40.0,
            step_robust: int = 8,
            radius_local: Optional[float] = None,
            step_local: Optional[int] = None,
            exact: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        """
        Detection steps 1-3: background statistics, single-channel S/N maps,
        spectral whitening and combination.

        The spectral covariances are first learned with the robust MCD
        estimator over large regions. With ``two_step``, regions above
        ``threshold`` are then masked and the covariances re-learned over
        small regions with the sample covariance (App. D of [FLA20]_).

        Parameters
        ----------
        prior : numpy.ndarray, optional
            (L,) prior spectrum; flat by default.
        nproc : int or None, optional
            Number of processes. If None, half of the available CPUs.
        two_step : bool, optional
            Whether to refine the spectral covariances after masking sources.
        threshold : float, optional
            Threshold for the masking of the second step, applied to the
            first-step wwS/N in units of its robust standard deviation.
        radius_robust, step_robust : float, int, optional
            Radius of the learning regions (default area ~5000 px) and spacing
            of their centres, in pixels, for the robust step.
        radius_local, step_local : float, int, optional
            Same for the second step. By default the area is
            max(300, 2 L fwhm^2) pixels: 300 px as in [FLA20]_, enlarged with
            many channels so that the L x L covariances are learned from
            enough independent samples (a too small area inflates the wwS/N).
            The default spacing is radius / 6.
        exact : bool, optional
            Exact rather than interpolated detection maps, see
            ``compute_detection_maps``.

        Returns
        -------
        snr : numpy.ndarray
            wwS/N detection map, close to standard normal under H0.
        flux : numpy.ndarray
            Spectrally integrated flux map, in PSF units.
        """
        if not exact:
            self.compute_statistics(nproc=nproc)
        self.compute_detection_maps(exact=exact, nproc=nproc)
        if not exact:
            self._a_maps = self._b_maps = None  # no longer needed
        self._sigma_tiles = None
        self.estimate_spectral_covariance(radius_robust, step_robust,
                                          robust=True, nproc=nproc)
        self.combine(prior)
        if two_step:
            if radius_local is None:
                area = max(300.0, 2 * self.n_channels * self.fwhm**2)
                radius_local = np.sqrt(area / np.pi)
            if step_local is None:
                step_local = max(2, int(round(radius_local / 6)))
            # The MCD covariances underestimate the noise of the wwS/N (its
            # std is > 1 under H0): threshold it in units of its robust std
            vals = self.snr[np.isfinite(self.snr)]
            scale = (1.4826 * np.median(np.abs(vals - np.median(vals)))
                     if vals.size else 1.0)
            snr = np.nan_to_num(self.snr, nan=0.0) / max(scale, 1e-12)
            mask = ndimage.binary_dilation(
                snr > threshold,
                iterations=max(1, int(np.ceil(2 * self.fwhm))))
            self.estimate_spectral_covariance(radius_local, step_local,
                                              robust=False, exclude=mask,
                                              nproc=nproc)
            self.combine(prior)
        return self.snr, self.flux

    def detect(self, threshold: float = 5.0) -> np.ndarray:
        """
        Local maxima of the wwS/N map above ``threshold``.

        Returns
        -------
        yx : numpy.ndarray
            (n, 2) pixel positions, sorted by decreasing S/N.
        """
        if self.snr is None:
            raise RuntimeError("Run the detection first (`run`).")
        return find_local_maxima(self.snr, threshold,
                                 size=max(3, int(round(self.fwhm))))

    # ------------------------------------------- exact (Alg. 1) evaluation ---
    def _cache(self, source=None) -> _StatsCache:
        """Statistics cache for a source model. Without a source (or with
        zero flux), the background cache is shared between calls."""
        if source is not None and np.any(source[1]):
            return _StatsCache(self, source)
        if self._bg_cache is None:
            self._bg_cache = _StatsCache(self)
        return self._bg_cache

    def clear_cache(self) -> None:
        """Free the background statistics cached by the exact computations."""
        self._bg_cache = None

    def _frame_pixels(self, yx0s: np.ndarray):
        """Trajectories (M, L, T, 2), their nearest pixels (clipped to the
        frame) and whether these are inside the frame."""
        traj = trajectory(np.reshape(yx0s, (-1, 2)), self.angles, self.zooms,
                          self.center)
        pix = np.rint(traj).astype(np.intp)
        inside = ((pix[..., 0] >= 0) & (pix[..., 0] < self.ny) &
                  (pix[..., 1] >= 0) & (pix[..., 1] < self.nx))
        return traj, np.where(inside[..., None], pix, 0), inside

    def _shift(self, pos: np.ndarray, pix: np.ndarray) -> np.ndarray:
        """Source position relative to the patch centre, as modelled."""
        return pos - pix if self.subpixel_psf else np.rint(pos) - pix

    def _model_mean(self, traj, pix, rows, cache,
                    gradient: bool = False) -> np.ndarray:
        """
        Weighted mean over frames t' of a unit-flux source model in the patch
        at pix[..., l, t]: its contribution to the background mean,
        (M, L, T, K). It depends on t only through the pixel, so it is
        computed once per distinct (position, channel, pixel). With
        ``gradient``, the same for the derivative of the model with respect
        to the sky position, (M, L, T, K, 2).
        """
        M, L, T = rows.shape
        K = self.n_pix_patch
        jac = trajectory_jacobian(self.angles, self.zooms) if gradient else None
        traj = traj.reshape(M * L, T, 2)
        ml = np.repeat(np.arange(M * L), T)
        keys, first, inv = np.unique(ml * len(cache.m) + rows.reshape(-1),
                                     return_index=True, return_inverse=True)
        u_ml, u_row = ml[first], rows.reshape(-1)[first]
        u_pix = pix.reshape(-1, 2)[first]
        u_ch = u_ml % L
        extra = (2,) if gradient else ()
        out = np.empty((len(keys), K) + extra)
        # Chunks of distinct pixels: the models are (T', K) each
        n = int(max(1, self.memory_budget // (12 * 8 * T * K * (1 + 2 *
                                                               gradient))))
        for i in range(0, len(keys), n):
            sl = slice(i, i + n)
            shifts = self._shift(traj[u_ml[sl]], u_pix[sl, None])  # (n, T', 2)
            w = 1 / cache.s2[u_row[sl], u_ch[sl]]                 # (n, T')
            chan = np.broadcast_to(u_ch[sl, None], w.shape)
            if gradient:
                frames = np.broadcast_to(np.arange(T), w.shape)
                h = (self.psf.gradient(chan, shifts) @
                     jac[chan, frames])
            else:
                h = self.psf.sample(chan, shifts)
            with np.errstate(invalid="ignore", divide="ignore"):
                norm = w.sum(axis=-1).reshape((-1, 1) + (1,) * len(extra))
                out[sl] = np.einsum("nu,nuk...->nk...", w, h) / norm
        return out[inv.reshape(-1)].reshape((M, L, T, K) + extra)

    def _apply_cinv(self, Cinv: np.ndarray, rows: np.ndarray,
                    rhs: np.ndarray) -> np.ndarray:
        """Cinv[rows] @ rhs, with rhs (..., K, n), without gathering more
        covariance matrices at once than the memory budget allows."""
        K, n_rhs = rhs.shape[-2:]
        flat_rows = rows.reshape(-1)
        flat = rhs.reshape(-1, K, n_rhs)
        out = np.empty_like(flat, dtype=float)
        n = int(max(1, self.memory_budget // (2 * 8 * K * K)))
        for i in range(0, len(flat_rows), n):
            out[i:i + n] = Cinv[flat_rows[i:i + n]] @ flat[i:i + n]
        return out.reshape(rhs.shape)

    def _exact_terms(self, yx0s: np.ndarray, cache: _StatsCache,
                     profile: bool = False):
        """
        Per channel a_l, b_l at sub-pixel sky positions, with patches at the
        nearest pixel of each frame position and a shifted PSF model (Alg. 1
        of [FLA18]_, Eqs. 6-8 of [FLA20]_). Positions are processed in chunks
        that fit the memory budget.

        With ``profile``, the background mean is profiled out of the
        likelihood: the template becomes h - mean_w(h), the source's own
        contribution to the mean being removed (C and sigma come from
        ``cache``, with the source model subtracted). Then b / a is the fixed
        point of the alternating scheme (Alg. 3 of [FLA18]_), with variance
        1 / a, and the criterion is consistent at any evaluated position (no
        bias toward the source model position in the astrometric search).

        Returns
        -------
        a, b : numpy.ndarray
            (M, L) terms.
        kappa : numpy.ndarray
            (M, L) fraction of the source flux absorbed by the mean
            (1 - a_profiled / a; zero without ``profile``).
        """
        yx0s = np.reshape(yx0s, (-1, 2))
        L, T, K = self.n_channels, self.n_frames, self.n_pix_patch
        if len(yx0s) == 0:
            return tuple(np.empty((0, L)) for _ in range(3))
        per_pos = 8 * L * T * 12 * K
        chunk = int(max(1, self.memory_budget // per_pos))
        out = [self._exact_chunk(yx0s[i:i + chunk], cache, profile)
               for i in range(0, len(yx0s), chunk)]
        return tuple(np.concatenate(o) for o in zip(*out))

    def _exact_chunk(self, yx0s, cache, profile):
        L, T = self.n_channels, self.n_frames
        traj, pix, inside = self._frame_pixels(yx0s)
        rows = cache.rows(pix)                                  # (M, L, T)
        ch = np.arange(L)[:, None]
        t = np.arange(T)
        chan = np.broadcast_to(ch, rows.shape)
        s2 = cache.s2[rows, ch, t]
        H = self.psf.sample(chan, self._shift(traj, pix))      # (M, L, T, K)
        yy = pix[..., 0, None] + self.offsets[:, 0] + self.pad
        xx = pix[..., 1, None] + self.offsets[:, 1] + self.pad
        res = self._padded[chan[..., None], t[:, None], yy, xx]
        res = res - cache.m[rows, ch]
        if profile:
            He = H - self._model_mean(traj, pix, rows, cache)
            W = self._apply_cinv(cache.Cinv, rows, np.stack((H, He), axis=-1))
            a_plain = np.sum(W[..., 0] * H, axis=-1)
            a_lt = np.sum(W[..., 1] * He, axis=-1)
            b_lt = np.sum(W[..., 1] * res, axis=-1)
        else:
            W = self._apply_cinv(cache.Cinv, rows, H[..., None])[..., 0]
            a_lt = a_plain = np.sum(W * H, axis=-1)
            b_lt = np.sum(W * res, axis=-1)
        good = (inside & np.isfinite(s2) & np.isfinite(b_lt) &
                np.isfinite(a_lt))
        with np.errstate(invalid="ignore", divide="ignore"):
            wt = np.where(good, 1 / s2, 0.0)
            a = np.sum(np.where(good, a_lt, 0.0) * wt, axis=-1)
            b = np.sum(np.where(good, b_lt, 0.0) * wt, axis=-1)
            ap = np.sum(np.where(good, a_plain, 0.0) * wt, axis=-1)
            kappa = 1 - a / ap
        return a, b, kappa

    def snr_at(self, positions: Sequence,
               source: Optional[Tuple[np.ndarray, np.ndarray]] = None
               ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Exact single-channel S/N_l and variances v_l at sub-pixel positions,
        without the interpolation of the fast detection maps.

        Parameters
        ----------
        positions : sequence
            (n, 2) sky (y, x) positions.
        source : tuple, optional
            (yx0, fluxes) of a source to subtract from the background model;
            the background mean is then profiled (see ``characterize``).

        Returns
        -------
        snr : numpy.ndarray
            (n, L) S/N values.
        var : numpy.ndarray
            (n, L) flux variances; fluxes are ``snr * sqrt(var)``.
        """
        a, b, _ = self._exact_terms(np.asarray(positions, dtype=float),
                                    self._cache(source),
                                    profile=source is not None)
        with np.errstate(divide="ignore", invalid="ignore"):
            return (np.where(a > 0, b / np.sqrt(a), np.nan),
                    np.where(a > 0, 1 / a, np.nan))

    # ----------------------------------------- step 4: characterization ---
    def _sigma_at(self, yx: np.ndarray) -> np.ndarray:
        """Detection-stage spectral covariance at ``yx`` (identity if the
        detection was not run)."""
        if self._sigma_tiles is None:
            return np.eye(self.n_channels)
        ty, tx = (np.clip(np.rint(yx), 0, [self.ny - 1, self.nx - 1]) //
                  self._sigma_step).astype(int)
        return self._sigma_tiles[ty, tx]

    def _local_sigma(self, yx: np.ndarray, radius: Optional[float] = None,
                     sources: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Spectral covariance of exact, profiled S/N vectors around a source,
        excluding the vicinity (2 FWHM) of the ``sources`` (step iii of
        Sect. 4 of [FLA20]_). Unlike the detection maps, these are not smoothed by
        interpolation, consistently with the exact S/N values used for
        characterization. By default, the learning area outside the source
        is max(300, 2 L fwhm^2) pixels, as in ``run``.
        """
        L, excl = self.n_channels, 2 * self.fwhm
        if radius is None:
            area = max(300.0, 2 * L * self.fwhm**2)
            radius = np.sqrt(area / np.pi + excl**2)
        sources = np.reshape(yx if sources is None else sources, (-1, 2))
        pts = np.rint(yx) + disk_offsets(radius)
        keep = ((pts[:, 0] >= 0) & (pts[:, 0] < self.ny) &
                (pts[:, 1] >= 0) & (pts[:, 1] < self.nx))
        for src in sources:
            keep &= np.hypot(*(pts - src).T) > excl
        pts = pts[keep]
        max_samples = max(200, 5 * L)
        if len(pts) > max_samples:
            pts = pts[np.random.default_rng(0).choice(len(pts), max_samples,
                                                      replace=False)]
        # Profiled S/N, as used for characterization: the unprofiled values
        # have a variance smaller by about (1 - kappa) near the star
        a, b, _ = self._exact_terms(pts, self._cache(), profile=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            x = np.where(a > 0, b / np.sqrt(a), np.nan)
        cov = _tile_covariance(x[np.all(np.isfinite(x), axis=1)],
                               robust=False, max_samples=max_samples)
        return self._sigma_at(yx) if cov is None else cov

    def _refine_position(self, yx0, prior, sigma_inv, cache, levels,
                         max_shifts: int = 3):
        """
        Maximize wwS/N over coarse-to-fine sub-pixel grids (Sect. 4.1), each
        grid being evaluated in one batch, and re-centred (up to
        ``max_shifts`` times) while its maximum lies on its border. Returns
        the position and its (a, b) terms.
        """
        best, best_val, best_ab = np.asarray(yx0, dtype=float), -np.inf, None
        for half_width, step in levels:
            n = int(round(half_width / step))
            g = np.arange(-n, n + 1) * step
            grid = np.stack(np.meshgrid(g, g, indexing="ij"), -1)
            grid = grid.reshape(-1, 2)
            # A maximum on the border of the grid repeats the level there
            for _ in range(max_shifts + 1):
                cand = best + grid
                a, b, _ = self._exact_terms(cand, cache, profile=True)
                ok = np.all(a > 0, axis=1)
                if not ok.any():
                    break
                with np.errstate(invalid="ignore", divide="ignore"):
                    x, beta = b / np.sqrt(a), prior * np.sqrt(a)   # beta'
                    val = (np.einsum("pl,lm,pm->p", x, sigma_inv, beta) /
                           np.sqrt(np.einsum("pl,lm,pm->p", beta, sigma_inv,
                                             beta)))
                val = np.where(ok, val, -np.inf)
                i = int(np.argmax(val))
                if val[i] <= best_val:
                    break
                best, best_val, best_ab = cand[i], val[i], (a[i], b[i])
                if np.max(np.abs(grid[i])) < half_width - 1e-9:
                    break
        if best_ab is None:
            a, b, _ = self._exact_terms(best, cache, profile=True)
            best_ab = (a[0], b[0])
        return best, best_ab

    def _crlb(self, yx0, alpha, cache, sigma: Optional[np.ndarray] = None
              ) -> np.ndarray:
        """
        Cramer-Rao standard deviations on the position, evaluated along the
        trajectory of the source.

        Without ``sigma``, this is Eq. 25 of [FLA20]_: the plain template
        and independent channels. With ``sigma`` (the (L, L) spectral
        covariance of the S/N), the template is profiled (as in
        ``_exact_terms``), the fluxes are marginalised per channel, and the
        resulting position information P_l of each channel is combined as
        sum_lm (sigma^-1)_lm P_l^1/2 P_m^1/2, i.e. assuming channels with
        the same spatial noise pattern up to the correlations in ``sigma``.
        Both coincide for white, uncorrelated noise and a negligible
        self-subtraction.
        """
        L, T = self.n_channels, self.n_frames
        traj, pix, inside = self._frame_pixels(yx0)
        rows = cache.rows(pix)                                  # (1, L, T)
        chan = np.broadcast_to(np.arange(L)[:, None], rows.shape[1:])
        shifts = self._shift(traj[0], pix[0])
        jac = trajectory_jacobian(self.angles, self.zooms)      # (L, T, 2, 2)
        h = self.psf.sample(chan, shifts)                       # (L, T, K)
        dh = self.psf.gradient(chan, shifts) @ jac              # (L, T, K, 2)
        if sigma is not None:
            h = h - self._model_mean(traj, pix, rows, cache)[0]
            dh = dh - self._model_mean(traj, pix, rows, cache,
                                       gradient=True)[0]
        G = np.concatenate((alpha[:, None, None, None] * dh, h[..., None]),
                           axis=-1)                             # (L, T, K, 3)
        rows, inside = rows[0], inside[0]
        s2 = cache.s2[rows, chan, np.arange(T)]
        with np.errstate(divide="ignore"):
            wt = np.where(inside & np.isfinite(s2), 1 / s2, 0.0)
        Fc = np.einsum("lt,ltki,ltkj->lij", wt, G,
                       self._apply_cinv(cache.Cinv, rows, G))
        try:
            if sigma is None:
                F = np.zeros((2 + L, 2 + L))
                F[:2, :2] = Fc[:, :2, :2].sum(axis=0)
                idx = 2 + np.arange(L)
                F[:2, idx] = Fc[:, :2, 2].T
                F[idx, :2] = Fc[:, 2, :2]
                F[idx, idx] = Fc[:, 2, 2]
                return np.sqrt(np.diag(np.linalg.inv(F))[:2])
            # Position information of each channel, flux marginalised
            with np.errstate(invalid="ignore", divide="ignore"):
                P = (Fc[:, :2, :2] - Fc[:, :2, 2, None] * Fc[:, None, 2, :2] /
                     Fc[:, 2, 2, None, None])
            P = np.where(Fc[:, 2, 2, None, None] > 0, P, 0.0)
            e, V = np.linalg.eigh(P)
            B = ((V * np.sqrt(np.clip(e, 0, None))[:, None]) @
                 np.swapaxes(V, 1, 2))                          # P_l^1/2
            F = np.einsum("lm,lij,mjk->ik", np.linalg.inv(sigma), B, B)
            return np.sqrt(np.diag(np.linalg.inv(F)))
        except np.linalg.LinAlgError:
            return np.full(2, np.nan)

    def characterize(self,
                     positions: Sequence,
                     prior: Optional[np.ndarray] = None,
                     smooth: bool = True,
                     max_iter: int = 10,
                     tol: float = 1e-2,
                     search: Sequence[Tuple[float, float]] = (
                         (1.0, 0.5), (0.5, 0.25), (0.25, 0.125),
                         (0.125, 0.05), (0.05, 0.025)),
                     sigma_radius: Union[float, str, None] = "auto",
                     crlb: Union[bool, str] = True,
                     initial_flux: Optional[np.ndarray] = None,
                     nproc: Optional[int] = 1
                     ) -> List[SourceEstimate]:
        """
        Unbiased characterization of detected sources (Sect. 4 of [FLA20]_).

        For each source, alternate until convergence: (i) learn the
        background covariance and scaling factors with the current source
        model subtracted, (ii) compute S/N_l and v_l, (iii) refine the
        sub-pixel position by maximizing wwS/N with the current spectrum as
        prior, (iv) estimate the spectrum (Eq. 28), optionally regularized
        with a SURE-tuned smoothness prior (Eqs. 30-34).

        Rather than being alternated on, the background mean is profiled out
        of the likelihood, which gives the fixed point of the alternating
        scheme directly. This also keeps the position search unbiased and
        includes self-subtraction in the uncertainties: with Eq. 20 of
        [FLA18]_ they are underestimated by 1 / sqrt(1 - kappa).

        The spectral covariance is learned once per source, from exact,
        profiled S/N vectors within ``sigma_radius`` but further than 2 FWHM
        from it (and from the other ``positions``), rather than re-learned at
        each iteration. The fixed point on the spectrum is accelerated with
        secant steps, and the coarse levels of the position ``search`` are
        only used at the first iteration (a grid is re-centred while its
        maximum lies on its border).

        Parameters
        ----------
        positions : sequence
            (n, 2) initial (y, x) positions, e.g. from ``detect``.
        prior : numpy.ndarray, optional
            (L,) prior spectrum for the first astrometric search; flat by
            default.
        smooth : bool, optional
            Whether to regularize the spectrum (Sect. 4.2).
        max_iter : int, optional
            Maximum number of alternating iterations.
        tol : float, optional
            Relative tolerance on the spectrum for convergence.
        search : sequence of (half_width, step), optional
            Coarse-to-fine sub-pixel search grids around the current position.
        sigma_radius : float, 'auto' or None, optional
            Radius in pixels of the region used to learn the spectral
            covariance. With 'auto', the area used (outside the 2 FWHM
            exclusion) is max(300, 2 L fwhm^2) pixels. If None, the
            detection-stage estimate is used (faster, but smoothed by the
            interpolation of the fast maps, hence underestimating the flux
            uncertainties), or the identity if the detection was not run.
            Irrelevant for a single channel.
        crlb : bool or {'profiled', 'paper'}, optional
            Cramer-Rao bounds on the position. 'paper' is Eq. 25 of
            [FLA20]_ (plain template, independent channels); 'profiled' (or
            True) accounts for the self-subtraction and the spectral
            correlations of the noise (see ``_crlb``). False skips them.
        initial_flux : numpy.ndarray, optional
            (n, L) (or (n,) for one channel) initial fluxes of the sources,
            subtracted at the first iteration. Zero by default.
        nproc : int or None, optional
            Number of processes, over sources. If None, half of the
            available CPUs.

        Returns
        -------
        sources : list of SourceEstimate
        """
        L = self.n_channels
        prior = _normalise_prior(prior, L)
        positions = np.asarray(positions, dtype=float).reshape(-1, 2)
        init = np.zeros((len(positions), L))
        if initial_flux is not None:
            init[:] = np.reshape(initial_flux, (len(positions), -1))
        if crlb not in (True, False, "profiled", "paper"):
            raise ValueError(f"Unknown `crlb`: {crlb!r}.")
        opts = (positions, prior, smooth, max_iter, tol, search,
                sigma_radius, crlb)
        tasks = [(yx, alpha) + opts for yx, alpha in zip(positions, init)]
        nproc = min(_nproc(nproc), len(tasks))
        if nproc > 1:
            return _run_shared(self, nproc, _characterize_worker, tasks)
        return [self._characterize_one(*task) for task in tasks]

    def _characterize_one(self, yx, alpha, positions, prior, smooth,
                          max_iter, tol, search, sigma_radius, crlb
                          ) -> SourceEstimate:
        """Characterization of the source starting at ``yx`` (see
        ``characterize``)."""
        L = self.n_channels
        if L == 1:
            sigma = np.eye(1)
        elif sigma_radius is None:
            sigma = self._sigma_at(yx)
        else:
            sigma = self._local_sigma(
                yx, None if sigma_radius == "auto" else sigma_radius,
                sources=positions)
        sigma_inv = np.linalg.inv(sigma)
        pos = yx.copy()
        x = v = cov = mu = None
        levels = search
        prev = None   # (alpha, g(alpha)) of the previous iteration
        for it in range(1, max_iter + 1):
            alpha_pos = np.clip(alpha, 0, None)
            cache = self._cache((pos, alpha_pos))  # alpha+ (Alg. 3)
            gamma = (alpha_pos / alpha_pos.sum() if alpha_pos.sum() > 0
                     else prior)
            pos_new, (a, b) = self._refine_position(pos, gamma, sigma_inv,
                                                    cache, levels)
            if not np.all(a > 0):
                break
            x, v = b / np.sqrt(a), 1 / a
            g, cov, mu = estimate_spectrum(x, v, sigma, smooth=smooth)
            done = (np.max(np.abs(g - alpha)) <=
                    tol * np.max(np.abs(g)) and
                    np.max(np.abs(pos_new - pos)) < 1e-2)
            if done:
                pos, alpha = pos_new, g
                break
            # Secant acceleration of the fixed point alpha = g(alpha):
            # g is close to linear, with a slope s in [0, 1)
            step = g - alpha
            if prev is not None:
                da, dg = alpha - prev[0], g - prev[1]
                slope = np.clip(da @ dg / max(da @ da, 1e-300), 0, 0.9)
                step = step / (1 - slope)
            prev = (alpha, g)
            pos, alpha = pos_new, alpha + step
            # The coarse search levels are only needed at first
            levels = ([lv for lv in search if lv[0] <= 0.25]
                      or search[-1:])
        if x is None:
            return SourceEstimate.invalid(pos, L, it)
        cache = self._cache((pos, np.clip(alpha, 0, None)))
        _, _, kappa = self._exact_terms(pos, cache, profile=True)
        yx_std = (self._crlb(pos, alpha, cache,
                             None if crlb == "paper" else sigma)
                  if crlb else np.full(2, np.nan))
        ones = np.ones(L)
        flux_int = ones @ alpha
        flux_int_std = np.sqrt(ones @ cov @ ones)
        alpha_pos = np.clip(alpha, 0, None)
        gamma = (alpha_pos / alpha_pos.sum() if alpha_pos.sum() > 0
                 else prior)
        beta = gamma / np.sqrt(v)
        snr = (x @ sigma_inv @ beta) / np.sqrt(beta @ sigma_inv @ beta)
        est = SourceEstimate(yx=pos, yx_std=yx_std, snr=snr,
                             flux_int=flux_int, flux_int_std=flux_int_std,
                             spectrum=alpha, spectrum_cov=cov,
                             spectrum_ml=np.sqrt(v) * x,
                             spectrum_ml_cov=np.sqrt(np.outer(v, v)) * sigma,
                             mu=mu, kappa=kappa[0], n_iter=it)
        if self.verbose:
            print(f"Source at (y, x) = ({pos[0]:.2f}, {pos[1]:.2f}): "
                  f"wwS/N = {snr:.1f}, integrated flux = "
                  f"{flux_int:.3e} +/- {flux_int_std:.1e}, "
                  f"{it} iterations")
        return est


# ----------------------------------------------------- spectral functions ---
def _normalise_prior(prior: Optional[np.ndarray], n: int) -> np.ndarray:
    """Prior spectrum gamma, normalised so that alpha_int = sum_l alpha_l."""
    prior = np.ones(n) if prior is None else np.asarray(prior, dtype=float)
    if prior.shape != (n,) or prior.sum() <= 0:
        raise ValueError(f"`prior` must be a positive (L={n},) spectrum.")
    return prior / prior.sum()


def _tile_covariance(samples: np.ndarray, robust: bool,
                     max_samples: int) -> Optional[np.ndarray]:
    """Spectral covariance of (n, L) samples; None if too few samples."""
    n, L = samples.shape
    if n < 2 * L + 2:
        return None
    if robust:
        from sklearn.covariance import MinCovDet
        if n > max_samples:
            rng = np.random.default_rng(0)
            samples = samples[rng.choice(n, max_samples, replace=False)]
        try:
            return MinCovDet(random_state=0).fit(samples).covariance_
        except (ValueError, np.linalg.LinAlgError):
            pass
    return np.atleast_2d(np.cov(samples, rowvar=False))


def local_spectral_covariances(snr: np.ndarray,
                               radius: float,
                               step: int,
                               robust: bool = True,
                               exclude: Optional[np.ndarray] = None,
                               fallback: Optional[Tuple[np.ndarray, int]] = None,
                               max_samples: int = 2000,
                               nproc: Optional[int] = 1) -> np.ndarray:
    """
    Local covariances Sigma of the vectors of S/N_l values (Sect. 3.2.2 and
    App. D of [FLA20]_). The field is cut into square tiles of ``step``
    pixels; each tile gets the covariance of the S/N vectors within
    ``radius`` of its centre.

    Parameters
    ----------
    snr : numpy.ndarray
        (L, y, x) single-channel S/N maps (NaN where invalid).
    radius : float
        Radius of the learning region, in pixels.
    step : int
        Tile size, in pixels.
    robust : bool, optional
        Use the minimum covariance determinant estimator (FAST-MCD), robust to
        the presence of sources. Otherwise the sample covariance, to be used
        with ``exclude``.
    exclude : numpy.ndarray, optional
        (y, x) bool mask of pixels not to learn from (e.g. detected sources).
    fallback : tuple, optional
        (tiles, step) of a previous estimate, used for tiles with too few
        samples. The global robust covariance is used otherwise.
    max_samples : int, optional
        Random subsampling of large regions for the MCD estimator.
    nproc : int or None, optional
        Number of processes. If None, half of the available CPUs.

    Returns
    -------
    tiles : numpy.ndarray
        (n_tiles_y, n_tiles_x, L, L) covariances.
    """
    L, ny, nx = snr.shape
    usable = np.all(np.isfinite(snr), axis=0)
    if exclude is not None:
        usable &= ~exclude
    vec = np.moveaxis(snr, 0, -1)
    n_ty, n_tx = int(np.ceil(ny / step)), int(np.ceil(nx / step))
    centres = np.stack(np.meshgrid(np.arange(n_ty), np.arange(n_tx),
                                   indexing="ij"), -1).reshape(-1, 2)
    centres = centres * step + (step - 1) / 2
    offsets = disk_offsets(radius)

    def samples_of(c):
        yx = np.rint(c).astype(int) + offsets
        keep = ((yx[:, 0] >= 0) & (yx[:, 0] < ny) &
                (yx[:, 1] >= 0) & (yx[:, 1] < nx))
        yx = yx[keep]
        return vec[yx[:, 0], yx[:, 1]][usable[yx[:, 0], yx[:, 1]]]

    # Process tiles in chunks to bound the memory of the gathered samples
    covs = []
    nproc = _nproc(nproc)
    chunk = max(1, 8 * nproc)
    for i in range(0, len(centres), chunk):
        samples = [samples_of(c) for c in centres[i:i + chunk]]
        covs += pool_map(nproc, _tile_covariance, iterable(samples), robust,
                         max_samples, verbose=False)

    glob = None
    tiles = np.empty((len(centres), L, L))
    for i, cov in enumerate(covs):
        if cov is None:
            if fallback is not None:
                ty, tx = (np.rint(centres[i]) // fallback[1]).astype(int)
                cov = fallback[0][min(ty, fallback[0].shape[0] - 1),
                                  min(tx, fallback[0].shape[1] - 1)]
            else:
                if glob is None:
                    glob = _tile_covariance(vec[usable], True, max_samples)
                    if glob is None:
                        glob = np.eye(L)
                cov = glob
        tiles[i] = cov
    return tiles.reshape(n_ty, n_tx, L, L)


def combine_spectral_snr(snr: np.ndarray,
                         var: np.ndarray,
                         tiles: np.ndarray,
                         step: int,
                         prior: Optional[np.ndarray] = None
                         ) -> Dict[str, np.ndarray]:
    """
    Combined detection criteria from the single-channel S/N maps, with
    spectral whitening (Sect. 3.2 of [FLA20]_).

    Parameters
    ----------
    snr : numpy.ndarray
        (L, y, x) single-channel S/N maps x_l.
    var : numpy.ndarray
        (L, y, x) flux variances v_l.
    tiles : numpy.ndarray
        Spectral covariances from ``local_spectral_covariances``.
    step : int
        Tile size used for ``tiles``.
    prior : numpy.ndarray, optional
        (L,) prior spectrum gamma; flat by default.

    Returns
    -------
    maps : dict
        ``wwsnr`` (Eq. 20), ``flux_int`` and ``flux_int_std`` (Eq. 18 and its
        standard deviation), ``wglrt`` (Eq. 16), ``glrt_plus`` (Eq. 13).
    """
    L, ny, nx = snr.shape
    gamma = _normalise_prior(prior, L)
    maps = {k: np.full((ny, nx), np.nan)
            for k in ("wwsnr", "flux_int", "flux_int_std", "wglrt")}
    with np.errstate(invalid="ignore"):
        maps["glrt_plus"] = np.sum(np.clip(snr, 0, None)**2, axis=0)
    sinv = np.linalg.inv(tiles)                       # (n_ty, n_tx, L, L)
    tx = np.minimum(np.arange(nx) // step, tiles.shape[1] - 1)
    # One strip of tiles at a time: (rows, x, L, L) inverse covariances
    for ty in range(tiles.shape[0]):
        sl = slice(ty * step, min((ty + 1) * step, ny))
        x = np.moveaxis(snr[:, sl], 0, -1)            # (rows, nx, L)
        v = np.moveaxis(var[:, sl], 0, -1)
        s = sinv[ty, tx]                              # (nx, L, L)
        beta = gamma / np.sqrt(v)                     # beta'
        sb = np.einsum("xlm,yxm->yxl", s, beta)
        num = np.sum(x * sb, axis=-1)
        den = np.sum(beta * sb, axis=-1)
        maps["wwsnr"][sl] = num / np.sqrt(den)
        maps["flux_int"][sl] = num / den
        maps["flux_int_std"][sl] = 1 / np.sqrt(den)
        maps["wglrt"][sl] = np.einsum("yxl,xlm,yxm->yx", x, s, x)
    return maps


def estimate_spectrum(x: np.ndarray,
                      var: np.ndarray,
                      sigma: np.ndarray,
                      smooth: bool = True,
                      mu: Optional[float] = None
                      ) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Spectrum of a source from its S/N_l values (Sect. 4.2 of [FLA20]_).

    Without regularization this is the maximum likelihood estimate (Eq. 28)
    with covariance sqrt(v_i v_j) Sigma_ij (Eq. 29). With ``smooth``, a
    finite-difference smoothness prior is added (MAP, Eq. 32), its weight
    being set by minimizing Stein's unbiased risk estimate (Eq. 34).

    Parameters
    ----------
    x : numpy.ndarray
        (L,) S/N_l values.
    var : numpy.ndarray
        (L,) variances v_l.
    sigma : numpy.ndarray
        (L, L) spectral covariance.
    smooth : bool, optional
        Whether to regularize the spectrum.
    mu : float, optional
        Fixed smoothing weight; selected by SURE if None.

    Returns
    -------
    alpha : numpy.ndarray
        (L,) estimated fluxes.
    cov : numpy.ndarray
        (L, L) covariance of ``alpha``.
    mu : float
        Smoothing weight used.
    """
    L = len(x)
    sigma_inv = np.linalg.inv(sigma)
    Lw = np.linalg.cholesky(sigma_inv)       # Sigma^-1 = Lw Lw^T
    s_hat = Lw.T @ x                         # whitened S/N vector
    V = np.diag(1 / np.sqrt(var))
    Q = V @ sigma_inv @ V
    B = V @ Lw
    D = np.diff(np.eye(L), axis=0)
    DtD = D.T @ D

    def M(m):
        return np.linalg.solve(Q + m * DtD, B)

    if smooth and L > 2 and mu is None:
        scale = np.trace(Q) / L

        def risk(log_mu):
            A = Lw.T @ V @ M(scale * 10**log_mu)
            res = s_hat - A @ s_hat
            return res @ res + 2 * np.trace(A)

        opt = minimize_scalar(risk, bounds=(-8, 4), method="bounded")
        # risk(mu=0) = 2L: keep the ML estimate if smoothing does not help
        mu = scale * 10**opt.x if opt.fun < 2 * L else 0.0
    elif not smooth or L <= 2:
        mu = 0.0
    Mmu = M(mu)
    return Mmu @ s_hat, Mmu @ Mmu.T, float(mu)
