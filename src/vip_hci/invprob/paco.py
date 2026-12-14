"""
Implementation of the PACO algorithm for VIP, based on [FLA18]_.

PACO models the background (speckles and noise) locally, with the mean and
the shrunk covariance of the patches observed at each pixel throughout the
ADI sequence, and detects point sources with a generalized likelihood ratio
test along their trajectories. Two variants are provided:

- ``FastPACO`` (Alg. 2 of [FLA18]_): the statistics are learned once per
  pixel, and the detection terms interpolated along the trajectories.
- ``FullPACO`` (Alg. 1 of [FLA18]_): the statistics are learned at the
  nearest pixel of each frame position, with a sub-pixel PSF model.

Both are thin layers over ``vip_hci.invprob.paco_asdi.PACOASDI``, which
handles ADI data as a single spectral channel. ``flux_estimate`` implements
the unbiased flux estimation of Alg. 3 of [FLA18]_, with sub-pixel
astrometry.

Variable naming is based on the notation of [FLA18]_, see table 1 in the
paper for a description. Positions are (y, x) unless stated otherwise: the
legacy methods taking or returning (x, y) say so.

.. [FLA18]
   | Flasseur et al. 2018
   | **Exoplanet detection in angular differential imaging by statistical
     learning of the nonstationary patch covariances. The PACO algorithm**
   | *Astronomy & Astrophysics, Volume 618, p. 138*
   | `https://ui.adsabs.harvard.edu/abs/2018A%26A...618A.138F/abstract
     <https://ui.adsabs.harvard.edu/abs/2018A%26A...618A.138F/abstract>`_

"""
__author__ = "Evert Nasedkin"
__all__ = ['FastPACO',
           'FullPACO']

import warnings
from abc import ABC
from abc import abstractmethod
from typing import Optional
from typing import Tuple
from typing import Union

import numpy as np

from ..metrics.detection import detection
from ..preproc.rescaling import cube_px_resampling
from ..preproc.rescaling import frame_px_resampling
from ..var.coords import frame_center
from .paco_asdi import PACOASDI
from .paco_asdi import _nproc as _nproc_default
from .utils_paco import disk_offsets
from .utils_paco import find_local_maxima
from .utils_paco import frame_positions
from .utils_paco import learn_background
from .utils_paco import radial_snr_scale
from .utils_paco import sample_map
from .utils_paco import shrinkage_factor as _shrinkage_factor


class PACO(ABC):
    """
    Base class of the PACO algorithm [FLA18]_. The idea is to take in an ADI
    stack of images and statistically determine if there is a signal above
    the background in each 'patch' of the image, by following the arc of the
    hypothesized planet through the stack and comparing it with a local
    statistical model of the background. The output is a signal-to-noise
    and a flux map over the field of view; the flux of detected sources can
    then be estimated without bias with ``flux_estimate``.

    Use ``FastPACO`` (recommended) or ``FullPACO``, which implement Alg. 2
    and 1 of [FLA18]_.

    Parameters
    ----------
    cube : numpy.ndarray
        3D science frames taken in pupil tracking/ADI mode, (time, y, x), in
        detector units. The data should be centered (star on
        ``vip_hci.var.frame_center``), with pre-processing already applied
        (e.g. bad pixel correction). NaNs mark missing data.
    angles : numpy.ndarray
        Derotation angles of the frames in degrees (VIP convention).
    psf : numpy.ndarray
        Unsaturated, centered PSF image. If a cube is provided, its median is
        used. Fluxes are returned in units of this PSF (scaled by
        dit_science/dit_psf/nd_transmission), i.e. as contrasts if it is the
        unsaturated star.
    dit_psf : float, optional
        Integration time of the unsaturated PSF in seconds.
    dit_science : float, optional
        Integration time of the science frames in seconds.
    nd_transmission : float, optional
        Transmission of an ND filter used to acquire the unsaturated PSF.
    fwhm : float, optional
        FWHM of the PSF in arcseconds.
    pixscale : float, optional
        Detector pixel scale in arcseconds per pixel. The patch radius is
        floor(fwhm / pixscale) pixels (4 px with the default values).
    rescaling_factor : float, optional
        Scaling for sub/super pixel resolution for PACO. Will rescale both the
        science cube and the PSF.
    verbose : bool, optional
        Sets level of printed outputs.
    robust : bool, optional
        If True, also estimate patch-specific scaling factors of the
        covariances (Alg. 1 of [FLA20]_), which makes the detection robust to
        frames of variable quality. False (default) gives the original PACO.
    patch_radius : float, optional
        Patch radius in pixels, overriding floor(fwhm / pixscale).
    """

    def __init__(self,
                 cube: np.ndarray,
                 angles: np.ndarray,
                 psf: np.ndarray,
                 dit_psf: Optional[float] = 1.0,
                 dit_science: Optional[float] = 1.0,
                 nd_transmission: Optional[float] = 1.0,
                 fwhm: Optional[float] = 4.0,
                 pixscale: Optional[float] = 1.0,
                 rescaling_factor: Optional[float] = 1.0,
                 verbose: Optional[bool] = False,
                 robust: bool = False,
                 patch_radius: Optional[float] = None) -> None:

        cube = np.asarray(cube)
        if cube.ndim != 3:
            raise ValueError("You must provide a 3D cube of science data!")
        self.set_cube(cube)
        self.set_angles(angles)
        if len(self.angles) != self.num_frames:
            raise ValueError("`angles` must have one entry per frame.")

        psf = np.asarray(psf, dtype=float)
        if psf.ndim > 2:
            psf = np.nanmedian(psf, axis=0)
        if psf.ndim != 2:
            raise ValueError("You must provide an unsaturated PSF image!")
        self.dit_science = dit_science
        self.dit_psf = dit_psf
        self.nd_transmission = nd_transmission
        self.psf = psf * dit_science / dit_psf / nd_transmission

        self.pixscale = pixscale
        self.rescaling_factor = rescaling_factor
        self.fwhm = fwhm / pixscale  # pixels
        self._patch_radius = patch_radius
        self.robust = robust
        self.verbose = verbose

        # These are what we're calculating
        self.snr = None
        self.flux = None
        self.std = None
        self.snr_scale = None
        self._engine = None

        if self.verbose:
            self._print_setup("Summary of PACO setup:")

    def _print_setup(self, title: str) -> None:
        print("---------------------- ")
        print(title)
        print(f"Image Cube shape = {self.cube.shape}")
        print(f"PIXSCALE = {self.pixscale:06}")
        print(f"FWHM = {self.fwhm:.2f} px, patch radius = "
              f"{self.patch_radius} px, K = {self.patch_area_pixels} pixels")
        print("---------------------- ")

    # ---------------------------------------------------------- geometry ---
    @property
    def num_frames(self) -> int:
        return self.cube.shape[0]

    @property
    def height(self) -> int:
        return self.cube.shape[1]

    @property
    def width(self) -> int:
        return self.cube.shape[2]

    @property
    def patch_radius(self) -> float:
        if self._patch_radius is not None:
            return self._patch_radius
        return float(max(1, np.floor(self.fwhm)))

    @property
    def patch_area_pixels(self) -> int:
        return len(disk_offsets(self.patch_radius))

    @property
    def patch_width(self) -> int:
        return 2 * int(self.patch_radius) + 3

    # ------------------------------------------------------- computation ---
    def _get_engine(self,
                    use_subpixel_psf_astrometry: bool = True) -> PACOASDI:
        """The PACO ASDI engine, with ADI data as a single channel."""
        if (self._engine is None or
                self._engine.subpixel_psf != use_subpixel_psf_astrometry):
            self._engine = PACOASDI(self.cube, self.angles, self.psf,
                                    fwhm=self.fwhm,
                                    patch_radius=self.patch_radius,
                                    robust=self.robust, aligned=True,
                                    subpixel_psf=use_subpixel_psf_astrometry)
        return self._engine

    @abstractmethod
    def _detection_maps(self, engine: PACOASDI, nproc: int) -> None:
        """Compute the single-channel maps of ``engine``."""

    def PACOCalc(self,
                 phi0s: np.ndarray,
                 use_subpixel_psf_astrometry: Optional[bool] = True,
                 nproc: Optional[int] = 1,
                 cpu: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Detection terms at a list of test positions.

        Parameters
        ----------
        phi0s : numpy.ndarray
            (n, 2) array of (x, y) pixel coordinates.
        use_subpixel_psf_astrometry : bool
            If True, the PSF model for each patch is shifted to the sub-pixel
            position predicted by the starting location and the parallactic
            angles (``FullPACO`` only; ``FastPACO`` always centers it).
        nproc : int or None, optional
            Number of processes. If None, half of the available CPUs.
        cpu : int, optional
            Deprecated alias of ``nproc``.

        Returns
        -------
        a : numpy.ndarray
            Sum over frames of a_l, Eq. 15 of [FLA18]_ (inverse variance of
            the flux estimate).
        b : numpy.ndarray
            Sum over frames of b_l, Eq. 16 of [FLA18]_.
        """
        nproc = _nproc(nproc, cpu)
        engine = self._get_engine(use_subpixel_psf_astrometry)
        if engine.snr_spectral is None:
            self._detection_maps(engine, nproc)
        xy = np.asarray(phi0s, dtype=float).reshape(-1, 2)
        coords = xy[:, ::-1].T
        var = sample_map(engine.var_spectral[0], coords)
        flux = sample_map(engine.flux_spectral[0], coords)
        return 1 / var, flux / var

    def run(self,
            nproc: Optional[int] = 1,
            imlib: Optional[str] = 'vip-fft',
            interpolation: Optional[str] = 'lanczos4',
            keep_center: Optional[bool] = True,
            use_subpixel_psf_astrometry: Optional[bool] = True,
            calibrate: Optional[bool] = False,
            cpu: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Run method of the PACO class. This function wraps up the PACO
        calculation steps, and returns the snr and flux estimates as
        outputs. The image library arguments are used if a rescaling of the
        data is desired: upsampling the images will result in a better SNR
        detection, but will be slower.

        Parameters
        ----------
        nproc : int or None, optional
            Number of processes. If None, half of the available CPUs.
        imlib : str, optional
            See the documentation of the ``vip_hci.preproc.frame_px_resampling``
            function.
        interpolation : str, optional
            See the documentation of the ``vip_hci.preproc.frame_px_resampling``
            function.
        keep_center: bool, opt
            If input dimensions are even and the star centered (i.e. on
            dim//2, dim//2), whether to keep the star centered after scaling,
            i.e. on (new_dim//2, new_dim//2). For a non-centered input cube,
            better to leave it to False.
        use_subpixel_psf_astrometry : bool
            If True, the PSF model for each patch is shifted to the sub-pixel
            position predicted by the starting location and the parallactic
            angles. If False, it is centered on the patch. Only used by
            ``FullPACO`` and ``flux_estimate``.
        calibrate : bool, optional
            If True, the S/N map is divided, and the ``std`` map multiplied,
            by the robust standard deviation of the S/N in annuli of 2 FWHM
            (``vip_hci.invprob.utils_paco.radial_snr_scale``, footnote 6 of
            [FLA18]_), stored in ``snr_scale``. The shrinkage of the
            covariances makes the raw S/N conservative (standard deviation
            ~0.6-0.9 under H0 on real data), so that this calibration gives
            a constant false alarm rate across the field for a given
            threshold. The flux map is not affected, nor are the
            uncertainties given by ``flux_estimate``.
        cpu : int, optional
            Deprecated alias of ``nproc``.

        Returns
        -------
        snr : numpy.ndarray
            2D map of the signal-to-noise estimate as computed by PACO.
            This is b/sqrt(a), as in eqn 24 of [FLA18]_.
        flux : numpy.ndarray
            2D map of the flux estimate as computed by PACO
            This is b/a, as in eqn 21 of [FLA18]_.
        """
        nproc = _nproc(nproc, cpu)
        if self.rescaling_factor != 1 and not self._rescaled:
            self.rescale_cube_and_psf(imlib=imlib,
                                      interpolation=interpolation,
                                      keep_center=keep_center)
            if self.verbose:
                self._print_setup("Rescaled PACO setup:")

        engine = self._get_engine(use_subpixel_psf_astrometry)
        if self.verbose:
            print(f"Computing the detection maps with {nproc} process(es)...")
        self._detection_maps(engine, nproc)
        self.snr = engine.snr_spectral[0]
        self.flux = engine.flux_spectral[0]
        self.std = np.sqrt(engine.var_spectral[0])
        self.snr_scale = None
        if calibrate:
            self.snr_scale = radial_snr_scale(self.snr,
                                              width=2 * engine.fwhm,
                                              center=engine.center,
                                              dilation=int(np.ceil(
                                                  engine.fwhm)))
            self.snr = self.snr / self.snr_scale
            self.std = self.std * self.snr_scale
        return self.snr, self.flux

    # ---------------------------------------------------------- setters ---
    def set_cube(self, cube: np.ndarray) -> None:
        """
        Provide a 3D image array to process (time, y, x). Float32 cubes are
        processed in float32.
        """
        cube = np.asarray(cube)
        if not np.issubdtype(cube.dtype, np.floating):
            cube = cube.astype(float)
        self.cube = cube
        self._rescaled = False
        self._engine = None

    def set_psf(self, psf: np.ndarray) -> None:
        """
        Set the PSF template, already scaled to the science frames.
        """
        self.psf = np.asarray(psf, dtype=float)
        self._engine = None

    def set_angles(self, angles: np.ndarray) -> None:
        """
        Set the derotation angle of each frame, in degrees.
        """
        self.angles = np.asarray(angles, dtype=float).ravel()
        self._engine = None

    def set_scale(self, scale: float) -> None:
        """
        Set subpixel scaling factor. Greater than one will result in an
        upsampled image, less than one will result in a downsampled image.
        Applied by the next ``run`` (or ``rescale_cube_and_psf``).
        """
        self.rescaling_factor = scale
        self._rescaled = False

    def rescale_cube_and_psf(self,
                             imlib: Optional[str] = 'vip-fft',
                             interpolation: Optional[str] = 'lanczos4',
                             keep_center: Optional[bool] = True,
                             verbose: Optional[bool] = False) -> None:
        """
        Rescale each image in the stack and the PSF by ``rescaling_factor``,
        and update the pixel scale and FWHM accordingly. Wraps
        ``vip_hci.preproc.cube_px_resampling``, see its documentation for the
        arguments.
        """
        if self.rescaling_factor == 1:
            if verbose or self.verbose:
                print("Scale is 1, no scaling applied.")
            return
        f = self.rescaling_factor
        cube = cube_px_resampling(self.cube, f, imlib=imlib,
                                  interpolation=interpolation,
                                  keep_center=keep_center, verbose=False)
        self.psf = frame_px_resampling(self.psf, f, imlib=imlib,
                                       interpolation=interpolation,
                                       keep_center=keep_center,
                                       verbose=False)
        self.set_cube(cube)
        self._rescaled = True
        self.pixscale = self.pixscale / f
        self.fwhm = self.fwhm * f
        if self._patch_radius is not None:
            self._patch_radius = self._patch_radius * f

    # ------------------------------------------------------ math helpers ---
    def get_patch(self,
                  px: Tuple[int, int],
                  width: Optional[int] = None,
                  mask: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Column of patches centered on pixel ``px`` = (y, x) through the
        (unrotated) stack, used to learn the background statistics.

        Parameters
        ----------
        px : Tuple[int, int]
            (y, x) pixel coordinates of the center of the patch.
        width : int, optional
            Unused, kept for backward compatibility.
        mask : numpy.ndarray, optional
            2D boolean mask selecting the patch pixels, instead of the disc
            of radius ``patch_radius`` centered on ``px``.

        Returns
        -------
        patch : numpy.ndarray
            (time, K) patches; all NaN if the patch crosses the frame edge.
        """
        if mask is not None:
            return self.cube[:, mask]
        offs = disk_offsets(self.patch_radius) + np.asarray(px, dtype=int)
        if (offs.min() < 0 or offs[:, 0].max() >= self.height or
                offs[:, 1].max() >= self.width):
            return np.full((self.num_frames, len(offs)), np.nan)
        return self.cube[:, offs[:, 0], offs[:, 1]]

    def al(self,
           hfl: Union[list, np.ndarray],
           Cfl_inv: Union[list, np.ndarray],
           method: Optional[str] = "") -> np.ndarray:
        """
        a = sum_l h_l^T C_l^-1 h_l, the sum over frames of a_l from Eq. 15 of
        [FLA18]_ (inverse variance of the flux estimate). ``method`` is
        unused, kept for backward compatibility.

        Parameters
        ----------
        hfl : array_like
            (time, K) PSF templates on the patches.
        Cfl_inv : array_like
            (time, K, K) inverse covariance matrices.
        """
        h = np.asarray(hfl, dtype=float)
        return np.einsum("lk,lkj,lj->", h, np.asarray(Cfl_inv), h)

    def bl(self, hfl: Union[list, np.ndarray],
           Cfl_inv: Union[list, np.ndarray],
           r_fl: Union[list, np.ndarray],
           m_fl: Union[list, np.ndarray],
           method: Optional[str] = "") -> np.ndarray:
        """
        b = sum_l h_l^T C_l^-1 (r_l - m_l), the sum over frames of b_l from
        Eq. 16 of [FLA18]_. ``method`` is unused, kept for backward
        compatibility.

        Parameters
        ----------
        hfl : array_like
            (time, K) PSF templates on the patches.
        Cfl_inv : array_like
            (time, K, K) inverse covariance matrices.
        r_fl : array_like
            (time, K) observed patches along the trajectory.
        m_fl : array_like
            (time, K) background means of these patches.
        """
        h = np.asarray(hfl, dtype=float)
        d = np.asarray(r_fl, dtype=float) - np.asarray(m_fl, dtype=float)
        return np.einsum("lk,lkj,lj->", h, np.asarray(Cfl_inv), d)

    # -------------------------------------------------------- flux / det ---
    def flux_estimate(self,
                      phi0s: np.ndarray,
                      eps: Optional[float] = 0.1,
                      initial_est: Optional[list] = None,
                      refine_position: bool = True,
                      max_iter: int = 10,
                      full_output: bool = False,
                      nproc: Optional[int] = 1) -> tuple:
        """
        Unbiased estimate of the flux of sources (Alg. 3 of [FLA18]_).

        The background statistics are re-learned with the current source
        model subtracted, alternately with the flux estimate, until the
        relative change of the flux is below ``eps``. The background mean is
        profiled out of the likelihood, which gives the fixed point of the
        alternating scheme, and its self-subtraction is accounted for in the
        uncertainties. Optionally, the sub-pixel position is refined at each
        iteration (Sect. 4.1 of [FLA20]_). See
        ``vip_hci.invprob.paco_asdi.PACOASDI.characterize``.

        Parameters
        ----------
        phi0s : numpy.ndarray
            (x, y) locations of the sources in pixels, e.g. from
            ``subpixel_threshold_detect``.
        eps : float
            Relative precision requirement of the iteration, in (0, 1).
        initial_est : list, optional
            Initial estimates of the fluxes, in PSF (contrast) units, e.g.
            from the ``flux`` map. Zero by default.
        refine_position : bool, optional
            Whether to also refine the sub-pixel positions.
        max_iter : int, optional
            Maximum number of iterations.
        full_output : bool, optional
            Also return the ``SourceEstimate`` of each source (positions in
            (y, x), with Cramer-Rao uncertainties).
        nproc : int or None, optional
            Number of processes, over sources. If None, half of the
            available CPUs.

        Returns
        -------
        ests : list
            Unbiased flux estimates, in units of the PSF (contrast units if
            the PSF is the normalised unsaturated star). Can be negative for
            spurious detections.
        stds : list
            Standard deviations of the flux estimates.
        norm : float
            Kept for backward compatibility: fluxes are already in PSF units,
            so this is 1.
        sources : list of SourceEstimate
            If ``full_output``.
        """
        xy = np.asarray(phi0s, dtype=float).reshape(-1, 2)
        init = None if initial_est is None else np.asarray(initial_est,
                                                           dtype=float)
        if self.rescaling_factor != 1 and not self._rescaled:
            self.rescale_cube_and_psf()
        engine = self._get_engine(self._engine.subpixel_psf
                                  if self._engine is not None else True)
        search = ((1.0, 0.5), (0.5, 0.25), (0.25, 0.125), (0.125, 0.05),
                  (0.05, 0.025)) if refine_position else ()
        sources = engine.characterize(xy[:, ::-1], smooth=False,
                                      max_iter=max_iter, tol=eps,
                                      search=search, sigma_radius=None,
                                      initial_flux=init, nproc=nproc)
        ests = [float(s.spectrum[0]) for s in sources]
        stds = [float(np.sqrt(s.spectrum_cov[0, 0])) for s in sources]
        if self.verbose:
            print("Extracted contrasts")
            print("-------------------")
            for s, f, e in zip(sources, ests, stds):
                print(f"x: {s.yx[1]:.2f}, y: {s.yx[0]:.2f}, "
                      f"flux: {f:.4e} +/- {e:.1e}")
        if full_output:
            return ests, stds, 1.0, sources
        return ests, stds, 1.0

    def subpixel_threshold_detect(self, snr_map: np.ndarray,
                                  threshold: float,
                                  mode: Optional[str] = 'lpeaks',
                                  bkg_sigma: Optional[float] = 5.0,
                                  matched_filter: Optional[bool] = False,
                                  mask: Optional[bool] = True,
                                  full_output: Optional[bool] = False,
                                  cpu: Optional[int] = 1,
                                  nproc: Optional[int] = None) -> np.ndarray:
        """ Wraps VIP.metrics.detection.detection, see that function for further
        documentation. Note that the output convention here is different - this
        function returns xx,yy.

        Parameters
        ----------
        snr_map : numpy ndarray, 2d
            Input frame.
        threshold : float
            S/N threshold for deciding whether the blob is a detection or not.
        mode : {'lpeaks', 'log', 'dog', 'snrmap', 'snrmapf'}, optional
            Sets with algorithm to use.
        bkg_sigma : int or float, optional
            The number standard deviations above the clipped median for setting
            the background level. Used when ``mode`` is either 'lpeaks', 'dog'
            or 'log'.
        matched_filter : bool, optional
            Whether to correlate with the psf of not.
        mask : bool, optional
            If True the central region (circular aperture of 2*FWHM radius) of
            the image will be masked out.
        full_output : bool, optional
            Whether to output just the coordinates of blobs that fulfill the
            SNR constraint or a table with all the blobs and the peak pixels
            and SNR.
        cpu, nproc : int, optional
            The number of processes for running the ``snrmap`` function
            (``cpu`` is the legacy name).

        Returns
        -------
        peaks : np.ndarray
            xx,yy values of the centers of local maxima above the provided
            threshold (transposed table if ``full_output``).
        """
        peaks = detection(np.nan_to_num(snr_map),
                          fwhm=self.fwhm,
                          psf=self.psf / np.nanmax(self.psf),
                          mode=mode,
                          bkg_sigma=bkg_sigma,
                          matched_filter=matched_filter,
                          mask=mask,
                          snr_thresh=threshold,
                          nproc=cpu if nproc is None else nproc,
                          plot=False,
                          debug=False,
                          full_output=full_output,
                          verbose=self.verbose)
        if full_output:
            return peaks.T
        return peaks

    def pixel_threshold_detection(
            self, snr_map: np.ndarray, threshold: float) -> np.ndarray:
        """
        Local maxima of the S/N map above a threshold, sorted by decreasing
        S/N.

        Parameters
        ----------
        snr_map : numpy.ndarray
            SNR map, b/sqrt(a) as computed by run()
        threshold: float
            Threshold for detection in sigma

        Returns
        -------
        locs : numpy.array
            (n, 2) array of (x, y) pixel locations of the maxima.
        """
        yx = find_local_maxima(snr_map, threshold,
                               size=max(3, int(round(self.fwhm))))
        return yx[:, ::-1]


class FastPACO(PACO):
    """
    Algorithm 2 of [FLA18]_: the background statistics are learned once per
    pixel, with the PSF model centered on the patch, and the detection terms
    are interpolated along the trajectories. Recommended for detection.
    """

    def _detection_maps(self, engine: PACOASDI, nproc: int) -> None:
        engine.compute_statistics(nproc=nproc)
        engine.compute_detection_maps()
        engine._a_maps = engine._b_maps = None  # free the precomputed terms


class FullPACO(PACO):
    """
    Algorithm 1 of [FLA18]_: for each tested position, the background
    statistics are learned at the nearest pixel of each frame position, and
    the PSF model is shifted to the sub-pixel source position. Slower than
    ``FastPACO``, but without the smoothing of the interpolation. Memory is
    bounded by processing the field in radial bands.
    """

    def _detection_maps(self, engine: PACOASDI, nproc: int) -> None:
        engine.compute_detection_maps(exact=True, nproc=nproc)


def _nproc(nproc: Optional[int], cpu: Optional[int]) -> int:
    """Resolve the deprecated ``cpu`` argument."""
    if cpu is not None:
        warnings.warn("`cpu` is deprecated, use `nproc` instead.",
                      DeprecationWarning, stacklevel=3)
        return cpu
    return _nproc_default(nproc)


# ---------------------------------------------------------------------------
# Legacy functions, kept for backward compatibility. The implementation used
# by the classes is in ``vip_hci.invprob.utils_paco``.
# ---------------------------------------------------------------------------
def compute_statistics_at_pixel(
        patch: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Mean and inverse shrunk covariance (Eqs. 7-12 of [FLA18]_) of a column
    of patches.

    Parameters
    ----------
    patch : numpy.ndarray
        (time, K) flattened patches centered on the same pixel throughout the
        image stack.
    """
    if patch is None:
        return None, None
    m, Cinv, _, _ = learn_background(np.asarray(patch)[None, None])
    return m[0, 0], Cinv[0]


def covariance(rho: np.ndarray, S: np.ndarray, F: np.ndarray) -> np.ndarray:
    """
    Shrinkage covariance matrix C = (1 - rho) S + rho F, Eq. 7 of [FLA18]_.

    Parameters
    ----------
    rho : float
        Shrinkage factor weight
    S : numpy.ndarray
        Sample covariance matrix
    F : numpy.ndarray
        Diagonal of sample covariance matrix
    """
    return (1.0 - rho) * S + rho * F


def sample_covariance(r: np.ndarray, m: np.ndarray,
                      T: np.ndarray) -> np.ndarray:
    """
    Sample covariance matrix S = (1/T) sum_l (r_l - m)(r_l - m)^T, Eq. 8 of
    [FLA18]_.

    Parameters
    ----------
    r : numpy.ndarray
        (T, K) observed patches.
    m : numpy.ndarray
        (K,) mean patch.
    T : int
        Number of temporal frames
    """
    d = np.asarray(r, dtype=float) - m
    return d.T @ d / T


def diagsample_covariance(S: np.ndarray) -> np.ndarray:
    """
    F: diagonal part of the sample covariance matrix.
    """
    return np.diag(np.diag(S))


def shrinkage_factor(S: np.ndarray, T: np.ndarray) -> float:
    """
    Shrinkage factor rho of Eq. 12 of [FLA18]_, clipped to [0, 1].

    Parameters
    ----------
    S : numpy.ndarray
        Sample covariance matrix
    T : int
        Number of temporal frames
    """
    return float(_shrinkage_factor(S, T))


def get_rotated_pixel_coords(x: np.ndarray,
                             y: np.ndarray,
                             p0: Tuple[int, int],
                             angles: np.ndarray,
                             astro_convention: Optional[bool] = False
                             ) -> np.ndarray:
    """
    Positions in each frame of a source located at a pixel of the derotated
    frame, following the VIP derotation convention (as
    ``vip_hci.fm.cube_inject_companions``).

    Parameters
    ----------
    x, y : numpy.ndarray
        Coordinate grids of the frame; only their shape is used (the star is
        at ``vip_hci.var.frame_center``).
    p0 : (int,int)
        (row, column) of the source in the derotated frame.
    angles : numpy.ndarray
        Derotation angles of the frames, in degrees.
    astro_convention : bool, optional
        Unused, kept for backward compatibility.

    Returns
    -------
    xy : numpy.ndarray
        (n_frames, 2) array of (x, y) positions.
    """
    center = frame_center(np.empty(np.shape(x)))
    yx = np.array([frame_positions(p0, a, 1.0, center)[0]
                   for a in np.atleast_1d(angles)])
    return yx[:, ::-1]


def create_boolean_circular_mask(shape: np.ndarray,
                                 radius: Optional[int] = 4,
                                 center: Optional[Tuple[int, int]] = None
                                 ) -> np.ndarray:
    """
    Returns a 2D boolean mask given some radius and location

    Parameters
    ----------
    shape : numpy.ndarray
        Shape of a 2D numpy array
    radius : int
        Radius of the mask in pixels
    center : (int,int)
        (row, column) of the center of the mask; None defaults to the
        center of the frame (``vip_hci.var.frame_center``).

    Returns
    -------
    mask : numpy.ndarray
        Boolean mask of shape ``shape``, True within ``radius`` of
        ``center``.
    """
    h, w = shape[0], shape[1]
    if center is None:
        center = frame_center(np.empty((h, w)))
    if radius is None:
        radius = min(center[0], center[1], h - center[0], w - center[1])
    Y, X = np.ogrid[:h, :w]
    return (Y - center[0])**2 + (X - center[1])**2 <= radius**2
