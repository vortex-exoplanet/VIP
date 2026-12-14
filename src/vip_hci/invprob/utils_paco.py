"""
Shared building blocks for the PACO family of algorithms: ADI PACO [FLA18]_
and PACO ASDI [FLA20]_.

Conventions
-----------
- Positions are (y, x) pixel coordinates, as elsewhere in VIP.
- Patches are discs of ``K`` pixels, flattened in row-major order. A patch
  "at pixel n" is centred on n.
- Patch stacks have shape (n_pixels, n_channels, n_frames, K). ADI data is the
  special case n_channels = 1.
- A source at sky position phi0 (derotated frame) appears in frame t of
  channel l at ``center + zoom[l] * R(angle[t]) (phi0 - center)``, matching
  ``vip_hci.fm.cube_inject_companions``.
"""

__author__ = "Evert Nasedkin"
__all__ = ["disk_offsets",
           "pad_cube",
           "extract_patches",
           "shrinkage_factor",
           "shrink_covariance",
           "learn_background",
           "PSFSampler",
           "frame_positions",
           "trajectory",
           "trajectory_jacobian",
           "bilinear_weights",
           "sample_map",
           "find_local_maxima"]

from typing import Optional
from typing import Tuple

import numpy as np
from scipy import ndimage

from ..var.coords import frame_center


# ---------------------------------------------------------------- patches ---
def disk_offsets(radius: float) -> np.ndarray:
    """
    Integer (dy, dx) offsets of the pixels of a disc-shaped patch.

    Parameters
    ----------
    radius : float
        Patch radius in pixels. Pixels with dy**2 + dx**2 <= radius**2 are kept.

    Returns
    -------
    offsets : numpy.ndarray
        (K, 2) array of offsets, row-major order.
    """
    r = int(np.floor(radius))
    dy, dx = np.mgrid[-r:r + 1, -r:r + 1]
    keep = dy**2 + dx**2 <= radius**2
    return np.column_stack((dy[keep], dx[keep]))


def pad_cube(cube: np.ndarray, pad: int) -> np.ndarray:
    """
    NaN-pad the two last (spatial) axes, so that every pixel has a full patch.
    Patches overlapping the padding are flagged invalid downstream. Floating
    point inputs keep their precision (float32 data is not doubled in size).
    """
    cube = np.asarray(cube)
    dtype = cube.dtype if np.issubdtype(cube.dtype, np.floating) else float
    out = np.full(cube.shape[:-2] + (cube.shape[-2] + 2 * pad,
                                     cube.shape[-1] + 2 * pad),
                  np.nan, dtype=dtype)
    out[..., pad:out.shape[-2] - pad, pad:out.shape[-1] - pad] = cube
    return out


def extract_patches(padded: np.ndarray,
                    pixels: np.ndarray,
                    offsets: np.ndarray,
                    pad: int) -> np.ndarray:
    """
    Extract the patches centred on a set of pixels, for all leading axes.

    Parameters
    ----------
    padded : numpy.ndarray
        Output of ``pad_cube``, shape (..., ny + 2 pad, nx + 2 pad).
    pixels : numpy.ndarray
        (P, 2) integer (y, x) patch centres, in unpadded coordinates. Centres
        outside the frame give all-NaN patches.
    offsets : numpy.ndarray
        (K, 2) offsets from ``disk_offsets``.
    pad : int
        Padding used in ``pad_cube``.

    Returns
    -------
    patches : numpy.ndarray
        Shape (P, ..., K), same dtype as ``padded``.
    """
    pixels = np.asarray(pixels, dtype=int).reshape(-1, 2)
    ny, nx = padded.shape[-2] - 2 * pad, padded.shape[-1] - 2 * pad
    inside = ((pixels[:, 0] >= 0) & (pixels[:, 0] < ny) &
              (pixels[:, 1] >= 0) & (pixels[:, 1] < nx))
    safe = np.where(inside[:, None], pixels, 0)
    yy = safe[:, None, 0] + offsets[None, :, 0] + pad
    xx = safe[:, None, 1] + offsets[None, :, 1] + pad
    patches = np.moveaxis(padded[..., yy, xx], -2, 0)
    if not inside.all():
        patches[~inside] = np.nan
    return patches


# ------------------------------------------------------------- statistics ---
def shrinkage_factor(S: np.ndarray, n_eff) -> np.ndarray:
    """
    Data-driven shrinkage weight rho: Eq. 12 of [FLA18]_, Alg. 2 of [FLA20]_.
    Batched over the leading axes of ``S``; clipped to [0, 1].

    Parameters
    ----------
    S : numpy.ndarray
        (..., K, K) sample covariance matrices.
    n_eff : float or numpy.ndarray
        (Equivalent) number of samples used to compute ``S``.
    """
    diag = np.diagonal(S, axis1=-2, axis2=-1)
    tr_s2 = np.sum(S * S, axis=(-2, -1))  # tr(S^2), S symmetric
    tr_s = np.sum(diag, axis=-1)
    sum_d2 = np.sum(diag**2, axis=-1)
    num = tr_s2 + tr_s**2 - 2 * sum_d2
    den = (np.asarray(n_eff) + 1) * (tr_s2 - sum_d2)
    with np.errstate(divide="ignore", invalid="ignore"):
        rho = np.where(den > 0, num / den, 1.0)  # diagonal S: nothing to shrink
    return np.clip(rho, 0.0, 1.0)


def shrink_covariance(S: np.ndarray, n_eff) -> np.ndarray:
    """
    Shrinkage covariance estimator C = (1 - rho) S + rho diag(S), Eq. 7 of
    [FLA18]_. Batched over the leading axes of ``S``.
    """
    rho = shrinkage_factor(S, n_eff)[..., None, None]
    C = (1 - rho) * S
    idx = np.arange(S.shape[-1])
    C[..., idx, idx] = S[..., idx, idx]
    return C


def _weighted_mean(r: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Mean patch per channel, weighted over frames. r (P,L,T,K), w (P,L,T)."""
    norm = w.sum(axis=2)[..., None]
    with np.errstate(divide="ignore", invalid="ignore"):
        m = np.einsum("plt,pltk->plk", w, r) / norm
    return np.where(norm > 0, m, 0.0)


def _shrunk_covariance(r: np.ndarray, m: np.ndarray, w: np.ndarray,
                       valid: np.ndarray, n_valid: np.ndarray) -> np.ndarray:
    """Weighted sample covariance (normalised by the number of valid patches)
    followed by shrinkage with the equivalent number of patches."""
    P, L, T, K = r.shape
    # sqrt(w)-weighted residuals: S = d^T d needs a single scratch array
    d = r - m[:, :, None]
    d *= np.sqrt(np.where(valid, w, 0.0))[..., None]
    d = d.reshape(P, L * T, K)
    S = np.swapaxes(d, 1, 2) @ d
    S /= np.maximum(n_valid, 1)[:, None, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        n_eff = w.sum(axis=(1, 2))**2 / (w**2).sum(axis=(1, 2))
    return shrink_covariance(S, np.nan_to_num(n_eff))


def _safe_inv(C: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """Batched inverse; non-usable pixels get the identity."""
    C = np.where(ok[:, None, None], C, np.eye(C.shape[-1]))
    return np.linalg.inv(C)


def learn_background(patches: np.ndarray,
                     robust: bool = False,
                     tol: float = 1e-3,
                     max_iter: int = 15
                     ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Learn the local background model from stacks of patches, one stack per
    pixel. Patches containing NaNs are ignored.

    With ``robust=False`` this is the PACO model of [FLA18]_ (Eqs. 7-12): a
    mean per channel and a shrunk spatial covariance, with unit scaling
    factors. With ``robust=True`` it is Alg. 1 of [FLA20]_: patch-specific
    scaling factors sigma^2[l, t] are estimated jointly by fixed-point
    iteration, and samples are weighted by 1/sigma^2. Pixels stop iterating
    individually once converged.

    Parameters
    ----------
    patches : numpy.ndarray
        (P, L, T, K) patches, all centred on the same pixel for each of the P
        stacks. L = 1 for ADI.
    robust : bool, optional
        Whether to estimate the scaling factors (Alg. 1 of [FLA20]_).
    tol : float, optional
        Convergence threshold on the relative change of sigma.
    max_iter : int, optional
        Maximum number of fixed-point iterations (robust mode only).

    Returns
    -------
    m : numpy.ndarray
        (P, L, K) mean patch per channel.
    Cinv : numpy.ndarray
        (P, K, K) inverse of the shrunk spatial covariance.
    sigma2 : numpy.ndarray
        (P, L, T) scaling factors; ``inf`` for invalid patches, so that their
        weight 1/sigma2 vanishes.
    ok : numpy.ndarray
        (P,) bool, False where too few valid patches were available.
    """
    P, L, T, K = patches.shape
    valid = np.all(np.isfinite(patches), axis=-1)
    r = np.where(valid[..., None], patches, 0.0).astype(float, copy=False)
    n_valid = valid.sum(axis=(1, 2))
    ok = n_valid >= 2

    w = valid.astype(float)
    sigma2 = np.where(valid, 1.0, np.inf)
    m = _weighted_mean(r, w)

    if not robust:
        C = _shrunk_covariance(r, m, w, valid, n_valid)
    else:
        C = np.broadcast_to(np.eye(K), (P, K, K)).copy()
        active = np.flatnonzero(ok)
        for _ in range(max_iter):
            if active.size == 0:
                break
            sel = slice(None) if active.size == P else active
            ra, va, Ca = r[sel], valid[sel], C[sel]
            # Step 1: scaling factors from the spatially whitened residuals
            trace = np.trace(Ca, axis1=1, axis2=2)
            good = trace > 0
            Ca *= (K / np.where(good, trace, 1))[:, None, None]
            d = (ra - m[sel][:, :, None]).reshape(len(Ca), L * T, K)
            q = np.sum((d @ _safe_inv(Ca, good)) * d, axis=-1)
            del d
            s2 = np.where(va, np.maximum(q.reshape(-1, L, T) / K, 1e-300),
                          np.inf)
            with np.errstate(invalid="ignore"):
                change = np.abs(np.sqrt(s2 / sigma2[sel]) - 1)
            sigma2[sel] = s2
            wa = np.where(va, 1 / s2, 0.0)
            w[sel] = wa
            # Step 2: weighted mean patches
            ma = _weighted_mean(ra, wa)
            m[sel] = ma
            # Step 3: weighted covariance and shrinkage
            C[sel] = _shrunk_covariance(ra, ma, wa, va, n_valid[sel])
            converged = np.all(np.where(va, change, 0) < tol, axis=(1, 2))
            active = active[~converged]

    trace = np.trace(C, axis1=1, axis2=2)
    ok &= trace > 0
    # Tiny ridge guards against exactly singular covariances (e.g. flat data)
    idx = np.arange(K)
    C[:, idx, idx] += 1e-10 * trace[:, None] / K
    return m, _safe_inv(C, ok), sigma2, ok


# -------------------------------------------------------------------- PSF ---
class PSFSampler:
    """
    Off-axis PSF models sampled on a disc patch, for a source at an arbitrary
    sub-pixel offset from the patch centre.

    The PSFs are evaluated once with cubic splines on a grid oversampled by
    ``oversample``; samples are then bilinear lookups in that table, which is
    much faster than evaluating the splines for every sample.

    Parameters
    ----------
    psfs : numpy.ndarray
        (L, ny, nx) PSF images (or a single 2D image), centred on
        ``vip_hci.var.frame_center``.
    offsets : numpy.ndarray
        (K, 2) patch offsets from ``disk_offsets``.
    oversample : int, optional
        Oversampling factor of the lookup table.
    """

    def __init__(self, psfs: np.ndarray, offsets: np.ndarray,
                 oversample: int = 10) -> None:
        psfs = np.asarray(psfs, dtype=float)
        if psfs.ndim == 2:
            psfs = psfs[None]
        n_ch, ny, nx = psfs.shape
        self.offsets = offsets
        self.oversample = oversample
        self.centre = np.array(frame_center(psfs[0]), dtype=float)
        gy = np.arange((ny - 1) * oversample + 1) / oversample
        gx = np.arange((nx - 1) * oversample + 1) / oversample
        coords = np.array(np.meshgrid(gy, gx, indexing="ij"))
        # Zero border: lookups outside the PSF frame return 0
        self._table = np.zeros((n_ch, len(gy) + 2, len(gx) + 2))
        for ch, p in enumerate(psfs):
            self._table[ch, 1:-1, 1:-1] = ndimage.map_coordinates(
                p, coords, order=3, mode="grid-constant", cval=0.0)
        # Beyond this offset a source no longer overlaps the patch
        self.reach = np.max(np.abs(offsets)) + max(ny, nx) / 2 + 1

    def __len__(self) -> int:
        return self._table.shape[0]

    def sample(self, channel, shifts: np.ndarray) -> np.ndarray:
        """
        PSF sampled on the patch, h(theta_k - phi).

        Parameters
        ----------
        channel : int or numpy.ndarray
            Channel index, or integer array broadcastable to
            ``shifts.shape[:-1]``.
        shifts : numpy.ndarray
            (..., 2) source positions relative to the patch centre (phi - n).

        Returns
        -------
        h : numpy.ndarray
            (..., K) sampled PSF models.
        """
        shifts = np.asarray(shifts, dtype=float)
        ch = np.broadcast_to(np.asarray(channel), shifts.shape[:-1])
        n_ch, nu, nv = self._table.shape
        pos = (self.centre + self.offsets -
               shifts[..., None, :]) * self.oversample + 1   # (..., K, 2)
        u0 = np.clip(np.floor(pos[..., 0]), 0, nu - 2).astype(np.intp)
        v0 = np.clip(np.floor(pos[..., 1]), 0, nv - 2).astype(np.intp)
        fu = np.clip(pos[..., 0] - u0, 0, 1)
        fv = np.clip(pos[..., 1] - v0, 0, 1)
        base = (ch[..., None] * nu + u0) * nv + v0
        t = self._table.ravel()
        return ((1 - fu) * ((1 - fv) * t[base] + fv * t[base + 1]) +
                fu * ((1 - fv) * t[base + nv] + fv * t[base + nv + 1]))

    def gradient(self, channel, shifts: np.ndarray) -> np.ndarray:
        """
        Derivative of ``sample`` w.r.t. the source position (central
        differences over one table step). Returns (..., K, 2), last axis
        (d/dy, d/dx).
        """
        shifts = np.asarray(shifts, dtype=float)
        step = 1.0 / self.oversample
        grads = [(self.sample(channel, shifts + e) -
                  self.sample(channel, shifts - e)) / (2 * step)
                 for e in np.eye(2) * step]
        return np.stack(grads, axis=-1)


# --------------------------------------------------------------- geometry ---
def frame_positions(yx0: np.ndarray, angle: float, zoom: float,
                    center: Tuple[float, float]) -> np.ndarray:
    """
    Positions in one frame of sources at sky positions ``yx0``: rotation by
    the derotation angle (VIP convention), then speckle-alignment zoom.

    Parameters
    ----------
    yx0 : numpy.ndarray
        (M, 2) sky positions (derotated frame).
    angle : float
        Derotation angle of the frame, in degrees.
    zoom : float
        Spectral rescaling factor of the channel (1 for ADI).
    center : tuple
        (y, x) position of the star.

    Returns
    -------
    yx : numpy.ndarray
        (M, 2) positions in the frame.
    """
    center = np.asarray(center, dtype=float)
    d = np.asarray(yx0, dtype=float).reshape(-1, 2) - center
    c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
    rot = np.column_stack((d[:, 0] * c - d[:, 1] * s,
                           d[:, 0] * s + d[:, 1] * c))
    return center + zoom * rot


def trajectory(yx0: np.ndarray, angles: np.ndarray, zooms: np.ndarray,
               center: Tuple[float, float]) -> np.ndarray:
    """
    Apparent positions of sources in every frame and channel.

    Parameters
    ----------
    yx0 : numpy.ndarray
        (2,) sky position of one source, or (M, 2) for several.

    Returns
    -------
    traj : numpy.ndarray
        (L, T, 2) positions for one source, (M, L, T, 2) for several;
        L = len(zooms), T = len(angles).
    """
    yx0 = np.asarray(yx0, dtype=float)
    center = np.asarray(center, dtype=float)
    d = yx0.reshape(-1, 2) - center
    a = np.deg2rad(np.asarray(angles, dtype=float))
    c, s = np.cos(a), np.sin(a)
    rot = np.stack((d[:, None, 0] * c - d[:, None, 1] * s,
                    d[:, None, 0] * s + d[:, None, 1] * c), axis=-1)
    zooms = np.asarray(zooms, dtype=float)
    traj = center + zooms[None, :, None, None] * rot[:, None]
    return traj[0] if yx0.ndim == 1 else traj


def trajectory_jacobian(angles: np.ndarray, zooms: np.ndarray) -> np.ndarray:
    """
    d(position in frame) / d(sky position), shape (L, T, 2, 2), for the
    Cramer-Rao bounds.
    """
    a = np.deg2rad(np.asarray(angles, dtype=float))
    c, s = np.cos(a), np.sin(a)
    rot = np.stack((np.stack((c, -s), -1), np.stack((s, c), -1)), -2)
    return np.asarray(zooms, dtype=float)[:, None, None, None] * rot[None]


# -------------------------------------------------------------------- maps ---
def bilinear_weights(coords: np.ndarray,
                     shape: Tuple[int, int]) -> Tuple[np.ndarray, np.ndarray]:
    """
    Flat indices and weights of the bilinear interpolation of a map of shape
    ``shape`` at (y, x) ``coords`` (2, M). Computed once, they can be applied
    to several maps sampled at the same coordinates. Points outside the map
    get NaN weights.

    Returns
    -------
    idx, w : numpy.ndarray
        (4, M) flat indices and weights.
    """
    y, x = coords
    ny, nx = shape
    inside = (y >= 0) & (y <= ny - 1) & (x >= 0) & (x <= nx - 1)
    y0 = np.clip(np.floor(y), 0, ny - 2).astype(np.intp)
    x0 = np.clip(np.floor(x), 0, nx - 2).astype(np.intp)
    fy, fx = y - y0, x - x0
    i = y0 * nx + x0
    idx = np.stack((i, i + 1, i + nx, i + nx + 1))
    w = np.stack(((1 - fy) * (1 - fx), (1 - fy) * fx,
                  fy * (1 - fx), fy * fx))
    w[:, ~inside] = np.nan
    return idx, w


def sample_map(image: np.ndarray, coords: np.ndarray = None,
               weights: Optional[Tuple[np.ndarray, np.ndarray]] = None
               ) -> np.ndarray:
    """
    Bilinear interpolation of a map, at (y, x) ``coords`` (2, M) or with
    precomputed ``bilinear_weights``. Returns NaN wherever a NaN pixel (with
    non-zero weight), or the outside of the map, contributes.
    """
    idx, w = (bilinear_weights(coords, image.shape) if weights is None
              else weights)
    vals = image.ravel()[idx]
    return np.sum(np.where(w != 0, w * vals, 0.0), axis=0)


def find_local_maxima(snr: np.ndarray, threshold: float,
                      size: Optional[int] = 3) -> np.ndarray:
    """
    Local maxima of a detection map above a threshold, sorted by decreasing
    value.

    Parameters
    ----------
    snr : numpy.ndarray
        2D detection map (NaNs are ignored).
    threshold : float
        Detection threshold.
    size : int, optional
        Size of the maximum filter, typically ~ the FWHM.

    Returns
    -------
    yx : numpy.ndarray
        (n, 2) positions of the maxima (centroid of flat-topped maxima).
    """
    img = np.where(np.isfinite(snr), snr, -np.inf)
    peaks = (img == ndimage.maximum_filter(img, size=size)) & (img > threshold)
    labels, n = ndimage.label(peaks)
    if n == 0:
        return np.empty((0, 2))
    yx = np.array(ndimage.center_of_mass(peaks, labels, range(1, n + 1)))
    vals = ndimage.maximum(img, labels, range(1, n + 1))
    return yx[np.argsort(vals)[::-1]]
