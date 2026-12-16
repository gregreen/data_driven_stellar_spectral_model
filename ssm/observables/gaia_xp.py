"""Gaia BP/RP spectra: a linear projection of the incident flux density.

Prediction
----------
Gaia's XP coefficients are an essentially **linear** function of the source
spectrum,

    c = P f_lambda ,

one projection matrix per instrument (BP, RP).  ``f_lambda`` is the model
spectrum on the model grid, in W m^-2 nm^-1; ``c`` is the vector of
``basis-function amplitudes`` the archive reports -- 51 for BP and 55 for RP.
These are *not* flux densities at sample wavelengths, and they are not
interchangeable with a spectrum: recovering the latter from the former is an
ill-posed inverse (regularised, it gives a spectrum good to R ~ 20-50).

``P`` is the **mean of the DR4 instrument-model ensemble**, so it is linear by
construction: Gaia does not deliver one instrument model but an ensemble of
them, and the mean of a set of linear maps is linear.  GaiaXPy's simulator
does appear to add a constant, but that is its DR4 output correction rather
than part of the projection, and the archive's coefficients never received it
-- see ``ModelConfig.xp_use_offset`` and ``scripts/xp_correction_coverage.py``.
Calling the map linear is therefore exact for the operator this module uses;
the constant was an artefact of the simulator's wrapper.

Because ``P`` is precomputed, the prediction is one matmul -- cheap, exact, and
independent of the network.

**The real matrices are built by :mod:`ssm.xp_projection`**, which reads the
ensemble straight out of GaiaXPy (``ssm.gaia_ensemble``) and writes
``P_bp.npy`` / ``P_rp.npy`` (one column per model grid point, zeros outside
300-1200 nm).  This module loads those files when they are present.
:func:`projection_matrix` keeps a box-car fallback for the case where they have
not been built yet -- that fallback is *not* the instrument operator and must
not be used for a real fit; it exists so that the likelihood and the plumbing
can be exercised offline.

    $ ssm xp-projection        # writes data/gaia_xp/P_{bp,rp}.npy

Likelihood
----------
The archive publishes a per-source covariance ``C`` in coefficient space, and
the full correlation matrix, which is strongly non-diagonal: the coefficients
are not independent measurements, and treating them as such would over-weight
directions the instrument cannot resolve.

    r = L (c_obs - P f - zp_xp),  with C^-1 = L^T L.

``zp_xp`` is the per-instrument offset that absorbs ``b`` along with the
absolute flux calibration.

:func:`residual` returns ``r`` and never re-evaluates the spectral model: it
reads ``spectrum.ln_f`` from the shared ``Spectrum`` (see
``observables/base.py``), so one model evaluation serves every observable.

What the fit uses is :func:`block`, which makes each instrument a **Student-t**
over its whole coefficient vector (``d = 51`` for BP, ``55`` for RP) with the
covariance

    C_eff = scale^2 C_archive + floor^2 diag(c_obs^2)

and a degrees-of-freedom ``nu``.  BP and RP are different observables, so each
has its own ``scale``, ``floor`` and ``nu`` (``GlobalParams.xp_calib``) and its
own magnitude offset (``GlobalParams.xp_zp``).  The floor is a *fractional* error
on each coefficient, which is what the model's misfit looks like at XP's
precision; it is bounded below (:data:`XP_FLOOR_MIN`) so that the float32
Cholesky of the archive's nearly singular covariances always succeeds.

A star without a BP (or RP) spectrum contributes nothing for that instrument.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from ..config import DATA_DIR

#: 1e-16 erg s^-1 cm^-2 A^-1 (the model's internal flux unit) in W m^-2 nm^-1.
FLUX_UNIT_W_M2_NM = 1.0e-18

#: Where ``ssm.xp_projection`` writes ``P_bp.npy`` and ``P_rp.npy``.
PROJECTION_DIR = DATA_DIR / "gaia_xp"


def box_projection(lam_model: np.ndarray, lam_samples: np.ndarray) -> np.ndarray:
    """Box-car sampling matrix ``(n_sample, n_wave)``.

    Row ``i`` is 1 for the model bins inside sample ``i``'s interval, normalised
    so the row sums to one -- i.e. a flux-density average over the sample.
    Placeholder for the real XP projection matrices.
    """
    lam_model = np.asarray(lam_model, dtype=float)
    lam_samples = np.asarray(lam_samples, dtype=float)
    n_sample = len(lam_samples)

    edges = np.empty(n_sample + 1)
    edges[1:-1] = 0.5 * (lam_samples[:-1] + lam_samples[1:])
    edges[0] = lam_samples[0] - (edges[1] - lam_samples[0])
    edges[-1] = lam_samples[-1] + (lam_samples[-1] - edges[-2])

    centers = lam_model[None, :]
    inside = (centers >= edges[:-1, None]) & (centers < edges[1:, None])
    weights = inside.astype(float)
    row_sum = weights.sum(axis=1, keepdims=True)
    # Samples that no model bin falls into stay empty (all-zero row); the rest
    # become averages rather than sums.
    with np.errstate(invalid="ignore", divide="ignore"):
        weights = np.where(row_sum > 0, weights / row_sum, 0.0)
    return weights


def projection_matrix(
    kind: str,
    lam_model: np.ndarray,
    lam_samples: np.ndarray,
    path: Optional[Path] = None,
) -> np.ndarray:
    """Projection matrix for ``kind`` (``'bp'`` or ``'rp'``).

    A file at ``path`` (or ``data/gaia_xp/P_<kind>.npy``) wins; otherwise the
    placeholder box-car matrix is returned.
    """
    for candidate in (
        Path(path) if path is not None else None,
        PROJECTION_DIR / f"P_{kind}.npy",
        PROJECTION_DIR / f"P_{kind}.npz",
    ):
        if candidate is None or not candidate.exists():
            continue
        loaded = np.load(candidate)
        if isinstance(loaded, np.lib.npyio.NpzFile):
            key = next(iter(loaded.files))
            loaded = loaded[key]
        matrix = np.asarray(loaded, dtype=float)
        if matrix.shape[1] != len(lam_model):
            raise ValueError(
                f"{candidate} has shape {matrix.shape}, but the model grid has "
                f"{len(lam_model)} bins"
            )
        return matrix
    return box_projection(lam_model, lam_samples)


def predicted_flux(
    spectrum, lam_samples: np.ndarray, kind: str, path: Optional[Path] = None
) -> np.ndarray:
    """``c_pred = P f_lambda`` from the shared spectrum evaluation."""
    import jax.numpy as jnp

    lam_model = np.asarray(spectrum.lam, dtype=float)
    matrix = projection_matrix(kind, lam_model, np.asarray(lam_samples), path)
    flux = jnp.exp(spectrum.ln_f) * FLUX_UNIT_W_M2_NM
    return jnp.asarray(matrix) @ flux


@dataclass
class XPObservation:
    """One star's BP or RP measurement, in sample space."""

    flux: np.ndarray           # (n_sample,)
    covariance: np.ndarray     # (n_sample, n_sample)
    wavelength: np.ndarray     # (n_sample,)

    @property
    def cholesky(self) -> np.ndarray:
        """Lower Cholesky factor of the covariance (jittered if needed)."""
        cov = np.asarray(self.covariance, dtype=float)
        scale = np.sqrt(np.maximum(np.diag(cov), 1e-30))
        jitter = 1e-12 * (scale[:, None] * scale[None, :])
        for _ in range(6):
            try:
                return np.linalg.cholesky(cov + jitter)
            except np.linalg.LinAlgError:
                jitter = jitter * 10.0
        raise np.linalg.LinAlgError("XP covariance is not positive definite")


def residual(
    spectrum,
    obs: XPObservation,
    kind: str,
    path: Optional[Path] = None,
):
    """Whitened residual ``L^-1 (c_obs - c_pred)``, shape ``(n_sample,)``."""
    import jax.numpy as jnp

    pred = predicted_flux(spectrum, obs.wavelength, kind, path)
    chol = obs.cholesky
    # L is lower triangular: solving is both cheaper and more stable than
    # inverting, and JAX differentiates through it.
    diff = jnp.asarray(obs.flux) - pred
    import jax.scipy.linalg as jsl

    return jsl.solve_triangular(jnp.asarray(chol), diff, lower=True)


def observations_from_coefficients(
    data: Dict[str, np.ndarray], row: int
) -> Dict[str, XPObservation]:
    """Observations from the *coefficient* columns of ``download-xp``.

    This is the native space of the archive: the measurement is the coefficient
    vector ``c`` and the covariance is built from the quoted errors and the
    packed correlations.  ``wavelength`` then only tells the placeholder
    projection where the samples sit; a real ``P_<kind>.npy`` ignores it.
    """
    from ..gaia_xp import coefficient_covariance, coefficient_wavelengths

    out: Dict[str, XPObservation] = {}
    for kind in ("bp", "rp"):
        coefficients = data.get(f"{kind}_coefficients")
        if coefficients is None:
            continue
        row_coefficients = np.asarray(coefficients[row], dtype=float)
        if not np.all(np.isfinite(row_coefficients)):
            continue
        covariance = np.asarray(coefficient_covariance(data, kind, row), dtype=float)
        if covariance.shape != (len(row_coefficients), len(row_coefficients)):
            continue
        if not np.all(np.isfinite(covariance)):
            continue
        out[kind] = XPObservation(
            flux=row_coefficients,
            covariance=covariance,
            wavelength=coefficient_wavelengths(kind, len(row_coefficients)),
        )
    return out


def observations_from_table(
    data: Dict[str, np.ndarray], row: int
) -> Dict[str, XPObservation]:
    """``{'bp': XPObservation, 'rp': XPObservation}`` for one row of the table.

    Sampled-flux columns (``bp_flux``/``bp_cov``/``bp_wavelength``) are used when
    present; otherwise the continuous-representation columns that
    ``ssm download-xp`` writes are read (see
    :func:`observations_from_coefficients`).
    """
    out: Dict[str, XPObservation] = {}
    for kind in ("bp", "rp"):
        flux = data.get(f"{kind}_flux")
        cov = data.get(f"{kind}_cov")
        wave = data.get(f"{kind}_wavelength")
        if flux is None or cov is None or wave is None:
            continue
        row_flux = np.asarray(flux[row], dtype=float)
        row_cov = np.asarray(cov[row], dtype=float)
        if row_flux.ndim != 1 or row_cov.shape != (len(row_flux), len(row_flux)):
            continue
        if not (np.all(np.isfinite(row_flux)) and np.all(np.isfinite(row_cov))):
            continue
        out[kind] = XPObservation(
            flux=row_flux,
            covariance=row_cov,
            wavelength=np.asarray(wave, dtype=float),
        )
    if out:
        return out
    return observations_from_coefficients(data, row)


# ---------------------------------------------------------------------------
# The batched likelihood block
# ---------------------------------------------------------------------------
#: ``XP_KINDS`` order fixes the index into ``GlobalParams.xp_zp``.
_KIND_INDEX = {"bp": 0, "rp": 1}


@dataclass(frozen=True)
class Projection:
    """The operator for one instrument, on the model grid."""

    kind: str
    matrix: np.ndarray   # (n_coeff, stop - start), linear part P
    start: int           # first model grid point the operator covers
    stop: int            # one past the last
    offset: np.ndarray   # (n_coeff,), the affine constant b = S(0)
    wavelength_angstrom: np.ndarray = None  # (stop - start,) grid of the columns

    @property
    def n_coeff(self) -> int:
        return self.matrix.shape[0]

    @property
    def zp_index(self) -> int:
        return _KIND_INDEX[self.kind]


_PROJECTION_CACHE: Dict[str, Projection] = {}


def load_projection(
    kind: str, path: Optional[Path] = None, *, config=None
) -> Projection:
    """Read ``projection.npz`` (written by :mod:`ssm.xp_projection`) once.

    The stored operator remains on the full model-grid support so it can stay
    the validated GaiaXPy ensemble mean; the applied instrument window comes
    from ``ModelConfig.xp_range_{kind}_nm`` and is sliced here by
    :func:`restrict_to_range`.

    The affine constant is zeroed when ``config.xp_use_offset`` is False, the
    default: it belongs to simulated coefficient space and the archive's
    coefficients do not carry it.  Applying it here rather than inside
    :func:`block` keeps the probability function free of Python control flow, so
    it stays jittable, and keeps the fit and the diagnostic panels on the same
    forward model.
    """
    if config is None:
        from ..config import ModelConfig

        config = ModelConfig()
    use_offset = bool(config.xp_use_offset)
    window = tuple(float(v) for v in getattr(config, f"xp_range_{kind}_nm"))

    key = f"{kind}:{path}:{use_offset}:{window}"
    if key in _PROJECTION_CACHE:
        return _PROJECTION_CACHE[key]
    source = Path(path) if path is not None else PROJECTION_DIR / "projection.npz"
    data = np.load(source)
    start, stop = (int(v) for v in data["model_slice"])
    offset = np.asarray(data[f"{kind}_offset"], dtype=np.float64)
    if not use_offset:
        offset = np.zeros_like(offset)
    projection = Projection(
        kind=kind,
        matrix=np.asarray(data[f"{kind}_matrix"], dtype=np.float64),
        start=start,
        stop=stop,
        offset=offset,
        wavelength_angstrom=np.asarray(data["lam_model_angstrom"], dtype=float)[
            start:stop
        ],
    )
    if projection.matrix.shape[1] != projection.stop - projection.start:
        raise ValueError(
            f"{source}: {kind} matrix has {projection.matrix.shape[1]} columns but "
            f"model_slice covers {projection.stop - projection.start} grid points"
        )
    projection = restrict_to_range(projection, window)
    _PROJECTION_CACHE[key] = projection
    return projection


def restrict_to_range(projection: Projection, window_nm) -> Projection:
    """Keep only the columns whose model wavelength lies in ``window_nm``.

    The stored operator covers the union of both instruments (300-1200 nm); each
    instrument only needs its own window.  The columns are contiguous, so this
    just narrows ``start``/``stop`` and the matrix.
    """
    lo, hi = window_nm
    lam_nm = np.asarray(projection.wavelength_angstrom, dtype=float) / 10.0
    inside = np.flatnonzero((lam_nm >= lo) & (lam_nm <= hi))
    if len(inside) < 2:
        raise ValueError(
            f"{projection.kind}: no model grid points in {lo:.0f}-{hi:.0f} nm"
        )
    first, last = int(inside[0]), int(inside[-1]) + 1
    return Projection(
        kind=projection.kind,
        matrix=projection.matrix[:, first:last],
        start=projection.start + first,
        stop=projection.start + last,
        offset=projection.offset,
        wavelength_angstrom=projection.wavelength_angstrom[first:last],
    )


def unpack_factor(packed, n_coeff: int):
    """``(n_coeff, n_coeff)`` lower Cholesky factor from its packed triangle."""
    import jax.numpy as jnp

    rows, cols = np.tril_indices(n_coeff)
    zeros = jnp.zeros((n_coeff, n_coeff), dtype=packed.dtype)
    return zeros.at[jnp.asarray(rows), jnp.asarray(cols)].set(packed)


#: Smallest fractional floor, as a variance.  The archive covariances have a
#: condition number up to ~1e12; in float32 the Cholesky of such a matrix fails
#: unless a diagonal of at least ~1e-3 of the coefficient is added (measured: 12
#: failures in 3000 stars without it, none with it).
XP_FLOOR_MIN = 1.0e-3


def block(spectrum, obs, projection: Projection):
    """Student-t contribution of one XP instrument.

    With ``C_eff = s^2 L L^T + f^2 diag(c^2) = K K^T`` and ``r = K^-1 (c - P f)``,

        -2 ln L = (nu + d) ln(1 + |r|^2 / nu) + 2 sum ln K_ii + norm(nu, d),

    where ``d`` is the number of coefficients.  ``K`` depends on the global
    calibration and on the *data*, not on the per-star latent, so it adds nothing
    to the Gauss-Newton Jacobian.  The IRLS weight ``(nu + d)/(nu + |r|^2)`` is one
    number for the whole vector, as for any Student-t block.
    """
    import jax.numpy as jnp
    import jax.scipy.linalg as jsl

    from ..calibration import (
        student_t_deviance,
        student_t_norm,
        student_t_weight,
    )
    from .base import Block

    kind = projection.kind
    present = obs[f"has_xp_{kind}"]
    n_coeff = projection.n_coeff

    # A star without this instrument's spectrum stores an all-zero factor.  Its
    # block must not enter the likelihood at all, and masking the *output* is
    # not enough: ``log(0)`` and a solve against a singular factor are computed
    # first, and ``where`` multiplies their infinite derivatives by zero, which
    # is NaN.  That NaN reaches every parameter the XP range touches.  So the
    # inputs are replaced by a harmless identity system *before* anything is
    # evaluated, and the outputs are then zeroed.
    factor = unpack_factor(obs[f"chol_{kind}"], n_coeff)
    factor = jnp.where(present, factor, jnp.eye(n_coeff, dtype=factor.dtype))
    data = jnp.where(present, obs[f"c_{kind}"], 0.0)

    flux = jnp.exp(spectrum.ln_f) * FLUX_UNIT_W_M2_NM
    linear = jnp.asarray(projection.matrix) @ flux[projection.start : projection.stop]
    # One multiplicative factor per instrument carries the absolute calibration
    # (and, formally, the affine constant); it is stored in magnitudes.
    scale = 10.0 ** (-0.4 * spectrum.gp.xp_zp[projection.zp_index])
    predicted = scale * linear + jnp.asarray(projection.offset)

    calib = spectrum.gp.xp_calib
    i = projection.zp_index
    cov = calib.scale[i] ** 2 * (factor @ factor.T) + jnp.diag(
        (calib.add_var[i] + XP_FLOOR_MIN) * data**2
    )
    # An absent instrument has ``data = 0``, so ``cov = scale^2 I``: harmless.
    k = jnp.linalg.cholesky(cov)
    residual = jsl.solve_triangular(k, data - predicted, lower=True)

    d = jnp.asarray(float(n_coeff))
    nu = calib.nu[i]
    chi2 = jnp.sum(residual**2)
    deviance = (
        student_t_deviance(chi2, d, nu)
        + 2.0 * jnp.sum(jnp.log(jnp.diagonal(k)))
        + student_t_norm(nu, d)
    )
    weight = student_t_weight(chi2, d, nu)

    return Block(
        r=jnp.where(present, residual, 0.0),
        w=jnp.where(present, weight, 0.0) * jnp.ones_like(residual),
        deviance=jnp.where(present, deviance, 0.0),
    )
