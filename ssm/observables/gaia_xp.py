"""Gaia BP/RP spectra: the linear projection observable.

Prediction
----------
Gaia's XP spectra are a linear projection of the incident flux density,

    c = P f_lambda ,

with one projection matrix per instrument (BP, RP).  ``f_lambda`` is the model
spectrum on the model grid, in W m^-2 nm^-1, and ``c`` the flux densities at the
XP sample wavelengths.  Because the map is linear the whole prediction is a
matmul against a precomputed ``(n_sample, n_wave)`` matrix -- cheap, exact, and
independent of the network.

**The projection matrices here are placeholders.**  The real ones must fold in
the instrument response and the basis functions, which are not published in a
form we can read for DR4 yet (GaiaXPy still ships the DR3 matrices).
:func:`projection_matrix` therefore builds a box-car sampler: each row averages
the model bins falling inside one XP sample.  That is enough to develop and test
the likelihood, and it is a one-line swap once the official matrices exist:

    np.save("data/gaia_xp/P_bp.npy", P_bp)   # (n_sample, n_wave)

Likelihood
----------
The archive publishes a per-source covariance ``C`` in sample space, so

    r = L (c_obs - c_pred),  with C^-1 = L^T L,
    -ln L = 0.5 |r|^2  (+ the log-determinant, constant in the parameters).

:func:`residual` returns ``r`` and never re-evaluates the spectral model: it
reads ``spectrum.ln_f`` from the shared ``Spectrum`` (see
``observables/base.py``), so one model evaluation serves every observable.

Calibration
-----------
One additive offset per instrument in magnitude space (the analogue of the
photometric zero point) will absorb the absolute calibration; it is not in the
placeholder yet, because it belongs in ``GlobalParams`` with the training wiring.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from ..config import DATA_DIR

#: 1e-16 erg s^-1 cm^-2 A^-1 (the model's internal flux unit) in W m^-2 nm^-1.
FLUX_UNIT_W_M2_NM = 1.0e-18

#: Where a real projection matrix would be dropped in.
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
