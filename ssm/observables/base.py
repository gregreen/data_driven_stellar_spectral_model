"""The observable contract.

Each observable is a pure function of **one** evaluation of the underlying
spectrum:

    def block(spectrum: Spectrum, data, **static) -> Block

The driver (``ssm.latent.star_blocks``) evaluates

    ln f_lambda(lambda | theta, ln r, E, xi)

once per star per Gauss-Newton iteration and hands the result to every
observable through ``spectrum``.  An observable must never call the spectral
model itself.  With ~20 photometric bands, plus XP coefficients and Euclid
spectra, recomputing the ResNet inside each observable would multiply the cost
of every iteration by the number of observables for no reason.

The Jacobian is still obtained with ``jax.jacfwd`` of the *stacked* residual
(``ssm.latent.star_residual``).  Because every observable reads the same
``spectrum.ln_f``, automatic differentiation differentiates one spectrum, not
one per observable; forward mode costs of order seven spectrum evaluations (one
per latent dimension) per star per iteration, however many observables there
are.

Observables that carry a non-diagonal covariance (Gaia XP, Euclid) return
``L (data - prediction)`` with ``L^T L = C^{-1}``; the stacked residual is just
concatenated, so the solver does not care.

Layout of the stack, in order:

    [photometry (n_band), parallax (1), theta prior (4), xi_raw prior (1)]

Notes on the observables implemented so far
-------------------------------------------
``photometry.py``
    One value per band in the catalog's native space (flux, AB magnitude, or
    Vega magnitude), a Student-t per band with a learned scale and floor, a
    per-band learned zero point and a low-order multiplicative correction to
    the filter curve.
``parallax.py``
    Gaia parallax, ``varpi = parallax_zp + 1/r`` (mas for r in kpc).  Gaussian.
``gaia_xp.py``
    The BP/RP coefficient vector, whitened by the coefficient covariance from
    the archive, as a Student-t over each instrument's whole coefficient vector.
    ``C_eff = scale^2 C + floor^2 diag(c_obs^2)``; BP and RP each have their own
    scale, fractional floor, ``nu`` and magnitude offset.  An instrument a star
    lacks contributes nothing.
``euclid.py``
    *Placeholder.*  Resample ``spectrum.ln_f`` onto the NISP pixel grid and use
    the per-pixel covariance from the archive.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class Block:
    """One observable's contribution to one star's objective.

    Attributes
    ----------
    r
        Whitened residuals, ``(data - prediction) / sigma_eff`` (or the
        covariance-whitened equivalent), one entry per measured axis.
    w
        Gauss-Newton weights, one per residual row.  ``1.0`` for a Gaussian
        block; ``(nu + d)/(nu + chi^2)`` for a Student-t one.  These are
        **frozen** at the current latent value: they weight the normal
        equations, they are not differentiated.
    deviance
        ``-2 ln L`` for this block, including the log-determinant of the
        (parameter-dependent) scale and, for a t block, its normalisation.
        Masked rows must contribute exactly zero.
    """

    r: Any
    w: Any
    deviance: Any


@dataclass
class Spectrum:
    """The underlying spectrum, evaluated once per star per iteration.

    Attributes
    ----------
    ln_f
        Log flux density on ``lam``, in ``1e-18 W m^-2 nm^-1``.
    lam
        The model wavelength grid (Angstrom), shared by every observable.
    latent
        ``(theta_0, theta_1, theta_2, theta_3, ln r, ln E, xi)``.
    gp
        The global parameters (network, extinction curve, per-band calibration,
        parallax zero point).
    """

    ln_f: Any
    lam: Any
    latent: Any
    gp: Any

