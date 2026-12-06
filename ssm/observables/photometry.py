"""Photometric bands: the workhorse observable.

Each band's residual is formed in the space the catalog reports:

* flux (nanomaggies): ``r = (f_obs - f_pred) / sigma_f``;
* AB magnitude: ``r = (m_obs - m_pred) / sigma_m``;
* Vega magnitude: ``r = (m_obs - (m_pred - (AB-Vega))) / sigma_m``.

The band's space and ``AB-Vega`` offset live in the filter bank
(``BandSet.space``, ``BandSet.ab_offset``), so a single vectorized call serves
all bands.

All of the survey-specific logic lives in ``ssm/surveys``; by the time a row
reaches this module it is simply ``(value, sigma, observed?)`` per band.

Every band is a **Student-t** with its own degrees of freedom, and the
uncertainty it is compared against is the *calibrated* one,
``sigma_eff^2 = (scale sigma)^2 + floor^2`` -- see :mod:`ssm.calibration`.  The
deviance includes ``ln det`` of that scale, which is not a constant once the
calibration is free; without it the scale would run to its bound.

The observable only reads ``spectrum.ln_f`` from the shared model evaluation
(see ``observables/base.py``); it never calls the spectral model itself.
"""

from __future__ import annotations

import jax.numpy as jnp

from ..calibration import (
    effective_sigma,
    student_t_deviance,
    student_t_norm,
    student_t_weight,
)
from ..filters import BandSet
from ..surveys.base import SPACE_FLUX, SPACE_VEGA
from .base import Block


def predicted_values(spectrum, bandset: BandSet):
    """Predict every band in its native space, shape ``(n_band,)``."""
    gp = spectrum.gp
    mag_ab = bandset.predicted_magnitudes(
        spectrum.ln_f, gp.shape_a, gp.shape_c, gp.zp
    )
    flux = bandset.predicted_fluxes(
        spectrum.ln_f, gp.shape_a, gp.shape_c, gp.zp
    )
    space = bandset.space
    mag_vega = mag_ab - bandset.ab_offset
    return jnp.where(
        space == SPACE_FLUX,
        flux,
        jnp.where(space == SPACE_VEGA, mag_vega, mag_ab),
    )


def residual(spectrum, obs, bandset: BandSet):
    """Whitened residuals only, shape ``(n_band,)``.

    Kept for the Gauss-Newton Jacobian, which needs ``dr/du`` and not the
    weights; :func:`block` is the full contribution.
    """
    pred = predicted_values(spectrum, bandset)
    sigma = effective_sigma(obs["error"], spectrum.gp.calib)
    r = (obs["value"] - pred) / sigma
    return jnp.where(obs["mask"], r, 0.0)


def block(spectrum, obs, bandset: BandSet) -> Block:
    """Student-t contribution of every band, one band per row."""
    calib = spectrum.gp.calib
    pred = predicted_values(spectrum, bandset)
    sigma = effective_sigma(obs["error"], calib)
    r = (obs["value"] - pred) / sigma

    mask = obs["mask"]
    chi2 = r**2
    d = jnp.ones_like(r)
    nu = calib.nu

    deviance = (
        student_t_deviance(chi2, d, nu)
        + 2.0 * jnp.log(sigma)
        + student_t_norm(nu, d)
    )
    weight = student_t_weight(chi2, d, nu)

    return Block(
        r=jnp.where(mask, r, 0.0),
        w=jnp.where(mask, weight, 0.0),
        deviance=jnp.sum(jnp.where(mask, deviance, 0.0)),
    )
