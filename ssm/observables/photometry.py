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

The observable only reads ``spectrum.ln_f`` from the shared model evaluation
(see ``observables/base.py``); it never calls the spectral model itself.
"""

from __future__ import annotations

import jax.numpy as jnp

from ..filters import BandSet
from ..surveys.base import SPACE_FLUX, SPACE_VEGA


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
    """Whitened photometric residuals, shape ``(n_band,)``.

    ``obs`` holds ``value``, ``error`` and ``mask`` arrays in the band's native
    space.  Masked bands contribute exactly zero (and zero gradient) without a
    branch on the error, which would otherwise produce ``0 * inf = nan``.
    """
    pred = predicted_values(spectrum, bandset)
    r = (obs["value"] - pred) / obs["error"]
    return jnp.where(obs["mask"], r, 0.0)
