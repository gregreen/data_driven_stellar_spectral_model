"""Photometric bands: the workhorse observable.

One number per band, diagonal errors, and a learned per-band calibration.  All
of the survey-specific logic lives in ``ssm/surveys``; by the time a row reaches
this module it is simply ``(AB magnitude, sigma, observed?)`` per band.
"""

from __future__ import annotations

import jax.numpy as jnp

from ..filters import BandSet


def predicted_magnitudes(gp, ln_f, bandset: BandSet):
    """AB magnitudes predicted from ``ln_f`` on the model grid."""
    return bandset.predicted_magnitudes(ln_f, gp.shape_a, gp.shape_c, gp.zp)


def residual(gp, ln_f, obs, bandset: BandSet):
    """Whitened photometric residuals, shape ``(n_band,)``.

    ``obs`` holds ``mag``, ``mag_err`` and ``mask`` arrays.  Masked bands
    contribute exactly zero (and zero gradient) without a branch on the error,
    which would otherwise produce ``0 * inf = nan``.
    """
    pred = predicted_magnitudes(gp, ln_f, bandset)
    r = (obs["mag"] - pred) / obs["mag_err"]
    return jnp.where(obs["mask"], r, 0.0)
