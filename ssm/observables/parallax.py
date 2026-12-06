"""Gaia parallax.

    varpi_pred [mas] = parallax_zp + 1 / r[kpc]

``parallax_zp`` is one global, learnable offset (the Gaia parallax zero point is
of order 10-20 microarcsec, but leaving it free also absorbs any residual
difference between the DR3 astrometric solution and the distances implied by
the spectra).

This observable needs only the latent ``ln r``; it takes the shared
``Spectrum`` for uniformity with the others but does not touch ``ln_f``.
"""

from __future__ import annotations

import jax.numpy as jnp

from .base import Block


def predicted_parallax(spectrum):
    return spectrum.gp.parallax_zp + jnp.exp(-spectrum.latent[4])


def residual(spectrum, obs):
    pred = predicted_parallax(spectrum)
    r = (obs["parallax"] - pred) / obs["parallax_error"]
    return jnp.where(obs["use_parallax"], r, 0.0)


def block(spectrum, obs) -> Block:
    """Gaussian contribution of the parallax (weight 1, no log-det term).

    The ``ln sigma`` term is left out deliberately: it is constant in the
    parameters, so it cancels in every comparison that matters, and the
    parallax has no learned calibration of its own.
    """
    r = residual(spectrum, obs)
    return Block(
        r=r[None],
        w=jnp.where(obs["use_parallax"], 1.0, 0.0)[None],
        deviance=jnp.sum(r**2),
    )
