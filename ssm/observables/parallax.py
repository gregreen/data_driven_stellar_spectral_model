"""Gaia parallax.

    varpi_pred [mas] = parallax_zp + 1 / r[kpc]

``parallax_zp`` is one global, learnable offset (the Gaia parallax zero point is
of order 10-20 microarcsec, but leaving it free also absorbs any residual
difference between the DR3 astrometric solution and the distances implied by
the spectra).
"""

from __future__ import annotations

import jax.numpy as jnp


def predicted_parallax(gp, ln_r):
    return gp.parallax_zp + jnp.exp(-ln_r)


def residual(gp, u, obs):
    pred = predicted_parallax(gp, u[4])
    r = (obs["parallax"] - pred) / obs["parallax_error"]
    return jnp.where(obs["use_parallax"], r, 0.0)
