"""The observable contract.

Every observable answers one question: *given the underlying spectrum and the
per-star latent parameters, what do I predict, and what is the whitened residual
and its Jacobian with respect to the latents?*  Keeping the answer in
``(residual, jacobian)`` form lets the same Gauss-Newton solver handle a
photometric band (one number), a parallax (one number) or a full XP coefficient
vector with a non-diagonal covariance -- the solver only ever sees a stacked
residual vector and its Jacobian.

An observable module must provide:

``name``
    Short identifier, used in diagnostics.
``predict(gp, latent, data)``
    The predicted observable, shape ``(n_obs,)``.
``residual(gp, latent, data)``
    ``C^{-1/2} (data - predict)``, shape ``(n_obs,)``.  For a diagonal
    covariance this is ``(data - predict) / sigma``.
``jacobian(gp, latent, data)``
    ``d residual / d latent``, shape ``(n_obs, 7)``.

Only ``residual`` is required by the trainer: the Jacobian is obtained with
``jax.jacfwd`` so that adding an observable never means writing derivatives by
hand.  The explicit methods exist for documentation and for observables whose
whitening is a matrix (Gaia XP), where an explicit implementation is cheaper and
clearer than differentiating through a solve.

Notes on the observables implemented so far
-------------------------------------------
``photometry.py``
    One AB magnitude per band, diagonal errors, per-band learned zero point and
    a low-order multiplicative correction to the filter curve.
``parallax.py``
    Gaia parallax, ``varpi = parallax_zp + 1/r`` (mas for r in kpc).
``gaia_xp.py``
    *Placeholder.*  The intended route is: predict the 55 + 55 Hermite
    coefficients from the spectrum through the GaiaXPy basis functions, and use
    the full coefficient covariance from the archive.  GaiaXPy
    (``astroquery``-independent, ``pip install gaiaxpy``) samples the basis and
    propagates the covariance to wavelength space, which is the cleanest way to
    turn a predicted spectrum into a predicted coefficient vector.
``euclid.py``
    *Placeholder.*  Predict the NISP spectrum on its native wavelength grid and
    use the per-pixel covariance from the archive.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class Observable(Protocol):
    name: str

    def predict(self, gp, latent, data) -> np.ndarray:  # pragma: no cover - protocol
        ...

    def residual(self, gp, latent, data) -> np.ndarray:  # pragma: no cover
        ...


@dataclass
class Residual:
    """A whitened residual stacked with the Jacobian that produced it."""

    r: np.ndarray
    jac: np.ndarray
    names: tuple[str, ...] = ()

    def __post_init__(self):
        self.r = np.asarray(self.r)
        self.jac = np.asarray(self.jac)
