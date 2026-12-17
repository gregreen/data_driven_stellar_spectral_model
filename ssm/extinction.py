"""The extinction model.

    A(lambda | E, xi) = E * R(lambda | xi)
    R(lambda | xi)    = exp(ln R0(lambda) + xi * dln R(lambda))

``ln R0`` and ``dln R`` are global vectors on the model wavelength grid.  The
curve is normalized to ``R = 1`` at :data:`ssm.config.EXTINCTION_REF_WAVELENGTH`,
so ``E`` is the natural-log attenuation at 5500 A and the overall scale of
``R0`` is not a free parameter (otherwise ``E`` and the normalization would be
exactly degenerate).

``dln R`` is initialized to a smooth tilt (not to zero) so that ``xi`` has a
non-zero gradient from the first step.
"""

from __future__ import annotations

import numpy as np

from .config import EXTINCTION_REF_WAVELENGTH, WavelengthGrid


def ccm89_a_over_ebv(lam_angstrom: np.ndarray, rv: float = 3.1) -> np.ndarray:
    """Cardelli, Clayton & Mathis (1989) ``A(lambda)/E(B-V)``.

    Only the infrared and optical/NIR branches are implemented; the model grid
    starts at 3000 A, so the ultraviolet branch is never needed (``x = 1/lambda``
    is clipped to 3.3).
    """
    x = np.clip(1.0e4 / np.asarray(lam_angstrom, dtype=float), 1.0e-3, 3.3)

    a = np.empty_like(x)
    b = np.empty_like(x)

    ir = x <= 1.1
    a[ir] = 0.574 * x[ir] ** 1.61
    b[ir] = -0.527 * x[ir] ** 1.61

    opt = ~ir
    y = x[opt] - 1.82
    a[opt] = (
        1.0
        + 0.17699 * y
        - 0.50447 * y**2
        - 0.02427 * y**3
        + 0.72085 * y**4
        + 0.01979 * y**5
        - 0.77530 * y**6
        + 0.32999 * y**7
    )
    b[opt] = (
        1.41338 * y
        + 2.28305 * y**2
        + 1.07233 * y**3
        - 5.38434 * y**4
        - 0.62251 * y**5
        + 5.30260 * y**6
        - 2.09002 * y**7
    )
    return a + b / rv


def initial_ln_r0(grid: WavelengthGrid, rv: float = 3.1) -> np.ndarray:
    """Starting point for ``ln R0``: CCM89 with R_V=3.1, normalized at 5500 A."""
    a_over_ebv = ccm89_a_over_ebv(grid.lam, rv=rv)
    ref = np.interp(
        EXTINCTION_REF_WAVELENGTH, grid.lam, a_over_ebv
    )
    return np.log(a_over_ebv / ref)


def initial_dln_r(grid: WavelengthGrid) -> np.ndarray:
    """A smooth, dimensionless tilt: what ``xi`` multiplies on its first step."""
    u = np.log(grid.lam / EXTINCTION_REF_WAVELENGTH)
    return 0.15 * u / np.max(np.abs(u))


def xi_from_raw(xi_raw, xi_max):
    """Map an unconstrained ``xi_raw`` to physical ``xi`` with smooth saturation.

    ``xi = xi_max * tanh(xi_raw / xi_max)`` is near-identity at the origin,
    approaches ``+-xi_max`` smoothly, and has a Gaussian prior on ``xi_raw``.
    """
    import jax.numpy as jnp

    raw = jnp.asarray(xi_raw)
    return xi_max * jnp.tanh(raw / xi_max)


def xi_raw_from_xi(xi, xi_max):
    """Inverse of :func:`xi_from_raw` (NumPy, for diagnostics and reports)."""
    import numpy as np

    ratio = np.clip(np.asarray(xi, dtype=float) / float(xi_max), -1.0 + 1.0e-7, 1.0 - 1.0e-7)
    return float(xi_max) * np.arctanh(ratio)


def extinction_ratio(ln_r0, dln_r, xi, lam, ref_wavelength=EXTINCTION_REF_WAVELENGTH):
    """``R(lambda | xi)`` with ``R(ref) = 1`` (JAX-compatible).

    Parameters
    ----------
    ln_r0, dln_r : array, shape (n_wave,)
    xi : scalar or array, shape (...) -- physical xi, after :func:`xi_from_raw`
    lam : array, shape (n_wave,)
    """
    import jax.numpy as jnp

    r0_ref = jnp.interp(ref_wavelength, lam, ln_r0)
    dr_ref = jnp.interp(ref_wavelength, lam, dln_r)
    ln_r = (ln_r0 - r0_ref) + xi[..., None] * (dln_r - dr_ref)
    return jnp.exp(ln_r)
