"""Uncertainty calibration and the Student-t likelihood algebra.

Two halves of one decision live here.

**Calibration.**  Every photometric band gets three learned numbers:

* a multiplicative ``scale`` on the reported uncertainty,
* an additive **variance** floor,
* a Student-t degrees-of-freedom parameter ``nu``, i.e. the prevalence of
  outliers.

so that

    sigma_eff^2 = (scale * sigma_reported)^2 + floor^2 .

Both are held in log space (``ln_scale``, ``ln_add`` with ``floor^2 = exp(ln_add)``)
so they are unconstrained and positive by construction.  They are initialised to
``scale = 1`` and ``floor = 0.01``, i.e. to the pipeline's old hard-coded floor,
but are then learned alongside the model: held frozen for the first fraction of
training, then ramped in (see ``ssm.train.make_optimizer``).

The priors are deliberately **tight** (``sigma_ln_scale = 0.1``,
``sigma_ln_add = 0.5``): the catalogues are broadly right, and the calibration is
there to absorb a few per cent, not to rewrite the error budget.  ``nu`` is
tighter still and shared: all bands start at 25 and stay near it unless the
likelihood strongly prefers otherwise.

**Student-t.**  For a block of ``d`` measured axes with whitened residual ``r``
and ``chi^2 = |r|^2``,

    -2 ln L = (nu + d) ln(1 + chi^2/nu) + ln det Sigma + norm(nu, d),   (*)

    norm(nu, d) = -2 [ ln Gamma((nu+d)/2) - ln Gamma(nu/2) - (d/2) ln(nu pi) ] .

The ``nu -> infinity`` limit of (*) is ``chi^2 + ln det Sigma``, i.e. the Gaussian
we already had -- apart from the ``ln det Sigma``, which used to be a constant and
is not any more once the scale is free.  **Dropping it makes the likelihood
improper**: every band would drive its scale to the clamp to shrink ``chi^2``
without penalty.

For the Gauss-Newton step we freeze the IRLS weight

    w = (nu + d) / (nu + chi^2)

at the current latent value.  With ``w`` fixed, ``0.5 sum w r^2`` minorises (*)
and the normal equations stay positive definite; the exact Hessian carries a
subtracted rank-one term that does not.  This is the sister project's argument
(``profile.data_weight``) and the reason its ``y`` step is an exact E-step.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from .config import ModelConfig


# ---------------------------------------------------------------------------
# The calibration parameters
# ---------------------------------------------------------------------------
@jax.tree_util.register_pytree_node_class
@dataclass
class Calibration:
    """Per-band scale, additive variance floor and outlier rate."""

    ln_scale: jnp.ndarray   # (n_band,)  log of the multiplicative sigma scale
    ln_add: jnp.ndarray     # (n_band,)  log of the additive variance floor
    raw_nu: jnp.ndarray     # (n_band,)  nu = 2 + softplus(raw_nu)

    def tree_flatten(self):
        return (self.ln_scale, self.ln_add, self.raw_nu), None

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        return cls(*children)

    @property
    def scale(self):
        return jnp.exp(self.ln_scale)

    @property
    def add_var(self):
        return jnp.exp(self.ln_add)

    @property
    def nu(self):
        """Degrees of freedom, ``2 + softplus(raw)``: structurally above 2."""
        return 2.0 + jax.nn.softplus(self.raw_nu)


def _inv_softplus(y: float) -> float:
    """``x`` such that ``softplus(x) = y``, stable for large ``y``."""
    return float(np.log(np.expm1(y)))


#: Anything beyond this whitened ``chi^2`` is treated as this value.
#: A residual that large means the prediction has already run away; the point of
#: the cap is that squaring it cannot produce ``inf``, which the ``ln det``
#: subtraction would turn into ``inf - inf = nan`` and from there into a dead
#: run.  It is far outside any range where the answer would be usable anyway.
CHI2_CAP = 1.0e20


def init_calibration(
    n_band: int,
    cfg: ModelConfig,
    *,
    scale: float = 1.0,
    floor: float = 0.01,
    nu: float | None = None,
) -> Calibration:
    """Start at the reported uncertainties, with the old fixed floor.

    ``ln_scale = 0`` and ``ln_add = ln(floor^2)`` reproduce what
    ``ssm.dataset`` used to apply, so step zero of training is the model we
    already have.
    """
    return Calibration(
        ln_scale=jnp.zeros((n_band,), dtype=jnp.float32),
        ln_add=jnp.full((n_band,), jnp.log(floor**2), dtype=jnp.float32),
        raw_nu=jnp.full(
            (n_band,),
            _inv_softplus((cfg.calib_nu_anchor if nu is None else nu) - 2.0),
            dtype=jnp.float32,
        ),
    )


def calibration_regularization(
    calib: Calibration,
    cfg: ModelConfig,
    *,
    floor: float | None = None,
    nu_anchor: float | None = None,
    ln_scale_sd: float | None = None,
    ln_add_sd: float | None = None,
    nu_sd: float | None = None,
):
    """Gaussian priors on the calibration, on the same -2 ln scale as the data.

    The defaults are the photometric ones; the Gaia XP instruments pass their
    own anchors and widths (see :func:`xp_calibration_regularization`).
    """
    floor = cfg.calib_floor_init if floor is None else floor
    nu_anchor = cfg.calib_nu_anchor if nu_anchor is None else nu_anchor
    ln_scale_sd = cfg.calib_ln_scale_prior_sd if ln_scale_sd is None else ln_scale_sd
    ln_add_sd = cfg.calib_ln_add_prior_sd if ln_add_sd is None else ln_add_sd
    nu_sd = cfg.calib_nu_prior_sd if nu_sd is None else nu_sd

    ln_add_anchor = jnp.log(floor**2)
    raw_nu_anchor = _inv_softplus(nu_anchor - 2.0)
    reg = jnp.mean((calib.ln_scale / ln_scale_sd) ** 2)
    reg = reg + jnp.mean(((calib.ln_add - ln_add_anchor) / ln_add_sd) ** 2)
    reg = reg + jnp.mean(((calib.raw_nu - raw_nu_anchor) / nu_sd) ** 2)
    return 0.5 * reg


def xp_calibration_regularization(calib: Calibration, cfg: ModelConfig):
    """Priors for the two XP instruments, looser than the photometric ones.

    The XP coefficients are measured to ~0.1 %, so the model's own misfit, not
    the archive covariance, sets the error budget: the floor has to be free to
    move by a factor of several, and the outlier rate is allowed to differ from
    the photometric anchor.
    """
    return calibration_regularization(
        calib,
        cfg,
        floor=cfg.xp_floor_init,
        nu_anchor=cfg.xp_nu_init,
        ln_scale_sd=cfg.xp_ln_scale_prior_sd,
        ln_add_sd=cfg.xp_ln_add_prior_sd,
        nu_sd=cfg.xp_nu_prior_sd,
    )


def effective_sigma(sigma, calib: Calibration):
    """``sqrt((scale sigma)^2 + floor^2)``, elementwise, per band."""
    scaled = calib.scale * sigma
    return jnp.sqrt(scaled**2 + calib.add_var)


# ---------------------------------------------------------------------------
# Student-t algebra
# ---------------------------------------------------------------------------
def student_t_deviance(chi2, d, nu):
    """``(nu + d) ln(1 + chi^2/nu)``: the -2 ln of the t kernel.

    ``chi^2`` is capped: a residual that large means the prediction has already
    run away, and squaring it turns a large number into ``inf``, which the
    ``ln det`` subtraction then turns into ``inf - inf = nan``.  The cap is far
    outside any usable range and keeps a broken star from poisoning a batch.
    """
    return (nu + d) * jnp.log1p(jnp.minimum(chi2, CHI2_CAP) / nu)


def student_t_weight(chi2, d, nu):
    """IRLS weight ``(nu + d) / (nu + chi^2)``.

    Frozen at the current latent value when building the Gauss-Newton system;
    see the module docstring.
    """
    return (nu + d) / (nu + jnp.minimum(chi2, CHI2_CAP))


def student_t_norm(nu, d):
    """The -2 ln of the t normalisation, without the ``ln det`` of the scale."""
    return -2.0 * (
        jax.scipy.special.gammaln(0.5 * (nu + d))
        - jax.scipy.special.gammaln(0.5 * nu)
        - 0.5 * d * jnp.log(nu * jnp.pi)
    )
