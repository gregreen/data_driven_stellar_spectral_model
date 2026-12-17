"""The forward model: one underlying spectrum, one global parameter set.

    ln f_lambda(lambda | theta, ln r, E, xi)
        = ln F_lambda(lambda | theta) - 2 ln(r / 1 kpc) - E R(lambda | xi)

Everything here is a pure function of ``(global params, latent params)`` so the
same code is used by the trainer, the Gauss-Newton per-star solve and any
inference script.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Dict

import jax
import jax.numpy as jnp
import numpy as np

from .calibration import Calibration, init_calibration
from .config import ModelConfig, WavelengthGrid
from .extinction import extinction_ratio, initial_dln_r, initial_ln_r0, xi_from_raw
from .filters import BandSet
from .network import (
    forward,
    init_network,
    planck_ln_f_lambda_jax,
    standardize_theta,
)


@jax.tree_util.register_pytree_node_class
@dataclass
class GlobalParams:
    """Global model parameters (all learned with Adam).

    ``calib`` is a separate pytree child on purpose: it is optimised with its
    own learning rate and its own freeze/ramp schedule, so it has to be addressable
    independently of the rest.
    """

    net: dict              # intrinsic-spectrum ResNet
    ln_r0: jnp.ndarray     # (n_wave,) baseline extinction curve
    dln_r: jnp.ndarray     # (n_wave,) xi response
    zp: jnp.ndarray        # (n_band,) per-band AB zero point offset
    shape_a: jnp.ndarray   # (n_band,) linear filter correction
    shape_c: jnp.ndarray   # (n_band,) quadratic filter correction
    parallax_zp: jnp.ndarray  # scalar, mas
    calib: Calibration     # (n_band,) scale, additive variance floor, nu
    #: Per-instrument offset for the XP coefficients, in magnitudes (``bp``,
    #: ``rp``).  The coefficient map is affine -- ``c = P f + b`` -- and ``b``
    #: together with the absolute flux calibration is a single multiplicative
    #: factor per instrument: ``b`` is negligible (~1e-8 of a G = 15 vector), so
    #: this parameter is in practice the XP absolute calibration.
    xp_zp: jnp.ndarray = None  # (2,)
    #: Scale, fractional floor and nu of the two XP instruments (BP, RP), in the
    #: same optimiser group as ``calib`` -- they are different observables, so
    #: they get separate calibration terms.
    xp_calib: Calibration = None  # (2,)
    #: ``ln s`` per dust map (none, Bayestar19, DECaPS, CSFD): the dust-map value
    #: is a measurement of ``E / s`` in the map's own units.
    ln_s_dust: jnp.ndarray = None  # (4,)

    def __post_init__(self):
        if self.ln_s_dust is None:
            self.ln_s_dust = jnp.log(
                jnp.asarray(ModelConfig().dust_s_init, dtype=jnp.float32)
            )
        if self.xp_zp is None:
            self.xp_zp = jnp.zeros((2,), dtype=jnp.float32)
        if self.xp_calib is None:
            self.xp_calib = init_calibration(2, ModelConfig(), floor=0.02)

    # -- pytree protocol, so GlobalParams can cross a jit boundary ----------
    def tree_flatten(self):
        children = (
            self.net,
            self.ln_r0,
            self.dln_r,
            self.zp,
            self.shape_a,
            self.shape_c,
            self.parallax_zp,
            self.calib,
            self.xp_zp,
            self.xp_calib,
            self.ln_s_dust,
        )
        return children, None

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        return cls(*children)

    def as_dict(self) -> Dict[str, object]:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    @classmethod
    def from_dict(cls, d: Dict[str, object]) -> "GlobalParams":
        return cls(**{f.name: d[f.name] for f in fields(cls)})


def init_global(
    cfg: ModelConfig,
    grid: WavelengthGrid,
    bandset: BandSet,
    key,
    parallax_zp: float = 0.0,
) -> GlobalParams:
    """A sensible starting point: CCM89 extinction, flat calibration, bb spectrum."""
    # The network learns a residual on top of a blackbody at the star's own
    # Teff, so its output bias starts at zero rather than at a 5000 K spectrum.
    net = init_network(
        key,
        n_in=4,
        n_out=len(grid),
        width=cfg.width,
        n_blocks=cfg.n_blocks,
        out_bias=np.zeros(len(grid)),
        out_scale=cfg.out_init_scale,
    )
    return GlobalParams(
        net=net,
        ln_r0=jnp.asarray(initial_ln_r0(grid), dtype=jnp.float32),
        dln_r=jnp.asarray(initial_dln_r(grid), dtype=jnp.float32),
        zp=jnp.zeros((bandset.n_band,), dtype=jnp.float32),
        shape_a=jnp.zeros((bandset.n_band,), dtype=jnp.float32),
        shape_c=jnp.zeros((bandset.n_band,), dtype=jnp.float32),
        parallax_zp=jnp.asarray(parallax_zp, dtype=jnp.float32),
        calib=init_calibration(
            bandset.n_band, cfg, floor=cfg.calib_floor_init
        ),
        xp_zp=jnp.zeros((2,), dtype=jnp.float32),
        xp_calib=init_calibration(
            2, cfg, floor=cfg.xp_floor_init, nu=cfg.xp_nu_init
        ),
        ln_s_dust=jnp.log(jnp.asarray(cfg.dust_s_init, dtype=jnp.float32)),
    )


def network_ln_f(gp: GlobalParams, theta, cfg: ModelConfig):
    """The network's part of ``ln F(theta)``: the departure from the blackbody."""
    x = standardize_theta(theta, cfg.theta_mean, cfg.theta_scale)
    return forward(gp.net, x, cfg.activation)


def intrinsic_ln_f(gp: GlobalParams, theta, cfg: ModelConfig, lam):
    """``ln F_lambda(theta)``: the de-reddened spectrum at 1 kpc.

    A blackbody at the star's own ``Teff`` (the first latent parameter is
    ``5 ln(Teff/5000 K)``) is the analytic baseline; the network learns the
    residual -- line blanketing, the radius-logg relation, and everything else
    that a blackbody misses.
    """
    teff = 5000.0 * jnp.exp(theta[..., 0] / 5.0)
    baseline = planck_ln_f_lambda_jax(lam, teff)
    return baseline + network_ln_f(gp, theta, cfg)


def latent_ln_f(gp: GlobalParams, u, cfg: ModelConfig, lam):
    """``ln f_lambda`` for one latent vector ``u`` (shape ``(7,)``) or a batch.

    Latent slot 6 stores the unconstrained ``xi_raw``; the physical extinction
    family coordinate is ``xi = xi_max * tanh(xi_raw / xi_max)``.
    """
    theta = u[..., :4]
    ln_f_intrinsic = intrinsic_ln_f(gp, theta, cfg, lam)

    xi = xi_from_raw(u[..., 6], cfg.xi_max)
    ratio = extinction_ratio(gp.ln_r0, gp.dln_r, xi, lam)
    extinction = jnp.exp(u[..., 5])[..., None] * ratio

    return ln_f_intrinsic - 2.0 * u[..., 4, None] - extinction


def initial_latent(
    theta: np.ndarray,
    parallax_mas: np.ndarray,
    *,
    extinction: float = 0.1,
    xi_raw: float = 0.0,
) -> np.ndarray:
    """``(theta, ln r, ln E, xi_raw)`` initialized from catalog and parallax.

    ``r`` is in kpc, so a parallax of 1 mas corresponds to ``ln r = 0``.
    ``xi_raw = 0`` corresponds to physical ``xi = 0``.
    """
    parallax = np.asarray(parallax_mas, dtype=float)
    # 1 mas -> 1 kpc is the neutral guess for a star without a usable parallax.
    parallax = np.where(np.isfinite(parallax) & (parallax > 1e-3), parallax, 1.0)
    ln_r = -np.log(parallax)
    latent = np.empty((len(theta), 7), dtype=np.float32)
    latent[:, :4] = theta
    latent[:, 4] = ln_r
    latent[:, 5] = np.log(extinction)
    latent[:, 6] = xi_raw
    return latent
