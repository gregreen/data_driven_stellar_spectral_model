"""The intrinsic-spectrum network.

A small residual MLP maps the four stellar parameters to the log flux density
on every model wavelength.  There is no wavelength input: the network emits the
whole spectrum at once, which keeps the Jacobian with respect to theta cheap and
makes the model a function of stellar type alone, exactly as in the previous
papers.

The network's output is a residual on a blackbody at the star's own effective
temperature, so its output bias starts at zero and the first forward pass is
already close to the data.
"""

from __future__ import annotations

from typing import Tuple

import jax
import jax.numpy as jnp
import numpy as np

from .config import FLUX_UNIT_ERG_S_CM2_AA

H_PLANCK = 6.62607015e-27  # erg s
C_CGS = 2.99792458e10  # cm / s
K_BOLTZMANN = 1.380649e-16  # erg / K
R_SUN = 6.957e10  # cm
KPC = 3.085677581491367e21  # cm


def _activation(name: str):
    if name == "gelu":
        return jax.nn.gelu
    if name == "silu":
        return jax.nn.silu
    if name == "tanh":
        return jnp.tanh
    raise ValueError(f"unknown activation {name!r}")


def planck_ln_f_lambda(wave_angstrom: np.ndarray, teff: float = 5000.0) -> np.ndarray:
    """Blackbody flux density of a solar-radius star at 1 kpc, in model units.

    Numpy version of the analytic baseline; the model itself uses
    :func:`planck_ln_f_lambda_jax`.
    """
    wave = np.asarray(wave_angstrom, dtype=float)
    wave_cm = wave * 1e-8
    x = H_PLANCK * C_CGS / (wave_cm * K_BOLTZMANN * teff)
    # Planck function per unit wavelength; the factor 1e-8 converts erg/cm^2/cm
    # to erg/cm^2/Angstrom.
    b_lambda = 2.0 * H_PLANCK * C_CGS**2 / wave_cm**5 / np.expm1(x) * 1e-8
    f_lambda = np.pi * b_lambda * (R_SUN / KPC) ** 2  # erg/s/cm^2/A
    return np.log(f_lambda / FLUX_UNIT_ERG_S_CM2_AA)


def init_network(
    key,
    n_in: int,
    n_out: int,
    width: int,
    n_blocks: int,
    out_bias: np.ndarray,
    out_scale: float = 0.01,
) -> dict:
    """Initialize the residual MLP as a nested dict of arrays (a JAX pytree).

    ``out_scale`` multiplies the output layer.  It matters more than it looks:
    the layer maps ``width`` features to *one value per wavelength bin*, so a
    Gaussian init makes the model's first spectrum a random vector in
    R^(n_wave) -- white noise along the grid rather than a smooth correction to
    the blackbody.  The measured consequence was an initial roughness of
    ``mean|d lnF / d ln lambda|`` around 1e2-1e3, which is what the smoothness
    prior then spent all its effort fighting.  At 0.01 the initial spectrum is
    within a few per cent of a blackbody, and the departure has to be learned.
    """
    keys = jax.random.split(key, 2 + 2 * n_blocks)

    def dense(k, fan_in, fan_out):
        w = jax.random.normal(k, (fan_in, fan_out)) * jnp.sqrt(2.0 / fan_in)
        return {"w": w, "b": jnp.zeros((fan_out,))}

    params = {
        "embed": dense(keys[0], n_in, width),
        "blocks": [
            {
                "w1": dense(keys[2 + 2 * i], width, width)["w"],
                "b1": jnp.zeros((width,)),
                "w2": dense(keys[3 + 2 * i], width, width)["w"],
                "b2": jnp.zeros((width,)),
            }
            for i in range(n_blocks)
        ],
        "out": {
            "w": (
                jax.random.normal(keys[1], (width, n_out))
                * jnp.sqrt(2.0 / width)
                * out_scale
            ),
            "b": jnp.asarray(out_bias, dtype=jnp.float32),
        },
    }
    return params


def forward(params: dict, x, activation: str = "gelu"):
    """Map standardized theta, shape ``(..., 4)``, to ``ln F``, shape ``(..., n_wave)``."""
    act = _activation(activation)
    h = act(x @ params["embed"]["w"] + params["embed"]["b"])
    for block in params["blocks"]:
        h = h + act(act(h @ block["w1"] + block["b1"]) @ block["w2"] + block["b2"])
    return h @ params["out"]["w"] + params["out"]["b"]


def planck_ln_f_lambda_jax(wave_angstrom, teff):
    """JAX blackbody flux density for a solar-radius star at 1 kpc.

    ``teff`` may be a scalar or have a leading batch axis; ``wave_angstrom`` is
    the model grid.  Used as the analytic baseline of the intrinsic spectrum.
    """
    wave_cm = jnp.asarray(wave_angstrom) * 1e-8
    teff = jnp.asarray(teff)
    x = H_PLANCK * C_CGS / (wave_cm * K_BOLTZMANN * teff[..., None])
    b_lambda = 2.0 * H_PLANCK * C_CGS**2 / wave_cm**5 / jnp.expm1(x) * 1e-8
    f_lambda = jnp.pi * b_lambda * (R_SUN / KPC) ** 2
    return jnp.log(f_lambda / FLUX_UNIT_ERG_S_CM2_AA)


def standardize_theta(theta, mean, scale):
    return (theta - jnp.asarray(mean)) / jnp.asarray(scale)


def l2_penalty(params: dict) -> jnp.ndarray:
    """Mean squared weight (biases excluded), matching ``l2_net`` in the config."""
    leaves = jax.tree_util.tree_leaves(params)
    weights = [leaf for leaf in leaves if leaf.ndim >= 2]
    if not weights:
        return jnp.asarray(0.0)
    return sum(jnp.mean(w**2) for w in weights) / len(weights)


def flatten_params(params: dict) -> Tuple[np.ndarray, object]:
    """Flatten a pytree to one vector plus its structure (for checkpointing)."""
    leaves, tree = jax.tree_util.tree_flatten(params)
    return np.concatenate([np.asarray(l).ravel() for l in leaves]), tree


def unflatten_params(vector: np.ndarray, tree) -> dict:
    leaves, treedef = tree
    sizes = [int(np.prod(l.shape)) for l in leaves]
    split = np.split(np.asarray(vector), np.cumsum(sizes)[:-1])
    return jax.tree_util.tree_unflatten(
        treedef, [s.reshape(l.shape) for s, l in zip(split, leaves)]
    )
