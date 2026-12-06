"""The per-star latent parameters and their Gauss-Newton solve.

A star's latent vector is

    u = (theta_0..theta_3, ln r, ln E, xi)

and its negative log posterior (up to constants) is the objective the solver
minimizes.  Every observable contributes a whitened residual; the Gaussian prior
on theta contributes four more rows; ``xi`` contributes one.  Stacking them
gives ``r(u)`` and ``J = dr/du``, and the Gauss-Newton step solves

    (J^T J + ridge) delta = -J^T r,     u <- u + step * delta

clipped to a trust region.  The Jacobian is obtained with ``jax.jacfwd`` -- no
derivative is written by hand, so a new observable automatically enters the
solve.

``E`` has **no prior**: the model maximizes the joint likelihood, so each
star's extinction is fixed by its data (multi-band photometry plus parallax).
A future version may add a prior from a 3-D dust map (e.g. Bayestar19) and
CSFD; that is the natural way to constrain stars whose own data leave the
$E$--distance direction poorly determined.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from .model import latent_ln_f
from .observables import parallax, photometry
from .observables.base import Block, Spectrum


def evaluate_spectrum(gp, u, cfg, lam) -> Spectrum:
    """Evaluate the underlying spectrum **once** for one star.

    Every observable reads this object; none of them may call
    ``latent_ln_f`` itself (see ``observables/base.py``).
    """
    return Spectrum(
        ln_f=latent_ln_f(gp, u, cfg, lam), lam=lam, latent=u, gp=gp
    )


def prior_block(obs, u, cfg) -> Block:
    """The harmonized-parameter prior on theta, and the prior on xi.

    Gaussian, hence weight 1.  **This is part of the objective the Gauss-Newton
    step maximizes**: a star's solution is the maximum of its likelihood times
    its prior, not of the likelihood alone.
    """
    chol = obs["prior_chol"]
    r_theta = chol.T @ (u[:4] - obs["prior_mean"])
    r_xi = (u[6] / cfg.xi_scale)[None]
    r = jnp.concatenate([r_theta, r_xi])
    return Block(r=r, w=jnp.ones_like(r), deviance=jnp.sum(r**2))


def star_blocks(gp, u, obs, cfg, bandset):
    """``(r, w, deviance)`` for one star, stacked over every observable.

    ``r`` is the whitened residual the Jacobian is taken of, ``w`` the frozen
    Gauss-Newton weights and ``deviance`` the ``-2 ln`` posterior contribution.
    """
    spectrum = evaluate_spectrum(gp, u, cfg, bandset.lam)
    blocks = (
        photometry.block(spectrum, obs, bandset),
        parallax.block(spectrum, obs),
        prior_block(obs, u, cfg),
    )
    return (
        jnp.concatenate([b.r for b in blocks]),
        jnp.concatenate([b.w for b in blocks]),
        sum(b.deviance for b in blocks),
    )


def star_residual(gp, u, obs, cfg, bandset):
    """Whitened residual vector for one star.

    Layout: ``[n_band photometry, 1 parallax, 4 theta prior, 1 xi prior]``.
    The weights are dropped here because this is what ``jax.jacfwd``
    differentiates, and the weights are held constant across the step.
    """
    return star_blocks(gp, u, obs, cfg, bandset)[0]


def residual_and_jacobian(gp, u, obs, cfg, bandset):
    r = star_residual(gp, u, obs, cfg, bandset)
    jac = jax.jacfwd(star_residual, argnums=1)(gp, u, obs, cfg, bandset)
    return r, jac


def star_neg_log_post(gp, u, obs, cfg, bandset):
    """The star's ``-ln`` objective (likelihood times prior)."""
    return 0.5 * star_blocks(gp, u, obs, cfg, bandset)[2]


def star_deviance(gp, u, obs, cfg, bandset):
    """``-2 ln`` of the star's posterior contribution, for the training loss."""
    return star_blocks(gp, u, obs, cfg, bandset)[2]


def gn_step(gp, u, obs, cfg, bandset):
    """One damped, IRLS-weighted Gauss-Newton step for a single star."""
    r, w, _ = star_blocks(gp, u, obs, cfg, bandset)
    jac = jax.jacfwd(star_residual, argnums=1)(gp, u, obs, cfg, bandset)

    # Sum-of-squares minoriser: 0.5 sum w r^2, so (J^T W J + ridge) d = -J^T W r.
    normal = jac.T @ (w[:, None] * jac)
    # ``r`` is (data - prediction), so ``jac = -d(prediction)/du``.  The Newton
    # step for 0.5 |r|^2 is therefore -(J^T J)^{-1} J^T r, i.e. rhs = -J^T r.
    rhs = -(jac.T @ (w * r))

    ridge = cfg.gn_ridge * jnp.mean(jnp.diag(normal)) + 1e-8
    normal = normal + ridge * jnp.eye(normal.shape[0])
    delta = jnp.linalg.solve(normal, rhs)
    delta = jnp.clip(delta, -cfg.gn_trust, cfg.gn_trust)

    u_new = u + cfg.gn_step * delta
    # Numerical guards on the log-parameters (not priors): r in [1e-5, 1e3] kpc
    # and E in [1e-6, 20] nepers.  With no prior on E, these only stop a star
    # whose data do not constrain it from running to an infinite value.
    u_new = u_new.at[4].set(jnp.clip(u_new[4], -11.5, 6.9))
    u_new = u_new.at[5].set(jnp.clip(u_new[5], -13.8, 3.0))
    return u_new


def solve_star(gp, u, obs, cfg, bandset):
    """``n_gn_steps`` Gauss-Newton iterations for one star."""
    body = lambda _, uu: gn_step(gp, uu, obs, cfg, bandset)
    return jax.lax.fori_loop(0, cfg.n_gn_steps, body, u)


def solve_batch(gp, u_batch, obs_batch, cfg, bandset):
    """Gauss-Newton solve for a batch of stars (vmapped over the leading axis)."""
    return jax.vmap(solve_star, in_axes=(None, 0, 0, None, None))(
        gp, u_batch, obs_batch, cfg, bandset
    )


def batch_neg_log_post(gp, u_batch, obs_batch, cfg, bandset):
    values = jax.vmap(star_neg_log_post, in_axes=(None, 0, 0, None, None))(
        gp, u_batch, obs_batch, cfg, bandset
    )
    return jnp.mean(values)
