"""The per-star latent parameters and their Gauss-Newton solve.

A star's latent vector is

    u = (theta_0..theta_3, ln r, ln E, xi_raw)

and its negative log posterior (up to constants) is the objective the solver
minimizes.  Physical ``xi = xi_max * tanh(xi_raw / xi_max)`` is derived inside
``latent_ln_f``.  Every observable contributes a whitened residual; the
Gaussian prior on theta contributes four more rows; ``xi_raw`` contributes one.
Stacking them gives ``r(u)`` and ``J = dr/du``, and the Gauss-Newton step solves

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
from .observables import gaia_xp, parallax, photometry
from .observables.base import Block, Spectrum

#: Hard limits on the two log coordinates, in ln(kpc) and ln(nepers of E).
#: With no prior on E these only stop a star whose data do not constrain it
#: from running to infinity; r in [1e-5, 1e3] kpc, E in [1e-6, 20].
DISTANCE_BOUNDS = (-11.5, 6.9)
EXTINCTION_BOUNDS = (-13.8, 3.0)


def evaluate_spectrum(gp, u, cfg, lam) -> Spectrum:
    """Evaluate the underlying spectrum **once** for one star.

    Every observable reads this object; none of them may call
    ``latent_ln_f`` itself (see ``observables/base.py``).
    """
    return Spectrum(
        ln_f=latent_ln_f(gp, u, cfg, lam), lam=lam, latent=u, gp=gp
    )


def prior_block(gp, obs, u, cfg) -> Block:
    """The priors on theta, xi_raw and, where a dust map covers the star, on E.

    Gaussian, hence weight 1.  **This is part of the objective the Gauss-Newton
    step maximizes**: a star's solution is the maximum of its likelihood times
    its prior, not of the likelihood alone.

    The dust map is a Gaussian *observation of E*, not of ``ln E``: near zero
    extinction the map's uncertainty is comparable to its value and a log-normal
    would be meaningless.  The map's own units differ from ours by a learned
    factor ``s`` per map, so the observation is ``E_hat ~ N(E / s, sigma^2)``;
    ``sigma`` is fixed data, so there is no ``ln sigma`` term.  A star with no map
    tier gets no row at all (inputs replaced before evaluation, output zeroed).
    """
    chol = obs["prior_chol"]
    r_theta = chol.T @ (u[:4] - obs["prior_mean"])
    # Gaussian prior on the unconstrained coordinate, not on physical xi.
    r_xi = (u[6] / cfg.xi_scale)[None]
    rows = [r_theta, r_xi]
    weights = [jnp.ones_like(r_theta), jnp.ones_like(r_xi)]
    if "E_tier" in obs:
        tier = obs["E_tier"]
        has = tier > 0
        scale = jnp.exp(gp.ln_s_dust[jnp.where(has, tier, 0)])
        sigma = jnp.where(has, obs["E_sigma"], 1.0)
        r_e = (jnp.exp(u[5]) / scale - jnp.where(has, obs["E_hat"], 0.0)) / sigma
        r_e = jnp.where(has, r_e, 0.0)[None]
        rows.append(r_e)
        weights.append(jnp.where(has, 1.0, 0.0)[None])
    r = jnp.concatenate(rows)
    return Block(r=r, w=jnp.concatenate(weights), deviance=jnp.sum(r**2))


def named_blocks(gp, u, obs, cfg, bandset):
    """``[(name, Block)]`` for one star, in the order they are stacked.

    A star contributes a block for every observable it *has*; an observable it
    lacks returns an all-zero block (see ``observables/gaia_xp.py``), so it adds
    nothing to the residual, the weights or the deviance.
    """
    spectrum = evaluate_spectrum(gp, u, cfg, bandset.lam)
    blocks = []
    # Gaia XP, when the observation table carries it.  The keys are static, so
    # this is resolved once at trace time and costs nothing when XP is absent.
    if "c_bp" in obs:
        for kind in ("bp", "rp"):
            projection = gaia_xp.load_projection(kind, config=cfg)
            blocks.append((f"xp_{kind}", gaia_xp.block(spectrum, obs, projection)))
    blocks += [
        ("photometry", photometry.block(spectrum, obs, bandset)),
        ("parallax", parallax.block(spectrum, obs)),
        ("prior", prior_block(gp, obs, u, cfg)),
    ]
    return blocks


def star_blocks(gp, u, obs, cfg, bandset):
    """``(r, w, deviance)`` for one star, stacked over every observable.

    ``r`` is the whitened residual the Jacobian is taken of, ``w`` the frozen
    Gauss-Newton weights and ``deviance`` the ``-2 ln`` posterior contribution.
    """
    blocks = [b for _, b in named_blocks(gp, u, obs, cfg, bandset)]
    return (
        jnp.concatenate([b.r for b in blocks]),
        jnp.concatenate([b.w for b in blocks]),
        sum(b.deviance for b in blocks),
    )


def star_deviance_parts(gp, u, obs, cfg, bandset):
    """``{name: -2 ln L contribution}`` for one star, for diagnostics."""
    return {
        name: block.deviance
        for name, block in named_blocks(gp, u, obs, cfg, bandset)
    }


def star_residual(gp, u, obs, cfg, bandset):
    """Whitened residual vector for one star.

    Layout: ``[XP bp, XP rp, n_band photometry, 1 parallax, 4 theta prior,
    1 xi prior, 1 E prior]``, the XP and E rows only when the table carries them.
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

    ridge = cfg.gn_ridge * jnp.mean(jnp.diag(normal)) + cfg.gn_ridge_abs
    normal = normal + ridge * jnp.eye(normal.shape[0])
    delta = jnp.linalg.solve(normal, rhs)
    # A singular system is a numerical accident, not a direction to move in:
    # where the solve returned a non-finite value, take no step at all.  Without
    # this the NaN goes straight into the latent and from there into every
    # subsequent batch, since latents are carried between steps.
    delta = jnp.where(jnp.isfinite(delta), delta, 0.0)
    # Trust region, scaled by the coordinate's own magnitude: a parameter near
    # zero may move a little, a large one proportionally further.  An absolute
    # bound let a star jump thirteen nepers of flux offset in one iteration.
    reach = cfg.gn_trust * (1.0 + jnp.abs(u))
    delta = jnp.clip(delta, -reach, reach)

    return clip_latent(u + cfg.gn_step * delta, cfg)


def clip_latent(u, cfg):
    """Keep a latent inside the region where the model means something.

    A Student-t likelihood is deliberately flat in its tails, so a star whose
    prediction is badly wrong can walk a very long way in theta at almost no
    cost in deviance.  Left alone it reaches ``exp(ln f) ~ 1e11``, where the
    deviance overflows float32 and ``inf - inf`` in the ``ln det`` term turns
    into a NaN -- which then kills the batch mean, the gradient, and every
    parameter in the model.

    The bounds are the ones the solver already applied to distance and
    extinction, extended to the stellar parameters and the flux offset, so that
    every coordinate has one.  ``xi_raw`` is deliberately left unbounded: its
    Gaussian prior keeps it finite while physical ``xi`` saturates smoothly at
    ``+-xi_max``.
    """
    mean = jnp.asarray(cfg.theta_mean)
    width = jnp.asarray(cfg.theta_scale) * cfg.theta_bound_sigmas
    lo = jnp.concatenate(
        [
            mean - width,
            jnp.asarray([DISTANCE_BOUNDS[0], EXTINCTION_BOUNDS[0]]),
        ]
    )
    hi = jnp.concatenate(
        [
            mean + width,
            jnp.asarray([DISTANCE_BOUNDS[1], EXTINCTION_BOUNDS[1]]),
        ]
    )
    bounded = jnp.clip(u[..., :6], lo, hi)
    return jnp.concatenate([bounded, u[..., 6:]], axis=-1)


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
