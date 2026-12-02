"""The per-star latent parameters and their Gauss-Newton solve.

A star's latent vector is

    u = (theta_0..theta_3, ln r, ln E, xi)

and its negative log posterior (up to constants) is the objective the solver
minimises.  Every observable contributes a whitened residual; the Gaussian prior
on theta contributes four more rows; ``xi`` contributes one.  Stacking them
gives ``r(u)`` and ``J = dr/du``, and the Gauss-Newton step solves

    (J^T J + ridge) delta = J^T r,      u <- u + step * delta

clipped to a trust region.  The Jacobian is obtained with ``jax.jacfwd`` -- no
derivative is written by hand, so a new observable automatically enters the
solve.

``ln E`` carries a log-normal prior, ``ln E ~ N(ln 0.1, 0.8^2)``.  A flat
prior on ``E >= 0`` would look harmless, but its Jacobian contributes ``-ln E``
to ``-ln p``, whose constant gradient (-1) has no restoring force: for any star
the model cannot fit, ``E`` inflates without bound and drags the global
extinction curve with it.  The log-normal bounds ``E`` while allowing three
decades either way.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from .model import latent_ln_f
from .observables import parallax, photometry


def star_residual(gp, u, obs, cfg, bandset):
    """Whitened residual vector for one star.

    Layout: ``[n_band photometry, 1 parallax, 4 theta prior, 1 xi prior,
    (1 E prior)]``.
    """
    ln_f = latent_ln_f(gp, u, cfg, bandset.lam)

    r_phot = photometry.residual(gp, ln_f, obs, bandset)
    r_par = parallax.residual(gp, u, obs)

    # Gaussian prior on theta, whitened by the lower Cholesky factor of the
    # precision: |L^T (theta - m)|^2 = (theta - m)^T P (theta - m).
    chol = obs["prior_chol"]
    r_theta = chol.T @ (u[:4] - obs["prior_mean"])

    r_xi = (u[6] / cfg.xi_scale)[None]
    r_e = ((u[5] - cfg.e_prior_ln_mean) / cfg.e_prior_ln_sigma)[None]

    return jnp.concatenate([r_phot, r_par[None], r_theta, r_xi, r_e])


def residual_and_jacobian(gp, u, obs, cfg, bandset):
    r = star_residual(gp, u, obs, cfg, bandset)
    jac = jax.jacfwd(star_residual, argnums=1)(gp, u, obs, cfg, bandset)
    return r, jac


def star_neg_log_post(gp, u, obs, cfg, bandset):
    """Objective for reporting and validation (the solver uses the GN form)."""
    return 0.5 * jnp.sum(star_residual(gp, u, obs, cfg, bandset) ** 2)


def gn_step(gp, u, obs, cfg, bandset):
    """One damped Gauss-Newton step for a single star."""
    r, jac = residual_and_jacobian(gp, u, obs, cfg, bandset)

    normal = jac.T @ jac
    # ``r`` is (data - prediction), so ``jac = -d(prediction)/du``.  The Newton
    # step for 0.5 |r|^2 is therefore -(J^T J)^{-1} J^T r, i.e. rhs = -J^T r.
    rhs = -(jac.T @ r)

    ridge = cfg.gn_ridge * jnp.mean(jnp.diag(normal)) + 1e-8
    normal = normal + ridge * jnp.eye(normal.shape[0])
    delta = jnp.linalg.solve(normal, rhs)
    delta = jnp.clip(delta, -cfg.gn_trust, cfg.gn_trust)

    u_new = u + cfg.gn_step * delta
    # Keep the two log-parameters in a sane range; these bounds are physics,
    # not tuning: r in [1e-5, 1e3] kpc, E in [1e-6, 20].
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
