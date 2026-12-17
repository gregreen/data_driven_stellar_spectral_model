"""Training: Adam on the global parameters, interlaced Gauss-Newton on the stars.

This is the coordinate-descent scheme of the sister project, applied to the
forward model:

1. every batch first has its per-star parameters solved (a few Gauss-Newton
   steps, with the global parameters held fixed), then
2. the global parameters take one Adam step on the same batch, with the
   per-star values held fixed.

Splitting the two keeps the map from training against latent values that are
about to move, and keeps the 7x7 Jacobian solve outside the tape that
differentiates the network.

The global loss is the mean negative log posterior over the batch plus
regularization:

* an L2 penalty on the network weights (a Gaussian prior),
* smoothness and a weak pull to CCM89 on ``ln R0``,
* a penalty on ``dln R`` so the family of curves stays close together,
* Gaussian priors on the per-band zero points and filter-shape coefficients,
* a Gaussian prior on the parallax zero point.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Dict, List

import jax
import jax.numpy as jnp
import numpy as np
import optax
from tqdm import tqdm

from . import progress, registry
from .calibration import calibration_regularization, xp_calibration_regularization
from .config import MODELS_DIR, ModelConfig, PLOT_DIR, WavelengthGrid
from .dataset import load_observations
from .filters import BandSet, load_band_set
from .latent import solve_batch, star_deviance_parts
from .model import GlobalParams, init_global, initial_latent, intrinsic_ln_f, network_ln_f
from .network import l2_penalty
from .parameter_panels import ParameterPanels
from .star_panels import StarPanels
from .subset import high_quality

log = logging.getLogger(__name__)

OBS_KEYS = (
    "value",
    "error",
    "mask",
    "parallax",
    "parallax_error",
    "use_parallax",
    "prior_mean",
    "prior_chol",
)

#: Extra per-star arrays that arrive with the Gaia XP group.  Kept separate so
#: that a table without XP trains exactly as before.
XP_KEYS = ("c_bp", "chol_bp", "c_rp", "chol_rp", "has_xp_bp", "has_xp_rp")

#: The dust-map prior on E, when the table carries it.
DUST_KEYS = ("E_hat", "E_sigma", "E_tier")


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------
#: Order of the penalty groups in the history, the progress bar and the
#: figures.  Changing it is cosmetic; the grouping itself is what keeps the
#: figure readable (eight separate curves would be a scribble).
PENALTY_GROUPS = (
    "network",
    "smoothness",
    "extinction",
    "photometry",
    "parallax",
    "calibration",
)


def smoothness_ln_f(gp: GlobalParams, theta, cfg: ModelConfig, lam):
    """The function the smoothness penalties see: ``ln F`` or just the network's part.

    With ``cfg.smooth_nn_only`` the blackbody baseline is excluded, so the physical
    shape is free and only the learned departure from it is regularized.
    """
    if cfg.smooth_nn_only:
        return network_ln_f(gp, theta, cfg)
    return intrinsic_ln_f(gp, theta, cfg, lam)


def _spectrum_batch(gp: GlobalParams, theta, cfg: ModelConfig, bandset: BandSet):
    """Intrinsic spectra of a batch of stellar parameters, shape ``(S, n_grid)``.

    Intrinsic, not observed: distance and extinction are deliberately excluded.
    The first differences make the flux offset and ``ln r`` irrelevant anyway,
    but extinction is a wavelength-dependent factor, so leaving it in would make
    these terms say something about the extinction curve -- which already has
    its own penalties (``extinction``).  Restricting to the intrinsic spectrum
    also makes them pure functions of ``theta``, which is what the theta terms
    below assume.
    """
    return jax.vmap(lambda t: smoothness_ln_f(gp, t, cfg, bandset.lam))(theta)


def _lambda_smoothness(gp: GlobalParams, cfg: ModelConfig, bandset: BandSet, u_sub):
    """``(P1, P2)``: roughness of the spectrum in wavelength.

    Both are written as integrals over ``ln lambda``, divided by the extent of
    the grid, so their value does not depend on how finely the grid is sampled:
    raising ``resolving_power`` from 300 to 1000 leaves them (to first order)
    unchanged, which is what makes the weights transferable.

        P1 = < (1/L) int (d lnF / d ln lambda)^2 d ln lambda >
        P2 = < (1/L) int (d^2 lnF / d ln lambda^2)^2 d ln lambda >

    A blackbody changes ``ln F_lambda`` by only a few over this grid, so a
    physical spectrum has ``P1`` of order one; the over-fitted spectra this was
    written for sit at 1e5 and above.
    """
    lam = bandset.lam
    dln = jnp.diff(jnp.log(lam))
    extent = jnp.sum(dln)

    ln_f = _spectrum_batch(gp, u_sub[:, :4], cfg, bandset)
    slope = jnp.diff(ln_f, axis=1) / dln[None, :]
    p1 = jnp.mean(jnp.sum(slope**2 * dln[None, :], axis=1)) / extent

    curvature = (ln_f[:, 2:] - 2.0 * ln_f[:, 1:-1] + ln_f[:, :-2]) / dln[None, 1:] ** 2
    p2 = jnp.mean(jnp.sum(curvature**2 * dln[None, 1:], axis=1)) / extent
    return p1, p2


def curve_roughness(curve, lam):
    """``(P1, P2)`` of one extinction-curve vector (``ln R0`` or ``dln R``) on ``lam``.

    The same integrals over ``ln lambda``, divided by the extent of the grid, as
    :func:`_lambda_smoothness`, so the weights do not depend on the grid spacing.
    """
    dln = jnp.diff(jnp.log(lam))
    extent = jnp.sum(dln)
    slope = jnp.diff(curve) / dln
    p1 = jnp.sum(slope**2 * dln) / extent
    curvature = (curve[2:] - 2.0 * curve[1:-1] + curve[:-2]) / dln[1:] ** 2
    p2 = jnp.sum(curvature**2 * dln[1:]) / extent
    return p1, p2


def curve_p0(curve, lam):
    """``P0[f] = (1/L) int f^2 dln(lambda)`` on the curve grid.

    Uses trapezoidal weights over ``ln lambda`` so the value is independent of
    the grid spacing.  Applied to ``dln R`` (not ``ln R0``) as the L2 prior.
    """
    dln = jnp.diff(jnp.log(lam))
    extent = jnp.sum(dln)
    weights = jnp.concatenate([dln[:1], dln[:-1] + dln[1:], dln[-1:]]) / 2.0
    return jnp.sum(weights * curve**2) / extent


def _curve_smoothness(gp: GlobalParams, cfg: ModelConfig, bandset: BandSet):
    """The roughness penalty of ``ln R0`` and ``dln R`` in wavelength."""
    total = 0.0
    for curve in (gp.ln_r0, gp.dln_r):
        p1, p2 = curve_roughness(curve, bandset.lam)
        total = total + cfg.smooth_r_lambda_1 * p1 + cfg.smooth_r_lambda_2 * p2
    return total


def _theta_smoothness(gp: GlobalParams, cfg: ModelConfig, bandset: BandSet, u_sub):
    """``(D1, D2)``: how the spectrum varies with stellar type.

    For each star and each parameter ``i``, the wavelength-integrated gradient
    norm is ``n_i = sqrt((1/L) int (d lnF / d theta_i)^2 d ln lambda)``.  Then

        D1 = sum_i n_i^2,          D2 = sum_ij (d n_i / d theta_j)^2

    and the loss uses ``std(D1)`` across stars plus ``mean(D2)``.  The standard
    deviation rather than the mean is the point: it asks for the gradients to be
    *uniform* across stellar type, not small, so there is no reward for flattening
    the model toward a featureless spectrum.

    Expensive (four tangents to get ``n``, four more to differentiate it), so it
    is only computed when one of its weights is non-zero -- see the Python-level
    branch, which is resolved at trace time.
    """
    lam = bandset.lam
    dln = jnp.diff(jnp.log(lam))
    extent = jnp.sum(dln)
    # One weight per grid point (the Jacobian has n_wave rows, ``dln`` only
    # n_wave - 1): trapezoid weights in ln lambda, which sum to ``extent``.
    # (This used a (n_wave - 1)-long vector against the n_wave-row Jacobian and
    # could not run at all; the terms were off by default, so nobody noticed.)
    weights = jnp.concatenate([dln[:1], 0.5 * (dln[:-1] + dln[1:]), dln[-1:]])

    def gradient_norm(theta):
        jac = jax.jacfwd(lambda t: smoothness_ln_f(gp, t, cfg, lam))(theta)
        # the epsilon keeps the derivative of sqrt finite if a gradient is exactly zero
        return jnp.sqrt(jnp.sum(jac**2 * weights[:, None], axis=0) / extent + 1.0e-12)

    def per_star(theta):
        n = gradient_norm(theta)
        return jnp.sum(n**2), jnp.sum(jax.jacfwd(gradient_norm)(theta) ** 2)

    d1, d2 = jax.vmap(per_star)(u_sub[:, :4])
    return d1, d2


def smoothness_terms(gp: GlobalParams, cfg: ModelConfig, bandset: BandSet, u_batch):
    """The four smoothness penalties, evaluated on a subsample of the batch.

    These are means (or a standard deviation) over stars, so a subsample is an
    unbiased estimate whose noise averages out over steps, and it keeps the
    second derivative terms off the critical path.  The subsample is a prefix of
    the batch, which is itself a random draw from a permuted index array, so the
    prefix is itself a random sample -- no extra bookkeeping needed.
    """
    n_sub = max(1, int(cfg.smooth_fraction * u_batch.shape[0]))
    u_sub = u_batch[:n_sub]

    p1, p2 = _lambda_smoothness(gp, cfg, bandset, u_sub)
    if cfg.smooth_theta_1 or cfg.smooth_theta_2:
        d1, d2 = _theta_smoothness(gp, cfg, bandset, u_sub)
        theta1 = cfg.smooth_theta_1 * jnp.std(d1)
        theta2 = cfg.smooth_theta_2 * jnp.mean(d2)
    else:
        theta1 = jnp.zeros(())
        theta2 = jnp.zeros(())
    return {
        "lambda_1": cfg.smooth_lambda_1 * p1,
        "lambda_2": cfg.smooth_lambda_2 * p2,
        "theta_1": theta1,
        "theta_2": theta2,
    }


def regularization_terms(
    gp: GlobalParams, cfg: ModelConfig, bandset: BandSet, u_batch
) -> Dict[str, jnp.ndarray]:
    """Penalty terms, one number per category.

    Grouped rather than summed straight away so the history and the progress
    figure can say *which* prior is doing the work: a fit that stalls is either
    the network fighting its L2 or the calibration pushing its bounds, and the
    total alone cannot tell them apart.

    The smoothness terms are functions of the *stellar parameters as well as the
    network*, but they are deliberately not part of the per-star objective: the
    Gauss-Newton step maximizes each star's own posterior (data times catalog
    prior) and must not be steered by a prior on the global function.
    """
    smooth = smoothness_terms(gp, cfg, bandset, u_batch)
    return {
        "network": cfg.l2_net * l2_penalty(gp.net),
        "smoothness": sum(smooth.values()),
        "extinction": (
            cfg.smooth_ln_r0 * jnp.mean(jnp.diff(gp.ln_r0, 2) ** 2)
            + _curve_smoothness(gp, cfg, bandset)
            + cfg.smooth_r_lambda_0 * curve_p0(gp.dln_r, bandset.lam)
            # the learned dust-map scales (index 0 is a placeholder)
            + 0.5
            * jnp.mean(
                (
                    (gp.ln_s_dust[1:] - jnp.log(jnp.asarray(cfg.dust_s_init[1:])))
                    / cfg.sigma_ln_s_dust
                )
                ** 2
            )
        ),
        "photometry": (
            0.5 * jnp.mean((gp.zp / cfg.sigma_zp) ** 2)
            + 0.5 * jnp.mean((gp.shape_a / cfg.sigma_shape) ** 2)
            + 0.5 * jnp.mean((gp.shape_c / cfg.sigma_shape) ** 2)
            + 0.5 * jnp.mean((gp.xp_zp / cfg.sigma_xp_zp) ** 2)
        ),
        "parallax": 0.5 * (gp.parallax_zp / cfg.sigma_parallax_zp) ** 2,
        "calibration": calibration_regularization(gp.calib, cfg)
        + xp_calibration_regularization(gp.xp_calib, cfg),
    }


def regularization(gp: GlobalParams, cfg: ModelConfig, bandset: BandSet, u_batch):
    terms = regularization_terms(gp, cfg, bandset, u_batch)
    return sum(terms[name] for name in PENALTY_GROUPS)


#: Parameter groups, for freezing.  Every leaf of ``GlobalParams`` is in one.
GROUPS = (
    "net",
    "ln_r0",
    "dln_r",
    "zp",
    "shape",
    "parallax_zp",
    "calib",
    "xp_zp",
    "xp_calib",
    "dust_scale",
)
CALIBRATION_GROUPS = ("zp", "shape", "parallax_zp", "calib", "xp_zp", "xp_calib")

#: ``fit_latents``: run the per-star Gauss-Newton solve.  ``free``: the groups
#: the optimizer may move.  ``subset``: train on the high-quality stars only.
STAGES = {
    # Frozen stars, frozen calibration: a rough spectrum model and extinction
    # curve.  ``dln_r`` only responds to xi, which is fixed at 0 here.
    "frozen": dict(
        fit_latents=False,
        free=("net", "ln_r0", "dust_scale"),
        subset=True,
    ),
    # Between ``frozen`` and ``latent``: one pass over the high-quality subset
    # with every global parameter fixed, running many Gauss-Newton steps per
    # star so the per-star latents (especially xi) settle before dln_r moves.
    "latent_init": dict(
        fit_latents=True,
        free=(),
        subset=True,
        latent_only=True,
    ),
    # Free the per-star parameters (and the curve's xi dependence); the
    # calibration stays at its starting values.
    "latent": dict(
        fit_latents=True,
        free=("net", "ln_r0", "dln_r", "dust_scale"),
        subset=True,
    ),
    # The same one-pass latent-only warm-up as ``latent_init``, but for every
    # star.  Non-HQ stars enter the Gauss-Newton solve for the first time here,
    # before the full stage lets the global parameters move.
    "latent_init_all": dict(
        fit_latents=True,
        free=(),
        subset=False,
        latent_only=True,
    ),
    "full": dict(fit_latents=True, free=GROUPS, subset=False),
}


def latent_only_chunks(indices, batch_size: int):
    """Split ``indices`` into one-pass batches, including a final short batch."""
    indices = np.asarray(indices, dtype=np.int64)
    step = max(1, int(batch_size))
    return [indices[i : i + step] for i in range(0, len(indices), step)]


def stage_spec(cfg: ModelConfig) -> dict:
    if cfg.stage not in STAGES:
        raise ValueError(f"unknown stage {cfg.stage!r}; choose from {sorted(STAGES)}")
    return STAGES[cfg.stage]


def param_labels(gp: GlobalParams, free=GROUPS):
    """Label every leaf ``"model"``, ``"calib"`` or ``"frozen"`` for ``optax.multi_transform``.

    The first two differ in learning rate, and the calibration one additionally
    carries the freeze/ramp schedule; a group not in ``free`` is not updated.
    """

    def label(group, kind="model"):
        return kind if group in free else "frozen"

    return GlobalParams(
        net=label("net"),
        ln_r0=label("ln_r0"),
        dln_r=label("dln_r"),
        zp=label("zp"),
        shape_a=label("shape"),
        shape_c=label("shape"),
        parallax_zp=label("parallax_zp"),
        calib=jax.tree_util.tree_map(lambda _: label("calib", "calib"), gp.calib),
        xp_zp=label("xp_zp"),
        xp_calib=jax.tree_util.tree_map(
            lambda _: label("xp_calib", "calib"), gp.xp_calib
        ),
        ln_s_dust=label("dust_scale"),
    )


def calibration_ramp(cfg: ModelConfig, n_steps: int, step_offset: int = 0):
    """1-D schedule: 0 while frozen, then linear to 1 over ``calib_ramp_frac``.

    Applied to the calibration's **updates**, not to its gradients: Adam's step
    is invariant to a constant rescaling of the gradient, so scaling gradients
    would not ramp anything.
    """
    release = cfg.calib_release_frac * n_steps
    span = max(1.0, cfg.calib_ramp_frac * n_steps)

    def schedule(count):
        return jnp.clip((count + step_offset - release) / span, 0.0, 1.0)

    return schedule


def lr_multiplier(cfg: ModelConfig, n_steps: int, step_offset: int = 0):
    """Step -> factor on the learning rate: ``None`` for a constant rate.

    ``"cosine"``: linear warmup from 0 over ``lr_warmup_frac`` of the run, then a
    half-cosine down to ``lr_final_frac``.
    """
    if cfg.lr_schedule == "constant":
        return None
    if cfg.lr_schedule != "cosine":
        raise ValueError(f"unknown lr_schedule {cfg.lr_schedule!r}")
    warm = max(1.0, cfg.lr_warmup_frac * n_steps)
    span = max(1.0, n_steps - warm)

    def schedule(count):
        count = jnp.asarray(count, dtype=jnp.float32) + step_offset
        t = jnp.clip((count - warm) / span, 0.0, 1.0)
        decay = cfg.lr_final_frac + (1.0 - cfg.lr_final_frac) * 0.5 * (1.0 + jnp.cos(jnp.pi * t))
        return jnp.where(count < warm, count / warm, decay)

    return schedule


def make_optimizer(cfg: ModelConfig, n_steps: int, gp: GlobalParams, step_offset: int = 0):
    """AdamW + AMSGrad, with the calibration in its own frozen/ramped group."""
    mult = lr_multiplier(cfg, n_steps, step_offset)

    def rate(base):
        """A float for a constant rate, a schedule otherwise."""
        return base if mult is None else (lambda count: base * mult(count))

    adamw_amsgrad = lambda lr: optax.chain(  # noqa: E731 - reads better inline
        optax.scale_by_amsgrad(b1=0.9, b2=cfg.adam_beta_2),
        optax.add_decayed_weights(cfg.weight_decay),
        optax.scale_by_learning_rate(lr),
    )
    transforms = {
        "model": adamw_amsgrad(rate(cfg.learning_rate)),
        "calib": optax.chain(
            optax.scale_by_amsgrad(b1=0.9, b2=cfg.adam_beta_2),
            optax.scale_by_learning_rate(rate(cfg.learning_rate * cfg.calib_lr_mult)),
            optax.scale_by_schedule(calibration_ramp(cfg, n_steps, step_offset)),
        ),
    }
    transforms["frozen"] = optax.set_to_zero()
    labels = param_labels(gp, stage_spec(cfg)["free"])
    # Frozen leaves are zeroed *before* the global-norm clip: their (ignored)
    # gradients must not shrink the step of the leaves that are being trained.
    return optax.chain(
        optax.multi_transform(
            {"model": optax.identity(), "calib": optax.identity(), "frozen": optax.set_to_zero()},
            labels,
        ),
        optax.clip_by_global_norm(cfg.grad_clip),
        optax.multi_transform(transforms, labels),
    )


def observable_deviances(parts, obs_batch) -> Dict[str, jnp.ndarray]:
    """Mean ``-2 ln L`` of each observable, over the stars that *have* it.

    Averaging over all stars would make an observable look better the rarer it
    is; a star without XP contributes exactly zero to the XP term, so the
    denominator is the number of stars with a spectrum.
    """
    present = {
        "photometry": jnp.any(obs_batch["mask"], axis=-1),
        "parallax": obs_batch["use_parallax"],
        "prior": jnp.ones(obs_batch["mask"].shape[:1], dtype=bool),
        "xp_bp": obs_batch.get("has_xp_bp"),
        "xp_rp": obs_batch.get("has_xp_rp"),
    }
    out = {}
    for name, deviance in parts.items():
        n = jnp.maximum(jnp.sum(present[name]), 1)
        out[f"dev_{name}"] = jnp.sum(deviance) / n
    return out


def fix_latents(gp: GlobalParams, u_batch, obs_batch):
    """Stage ``frozen``: the per-star values at their measured settings.

    theta and ``ln r`` are already at the catalog mean and the parallax distance
    (``initial_latent``) and never move.  ``E`` is the dust-map value times the
    learned scale ``s`` -- *differentiable in s*, which is how the dust scales get
    learned while the stars stay fixed -- and ``xi_raw`` is zero (so physical
    ``xi`` is zero).
    """
    u = u_batch.at[:, 6].set(0.0)
    if "E_tier" in obs_batch:
        tier = obs_batch["E_tier"]
        has = tier > 0
        e_native = jnp.maximum(jnp.where(has, obs_batch["E_hat"], 0.0), 1.0e-4)
        ln_e = jnp.log(e_native) + gp.ln_s_dust[jnp.where(has, tier, 0)]
        u = u.at[:, 5].set(jnp.where(has, ln_e, u[:, 5]))
    return u


def make_functions(cfg: ModelConfig, bandset: BandSet, n_steps: int, gp, step_offset: int = 0):
    optimizer = make_optimizer(cfg, n_steps, gp, step_offset)
    fit_latents = stage_spec(cfg)["fit_latents"]

    def global_loss(gp, u_batch, obs_batch):
        if not fit_latents:
            u_batch = fix_latents(gp, u_batch, obs_batch)
        parts = jax.vmap(star_deviance_parts, in_axes=(None, 0, 0, None, None))(
            gp, u_batch, obs_batch, cfg, bandset
        )
        deviance = sum(parts.values())
        # 0.5 * deviance, so that the Gaussian limit is exactly the old
        # 0.5 * chi^2 and the regularization keeps its relative weight.
        nll = 0.5 * jnp.mean(deviance)
        terms = regularization_terms(gp, cfg, bandset, u_batch)
        total = nll + sum(terms[name] for name in PENALTY_GROUPS)
        # ``aux`` carries the breakdown out of the same forward pass: splitting
        # the loss into the pieces would otherwise cost another evaluation.
        return total, {
            "nll": nll,
            **{f"pen_{k}": v for k, v in terms.items()},
            **observable_deviances(parts, obs_batch),
        }

    @jax.jit
    def step(gp, opt_state, u_batch, obs_batch):
        if fit_latents:
            u_batch = solve_batch(gp, u_batch, obs_batch, cfg, bandset)
        else:
            u_batch = jax.lax.stop_gradient(fix_latents(gp, u_batch, obs_batch))
        (loss, metrics), grads = jax.value_and_grad(
            global_loss, argnums=0, has_aux=True
        )(gp, u_batch, obs_batch)
        updates, opt_state = optimizer.update(grads, opt_state, gp)
        proposed = optax.apply_updates(gp, updates)
        # A single non-finite gradient is enough to turn every parameter into a
        # NaN, after which every subsequent loss is NaN and the run is over --
        # there is no way back, because the optimizer state carries the NaN too.
        # So refuse the update outright rather than trust it: one lost step is
        # cheap, a dead run is not.
        sane = jnp.all(
            jnp.stack(
                [jnp.all(jnp.isfinite(x)) for x in jax.tree_util.tree_leaves(proposed)]
            )
        )
        gp = jax.tree_util.tree_map(
            lambda new, old: jnp.where(sane, new, old), proposed, gp
        )
        return gp, opt_state, u_batch, {**metrics, "loss": loss, "sane": sane}

    @jax.jit
    def refit(gp, u_batch, obs_batch):
        if not fit_latents:
            return fix_latents(gp, u_batch, obs_batch)
        return solve_batch(gp, u_batch, obs_batch, cfg, bandset)

    @jax.jit
    def evaluate(gp, u_batch, obs_batch):
        """``(loss, metrics)`` without touching the optimizer state."""
        return global_loss(gp, u_batch, obs_batch)

    return step, refit, evaluate


# ---------------------------------------------------------------------------
# Checkpointing
# ---------------------------------------------------------------------------
def _atomic_savez(path: Path, **arrays) -> None:
    """``np.savez`` that never leaves a half-written file behind."""
    path = Path(path)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(path)


def save_global(path: Path, gp: GlobalParams) -> None:
    leaves, _ = jax.tree_util.tree_flatten(gp)
    arrays = {f"leaf_{i:03d}": np.asarray(leaf) for i, leaf in enumerate(leaves)}
    _atomic_savez(path, **arrays)


def save_checkpoint(run_dir: Path, cfg, gp, u_all, obs, val_idx, grid, history) -> None:
    """Everything a later run needs to warm-start from this one (``--init-from``).

    Written at every progress step as well as at the end, so a run that dies after
    hours still leaves its model behind.  (The optimizer state is not kept: a
    warm start begins with a fresh one, which is what the stages do anyway.)
    """
    cfg.save(run_dir / "config.json")
    save_global(run_dir / "params.npz", gp)
    _atomic_savez(
        run_dir / "latents.npz",
        latent=np.asarray(u_all),
        source_id=obs["source_id"],
        validation=np.isin(np.arange(len(obs["source_id"])), val_idx),
        wavelength=grid.lam,
    )
    progress.save_history(history, run_dir / "history.json")


def load_global(
    path: Path, cfg: ModelConfig, bandset: BandSet, grid, key=None
) -> GlobalParams:
    if key is None:
        key = jax.random.PRNGKey(0)
    template = init_global(cfg, grid, bandset, key)
    tleaves, treedef = jax.tree_util.tree_flatten(template)
    data = np.load(path)
    # JAX arrays, not numpy: a numpy leaf cannot be indexed by a traced value
    # (``gp.ln_s_dust[tier]``) when ``gp`` is closed over by a jitted function.
    leaves = [jnp.asarray(data[f"leaf_{i:03d}"]) for i in range(len(tleaves))]
    return jax.tree_util.tree_unflatten(treedef, leaves)


def calibrate_flux_scale(gp: GlobalParams, u_all, obs_all, bandset: BandSet, cfg: ModelConfig, max_stars: int = 4096) -> GlobalParams:
    """Shift the network's output bias so that the initial flux scale matches.

    The blackbody initialization is a guess; the data pin the absolute flux.  We
    put every band into AB magnitude space for this one calibration step (a
    magnitude offset is a flux scale), take the inverse-variance weighted mean
    of ``m_obs - m_pred``, and add the corresponding constant to the network's
    output bias.  The per-band zero points and the per-star distances absorb the
    rest.
    """
    import dataclasses

    from .filters import NANOMAGGIE_ZP
    from .model import latent_ln_f
    from .surveys.base import SPACE_FLUX, SPACE_VEGA

    n = min(len(u_all), max_stars)
    u = u_all[:n]
    ln_f = jax.vmap(lambda uu: latent_ln_f(gp, uu, cfg, bandset.lam))(u)
    m_pred = jax.vmap(
        lambda f: bandset.predicted_magnitudes(f, gp.shape_a, gp.shape_c, gp.zp)
    )(ln_f)

    value = obs_all["value"][:n]
    sigma = obs_all["error"][:n]
    mask = obs_all["mask"][:n]
    space = jnp.asarray(bandset.space)[None, :]
    ab_offset = jnp.asarray(bandset.ab_offset)[None, :]
    mag_ratio = 2.5 / jnp.log(10.0)

    positive = value > 0.0
    safe_value = jnp.where(positive, value, 1.0)
    m_obs = jnp.where(
        space == SPACE_FLUX,
        NANOMAGGIE_ZP - 2.5 * jnp.log10(safe_value),
        jnp.where(space == SPACE_VEGA, value + ab_offset, value),
    )
    sigma_m = jnp.where(
        space == SPACE_FLUX,
        mag_ratio * sigma / jnp.maximum(safe_value, 1e-30),
        sigma,
    )
    valid = mask & jnp.where(space == SPACE_FLUX, positive, True)
    weight = jnp.where(valid, 1.0 / sigma_m**2, 0.0)
    delta = jnp.where(valid, m_obs - m_pred, 0.0)
    offset = jnp.sum(weight * delta) / jnp.maximum(jnp.sum(weight), 1e-30)
    shift = -offset * jnp.log(10.0) / 2.5
    log.info("initial flux-scale correction: %.2f mag", float(offset))
    return dataclasses.replace(
        gp,
        net={
            **gp.net,
            "out": {**gp.net["out"], "b": gp.net["out"]["b"] + shift},
        },
    )


def validation_mask(source_id, fraction: float, seed: int = 0) -> np.ndarray:
    """``True`` for the ~``fraction`` of stars held out, by a hash of the id.

    SplitMix64 finalizer: a star's membership depends on its id and the seed only,
    not on which other stars are in the table.
    """
    x = np.asarray(source_id).astype(np.uint64) + np.uint64(seed)
    with np.errstate(over="ignore"):
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        x = x ^ (x >> np.uint64(31))
    return (x >> np.uint64(11)).astype(np.float64) / float(1 << 53) < fraction


def _warm_start(run_dir: Path, gp, latent, source_id, cfg, bandset, grid):
    """Parameters (and, where the ids match, per-star latents) of an earlier run."""
    gp = load_global(run_dir / "params.npz", cfg, bandset, grid)
    path = run_dir / "latents.npz"
    if path.exists():
        previous = np.load(path)
        ids = np.asarray(previous["source_id"])
        order = np.argsort(ids)
        pos = np.searchsorted(ids[order], source_id)
        pos = np.clip(pos, 0, len(ids) - 1)
        found = ids[order][pos] == source_id
        latent = np.array(latent, copy=True)
        latent[found] = np.asarray(previous["latent"])[order[pos[found]]]
        log.info("warm start from %s: %d of %d stars carried over", run_dir, found.sum(), len(found))
    return gp, latent


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------
def train(
    cfg: ModelConfig,
    *,
    run_name: str | None = None,
    max_stars: int | None = None,
    observations_path=None,
    verbose: bool = True,
) -> Path:
    run_name = run_name or cfg.run_name
    run_dir = MODELS_DIR / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    obs = load_observations(observations_path) if observations_path else load_observations()
    bandset = load_band_set()
    expected = registry.band_names()
    if tuple(obs["band_names"]) != expected or tuple(bandset.names) != expected:
        raise RuntimeError(
            "the filter bank and the observation table disagree about the band "
            "order; re-run `ssm download-filters` and `ssm build-observations`"
        )

    if "dust_s_init" in obs:
        # The scales the dust maps were put on when the priors were built.
        cfg.dust_s_init = obs["dust_s_init"]

    n_star = len(obs["source_id"])
    if max_stars is not None and max_stars < n_star:
        keep = np.random.default_rng(cfg.seed).choice(n_star, max_stars, replace=False)
        keep.sort()
        for key in list(obs):
            if isinstance(obs[key], np.ndarray) and obs[key].shape[:1] == (n_star,):
                obs[key] = obs[key][keep]
        n_star = max_stars

    spec = stage_spec(cfg)
    latent_only = bool(spec.get("latent_only", False))
    rng = np.random.default_rng(cfg.seed)
    if spec["subset"]:
        pool = np.flatnonzero(high_quality(obs))
        log.info(
            "stage %r trains on the high-quality subset: %d of %d stars",
            cfg.stage,
            len(pool),
            n_star,
        )
        if len(pool) < 2:
            raise RuntimeError(
                "the high-quality subset is empty; has `ssm dust-priors` been run?"
            )
    else:
        pool = np.arange(n_star)
    # Validation by star, from a hash of its id: the same stars are held out in
    # every stage and every run, whatever pool the stage trains on.  (A random
    # split of the pool would let stage 2 validate on stars that stages 1 and 1.5
    # trained on.)
    held_out = validation_mask(obs["source_id"], cfg.validation_fraction, cfg.seed)
    val_idx = pool[held_out[pool]]
    train_idx = pool[~held_out[pool]]
    if len(val_idx) == 0 and len(pool) > 1:  # a tiny sample: keep one to validate on
        val_idx, train_idx = pool[:1], pool[1:]

    # The filter bank fixes the model grid: the network emits one number per
    # band-integration bin, so the two must not drift apart.
    grid = WavelengthGrid(lam=bandset.lam, dlam=bandset.dlam)
    gp = init_global(cfg, grid, bandset, jax.random.PRNGKey(cfg.seed))
    latent = initial_latent(obs["prior_mean"], obs["parallax"])

    # Kept on the host: the XP Cholesky factors alone are ~4 GB for 318k stars,
    # so only the batch being worked on goes to the (shared) GPU.
    host = {
        key: np.asarray(obs[key]) for key in (*OBS_KEYS, *XP_KEYS, *DUST_KEYS) if key in obs
    }

    def batch_obs(idx):
        idx = np.asarray(idx)
        return {key: jnp.asarray(value[idx]) for key, value in host.items()}

    history: List[Dict[str, float]] = []
    resumed_at = 0
    if cfg.resume and (run_dir / "history.json").exists() and (run_dir / "params.npz").exists():
        # Pick up a run that was killed: parameters, latents and history come from its
        # last checkpoint, the schedules continue from that step.  Not kept in the
        # checkpoint: the optimizer's moments (rebuilt within ~1000 steps) and the batch order.
        gp, latent = _warm_start(run_dir, gp, latent, obs["source_id"], cfg, bandset, grid)
        history = json.load(open(run_dir / "history.json"))
        resumed_at = len(history)
        rng = np.random.default_rng(cfg.seed + resumed_at)
        log.info("resuming %s from step %d", run_name, resumed_at)
    elif cfg.init_from:
        gp, latent = _warm_start(Path(cfg.init_from), gp, latent, obs["source_id"], cfg, bandset, grid)
    u_all = jnp.asarray(latent)

    if not cfg.init_from and not resumed_at:
        gp = calibrate_flux_scale(
            gp, u_all, batch_obs(np.arange(min(n_star, 4096))), bandset, cfg
        )

    # The freeze/ramp schedule is defined in steps, so it has to know the budget.
    if latent_only:
        chunks = latent_only_chunks(train_idx, cfg.batch_size)
        n_batch = max(1, len(chunks))
        n_steps = n_batch
        log.info(
            "stage %r: one pass over %d stars in %d batches, %d GN steps per star",
            cfg.stage,
            len(train_idx),
            n_batch,
            cfg.n_gn_steps,
        )
    else:
        n_batch = max(1, len(train_idx) // cfg.batch_size)
        n_steps = max(1, n_batch * cfg.n_epochs)
        log.info(
            "%d steps total (%d batches of %d stars over %d epochs); "
            "calibration frozen for the first %.0f%% and ramped over the next %.0f%%",
            n_steps,
            n_batch,
            cfg.batch_size,
            cfg.n_epochs,
            100 * cfg.calib_release_frac,
            100 * cfg.calib_ramp_frac,
        )

    step, refit, evaluate = make_functions(cfg, bandset, n_steps, gp, resumed_at)
    opt_state = (
        None if latent_only
        else make_optimizer(cfg, n_steps, gp, resumed_at).init(gp)
    )

    def validate(gp, u_all, vidx):
        """Validation metrics over ``vidx``, in chunks so the GPU holds one batch."""
        totals = {"nll": 0.0, "pen_total": 0.0, "loss": 0.0}
        for lo in range(0, len(vidx), cfg.batch_size):
            sl = vidx[lo : lo + cfg.batch_size]
            vobs = batch_obs(sl)
            u_val = refit(gp, u_all[sl], vobs)
            u_all = u_all.at[sl].set(u_val)
            vloss, vm = evaluate(gp, u_val, vobs)
            w = len(sl) / len(vidx)
            totals["nll"] += w * float(vm["nll"])
            totals["pen_total"] += w * float(sum(vm[f"pen_{g}"] for g in PENALTY_GROUPS))
            totals["loss"] += w * float(vloss)
        return {**totals, "u_all": u_all}

    # Six fixed bright stars, drawn at every progress figure.  Their XP inversions
    # are solved here, once; a failure only costs the panels.
    try:
        panels = StarPanels.standard(obs, bandset, cfg)
        log.info("star panels: %s", [int(i) for i in panels.source_id])
    except Exception as exc:  # noqa: BLE001
        log.warning("no star panels: %s", exc)
        panels = None
    try:
        parameter_panels = ParameterPanels.for_stage(obs, cfg, pool)
    except Exception as exc:  # noqa: BLE001
        log.warning("no parameter panels: %s", exc)
        parameter_panels = None

    if latent_only:
        log.info(
            "training %d stars (%d validation) on %d bands for one latent-only pass",
            len(train_idx),
            len(val_idx),
            bandset.n_band,
        )
    else:
        log.info(
            "training %d stars (%d validation) on %d bands for %d epochs",
            len(train_idx),
            len(val_idx),
            bandset.n_band,
            cfg.n_epochs,
        )

    val_every = max(1, cfg.val_every)
    progress_every = max(1, cfg.progress_every)
    vidx = val_idx if len(val_idx) else None

    bar = tqdm(
        total=n_steps,
        disable=not verbose,
        desc=run_name,
        unit="step",
        dynamic_ncols=True,
    )
    step_count = resumed_at
    n_rejected = 0
    consecutive = 0

    def record_and_draw(step_count, epoch, metrics, val, t0):
        row = progress.record(
            step_count,
            epoch,
            {k: float(v) for k, v in metrics.items()},
            PENALTY_GROUPS,
            val=val,
            seconds=time.time() - t0,
        )
        history.append(row)
        bar.update(1)
        bar.set_postfix(
            loss=f"{row['loss']:.4f}",
            nll=f"{row['nll']:.4f}",
            pen=f"{row['pen_total']:.3e}",
            val="--" if val is None else f"{row['val_loss']:.4f}",
            refresh=False,
        )
        if step_count % progress_every == 0:
            save_checkpoint(run_dir, cfg, gp, u_all, obs, val_idx, grid, history)
            progress.progress_figure(
                history,
                gp,
                cfg,
                bandset,
                run_dir / f"progress_{step_count:06d}.png",
                penalty_groups=PENALTY_GROUPS,
                title=f"{run_name} - step {step_count}/{n_steps}",
            )
            if panels is not None:
                panels.draw(
                    gp, u_all, run_dir / f"stars_{step_count:06d}.png",
                    title=f"{run_name} - step {step_count}/{n_steps}",
                )
            if parameter_panels is not None:
                parameter_panels.draw(
                    gp, u_all, run_dir / f"parameters_{step_count:06d}.png",
                    title=f"{run_name} - step {step_count}/{n_steps}",
                )
        return row

    if latent_only:
        for b, idx in enumerate(chunks):
            if b < resumed_at:
                continue
            t0 = time.time()
            obs_batch = batch_obs(idx)
            u_batch = refit(gp, u_all[idx], obs_batch)
            u_all = u_all.at[idx].set(u_batch)
            loss, metrics = evaluate(gp, u_batch, obs_batch)
            metrics = {**metrics, "loss": loss, "sane": True}
            step_count += 1

            val = None
            is_last = b == len(chunks) - 1
            if vidx is not None and (step_count % val_every == 0 or is_last):
                val = validate(gp, u_all, vidx)
                u_all = val.pop("u_all")

            record_and_draw(step_count, 0, metrics, val, t0)
    else:
        for epoch in range(resumed_at // n_batch, cfg.n_epochs):
            perm = rng.permutation(train_idx)
            for b in range(n_batch):
                if epoch * n_batch + b < resumed_at:
                    continue
                idx = perm[b * cfg.batch_size : (b + 1) * cfg.batch_size]
                t0 = time.time()
                gp, opt_state, u_batch, metrics = step(
                    gp, opt_state, u_all[idx], batch_obs(idx)
                )
                u_all = u_all.at[idx].set(u_batch)
                step_count += 1

                if bool(metrics["sane"]):
                    consecutive = 0
                else:
                    n_rejected += 1
                    consecutive += 1
                    log.warning(
                        "step %d: non-finite update refused (%d so far)",
                        step_count,
                        n_rejected,
                    )
                    if consecutive >= cfg.max_consecutive_rejections:
                        raise RuntimeError(
                            f"{consecutive} consecutive optimizer steps were refused "
                            "for a non-finite gradient; the run is not training"
                        )

                # Validation starts from the per-star values the previous call left
                # behind, so one Gauss-Newton sweep per call is enough to keep them
                # profiled.  A cold start would report the metric of a solution the
                # fit never claimed, which reads as a permanent validation gap.
                val = None
                if vidx is not None and step_count % val_every == 0:
                    val = validate(gp, u_all, vidx)
                    u_all = val.pop("u_all")

                record_and_draw(step_count, epoch, metrics, val, t0)
    bar.close()

    if n_rejected:
        log.warning("%d of %d steps were refused as non-finite", n_rejected, step_count)
    save_checkpoint(run_dir, cfg, gp, u_all, obs, val_idx, grid, history)
    progress.progress_figure(
        history,
        gp,
        cfg,
        bandset,
        run_dir / "progress.png",
        penalty_groups=PENALTY_GROUPS,
        title=f"{run_name} - final ({step_count} steps)",
    )
    if panels is not None:
        panels.draw(
            gp, u_all, run_dir / "stars.png",
            title=f"{run_name} - final ({step_count} steps)",
        )
    if parameter_panels is not None:
        parameter_panels.draw(
            gp, u_all, run_dir / "parameters.png",
            title=f"{run_name} - final ({step_count} steps)",
        )
    log.info("wrote %s", run_dir)
    return run_dir
