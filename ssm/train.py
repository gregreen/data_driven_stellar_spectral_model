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

import jax
import jax.numpy as jnp
import numpy as np
import optax

from . import registry
from .calibration import calibration_regularization
from .config import MODELS_DIR, ModelConfig, PLOT_DIR, WavelengthGrid
from .dataset import load_observations
from .filters import BandSet, load_band_set
from .latent import solve_batch, star_deviance
from .model import GlobalParams, init_global, initial_latent
from .network import l2_penalty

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


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------
def regularization(gp: GlobalParams, cfg: ModelConfig, ln_r0_init):
    reg = cfg.l2_net * l2_penalty(gp.net)
    reg = reg + cfg.l2_ln_r0 * jnp.mean((gp.ln_r0 - ln_r0_init) ** 2)
    reg = reg + cfg.smooth_ln_r0 * jnp.mean(jnp.diff(gp.ln_r0, 2) ** 2)
    reg = reg + cfg.l2_dln_r * jnp.mean(gp.dln_r**2)
    reg = reg + 0.5 * jnp.mean((gp.zp / cfg.sigma_zp) ** 2)
    reg = reg + 0.5 * jnp.mean((gp.shape_a / cfg.sigma_shape) ** 2)
    reg = reg + 0.5 * jnp.mean((gp.shape_c / cfg.sigma_shape) ** 2)
    reg = reg + 0.5 * (gp.parallax_zp / cfg.sigma_parallax_zp) ** 2
    reg = reg + calibration_regularization(gp.calib, cfg)
    return reg


def param_labels(gp: GlobalParams):
    """Label every leaf ``"model"`` or ``"calib"`` for ``optax.multi_transform``.

    The two groups differ in learning rate, and the calibration one additionally
    carries the freeze/ramp schedule.
    """
    return GlobalParams(
        net="model",
        ln_r0="model",
        dln_r="model",
        zp="model",
        shape_a="model",
        shape_c="model",
        parallax_zp="model",
        calib=jax.tree_util.tree_map(lambda _: "calib", gp.calib),
    )


def calibration_ramp(cfg: ModelConfig, n_steps: int):
    """1-D schedule: 0 while frozen, then linear to 1 over ``calib_ramp_frac``.

    Applied to the calibration's **updates**, not to its gradients: Adam's step
    is invariant to a constant rescaling of the gradient, so scaling gradients
    would not ramp anything.
    """
    release = cfg.calib_release_frac * n_steps
    span = max(1.0, cfg.calib_ramp_frac * n_steps)

    def schedule(count):
        return jnp.clip((count - release) / span, 0.0, 1.0)

    return schedule


def make_optimizer(cfg: ModelConfig, n_steps: int, gp: GlobalParams):
    """AdamW + AMSGrad, with the calibration in its own frozen/ramped group."""
    adamw_amsgrad = lambda lr: optax.chain(  # noqa: E731 - reads better inline
        optax.scale_by_amsgrad(b1=0.9, b2=cfg.adam_beta_2),
        optax.add_decayed_weights(cfg.weight_decay),
        optax.scale_by_learning_rate(lr),
    )
    transforms = {
        "model": adamw_amsgrad(cfg.learning_rate),
        "calib": optax.chain(
            optax.scale_by_amsgrad(b1=0.9, b2=cfg.adam_beta_2),
            optax.scale_by_learning_rate(cfg.learning_rate * cfg.calib_lr_mult),
            optax.scale_by_schedule(calibration_ramp(cfg, n_steps)),
        ),
    }
    return optax.chain(
        optax.clip_by_global_norm(cfg.grad_clip),
        optax.multi_transform(transforms, param_labels(gp)),
    )


def make_functions(cfg: ModelConfig, bandset: BandSet, ln_r0_init, n_steps: int, gp):
    optimizer = make_optimizer(cfg, n_steps, gp)

    def global_loss(gp, u_batch, obs_batch, ln_r0_init):
        deviance = jax.vmap(star_deviance, in_axes=(None, 0, 0, None, None))(
            gp, u_batch, obs_batch, cfg, bandset
        )
        # 0.5 * deviance, so that the Gaussian limit is exactly the old
        # 0.5 * chi^2 and the regularization keeps its relative weight.
        data = 0.5 * jnp.mean(deviance)
        return data + regularization(gp, cfg, ln_r0_init)

    @jax.jit
    def step(gp, opt_state, u_batch, obs_batch, ln_r0_init):
        u_batch = solve_batch(gp, u_batch, obs_batch, cfg, bandset)
        loss, grads = jax.value_and_grad(global_loss, argnums=0)(
            gp, u_batch, obs_batch, ln_r0_init
        )
        updates, opt_state = optimizer.update(grads, opt_state, gp)
        gp = optax.apply_updates(gp, updates)
        return gp, opt_state, u_batch, loss

    @jax.jit
    def refit(gp, u_batch, obs_batch):
        return solve_batch(gp, u_batch, obs_batch, cfg, bandset)

    @jax.jit
    def loss(gp, u_batch, obs_batch, ln_r0_init):
        return global_loss(gp, u_batch, obs_batch, ln_r0_init)

    return step, refit, loss


# ---------------------------------------------------------------------------
# Checkpointing
# ---------------------------------------------------------------------------
def save_global(path: Path, gp: GlobalParams) -> None:
    leaves, _ = jax.tree_util.tree_flatten(gp)
    arrays = {f"leaf_{i:03d}": np.asarray(leaf) for i, leaf in enumerate(leaves)}
    np.savez(path, **arrays)


def load_global(
    path: Path, cfg: ModelConfig, bandset: BandSet, grid, key=None
) -> GlobalParams:
    if key is None:
        key = jax.random.PRNGKey(0)
    template = init_global(cfg, grid, bandset, key)
    tleaves, treedef = jax.tree_util.tree_flatten(template)
    data = np.load(path)
    leaves = [data[f"leaf_{i:03d}"] for i in range(len(tleaves))]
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

    n_star = len(obs["source_id"])
    if max_stars is not None and max_stars < n_star:
        keep = np.random.default_rng(cfg.seed).choice(n_star, max_stars, replace=False)
        keep.sort()
        for key in list(obs):
            if isinstance(obs[key], np.ndarray) and obs[key].shape[:1] == (n_star,):
                obs[key] = obs[key][keep]
        n_star = max_stars

    rng = np.random.default_rng(cfg.seed)
    order = rng.permutation(n_star)
    n_val = max(1, int(cfg.validation_fraction * n_star)) if n_star > 1 else 0
    val_idx = np.sort(order[:n_val])
    train_idx = np.sort(order[n_val:])

    # The filter bank fixes the model grid: the network emits one number per
    # band-integration bin, so the two must not drift apart.
    grid = WavelengthGrid(lam=bandset.lam, dlam=bandset.dlam)
    gp = init_global(cfg, grid, bandset, jax.random.PRNGKey(cfg.seed))
    ln_r0_init = gp.ln_r0

    latent = initial_latent(obs["prior_mean"], obs["parallax"])
    u_all = jnp.asarray(latent)

    obs_all = {
        key: jnp.asarray(obs[key])
        for key in OBS_KEYS
    }

    gp = calibrate_flux_scale(gp, u_all, obs_all, bandset, cfg)

    # The freeze/ramp schedule is defined in steps, so it has to know the budget.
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

    step, refit, loss_fn = make_functions(cfg, bandset, ln_r0_init, n_steps, gp)
    opt_state = make_optimizer(cfg, n_steps, gp).init(gp)

    def batch_obs(idx):
        return {key: obs_all[key][idx] for key in OBS_KEYS}

    history = []
    log.info(
        "training %d stars (%d validation) on %d bands for %d epochs",
        len(train_idx),
        len(val_idx),
        bandset.n_band,
        cfg.n_epochs,
    )

    for epoch in range(cfg.n_epochs):
        t0 = time.time()
        perm = rng.permutation(train_idx)
        running = 0.0
        for b in range(n_batch):
            idx = jnp.asarray(perm[b * cfg.batch_size : (b + 1) * cfg.batch_size])
            gp, opt_state, u_batch, value = step(gp, opt_state, u_all[idx], batch_obs(idx), ln_r0_init)
            u_all = u_all.at[idx].set(u_batch)
            running += float(value)

        train_loss = running / max(n_batch, 1)
        val_loss = float("nan")
        if len(val_idx):
            vidx = jnp.asarray(val_idx)
            vobs = batch_obs(vidx)
            u_val = refit(gp, u_all[vidx], vobs)
            u_all = u_all.at[vidx].set(u_val)
            val_loss = float(loss_fn(gp, u_val, vobs, ln_r0_init))

        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "seconds": round(time.time() - t0, 2),
            "learning_rate": float(cfg.learning_rate),
        }
        history.append(record)
        if verbose:
            log.info(
                "epoch %3d  train %.4f  val %.4f  (%.1fs)",
                epoch,
                train_loss,
                val_loss,
                record["seconds"],
            )

    cfg.save(run_dir / "config.json")
    save_global(run_dir / "params.npz", gp)
    np.savez(
        run_dir / "latents.npz",
        latent=np.asarray(u_all),
        source_id=obs["source_id"],
        validation=np.isin(np.arange(n_star), val_idx),
        wavelength=grid.lam,
    )
    with open(run_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)

    try:
        from .plots import plot_training

        plot_training(history, run_dir / "training_curve.png")
    except Exception as exc:  # noqa: BLE001 - plotting must never fail a run
        log.warning("could not plot training curve: %s", exc)

    log.info("wrote %s", run_dir)
    return run_dir
