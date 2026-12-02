"""The Gauss-Newton step must decrease the per-star objective."""

from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

from ssm import latent, model, train  # noqa: E402
from ssm.config import ModelConfig, TINY_CONFIG, WavelengthGrid  # noqa: E402
from ssm.filters import BandSet  # noqa: E402


def _bandset(grid):
    transmission = np.zeros((2, len(grid)))
    transmission[0] = ((grid.lam > 4000) & (grid.lam < 6000)).astype(float)
    transmission[1] = ((grid.lam > 6000) & (grid.lam < 9000)).astype(float)
    return BandSet(
        lam=grid.lam,
        dlam=grid.dlam,
        transmission=transmission,
        pivot=np.array([5000.0, 7500.0]),
        width=np.array([1000.0, 1500.0]),
        space=np.ones(2, dtype=np.int32),
        ab_offset=np.zeros(2),
        names=("a", "b"),
        surveys=("x", "x"),
    )


def test_gn_decreases_objective():
    cfg = ModelConfig(**TINY_CONFIG)
    grid = cfg.wavelength_grid()
    bandset = _bandset(grid)
    gp = model.init_global(cfg, grid, bandset, jax.random.PRNGKey(0))

    u = jnp.asarray([0.05, 0.1, 4.2, 0.0, 0.0, np.log(0.2), 0.1])
    ln_f = model.latent_ln_f(gp, u, cfg, grid.lam)
    mag = np.asarray(
        bandset.predicted_magnitudes(ln_f, gp.shape_a, gp.shape_c, gp.zp)
    )

    # Observations 0.1 mag fainter than the model at u, with 0.01 mag errors.
    obs = {
        "value": jnp.asarray(mag + 0.1),
        "error": jnp.asarray([0.01, 0.01]),
        "mask": jnp.asarray([True, True]),
        "parallax": jnp.asarray(1.0),
        "parallax_error": jnp.asarray(0.05),
        "use_parallax": jnp.asarray(True),
        "prior_mean": jnp.asarray([0.0, 0.0, 4.0, 0.0]),
        "prior_chol": jnp.asarray(np.eye(4)),
    }

    before = float(latent.star_neg_log_post(gp, u, obs, cfg, bandset))
    u2 = latent.solve_star(gp, u, obs, cfg, bandset)
    after = float(latent.star_neg_log_post(gp, u2, obs, cfg, bandset))
    assert np.isfinite(after)
    assert after < before


def test_spectrum_evaluated_once(monkeypatch):
    """All observables must consume a single model evaluation per star."""
    cfg = ModelConfig(**TINY_CONFIG)
    grid = cfg.wavelength_grid()
    bandset = _bandset(grid)
    gp = model.init_global(cfg, grid, bandset, jax.random.PRNGKey(0))

    u = jnp.asarray([0.05, 0.1, 4.2, 0.0, 0.0, np.log(0.2), 0.1])
    obs = {
        "value": jnp.asarray([20.0, 21.0]),
        "error": jnp.asarray([0.1, 0.1]),
        "mask": jnp.asarray([True, True]),
        "parallax": jnp.asarray(1.0),
        "parallax_error": jnp.asarray(0.05),
        "use_parallax": jnp.asarray(True),
        "prior_mean": jnp.asarray([0.0, 0.0, 4.0, 0.0]),
        "prior_chol": jnp.asarray(np.eye(4)),
    }

    calls = {"n": 0}
    original = latent.latent_ln_f

    def counted(*args, **kwargs):
        calls["n"] += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(latent, "latent_ln_f", counted)
    r = latent.star_residual(gp, u, obs, cfg, bandset)
    assert calls["n"] == 1
    assert np.all(np.isfinite(np.asarray(r)))
