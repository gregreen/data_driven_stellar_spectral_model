"""Training stages: what is frozen, what is held at its measured value."""

from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

from ssm import model, train  # noqa: E402
from ssm.config import TINY_CONFIG, ModelConfig  # noqa: E402
from ssm.filters import BandSet  # noqa: E402
from ssm.subset import high_quality  # noqa: E402


def _bandset(grid):
    transmission = np.zeros((2, len(grid)))
    transmission[0] = ((grid.lam > 4000) & (grid.lam < 6000)).astype(float)
    transmission[1] = ((grid.lam > 6000) & (grid.lam < 9000)).astype(float)
    return BandSet(
        lam=grid.lam, dlam=grid.dlam, transmission=transmission,
        pivot=np.array([5000.0, 7500.0]), width=np.array([1000.0, 1500.0]),
        space=np.ones(2, dtype=np.int32), ab_offset=np.zeros(2),
        names=("a", "b"), surveys=("x", "x"),
    )


@pytest.fixture
def setup():
    cfg = ModelConfig(**TINY_CONFIG)
    grid = cfg.wavelength_grid()
    bandset = _bandset(grid)
    gp = model.init_global(cfg, grid, bandset, jax.random.PRNGKey(0))
    return cfg, bandset, gp


def test_every_leaf_of_the_model_is_in_exactly_one_group(setup):
    _, _, gp = setup
    labels = train.param_labels(gp, free=())
    assert set(jax.tree_util.tree_leaves(labels)) == {"frozen"}
    free_all = jax.tree_util.tree_leaves(train.param_labels(gp, free=train.GROUPS))
    assert "frozen" not in free_all


def test_frozen_stage_trains_only_the_global_spectrum_model(setup):
    cfg, _, gp = setup
    labels = train.param_labels(gp, train.STAGES["frozen"]["free"])
    trained = {
        name
        for name in ("net", "ln_r0", "dln_r", "zp", "shape_a", "shape_c", "parallax_zp",
                     "xp_zp", "ln_s_dust")
        if "frozen" not in jax.tree_util.tree_leaves(getattr(labels, name))
    }
    assert trained == {"net", "ln_r0", "ln_s_dust"}
    for name in ("calib", "xp_calib"):
        assert set(jax.tree_util.tree_leaves(getattr(labels, name))) == {"frozen"}


def test_latent_init_stage_freezes_globals_and_updates_latents(setup):
    cfg, _, gp = setup
    spec = train.STAGES["latent_init"]
    assert spec["fit_latents"] is True
    assert spec["subset"] is True
    assert spec.get("latent_only") is True
    assert spec["free"] == ()
    labels = train.param_labels(gp, spec["free"])
    assert set(jax.tree_util.tree_leaves(labels)) == {"frozen"}
    assert train.stage_spec(ModelConfig(stage="latent_init")) is spec


def test_latent_only_chunks_cover_every_star_including_the_tail():
    indices = np.arange(10)
    chunks = train.latent_only_chunks(indices, 4)
    assert [len(chunk) for chunk in chunks] == [4, 4, 2]
    assert np.array_equal(np.concatenate(chunks), indices)


def test_latent_init_all_stage_is_all_star_latent_only(setup):
    cfg, _, gp = setup
    spec = train.STAGES["latent_init_all"]
    assert spec["fit_latents"] is True
    assert spec["subset"] is False
    assert spec.get("latent_only") is True
    assert spec["free"] == ()
    labels = train.param_labels(gp, spec["free"])
    assert set(jax.tree_util.tree_leaves(labels)) == {"frozen"}
    assert train.stage_spec(ModelConfig(stage="latent_init_all")) is spec


def test_a_frozen_leaf_does_not_move_and_does_not_slow_the_others(setup):
    cfg, _, gp = setup
    cfg = ModelConfig(**TINY_CONFIG, stage="frozen")
    opt = train.make_optimizer(cfg, 100, gp)
    state = opt.init(gp)
    grads = jax.tree_util.tree_map(jnp.ones_like, gp)
    updates, _ = opt.update(grads, state, gp)
    assert float(jnp.abs(updates.zp).max()) == 0.0
    assert float(jnp.abs(updates.xp_calib.ln_add).max()) == 0.0
    assert float(jnp.abs(updates.ln_r0).max()) > 0.0

    # a huge gradient on a frozen leaf must not shrink the free leaves' step
    huge = grads.__class__(**{**grads.as_dict(), "zp": grads.zp * 1e9})
    updates_huge, _ = opt.update(huge, opt.init(gp), gp)
    assert float(jnp.abs(updates_huge.ln_r0).max()) == pytest.approx(
        float(jnp.abs(updates.ln_r0).max()), rel=1e-4
    )


def test_unknown_stage_is_an_error():
    with pytest.raises(ValueError):
        train.stage_spec(ModelConfig(stage="nope"))


def test_fix_latents_puts_E_at_the_scaled_map_value_and_xi_at_zero(setup):
    _, _, gp = setup
    u = jnp.tile(jnp.asarray([0.0, 0.0, 4.0, 0.0, 0.3, -1.0, 0.7]), (3, 1))
    obs = {
        "E_tier": jnp.asarray([1, 2, 0]),
        "E_hat": jnp.asarray([0.1, 0.2, 0.0]),
    }
    out = train.fix_latents(gp, u, obs)
    s = np.exp(np.asarray(gp.ln_s_dust))
    assert float(jnp.exp(out[0, 5])) == pytest.approx(0.1 * s[1], rel=1e-5)
    assert float(jnp.exp(out[1, 5])) == pytest.approx(0.2 * s[2], rel=1e-5)
    assert float(out[2, 5]) == -1.0  # no tier: left alone
    assert np.all(np.asarray(out[:, 6]) == 0.0)
    assert np.allclose(np.asarray(out[:, :5]), np.asarray(u[:, :5]))


def test_fix_latents_is_differentiable_in_the_dust_scale(setup):
    _, _, gp = setup
    u = jnp.tile(jnp.asarray([0.0, 0.0, 4.0, 0.0, 0.3, -1.0, 0.7]), (1, 1))
    obs = {"E_tier": jnp.asarray([1]), "E_hat": jnp.asarray([0.1])}
    g = jax.grad(lambda ln_s: train.fix_latents(
        model.GlobalParams(**{**gp.as_dict(), "ln_s_dust": ln_s}), u, obs)[0, 5])(gp.ln_s_dust)
    assert float(g[1]) == pytest.approx(1.0) and float(g[0]) == 0.0


def _table(**kw):
    n = 4
    cov = np.tile(np.diag([0.01, 0.01, 0.01, 0.01]), (n, 1, 1))
    base = {
        "prior_mean": np.zeros((n, 4)),
        "prior_cov": cov,
        "measured": np.ones((n, 4), dtype=bool),
        "parallax": np.full(n, 1.0),
        "parallax_error": np.full(n, 0.05),
        "use_parallax": np.ones(n, dtype=bool),
        "E_tier": np.array([1, 2, 3, 0]),
        "E_sigma": np.array([0.02, 0.02, 0.02, 1.0]),
    }
    base.update(kw)
    return base


def test_the_high_quality_subset_needs_parameters_parallax_and_a_dust_tier():
    assert high_quality(_table()).tolist() == [True, True, True, False]


def test_each_cut_removes_a_star():
    cov = _table()["prior_cov"].copy()
    cov[0, 0, 0] = 0.3**2   # sigma(theta_0) 0.3 -> Teff sigma 300 K at 5000 K
    cov[1, 1, 1] = 0.3**2   # [Fe/H] sigma 0.3
    cov[2, 2, 2] = 0.3**2   # logg sigma 0.3
    keep = high_quality(_table(prior_cov=cov))
    assert keep.tolist() == [False, False, False, False]

    use = np.array([True, False, True, True])
    assert high_quality(_table(use_parallax=use)).tolist() == [True, False, True, False]
    err = np.array([0.05, 0.05, 0.2, 0.05])  # S/N 5 for the third star
    assert high_quality(_table(parallax_error=err)).tolist() == [True, True, False, False]
    sig = np.array([0.02, 0.5, 0.02, 1.0])   # a loose dust prior on the second
    assert high_quality(_table(E_sigma=sig)).tolist() == [True, False, True, False]


def test_unmeasured_axes_fail_the_subset():
    measured = np.ones((4, 4), dtype=bool)
    measured[0, 1] = False
    assert high_quality(_table(measured=measured)).tolist() == [False, True, True, False]
