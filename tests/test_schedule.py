"""Learning-rate schedule, checkpoints and the adopted smoothness weight."""

from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

from ssm import model, train  # noqa: E402
from ssm.config import TINY_CONFIG, ModelConfig  # noqa: E402


def test_the_curvature_weight_is_ten_times_the_old_one():
    assert ModelConfig().smooth_lambda_2 == pytest.approx(1.0e-4)


def test_a_constant_schedule_has_no_multiplier():
    assert train.lr_multiplier(ModelConfig(), 1000) is None


def test_cosine_warms_up_then_decays_to_the_floor():
    cfg = ModelConfig(lr_schedule="cosine", lr_warmup_frac=0.1, lr_final_frac=0.01)
    mult = train.lr_multiplier(cfg, 1000)
    steps = np.array([0, 50, 100, 550, 999, 1000, 5000])
    m = np.asarray(mult(steps))
    assert m[0] == 0.0 and m[1] == pytest.approx(0.5)      # linear warmup
    assert m[2] == pytest.approx(1.0, abs=1e-3)           # peak at the end of warmup
    assert m[3] == pytest.approx(0.505, abs=0.01)          # half-way down the cosine
    assert m[4] == pytest.approx(0.01, abs=1e-3) and m[5] == pytest.approx(0.01, abs=1e-6)
    assert m[6] == pytest.approx(0.01, abs=1e-6)           # stays at the floor
    assert np.all(np.diff(m[2:6]) < 0)


def test_unknown_schedule_is_an_error():
    with pytest.raises(ValueError):
        train.lr_multiplier(ModelConfig(lr_schedule="nope"), 10)


def _step_size(cfg, count):
    """Size of the first free-leaf update after ``count`` optimizer steps."""
    grid = cfg.wavelength_grid()
    from ssm.filters import BandSet

    t = np.zeros((2, len(grid)))
    t[0] = ((grid.lam > 4000) & (grid.lam < 6000)).astype(float)
    t[1] = ((grid.lam > 6000) & (grid.lam < 9000)).astype(float)
    bandset = BandSet(grid.lam, grid.dlam, t, np.array([5000.0, 7500.0]), np.array([1000.0, 1500.0]),
                      np.ones(2, dtype=np.int32), np.zeros(2), ("a", "b"), ("x", "x"))
    gp = model.init_global(cfg, grid, bandset, jax.random.PRNGKey(0))
    opt = train.make_optimizer(cfg, 1000, gp)
    state = opt.init(gp)
    grads = jax.tree_util.tree_map(jnp.ones_like, gp)
    update = None
    for _ in range(count + 1):
        update, state = opt.update(grads, state, gp)
    return float(jnp.abs(update.ln_r0).max())


def test_the_optimizer_follows_the_schedule():
    cfg = ModelConfig(**TINY_CONFIG, lr_schedule="cosine", lr_warmup_frac=0.1)
    warm, peak, late = _step_size(cfg, 1), _step_size(cfg, 100), _step_size(cfg, 990)
    assert warm < 0.05 * peak and late < 0.05 * peak and peak > 0


def test_a_checkpoint_is_complete_and_leaves_no_temporary_file(tmp_path):
    cfg = ModelConfig(**TINY_CONFIG)
    grid = cfg.wavelength_grid()
    from ssm.filters import BandSet

    t = np.zeros((2, len(grid)))
    t[0] = 1.0
    bandset = BandSet(grid.lam, grid.dlam, t, np.array([5000.0, 7500.0]), np.array([1000.0, 1500.0]),
                      np.ones(2, dtype=np.int32), np.zeros(2), ("a", "b"), ("x", "x"))
    gp = model.init_global(cfg, grid, bandset, jax.random.PRNGKey(0))
    obs = {"source_id": np.arange(5)}
    train.save_checkpoint(tmp_path, cfg, gp, np.zeros((5, 7)), obs, np.array([1]), grid, [{"step": 1}])
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "config.json", "history.json", "latents.npz", "params.npz",
    ]
    loaded = train.load_global(tmp_path / "params.npz", cfg, bandset, grid)
    assert np.allclose(np.asarray(loaded.ln_r0), np.asarray(gp.ln_r0))
    assert np.load(tmp_path / "latents.npz")["validation"].tolist() == [False, True, False, False, False]


def test_validation_split_depends_on_the_star_only():
    ids = np.random.default_rng(0).integers(1, 4_000_000_000_000_000_000, 50_000)
    held = train.validation_mask(ids, 0.125)
    assert held.mean() == pytest.approx(0.125, abs=0.01)
    # the same stars whatever else is in the table, and in any order
    subset = np.arange(0, 50_000, 7)
    assert np.array_equal(train.validation_mask(ids[subset], 0.125), held[subset])
    assert np.array_equal(train.validation_mask(ids[::-1], 0.125), held[::-1])
    # and a different seed gives a different split
    assert not np.array_equal(train.validation_mask(ids, 0.125, seed=1), held)


def test_a_resumed_schedule_continues_where_it_stopped():
    cfg = ModelConfig(**TINY_CONFIG, lr_schedule="cosine", lr_warmup_frac=0.1)
    whole, resumed = train.lr_multiplier(cfg, 1000), train.lr_multiplier(cfg, 1000, step_offset=300)
    for count in (0, 50, 400):
        assert float(resumed(count)) == pytest.approx(float(whole(count + 300)))
    ramp, resumed_ramp = train.calibration_ramp(cfg, 1000), train.calibration_ramp(cfg, 1000, step_offset=300)
    for count in (0, 50, 400):
        assert float(resumed_ramp(count)) == pytest.approx(float(ramp(count + 300)))
