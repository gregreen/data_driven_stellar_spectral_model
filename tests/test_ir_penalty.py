"""The network-only smoothness option and the IR metrics."""

from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

from ssm import ir_metrics, model, train  # noqa: E402
from ssm.config import TINY_CONFIG, ModelConfig  # noqa: E402
from ssm.filters import BandSet  # noqa: E402


def _setup(**kw):
    cfg = ModelConfig(**TINY_CONFIG, **kw)
    grid = cfg.wavelength_grid()
    t = np.zeros((1, len(grid)))
    t[0] = 1.0
    bandset = BandSet(grid.lam, grid.dlam, t, np.array([5000.0]), np.array([1000.0]),
                      np.ones(1, dtype=np.int32), np.zeros(1), ("a",), ("x",))
    gp = model.init_global(cfg, grid, bandset, jax.random.PRNGKey(0))
    return cfg, bandset, gp


def test_by_default_the_penalties_see_baseline_plus_network():
    cfg, bandset, gp = _setup()
    theta = jnp.asarray([[0.1, 0.0, 4.0, 0.0]])
    lam = jnp.asarray(bandset.lam)
    assert not cfg.smooth_nn_only
    assert np.allclose(train.smoothness_ln_f(gp, theta, cfg, lam), model.intrinsic_ln_f(gp, theta, cfg, lam))


def test_network_only_excludes_the_blackbody():
    cfg, bandset, gp = _setup(smooth_nn_only=True)
    theta = jnp.asarray([[0.1, 0.0, 4.0, 0.0]])
    lam = jnp.asarray(bandset.lam)
    nn = train.smoothness_ln_f(gp, theta, cfg, lam)
    assert np.allclose(nn, model.network_ln_f(gp, theta, cfg))
    assert np.allclose(
        model.intrinsic_ln_f(gp, theta, cfg, lam) - nn,
        np.asarray(model.intrinsic_ln_f(gp, theta, cfg, lam) - model.network_ln_f(gp, theta, cfg)),
    )
    # the baseline is what makes the two differ
    assert not np.allclose(nn, model.intrinsic_ln_f(gp, theta, cfg, lam))


def test_the_blackbody_slope_costs_nothing_when_network_only():
    """The network starts near zero, so its own roughness is tiny; the baseline's is not."""
    u = jnp.tile(jnp.asarray([0.1, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0]), (8, 1))
    out = {}
    for flag in (False, True):
        cfg, bandset, gp = _setup(smooth_nn_only=flag, smooth_lambda_1=1.0, smooth_theta_1=0.0)
        out[flag] = float(train.smoothness_terms(gp, cfg, bandset, u)["lambda_1"])
    assert out[False] > 10.0 * out[True]


def test_a_straight_line_has_no_ir_undulation_and_a_sine_does():
    lam = np.exp(np.linspace(np.log(3000.0), np.log(54000.0), 512))
    x = np.log(lam)
    line = 3.0 - 2.0 * x
    assert ir_metrics.ir_roughness(line, lam)[1] < 1e-8
    wave = line + 0.5 * np.sin(2 * np.pi * x / 0.6)
    rms, ptp = ir_metrics.ir_roughness(wave, lam)
    # about two periods of amplitude 0.5 fit in the range: peak-to-peak ~1, rms ~0.35
    assert 0.9 < ptp < 1.3 and 0.27 < rms < 0.43


def test_curvature_rms_sees_sharp_features_more_than_broad_ones():
    lam = np.exp(np.linspace(np.log(3000.0), np.log(54000.0), 512))
    x = np.log(lam)
    sharp = 0.3 * np.sin(2 * np.pi * x / 0.04)   # well sampled: 7 grid points per period
    broad = 0.3 * np.sin(2 * np.pi * x / 0.6)
    # curvature goes as k^2, so the ratio of rms values is (0.6 / 0.04)^2 = 225
    ratio = ir_metrics.curvature_rms(sharp, lam, 0.3, 0.6) / ir_metrics.curvature_rms(broad, lam, 0.3, 0.6)
    assert ratio > 100
