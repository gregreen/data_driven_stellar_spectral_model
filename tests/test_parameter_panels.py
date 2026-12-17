"""Diagnostics for the per-star latent parameters."""

from __future__ import annotations

import types

import numpy as np
import pytest

from ssm.config import ModelConfig
from ssm.parameter_panels import (
    ParameterPanels,
    bound_fractions,
    latent_bounds,
    parallax_scores,
    theta_scores,
)


def _table(n=200, seed=0, dust=True):
    rng = np.random.default_rng(seed)
    prior_mean = np.column_stack(
        [
            rng.normal(0.0, 0.2, n),
            rng.normal(0.0, 0.2, n),
            rng.normal(4.0, 0.2, n),
            rng.normal(0.0, 0.1, n),
        ]
    )
    prior_cov = np.tile(np.diag([0.04, 0.04, 0.04, 0.04]), (n, 1, 1))
    measured = np.ones((n, 4), dtype=bool)
    measured[:20, 3] = False
    obs = {
        "source_id": np.arange(n, dtype=np.int64),
        "prior_mean": prior_mean,
        "prior_cov": prior_cov,
        "measured": measured,
        "parallax": rng.normal(1.0, 0.5, n),
        "parallax_error": np.full(n, 0.05),
        "use_parallax": np.ones(n, dtype=bool),
    }
    if dust:
        obs.update(
            {
                "E_tier": rng.integers(0, 4, n),
                "E_hat": np.abs(rng.normal(0.2, 0.1, n)),
                "E_sigma": np.full(n, 0.05),
                "dust_s_init": (1.0, 2.5, 2.5, 2.5),
            }
        )
    latent = np.column_stack(
        [
            prior_mean + rng.normal(0.0, 0.05, (n, 4)),
            rng.normal(0.0, 0.5, n),
            rng.normal(-2.0, 0.3, n),
            rng.normal(0.0, 0.5, n),
        ]
    )
    return obs, latent


def _gp(cfg):
    return types.SimpleNamespace(
        ln_s_dust=np.log(np.asarray(cfg.dust_s_init)),
        parallax_zp=0.0,
    )


def test_theta_scores_are_prior_shift_over_sigma_and_mask_unmeasured():
    theta = np.array([[1.0, 2.0, 3.0, 4.0]])
    mean = np.zeros((1, 4))
    cov = np.tile(np.diag([4.0, 1.0, 0.25, 0.04]), (1, 1, 1))
    measured = np.array([[True, False, True, True]])
    scores = theta_scores(theta, mean, cov, measured)
    assert scores[0, 0] == pytest.approx(0.5)
    assert np.isnan(scores[0, 1])
    assert scores[0, 2] == pytest.approx(6.0)
    assert scores[0, 3] == pytest.approx(20.0)


def test_parallax_score_matches_the_likelihood_residual_convention():
    u = np.zeros((2, 7))
    parallax = np.array([1.2, 1.0])
    error = np.array([0.1, 0.1])
    use = np.array([True, False])
    score = parallax_scores(u, parallax, error, use)
    assert score[0] == pytest.approx(2.0)
    assert np.isnan(score[1])
    shifted = parallax_scores(u, parallax, error, use, parallax_zp=0.1)
    assert shifted[0] == pytest.approx(1.0)


def test_bound_fractions_and_xi_saturation():
    from ssm.extinction import xi_raw_from_xi

    cfg = ModelConfig()
    lo, hi = latent_bounds(cfg)
    assert len(lo) == len(hi) == 6
    u = np.zeros((4, 7))
    u[0, 0] = hi[0]
    raw = float(xi_raw_from_xi(0.995 * cfg.xi_max, cfg.xi_max))
    u[1, 6] = raw
    frac = bound_fractions(u, cfg)
    assert frac[0] == pytest.approx(0.25)
    assert frac[6] == pytest.approx(0.25)


def test_xi_hist_ylim_follows_the_histogram_not_the_prior_tail():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from ssm.extinction import xi_from_raw

    cfg = ModelConfig()
    obs, latent = _table()
    panels = ParameterPanels.for_stage(obs, cfg, np.arange(len(latent)))
    xi = np.asarray(xi_from_raw(latent[:, 6], cfg.xi_max), dtype=float)
    fig, ax = plt.subplots()
    try:
        panels._xi_hist(ax, xi)
        density, _ = np.histogram(
            xi, bins=np.linspace(-cfg.xi_max, cfg.xi_max, 61), density=True
        )
        peak = float(density[density > 0.0].max())
        lo, hi = ax.get_ylim()
        assert hi == pytest.approx(1.5 * peak, rel=1e-6)
        assert lo >= 1.0e-6 * peak
    finally:
        plt.close(fig)


def test_draw_writes_a_finite_parameter_figure(tmp_path):
    import matplotlib.image as mpimg

    pytest.importorskip("matplotlib")
    cfg = ModelConfig()
    obs, latent = _table()
    path = tmp_path / "parameters.png"
    panels = ParameterPanels.for_stage(obs, cfg, np.arange(len(latent)))
    out = panels.draw(_gp(cfg), latent, path, title="test parameter panels")
    assert out == path and path.exists()
    image = mpimg.imread(path)
    assert image.shape[0] > 100 and image.shape[1] > 100
    assert np.isfinite(image).all()


def test_draw_does_not_require_dust_columns(tmp_path):
    import matplotlib.image as mpimg

    pytest.importorskip("matplotlib")
    cfg = ModelConfig()
    obs, latent = _table(dust=False)
    path = tmp_path / "parameters_no_dust.png"
    panels = ParameterPanels.for_stage(obs, cfg, np.arange(len(latent)))
    out = panels.draw(_gp(cfg), latent, path, title="no dust")
    assert out == path and path.exists()
    assert np.isfinite(mpimg.imread(path)).all()
