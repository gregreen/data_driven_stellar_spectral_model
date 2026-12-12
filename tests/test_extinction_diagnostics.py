"""The extinction-curve information map, against a brute-force Jacobian."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

from ssm import extinction_diagnostics as ed  # noqa: E402
from ssm import model  # noqa: E402
from ssm.config import TINY_CONFIG, ModelConfig  # noqa: E402
from ssm.filters import BandSet  # noqa: E402
from ssm.latent import evaluate_spectrum  # noqa: E402
from ssm.observables.base import Spectrum  # noqa: E402


def _setup():
    cfg = ModelConfig(**TINY_CONFIG)
    grid = cfg.wavelength_grid()
    transmission = np.zeros((2, len(grid)))
    transmission[0] = ((grid.lam > 4000) & (grid.lam < 6000)).astype(float)
    transmission[1] = ((grid.lam > 6000) & (grid.lam < 9000)).astype(float)
    bandset = BandSet(grid.lam, grid.dlam, transmission, np.array([5000.0, 7500.0]),
                      np.array([1000.0, 1500.0]), np.ones(2, dtype=np.int32), np.zeros(2),
                      ("a", "b"), ("x", "x"))
    gp = model.init_global(cfg, grid, bandset, jax.random.PRNGKey(0))
    obs = {
        "source_id": np.arange(2),
        "value": np.array([[20.0, 21.0], [20.5, 21.5]]),
        "error": np.full((2, 2), 0.1),
        "mask": np.array([[True, True], [True, False]]),
        "parallax": np.array([1.0, 0.5]),
        "parallax_error": np.array([0.05, 0.05]),
        "use_parallax": np.array([True, True]),
        "prior_mean": np.tile([0.0, 0.0, 4.0, 0.0], (2, 1)),
        "prior_chol": np.tile(np.eye(4, dtype=np.float32), (2, 1, 1)),
    }
    latent = np.array([[0.05, 0.1, 4.2, 0.0, 0.0, np.log(0.4), 0.3],
                       [0.0, 0.0, 4.0, 0.0, 0.1, np.log(1.2), -0.5]])
    return cfg, bandset, gp, obs, latent


def test_information_matches_the_jacobian_taken_through_the_curve():
    cfg, bandset, gp, obs, latent = _setup()
    n_wave = len(bandset.lam)
    info = ed.information_map(gp, cfg, bandset, obs, latent, np.arange(2), batch_size=2)
    got = info.info["photometry"]

    def direct(star):
        ob = {k: jnp.asarray(v[star]) for k, v in obs.items() if k != "source_id"}
        u = jnp.asarray(latent[star])

        def resid(p):
            g = replace(gp, ln_r0=p[:n_wave], dln_r=p[n_wave:])
            sp = evaluate_spectrum(g, u, cfg, jnp.asarray(bandset.lam))
            blocks = ed._blocks(sp, ob, cfg, bandset)["photometry"]
            return blocks.r, blocks.w

        p0 = jnp.concatenate([gp.ln_r0, gp.dln_r])
        jac = jax.jacfwd(lambda p: resid(p)[0])(p0)
        w = resid(p0)[1]
        return np.asarray((jac * w[:, None]).T @ jac, dtype=np.float64)

    want = (direct(0) + direct(1)) / 2.0          # mean over the two stars
    scale = np.abs(want).max()
    assert scale > 0
    assert np.abs(got - want).max() < 2e-3 * scale


def test_the_level_of_ln_r0_is_a_null_direction():
    cfg, bandset, gp, obs, latent = _setup()
    info = ed.information_map(gp, cfg, bandset, obs, latent, np.arange(2), batch_size=2)
    n_wave = len(bandset.lam)
    flat = np.concatenate([np.ones(n_wave), np.zeros(n_wave)])
    assert abs(flat @ info.info["photometry"] @ flat) < 1e-8 * np.abs(info.info["photometry"]).max()


def test_feature_vector_keeps_only_the_narrow_structure():
    lam = np.geomspace(3000.0, 54000.0, 512)
    smooth = 0.3 * np.log(lam / 10000.0)
    bump = 0.8 * np.exp(-0.5 * ((np.log(lam) - np.log(40000.0)) / 0.02) ** 2)
    feature, rest = ed.feature_vector(smooth + bump, lam)
    assert feature.max() > 0.6 * bump.max()
    assert np.abs(feature[lam < 25000]).max() == 0.0
    assert np.abs(rest - smooth)[(lam > 30000) & (lam < 50000)].max() < 0.2


def test_the_feature_test_reports_zero_for_an_identical_curve():
    cfg, bandset, gp, obs, latent = _setup()
    out = ed.feature_test(gp, gp, cfg, bandset, obs, latent, np.arange(2), batch_size=2)
    assert np.allclose(out["fixed"]["photometry"], 0.0)
    assert np.allclose(out["refit"]["photometry"], 0.0)
