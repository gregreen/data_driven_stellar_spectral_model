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


# ---------------------------------------------------------------------------
# the curve's wavelength penalties
# ---------------------------------------------------------------------------
def test_curve_roughness_of_a_line_in_ln_lambda():
    from ssm.train import curve_roughness

    lam = jnp.asarray(np.geomspace(3000.0, 54000.0, 512))
    p1, p2 = curve_roughness(0.4 * jnp.log(lam / 5500.0), lam)
    assert float(p1) == pytest.approx(0.16, rel=1e-4)
    assert float(p2) < 1e-3


def test_curve_roughness_of_a_bump_matches_the_analytic_estimate():
    from ssm.train import curve_roughness

    lam = np.geomspace(3000.0, 54000.0, 2048)
    x = np.log(lam / 40000.0)
    amp, width = 0.9, 0.02
    bump = amp * np.exp(-0.5 * (x / width) ** 2)
    extent = np.log(lam[-1] / lam[0])
    p1, p2 = curve_roughness(jnp.asarray(bump), jnp.asarray(lam))
    assert float(p1) == pytest.approx(amp**2 * np.sqrt(np.pi) / (2 * width) / extent, rel=0.02)
    assert float(p2) == pytest.approx(amp**2 * 3 * np.sqrt(np.pi) / (4 * width**3) / extent, rel=0.02)


def test_curve_roughness_does_not_depend_on_the_grid_spacing():
    from ssm.train import curve_roughness

    out = []
    for n in (512, 1024):
        lam = np.geomspace(3000.0, 54000.0, n)
        x = np.log(lam / 40000.0)
        out.append([float(v) for v in curve_roughness(jnp.asarray(0.9 * np.exp(-0.5 * (x / 0.05) ** 2)), jnp.asarray(lam))])
    assert out[0][0] == pytest.approx(out[1][0], rel=0.03)
    assert out[0][1] == pytest.approx(out[1][1], rel=0.03)


def test_the_curve_penalties_reach_both_curves_and_have_v12_defaults():
    from ssm import train

    cfg, bandset, gp = _setup()[:3]
    assert cfg.smooth_r_lambda_1 == pytest.approx(2.0e-2)
    assert cfg.smooth_r_lambda_2 == pytest.approx(1.0e-5)
    assert cfg.smooth_r_lambda_0 == pytest.approx(200.0)
    cfg_on = ModelConfig(
        **TINY_CONFIG, smooth_r_lambda_1=1e-2, smooth_r_lambda_2=1e-5,
        smooth_r_lambda_0=200.0,
    )
    cfg_off = ModelConfig(
        **TINY_CONFIG, smooth_r_lambda_1=0.0, smooth_r_lambda_2=0.0,
        smooth_r_lambda_0=0.0,
    )
    u = jnp.tile(jnp.asarray([0.1, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0]), (4, 1))
    gp = replace(gp, ln_r0=gp.ln_r0 + 0.3 * jnp.sin(jnp.arange(len(gp.ln_r0)) * 0.7),
                 dln_r=gp.dln_r + 0.2 * jnp.cos(jnp.arange(len(gp.dln_r)) * 0.9))
    off = float(train.regularization_terms(gp, cfg_off, bandset, u)["extinction"])
    on = float(train.regularization_terms(gp, cfg_on, bandset, u)["extinction"])
    assert on > off
    grad = jax.grad(lambda g: train.regularization_terms(g, cfg_on, bandset, u)["extinction"])(gp)
    assert float(jnp.abs(grad.ln_r0).max()) > 0 and float(jnp.abs(grad.dln_r).max()) > 0


def test_curve_p0_matches_the_ccm89_scale_and_initial_tilt():
    from ssm.extinction import initial_dln_r, initial_ln_r0
    from ssm.train import curve_p0

    cfg = ModelConfig()
    grid = cfg.wavelength_grid()
    lam = jnp.asarray(grid.lam)
    p0_ccm = float(curve_p0(jnp.asarray(initial_ln_r0(grid)), lam))
    p0_tilt = float(curve_p0(jnp.asarray(initial_dln_r(grid)), lam))
    assert p0_ccm == pytest.approx(3.42517, rel=1.0e-4)
    assert p0_tilt == pytest.approx(0.006038, rel=1.0e-3)
    assert cfg.smooth_r_lambda_0 == pytest.approx(200.0)
    assert cfg.smooth_r_lambda_0 * p0_tilt == pytest.approx(1.2076, rel=1.0e-2)


def test_curve_p0_does_not_depend_on_the_grid_spacing():
    from ssm.train import curve_p0

    values = []
    for n in (512, 1024):
        lam = jnp.asarray(np.geomspace(3000.0, 54000.0, n))
        x = jnp.log(lam / 40000.0)
        values.append(float(curve_p0(0.9 * jnp.exp(-0.5 * (x / 0.05) ** 2), lam)))
    assert values[0] == pytest.approx(values[1], rel=0.02)


def test_the_penalty_hessian_matches_the_loss_terms():
    from ssm import train

    cfg, bandset, gp = _setup()[:3]
    cfg = ModelConfig(**TINY_CONFIG, smooth_r_lambda_1=1e-2, smooth_r_lambda_2=1e-5)
    n = len(bandset.lam)
    rng = np.random.default_rng(1)
    p = rng.normal(size=2 * n) * 0.1
    h = ed.penalty_hessian(cfg, bandset.lam)

    def curve_terms(q):
        total = 0.0
        for c in (q[:n], q[n:]):
            p1, p2 = train.curve_roughness(c, jnp.asarray(bandset.lam))
            total = total + cfg.smooth_r_lambda_1 * p1 + cfg.smooth_r_lambda_2 * p2
        total = total + cfg.smooth_ln_r0 * jnp.mean(jnp.diff(q[:n], 2) ** 2)
        return total + cfg.smooth_r_lambda_0 * train.curve_p0(q[n:], jnp.asarray(bandset.lam))

    want = jax.hessian(curve_terms)(jnp.asarray(p))
    assert np.allclose(h, np.asarray(want), rtol=1e-3, atol=1e-4 * np.abs(h).max())
