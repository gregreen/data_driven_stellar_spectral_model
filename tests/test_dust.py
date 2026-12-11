"""The dust-map prior on E: tier selection, and its place in the posterior."""

from __future__ import annotations

import numpy as np
import pytest

from ssm import dust


# ---------------------------------------------------------------------------
# Tier selection
# ---------------------------------------------------------------------------
def test_a_parallax_is_well_determined_above_snr_10():
    plx = np.array([1.0, 1.0, 1.0, -1.0])
    err = np.array([0.05, 0.2, 0.05, 0.05])
    use = np.array([True, True, False, True])
    assert dust.good_parallax(plx, err, use).tolist() == [True, False, False, False]


def test_above_the_dust_uses_the_nearest_allowed_distance():
    # b = 90 deg: z = d.  parallax 1 mas, error 0.1: d_min = 1/(1.2) = 0.83 kpc.
    assert dust.above_the_dust([1.0], [0.1], [90.0]).tolist() == [True]
    # parallax 2 mas: d = 0.5 kpc, but d_min = 1/2.4 = 0.417 > 0.4 still passes;
    assert dust.above_the_dust([2.0], [0.2], [90.0]).tolist() == [True]
    # a larger error pulls the lower bound under 400 pc
    assert dust.above_the_dust([2.0], [0.4], [90.0]).tolist() == [False]
    # sin b matters: the same star at b = 10 deg is only 0.14 kpc above the plane
    assert dust.above_the_dust([1.0], [0.1], [10.0]).tolist() == [False]
    # symmetric in the sign of b
    assert dust.above_the_dust([1.0], [0.1], [-90.0]).tolist() == [True]


def test_above_the_dust_is_false_for_a_parallax_consistent_with_zero():
    assert dust.above_the_dust([-1.0], [0.3], [90.0]).tolist() == [False]
    assert dust.above_the_dust([0.0], [0.0], [90.0]).tolist() == [False]


def test_tier_priority_is_bayestar_then_decaps_then_csfd():
    yes = np.ones(4, dtype=bool)
    tier = dust.assign_tiers(
        ok_bayestar=np.array([True, False, False, False]),
        ok_decaps=np.array([True, True, False, False]),
        ok_csfd=np.array([True, True, True, False]),
        good=yes,
        high=yes,
        finite_position=yes,
    )
    assert tier.tolist() == [1, 2, 3, 0]


def test_csfd_needs_the_height_cut_and_the_3d_maps_need_a_good_parallax():
    ok = np.ones(3, dtype=bool)
    tier = dust.assign_tiers(
        ok_bayestar=ok,
        ok_decaps=ok,
        ok_csfd=ok,
        good=np.array([False, False, True]),
        high=np.array([False, True, False]),
        finite_position=ok,
    )
    assert tier.tolist() == [0, 3, 1]


def test_a_star_without_a_position_gets_no_prior():
    ok = np.ones(2, dtype=bool)
    tier = dust.assign_tiers(
        ok_bayestar=ok, ok_decaps=ok, ok_csfd=ok, good=ok, high=ok,
        finite_position=np.array([True, False]),
    )
    assert tier.tolist() == [1, 0]


def test_native_sigma_adds_map_scatter_fraction_and_floor_in_quadrature():
    sigma = dust.native_sigma(
        np.array([1.0, 1.0]), np.array([0.3, 0.3]), np.array([1, 0]),
        frac=(0.0, 0.4, 0.0, 0.0), floor=(0.0, 0.0, 0.0, 0.0),
    )
    assert sigma[0] == pytest.approx(0.5)
    assert sigma[1] == 1.0  # off-tier placeholder


def test_galactic_pole_has_b_90():
    # the north Galactic pole in ICRS
    l, b = dust.galactic(192.85948, 27.12825)
    assert float(b) == pytest.approx(90.0, abs=1e-3)


# ---------------------------------------------------------------------------
# The prior row in the posterior
# ---------------------------------------------------------------------------
jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

from ssm import latent, model  # noqa: E402
from ssm.config import TINY_CONFIG, ModelConfig  # noqa: E402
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


@pytest.fixture
def setup():
    cfg = ModelConfig(**TINY_CONFIG)
    grid = cfg.wavelength_grid()
    bandset = _bandset(grid)
    gp = model.init_global(cfg, grid, bandset, jax.random.PRNGKey(0))
    u = jnp.asarray([0.05, 0.1, 4.2, 0.0, 0.0, np.log(0.2), 0.1])
    return cfg, bandset, gp, u


def _obs(tier, e_hat=0.1, sigma=0.02):
    return {
        "prior_mean": jnp.asarray([0.0, 0.0, 4.0, 0.0]),
        "prior_chol": jnp.asarray(np.eye(4), dtype=jnp.float32),
        "E_hat": jnp.asarray(e_hat if tier else 0.0),
        "E_sigma": jnp.asarray(sigma if tier else 1.0),
        "E_tier": jnp.asarray(tier),
    }


def test_the_dust_row_is_a_gaussian_in_E_over_the_learned_scale(setup):
    cfg, _, gp, u = setup
    s = float(np.exp(gp.ln_s_dust[1]))
    blk = latent.prior_block(gp, _obs(1, e_hat=0.1, sigma=0.02), u, cfg)
    expected = (0.2 / s - 0.1) / 0.02
    assert float(blk.r[-1]) == pytest.approx(expected, rel=1e-5)
    assert float(blk.w[-1]) == 1.0


def test_a_star_with_no_tier_has_no_dust_row_contribution(setup):
    cfg, _, gp, u = setup
    with_row = latent.prior_block(gp, _obs(0), u, cfg)
    without = latent.prior_block(gp, {k: v for k, v in _obs(0).items() if "E_" not in k}, u, cfg)
    assert float(with_row.r[-1]) == 0.0 and float(with_row.w[-1]) == 0.0
    assert float(with_row.deviance) == pytest.approx(float(without.deviance))


def test_the_dust_prior_pulls_E_toward_the_map_value(setup):
    cfg, bandset, gp, u = setup
    s = float(np.exp(gp.ln_s_dust[1]))
    target = 0.05 * s  # in nepers
    obs = {
        "value": jnp.asarray([20.0, 21.0]),
        "error": jnp.asarray([1.0e3, 1.0e3]),  # photometry carries no information
        "mask": jnp.asarray([True, True]),
        "parallax": jnp.asarray(1.0),
        "parallax_error": jnp.asarray(1.0e3),
        "use_parallax": jnp.asarray(True),
        **_obs(1, e_hat=0.05, sigma=0.005),
    }
    u2 = u
    for _ in range(30):
        u2 = latent.gn_step(gp, u2, obs, cfg, bandset)
    assert float(jnp.exp(u2[5])) == pytest.approx(target, rel=0.1)


def test_the_gradient_to_the_scales_is_finite_and_index_zero_is_inert(setup):
    cfg, bandset, gp, u = setup
    obs = {**_obs(2), "value": jnp.asarray([20.0, 21.0]), "error": jnp.asarray([0.1, 0.1]),
           "mask": jnp.asarray([True, True]), "parallax": jnp.asarray(1.0),
           "parallax_error": jnp.asarray(0.05), "use_parallax": jnp.asarray(True)}
    grad = jax.grad(latent.star_deviance, argnums=0)(gp, u, obs, cfg, bandset)
    g = np.asarray(grad.ln_s_dust)
    assert np.all(np.isfinite(g))
    assert g[2] != 0.0 and g[0] == 0.0 and g[1] == 0.0 and g[3] == 0.0
