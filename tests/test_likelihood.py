"""The calibrated Student-t likelihood: algebra, priors and the GN weights."""

from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

from ssm import calibration as cal  # noqa: E402
from ssm import model, train  # noqa: E402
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


# ---------------------------------------------------------------------------
# The Student-t algebra
# ---------------------------------------------------------------------------
def test_deviance_and_weight_tend_to_the_gaussian_limit():
    chi2 = jnp.array([0.5, 2.0, 30.0])
    d = jnp.ones_like(chi2)
    big = 1e7
    assert np.allclose(
        np.asarray(cal.student_t_deviance(chi2, d, big)), np.asarray(chi2), rtol=1e-5
    )
    assert np.allclose(
        np.asarray(cal.student_t_weight(chi2, d, big)), 1.0, atol=1e-6
    )


def test_norm_reproduces_the_t_density_at_zero():
    """``-2 ln p(0)`` for a 1-d t is ``ln(nu pi) + 2[lnGamma(nu/2) - lnGamma((nu+1)/2)]``."""
    nu, d = 5.0, jnp.ones(1)
    got = np.asarray(
        cal.student_t_deviance(jnp.zeros(1), d, nu) + cal.student_t_norm(nu, d)
    )[0]
    want = float(
        jnp.log(nu * jnp.pi)
        + 2.0
        * (
            jax.scipy.special.gammaln(nu / 2)
            - jax.scipy.special.gammaln((nu + 1) / 2)
        )
    )
    assert float(got) == pytest.approx(want, abs=1e-4)


def test_outliers_get_smaller_weight():
    nu, d = 25.0, jnp.ones(1)
    clean = float(np.asarray(cal.student_t_weight(jnp.zeros(1), d, nu))[0])
    outlier = float(np.asarray(cal.student_t_weight(jnp.array([100.0]), d, nu))[0])
    # At zero residual the weight is (nu + d)/nu, not 1: the minoriser is
    # normalised so that the Gaussian limit is recovered as nu -> infinity.
    assert clean == pytest.approx((nu + 1.0) / nu)
    assert outlier < 0.25, "a 10-sigma point must be down-weighted, not trusted"


def test_log_det_stops_the_scale_running_away():
    """Without ``2 ln sigma`` the objective would decrease as the scale grows.

    The residual is fixed at one sigma, so scaling the uncertainty down shrinks
    chi2; the log-determinant is the only term that grows.  Its absence is the
    classic way to get an improperly normalised likelihood that drives every
    band's scale to its bound.
    """
    nu, d = 25.0, jnp.ones(1)

    def objective(sigma):
        chi2 = (1.0 / sigma) ** 2
        return float(
            np.asarray(
                cal.student_t_deviance(jnp.array([chi2]), d, nu)
                + 2.0 * jnp.log(sigma)
                + cal.student_t_norm(nu, d)
            )[0]
        )

    with_logdet = [objective(s) for s in (1.0, 3.0, 10.0)]
    assert with_logdet[0] < with_logdet[1] < with_logdet[2]

    def without_logdet(sigma):
        chi2 = (1.0 / sigma) ** 2
        return float(
            np.asarray(cal.student_t_deviance(jnp.array([chi2]), d, nu))[0]
        )

    bare = [without_logdet(s) for s in (1.0, 3.0, 10.0)]
    assert bare[0] > bare[1] > bare[2], "this is the divergence the log-det prevents"


# ---------------------------------------------------------------------------
# Calibration defaults and priors
# ---------------------------------------------------------------------------
def test_init_reproduces_the_old_fixed_floor():
    cfg = ModelConfig()
    c = cal.init_calibration(4, cfg, floor=0.01)
    assert np.allclose(np.asarray(c.scale), 1.0)
    assert np.allclose(np.asarray(c.add_var), 1.0e-4)
    assert np.allclose(np.asarray(c.nu), cfg.calib_nu_anchor, rtol=1e-5)


def test_effective_sigma_adds_the_floor_as_a_variance():
    cfg = ModelConfig()
    c = cal.init_calibration(1, cfg, floor=0.01)
    sigma = jnp.array([0.1])
    want = np.sqrt(0.1**2 + 0.01**2)
    assert float(cal.effective_sigma(sigma, c)[0]) == pytest.approx(want, rel=1e-6)


def test_regularization_vanishes_at_the_initial_point():
    cfg = ModelConfig()
    c = cal.init_calibration(6, cfg, floor=cfg.calib_floor_init)
    assert float(cal.calibration_regularization(c, cfg)) == pytest.approx(0.0, abs=1e-6)


def test_prior_widths_are_the_agreed_ones():
    cfg = ModelConfig()
    assert cfg.calib_ln_scale_prior_sd == pytest.approx(0.1)
    assert cfg.calib_ln_add_prior_sd == pytest.approx(0.5)
    assert cfg.calib_nu_prior_sd == pytest.approx(0.5)
    assert cfg.calib_nu_anchor == pytest.approx(25.0)


def test_nu_stays_near_the_anchor_under_its_prior():
    """A one-sigma excursion in the raw coordinate barely moves nu."""
    cfg = ModelConfig()
    c = cal.init_calibration(1, cfg)
    nudged = cal.Calibration(
        ln_scale=c.ln_scale,
        ln_add=c.ln_add,
        raw_nu=c.raw_nu + cfg.calib_nu_prior_sd,
    )
    assert abs(float(nudged.nu[0]) - 25.0) < 1.0


# ---------------------------------------------------------------------------
# Optimizer wiring
# ---------------------------------------------------------------------------
def test_only_the_calibration_is_labelled_calib():
    cfg = ModelConfig(**TINY_CONFIG)
    grid = cfg.wavelength_grid()
    bandset = _bandset(grid)
    gp = model.init_global(cfg, grid, bandset, jax.random.PRNGKey(0))

    labels = train.param_labels(gp)
    calib_leaves, _ = jax.tree_util.tree_flatten(labels.calib)
    all_leaves, _ = jax.tree_util.tree_flatten(labels)
    assert set(calib_leaves) == {"calib"}
    assert len(calib_leaves) == 3, "ln_scale, ln_add, raw_nu"
    xp_leaves, _ = jax.tree_util.tree_flatten(labels.xp_calib)
    assert set(xp_leaves) == {"calib"} and len(xp_leaves) == 3
    # the photometric calibration and the BP/RP calibration, three leaves each
    assert all_leaves.count("calib") == 6
    assert all_leaves.count("model") == len(all_leaves) - 6


def test_calibration_ramp_is_frozen_then_released():
    cfg = ModelConfig()
    schedule = train.calibration_ramp(cfg, n_steps=100)
    assert float(schedule(0)) == 0.0
    assert float(schedule(25)) == 0.0, "still frozen at the release step"
    assert float(schedule(27)) == pytest.approx(0.4, abs=1e-6)
    assert float(schedule(30)) == pytest.approx(1.0)
    assert float(schedule(999)) == 1.0
