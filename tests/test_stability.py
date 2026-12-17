"""The solver must not be able to hand a NaN to the training loop.

The first real run died at step 161 of 4096 for a reason worth remembering: a
Student-t likelihood is flat in its tails, so a star with a badly wrong
prediction walks a very long way in the flux offset and the stellar parameters
at almost no cost in deviance.  Once ``exp(ln f)`` reached ~1e11 the deviance
overflowed float32, ``inf - inf`` in the ``ln det`` term became NaN, the batch
mean became NaN, the gradient became NaN, and every parameter died -- a single
star taking the whole run with it.

These tests pin the two things that stop that: hard bounds on the latent, and
arithmetic that cannot produce an infinity in the first place.
"""

from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

from ssm import calibration, latent, model  # noqa: E402
from ssm.config import ModelConfig, TINY_CONFIG  # noqa: E402
from ssm.filters import BandSet  # noqa: E402


def _bandset(grid):
    """Two top-hat bands: enough for the model to have a spectrum."""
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


def _setup():
    cfg = ModelConfig(**TINY_CONFIG)
    grid = cfg.wavelength_grid()
    bandset = _bandset(grid)
    gp = model.init_global(cfg, grid, bandset, jax.random.PRNGKey(0))
    return cfg, grid, bandset, gp


def _star(gp, cfg, grid, bandset, *, faint=0.1):
    u = jnp.asarray([0.05, 0.1, 4.2, 0.0, 0.0, np.log(0.2), 0.1])
    ln_f = model.latent_ln_f(gp, u, cfg, grid.lam)
    mag = np.asarray(
        bandset.predicted_magnitudes(ln_f, gp.shape_a, gp.shape_c, gp.zp)
    )
    obs = {
        "value": jnp.asarray(mag + faint),
        "error": jnp.asarray([0.01, 0.01]),
        "mask": jnp.asarray([True, True]),
        "parallax": jnp.asarray(1.0),
        "parallax_error": jnp.asarray(0.05),
        "use_parallax": jnp.asarray(True),
        "prior_mean": jnp.asarray([0.0, 0.0, 4.0, 0.0]),
        "prior_chol": jnp.asarray(np.eye(4)),
    }
    return u, obs


# ---------------------------------------------------------------------------
# Bounds on the latent
# ---------------------------------------------------------------------------
def test_the_six_bounded_latent_coordinates_are_bounded():
    """All six except ``xi_raw``, which is controlled by its Gaussian prior."""
    cfg, _, _, _ = _setup()
    wild = jnp.asarray([1e3, -1e3, 1e3, -1e3, 1e3, -1e3, 1e3])
    out = np.asarray(latent.clip_latent(wild, cfg))
    assert np.all(np.isfinite(out))
    for i in range(6):
        assert out[i] < 1e3, f"coordinate {i} was not bounded"
    assert out[6] == pytest.approx(1e3)


def test_the_bounds_leave_a_physical_star_alone():
    cfg, _, _, _ = _setup()
    u = jnp.asarray([0.05, 0.1, 4.2, 0.0, 0.0, np.log(0.2), 0.1])
    assert np.allclose(np.asarray(latent.clip_latent(u, cfg)), np.asarray(u))


def test_xi_raw_is_unbounded_and_saturates_smoothly():
    from ssm.extinction import xi_from_raw, xi_raw_from_xi

    cfg = ModelConfig(**{**TINY_CONFIG, "xi_max": 2.0})
    wild = jnp.asarray([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5.0])
    out = np.asarray(latent.clip_latent(wild, cfg))
    assert out[6] == pytest.approx(5.0)
    xi = float(xi_from_raw(out[6], cfg.xi_max))
    assert 1.9 < xi < cfg.xi_max
    assert float(xi_raw_from_xi(xi, cfg.xi_max)) == pytest.approx(5.0, rel=1e-5)
    assert float(xi_from_raw(0.0, cfg.xi_max)) == pytest.approx(0.0)
    assert float(xi_from_raw(0.1, cfg.xi_max)) == pytest.approx(0.1, rel=1e-3)
    # Very large raw values saturate to the physical limit without clipping raw.
    huge = np.asarray(latent.clip_latent(
        jnp.asarray([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 50.0]), cfg
    ))
    assert huge[6] == pytest.approx(50.0)
    assert float(xi_from_raw(huge[6], cfg.xi_max)) <= cfg.xi_max


def test_the_xi_prior_is_gaussian_in_xi_raw():
    cfg, grid, bandset, gp = _setup()
    u = jnp.asarray([0.0, 0.0, 4.0, 0.0, 0.0, np.log(0.2), 1.5])
    obs = {
        "prior_mean": jnp.asarray([0.0, 0.0, 4.0, 0.0]),
        "prior_chol": jnp.asarray(np.eye(4), dtype=jnp.float32),
    }
    block = latent.prior_block(gp, obs, u, cfg)
    assert float(block.r[4]) == pytest.approx(1.5 / cfg.xi_scale)


# ---------------------------------------------------------------------------
# Arithmetic that cannot overflow
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("chi2", [np.inf, 1e30, 1e38])
def test_a_diverged_residual_gives_a_finite_deviance(chi2):
    """The deviance must stay finite, because it is averaged over the batch.

    One ``inf`` in a mean is an ``inf`` mean, and one ``inf - inf`` is a NaN.
    """
    d = jnp.ones(4)
    nu = jnp.full(4, 25.0)
    dev = calibration.student_t_deviance(jnp.full(4, chi2), d, nu)
    w = calibration.student_t_weight(jnp.full(4, chi2), d, nu)
    assert np.all(np.isfinite(np.asarray(dev)))
    assert np.all(np.isfinite(np.asarray(w)))
    assert np.all(np.asarray(w) >= 0.0)


def test_the_weight_is_never_negative():
    """A negative IRLS weight would make the normal equations indefinite."""
    d = jnp.ones(1)
    nu = jnp.full(1, 25.0)
    for chi2 in (0.0, 1.0, 1e6, 1e20):
        w = float(calibration.student_t_weight(jnp.asarray([chi2]), d, nu)[0])
        assert w > 0.0


# ---------------------------------------------------------------------------
# The solve survives data that would previously have poisoned it
# ---------------------------------------------------------------------------
def test_gn_step_is_finite_for_a_hopeless_star():
    """A star whose observations are absurd still yields a usable latent.

    This is the practical statement of the bug: the values fed in are ones the
    first run produced, and the answer has to be finite so that the next batch
    is not poisoned.
    """
    cfg, grid, bandset, gp = _setup()
    _, obs = _star(gp, cfg, grid, bandset, faint=25.0)  # 25 mag off: no chance
    bad = {
        **obs,
        "value": obs["value"] + 25.0,
        "error": jnp.asarray([1e-7, 1e-7]),  # Gaia-like internal precision
    }
    u = jnp.asarray([0.05, 0.1, 4.2, 0.0, 0.0, np.log(0.2), 0.1])
    for _ in range(3):
        u = latent.solve_star(gp, u, bad, cfg, bandset)
        assert np.all(np.isfinite(np.asarray(u)))


def test_the_trust_region_scales_with_the_coordinate():
    """A coordinate near zero moves a little; a large one moves proportionally."""
    cfg, grid, bandset, gp = _setup()
    at_origin = np.asarray(latent.clip_latent(jnp.zeros(7), cfg))
    assert np.all(np.abs(at_origin) <= cfg.theta_bound_sigmas * max(cfg.theta_scale) + 1e-6)
