"""The fixed-star panels, and the guarantee that drawing them cannot change training."""

from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip("jax")

from ssm import model  # noqa: E402
from ssm.config import TINY_CONFIG, ModelConfig  # noqa: E402
from ssm.filters import BandSet  # noqa: E402
from ssm.star_panels import StarPanels, gaia_g_magnitude, select_stars  # noqa: E402


def _bandset(grid):
    transmission = np.zeros((2, len(grid)))
    transmission[0] = ((grid.lam > 4000) & (grid.lam < 6500)).astype(float)
    transmission[1] = ((grid.lam > 6000) & (grid.lam < 9000)).astype(float)
    return BandSet(
        lam=grid.lam, dlam=grid.dlam, transmission=transmission,
        pivot=np.array([5000.0, 7500.0]), width=np.array([1000.0, 1500.0]),
        space=np.ones(2, dtype=np.int32), ab_offset=np.zeros(2),
        names=("gaia_G", "x_a"), surveys=("gaia", "x"),
    )


def _obs(n=60, seed=0):
    rng = np.random.default_rng(seed)
    return {
        "source_id": np.arange(n) + 1000,
        "value": np.stack([rng.uniform(8.0, 16.0, n), rng.uniform(8.0, 16.0, n)], axis=1),
        "error": np.full((n, 2), 0.02),
        "mask": np.ones((n, 2), dtype=bool),
        "space": np.ones(2, dtype=np.int32),
        "ab_offset": np.zeros(2),
        "band_names": ("gaia_G", "x_a"),
        "prior_mean": np.tile([0.0, 0.0, 4.0, 0.0], (n, 1)),
        "prior_cov": np.tile(np.diag([0.01] * 4), (n, 1, 1)),
        "measured": np.ones((n, 4), dtype=bool),
        "parallax": np.full(n, 1.0),
        "parallax_error": np.full(n, 0.05),
        "use_parallax": np.ones(n, dtype=bool),
        "has_xp_bp": np.ones(n, dtype=bool),
        "has_xp_rp": np.ones(n, dtype=bool),
    }


def test_g_magnitude_is_read_from_the_gaia_band():
    obs = _obs()
    assert np.allclose(gaia_g_magnitude(obs, obs["band_names"]), obs["value"][:, 0])
    obs["mask"][3, 0] = False
    assert np.isnan(gaia_g_magnitude(obs, obs["band_names"])[3])


def test_the_same_stars_every_time():
    obs = _obs()
    assert np.array_equal(select_stars(obs), select_stars(obs))
    assert not np.array_equal(select_stars(obs, seed=0), select_stars(obs, seed=1))


def test_the_stars_are_bright_have_xp_and_are_sorted_by_g():
    obs = _obs()
    obs["has_xp_bp"][:20] = False
    idx = select_stars(obs)
    g = obs["value"][idx, 0]
    assert len(idx) == 6 and len(set(idx)) == 6
    assert np.all((g >= 9.0) & (g <= 13.0))
    assert np.all(obs["has_xp_bp"][idx]) and np.all(np.diff(g) >= 0)


def test_the_constraints_relax_instead_of_returning_nothing():
    obs = _obs()
    obs["has_xp_bp"][:] = False
    assert len(select_stars(obs)) == 6  # falls back to bright stars without XP


def test_drawing_the_panels_writes_a_figure_and_never_raises(tmp_path):
    cfg = ModelConfig(**TINY_CONFIG)
    grid = cfg.wavelength_grid()
    bandset = _bandset(grid)
    gp = model.init_global(cfg, grid, bandset, jax.random.PRNGKey(0))
    obs = _obs()
    panels = StarPanels(obs, bandset, cfg, select_stars(obs), solve_xp=False)

    u = np.tile([0.0, 0.0, 4.0, 0.0, 0.0, np.log(0.1), 0.0], (len(obs["source_id"]), 1))
    out = panels.draw(gp, u, tmp_path / "stars_000001.png", title="t")
    assert out is not None and out.exists() and out.stat().st_size > 1000

    # a broken input is a warning, not a dead training run
    assert panels.draw(gp, u[:, :3], tmp_path / "bad.png") is None


def test_the_xp_inversion_does_not_switch_the_process_to_float64():
    """It runs inside the training loop; a global x64 switch would change the run."""
    from ssm import starplot

    n_coeff, n_points = 4, 30
    rng = np.random.default_rng(0)
    matrix = np.abs(rng.normal(size=(n_coeff, n_points))) * 1e-3
    lam = np.linspace(4000.0, 7000.0, n_points)
    factor = np.tril(rng.normal(size=(n_coeff, n_coeff)) * 1e-3, -1) + np.diag(np.full(n_coeff, 1e-2))
    packed = factor[np.tril_indices(n_coeff)]
    flux = np.linspace(2.0, 3.0, n_points)
    coefficients = matrix @ (flux * starplot.FLUX_UNIT_W_M2_NM)

    assert not jax.config.jax_enable_x64
    rec = starplot.reconstruct(
        coefficients, packed, (matrix, np.zeros(n_coeff), lam), label="bp"
    )
    assert not jax.config.jax_enable_x64
    import jax.numpy as jnp

    assert jnp.zeros(1).dtype == jnp.float32
    assert np.all(np.isfinite(rec.flux))


def test_a_flux_band_and_the_same_ab_magnitude_give_the_same_flambda():
    """A nanomaggy is 3.631e-6 Jy; the panels once used 1e-9 Jy (off by 3631)."""
    from ssm.starplot import band_to_flambda
    from ssm.surveys.base import SPACE_AB, SPACE_FLUX

    flux_nmgy, err_nmgy = 100.0, 5.0
    mag = 22.5 - 2.5 * np.log10(flux_nmgy)
    f_flux, s_flux = band_to_flambda(flux_nmgy, err_nmgy, SPACE_FLUX, 0.0, 12000.0)
    f_mag, s_mag = band_to_flambda(mag, 2.5 / np.log(10.0) * err_nmgy / flux_nmgy,
                                   SPACE_AB, 0.0, 12000.0)
    assert f_flux == pytest.approx(f_mag, rel=1e-6)
    assert s_flux == pytest.approx(s_mag, rel=1e-6)
    assert f_flux > 0
