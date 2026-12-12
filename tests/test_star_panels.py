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


# ---------------------------------------------------------------------------
# The standard 4 x 4 figure
# ---------------------------------------------------------------------------
def _column_obs(n=600, seed=0):
    from ssm.star_panels import Column  # noqa: F401  (import check)

    obs = _obs(n, seed)
    rng = np.random.default_rng(seed + 1)
    teff = rng.uniform(3000.0, 22000.0, n)
    obs["prior_mean"] = np.stack(
        [5.0 * np.log(teff / 5000.0), np.zeros(n), np.full(n, 4.0), np.zeros(n)], axis=1
    )
    obs["value"][:, 0] = rng.uniform(9.5, 14.0, n)           # Gaia G
    obs["E_tier"] = rng.integers(0, 4, n).astype(np.int8)
    obs["E_hat"] = rng.uniform(0.0, 0.5, n)
    obs["dust_s_init"] = (1.0, 2.0, 2.0, 2.0)                # E = 2 x map value
    obs["c_bp"] = rng.normal(size=(n, 4))
    obs["c_rp"] = rng.normal(size=(n, 5))
    obs["chol_bp"] = np.tile(np.eye(4)[np.tril_indices(4)], (n, 1))
    obs["chol_rp"] = np.tile(np.eye(5)[np.tril_indices(5)], (n, 1))
    return obs, teff


def test_the_four_columns_obey_their_rules():
    from ssm.star_panels import prior_extinction, select_columns

    obs, teff = _column_obs()
    cols = select_columns(obs, min_bands=2)
    e = prior_extinction(obs)
    assert [len(c) for c in cols] == [4, 4, 4, 4]
    assert np.all(teff[cols[0]] < 4000)
    assert np.all((teff[cols[1]] > 5000) & (teff[cols[1]] < 8000))
    assert np.all(teff[cols[2]] > 15000)
    assert np.all(e[cols[3]] > 0.5)          # E in nepers: map value x the prior's scale
    g = obs["value"][:, 0]
    for c in cols:
        assert np.all(np.diff(g[c]) >= 0) and np.all(g[c] <= 14.5)


def test_the_extinction_is_the_map_value_times_its_scale():
    from ssm.star_panels import prior_extinction

    obs, _ = _column_obs()
    e = prior_extinction(obs)
    has = obs["E_tier"] > 0
    assert np.allclose(e[has], 2.0 * obs["E_hat"][has])
    assert np.all(np.isnan(e[~has]))


def test_the_columns_are_reproducible_and_independent():
    from ssm.star_panels import STANDARD_COLUMNS, Column, select_columns

    obs, _ = _column_obs()
    a = select_columns(obs, min_bands=2)
    b = select_columns(obs, min_bands=2)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    other = select_columns(obs, min_bands=2, seed=1)
    assert not all(np.array_equal(x, y) for x, y in zip(a, other))

    # changing the rule of column 2 leaves the others exactly as they were
    changed = (STANDARD_COLUMNS[0], Column("T > 6000 K", lambda t, e: t > 6000.0),
               *STANDARD_COLUMNS[2:])
    c = select_columns(obs, changed, min_bands=2)
    assert np.array_equal(c[0], a[0]) and np.array_equal(c[2], a[2]) and np.array_equal(c[3], a[3])


def test_a_scarce_column_returns_fewer_stars_instead_of_failing():
    from ssm.star_panels import select_columns

    obs, _ = _column_obs()
    obs["prior_mean"][:, 0] = 5.0 * np.log(5500.0 / 5000.0)    # nobody is cool or hot
    cols = select_columns(obs, min_bands=2)
    assert len(cols[0]) == 0 and len(cols[2]) == 0 and len(cols[1]) == 4


def test_the_standard_figure_is_4_by_4_with_headings(tmp_path):
    cfg = ModelConfig(**TINY_CONFIG)
    grid = cfg.wavelength_grid()
    bandset = _bandset(grid)
    gp = model.init_global(cfg, grid, bandset, jax.random.PRNGKey(0))
    obs, _ = _column_obs()
    obs["mask"][:, :] = True
    panels = StarPanels.standard(obs, bandset, cfg, min_bands=2, solve_xp=False)
    assert panels.shape == (4, 4) and len(panels.indices) == 16
    assert panels.column_labels[0] == "T < 4000 K" and panels.column_labels[3] == "E (prior) > 0.5"
    assert sorted(set(panels.positions)) == [(r, c) for r in range(4) for c in range(4)]

    u = np.tile([0.0, 0.0, 4.0, 0.0, 0.0, np.log(0.1), 0.0], (len(obs["source_id"]), 1))
    out = panels.draw(gp, u, tmp_path / "stars.png", title="t")
    assert out is not None and out.exists() and out.stat().st_size > 5000


def test_the_plotted_rp_spectrum_is_regularised_100_times_harder(monkeypatch):
    """BP keeps the default weights; RP is raised so its oscillations go away."""
    from ssm import starplot
    from ssm.star_panels import PLOT_REGULARIZATION

    calls = {}

    def fake_reconstruct(coefficients, packed, operator, *, eps=None, slope=None, label="xp", **kw):
        calls[label] = (eps, slope)
        n = 8
        return starplot.Reconstruction(
            lam_um=np.linspace(0.4, 1.0, n), flux=np.ones(n), sigma=np.ones(n) * 0.1,
            n_eff=5.0, chi2=1.0,
        )

    monkeypatch.setattr(starplot, "reconstruct", fake_reconstruct)
    monkeypatch.setattr(starplot, "load_operator", lambda kind: None)
    cfg = ModelConfig(**TINY_CONFIG)
    obs, _ = _column_obs()
    StarPanels(obs, _bandset(cfg.wavelength_grid()), cfg, [0])

    assert PLOT_REGULARIZATION == {"bp": 1.0, "rp": 100.0}
    assert calls["bp"] == pytest.approx(
        (starplot.XP_EPS_DEFAULT["bp"], starplot.XP_SLOPE_DEFAULT["bp"])
    )
    assert calls["rp"] == pytest.approx(
        (100 * starplot.XP_EPS_DEFAULT["rp"], 100 * starplot.XP_SLOPE_DEFAULT["rp"])
    )
