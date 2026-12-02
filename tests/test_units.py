"""Unit tests that do not touch the network or the TAP services."""

from __future__ import annotations

import numpy as np
import pytest

from ssm.config import ModelConfig, TINY_CONFIG, WavelengthGrid
from ssm.extinction import ccm89_a_over_ebv, initial_ln_r0
from ssm.filters import ab_magnitude
from ssm import registry


def test_grid_widths_sum_to_range():
    grid = WavelengthGrid.logspace(3000.0, 55000.0, 120.0)
    assert np.isclose(grid.dlam.sum(), grid.lam[-1] - grid.lam[0], rtol=1e-6)
    assert np.all(np.diff(grid.lam) > 0)


def test_flat_spectrum_ab_magnitude():
    """A spectrum with m_AB = 0 must give ln f = log10(3631 Jy) etc."""
    lam = np.array([5500.0])
    # f_lambda for m_AB = 0 at 5500 A, in 1e-18 W/m^2/nm.
    f_nu = 3631.0 * 1e-23  # erg/s/cm^2/Hz
    c = 2.99792458e18
    f_lambda = f_nu * c / lam**2  # erg/s/cm^2/A
    ln_f = np.log(f_lambda / 1e-16)  # model units
    mag = float(ab_magnitude(ln_f, lam)[0])
    assert abs(mag) < 1e-4


def test_extinction_normalized_at_reference():
    grid = WavelengthGrid.logspace(3000.0, 55000.0, 200.0)
    ln_r0 = initial_ln_r0(grid)
    assert abs(np.interp(5500.0, grid.lam, ln_r0)) < 1e-4
    assert np.all(np.isfinite(ln_r0))


def test_ccm89_positive_and_reddening():
    lam = np.array([3500.0, 5500.0, 8000.0])
    a = ccm89_a_over_ebv(lam)
    assert np.all(a > 0)
    # Blue is extinguished more than red.
    assert a[0] > a[1] > a[2]


def test_band_order_is_frozen_and_unique():
    bands = registry.all_bands()
    names = [f"{survey}_{name}" for survey, name, *_ in bands]
    assert len(names) == len(set(names))
    assert names[0] == "sdss_u"
    assert names[-1] == "gaia_RP"


def test_model_forward_shapes():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    from ssm import model
    from ssm.filters import BandSet

    cfg = ModelConfig(**TINY_CONFIG)
    grid = cfg.wavelength_grid()
    n_band = 2
    transmission = np.zeros((n_band, len(grid)))
    transmission[0] = ((grid.lam > 4000) & (grid.lam < 6000)).astype(float)
    transmission[1] = ((grid.lam > 6000) & (grid.lam < 9000)).astype(float)
    bandset = BandSet(
        lam=grid.lam,
        dlam=grid.dlam,
        transmission=transmission,
        pivot=np.array([5000.0, 7500.0]),
        width=np.array([1000.0, 1500.0]),
        space=np.ones(n_band, dtype=np.int32),
        ab_offset=np.zeros(n_band),
        names=("a", "b"),
        surveys=("x", "x"),
    )
    gp = model.init_global(cfg, grid, bandset, jax.random.PRNGKey(0))
    u = jnp.asarray([0.0, 0.0, 4.0, 0.0, 0.0, np.log(0.1), 0.0])
    ln_f = model.latent_ln_f(gp, u, cfg, grid.lam)
    assert ln_f.shape == (len(grid),)
    assert np.all(np.isfinite(np.asarray(ln_f)))
    mags = bandset.predicted_magnitudes(ln_f, gp.shape_a, gp.shape_c, gp.zp)
    assert mags.shape == (n_band,)
    assert np.all(np.isfinite(np.asarray(mags)))
