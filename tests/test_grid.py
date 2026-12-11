"""The model wavelength grid: a point count, or a resolving power."""

from __future__ import annotations

import numpy as np
import pytest

from ssm.config import ModelConfig, WavelengthGrid


def test_default_grid_is_512_points_over_0p3_to_5p4_micron():
    grid = ModelConfig().wavelength_grid()
    assert len(grid) == 512
    assert grid.lam_min == pytest.approx(3000.0)
    assert grid.lam_max == pytest.approx(54000.0)
    assert grid.resolving_power == pytest.approx(176.8, abs=0.1)
    assert np.sum(grid.dlam) == pytest.approx(51000.0)


def test_n_wave_is_configurable():
    assert len(ModelConfig(n_wave=256).wavelength_grid()) == 256


def test_resolving_power_is_used_when_n_wave_is_none():
    grid = ModelConfig(n_wave=None, resolving_power=300.0, lam_max=55000.0).wavelength_grid()
    assert len(grid) == 874
    assert grid.resolving_power == pytest.approx(300.0, rel=1e-2)


def test_n_wave_wins_over_resolving_power():
    grid = WavelengthGrid.logspace(3000.0, 54000.0, resolving_power=300.0, n_wave=100)
    assert len(grid) == 100


def test_a_grid_needs_one_of_them():
    with pytest.raises(ValueError):
        WavelengthGrid.logspace(3000.0, 54000.0, resolving_power=None, n_wave=None)


def test_an_old_config_keeps_its_resolving_power_grid():
    """A config.json from before ``n_wave`` must not silently change grid."""
    old = {"lam_min": 3000.0, "lam_max": 55000.0, "resolving_power": 300.0}
    grid = ModelConfig.from_dict(old).wavelength_grid()
    assert len(grid) == 874


def test_config_round_trips_n_wave():
    cfg = ModelConfig(n_wave=300)
    assert ModelConfig.from_dict(cfg.to_dict()).n_wave == 300
