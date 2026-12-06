"""Training progress: history bookkeeping and the four-panel figure."""

import json
import types

import numpy as np
import pytest

from ssm import progress
from ssm.config import ModelConfig, WavelengthGrid


def test_record_folds_the_penalty_categories():
    metrics = {
        "nll": 2.0,
        "loss": 2.75,
        "pen_network": 0.5,
        "pen_extinction": 0.125,
        "pen_photometry": 0.0625,
        "pen_parallax": 0.03125,
        "pen_calibration": 0.03125,
    }
    row = progress.record(7, 1, metrics, progress_groups := ("network", "extinction",
                                                            "photometry", "parallax",
                                                            "calibration"))
    assert row["step"] == 7 and row["epoch"] == 1
    assert row["nll"] == 2.0
    assert row["pen_network"] == 0.5
    assert row["pen_total"] == pytest.approx(0.75)
    assert row["loss"] == 2.75
    assert "val_loss" not in row


def test_record_keeps_validation_metrics_when_present():
    metrics = {"nll": 1.0, "loss": 1.5, "pen_network": 0.5}
    val = {"nll": 1.2, "pen_total": 0.4, "loss": 1.6}
    row = progress.record(1, 0, metrics, ("network",), val=val, seconds=0.25)
    assert row["val_nll"] == 1.2 and row["val_loss"] == 1.6
    assert row["seconds"] == 0.25


def test_history_is_written_atomically_and_reads_back(tmp_path):
    path = tmp_path / "history.json"
    history = [{"step": 1, "loss": 2.0}, {"step": 2, "loss": 1.9}]
    progress.save_history(history, path)
    assert json.loads(path.read_text()) == history
    assert not path.with_suffix(".json.tmp").exists()


def test_main_sequence_logg_falls_towards_hot_stars():
    teff = np.array([3000.0, 5772.0, 12000.0, 20000.0])
    logg = progress.main_sequence_logg(teff)
    assert np.all(np.diff(logg) < 0), "MS surface gravity decreases with Teff"
    assert logg[1] == pytest.approx(4.44, abs=0.05), "solar point is anchored"


def _stub_model():
    """A tiny model and wavelength grid: enough to draw real spectra."""
    cfg = ModelConfig(width=8, n_blocks=1)
    lam = np.linspace(3000.0, 55000.0, 120)
    grid = WavelengthGrid(lam=lam, dlam=np.full(len(lam), 100.0))
    bandset = types.SimpleNamespace(lam=lam, n_band=5)
    import jax

    from ssm.model import init_global

    gp = init_global(cfg, grid, bandset, jax.random.PRNGKey(0))
    return cfg, bandset, gp


def test_progress_figure_renders_all_four_panels(tmp_path):
    import matplotlib.image as mpimg

    cfg, bandset, gp = _stub_model()
    groups = ("network", "extinction", "photometry", "parallax", "calibration")
    history = [
        progress.record(
            step,
            0,
            {
                "nll": 2.0 / (step + 1),
                "loss": 2.0 / (step + 1) + 0.01,
                "pen_network": 0.01,
                "pen_extinction": 0.0,
                "pen_photometry": 0.0,
                "pen_parallax": 0.0,
                "pen_calibration": 0.0,
            },
            groups,
            val={"nll": 2.2 / (step + 1), "pen_total": 0.01, "loss": 2.2 / (step + 1)},
        )
        for step in range(1, 9)
    ]
    path = tmp_path / "progress.png"

    out = progress.progress_figure(
        history, gp, cfg, bandset, path,
        penalty_groups=groups,
        title="test run",
    )

    assert out == path and path.exists()
    image = mpimg.imread(path)
    assert image.shape[0] > 100 and image.shape[1] > 100
    assert np.isfinite(image).all()
