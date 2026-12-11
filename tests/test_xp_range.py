"""Each XP operator is applied to its own wavelength window only."""

from __future__ import annotations

import numpy as np
import pytest

from ssm.config import ModelConfig
from ssm.observables import gaia_xp
from ssm.xp_projection import XP_DIR

pytestmark = pytest.mark.skipif(
    not (XP_DIR / "projection.npz").exists(), reason="no projection.npz on disk"
)


def _stored():
    return np.load(XP_DIR / "projection.npz")


@pytest.mark.parametrize(
    "kind,window", [("bp", (300.0, 700.0)), ("rp", (600.0, 1160.0))]
)
def test_the_columns_lie_inside_the_window(kind, window):
    p = gaia_xp.load_projection(kind, config=ModelConfig())
    lam_nm = p.wavelength_angstrom / 10.0
    assert lam_nm.min() >= window[0] and lam_nm.max() <= window[1]
    assert p.matrix.shape == (p.n_coeff, p.stop - p.start)
    # the next grid point on either side is outside the window (nothing was lost)
    grid = _stored()["lam_model_angstrom"] / 10.0
    assert grid[p.start - 1] < window[0] or p.start - 1 < int(_stored()["model_slice"][0])
    assert grid[p.stop] > window[1] or p.stop >= int(_stored()["model_slice"][1])


def test_the_two_instruments_have_different_columns():
    bp = gaia_xp.load_projection("bp", config=ModelConfig())
    rp = gaia_xp.load_projection("rp", config=ModelConfig())
    assert bp.matrix.shape[1] < 245 and rp.matrix.shape[1] < 245
    assert bp.stop < rp.stop and bp.start < rp.start


@pytest.mark.parametrize("kind", ["bp", "rp"])
def test_trimming_changes_the_prediction_far_less_than_the_precision(kind):
    """Against the full 300-1200 nm operator, on smooth spectra of every kind of star."""
    data = _stored()
    lam = data["lam_model_angstrom"]
    start, stop = (int(v) for v in data["model_slice"])
    full = data[f"{kind}_matrix"]
    p = gaia_xp.load_projection(kind, config=ModelConfig())
    for teff in (3500.0, 5000.0, 7000.0, 12000.0):
        x = 1.4388e8 / (lam * teff)  # hc / (lambda k T), lambda in Angstrom
        flux = 1.0 / (lam**5 * np.expm1(x))
        flux /= flux.max()
        a = full @ flux[start:stop]
        b = p.matrix @ flux[p.start : p.stop]
        assert np.linalg.norm(a - b) / np.linalg.norm(a) < 2.0e-4


def test_the_window_is_configurable():
    wide = ModelConfig(xp_range_bp_nm=(300.0, 1000.0))
    assert (
        gaia_xp.load_projection("bp", config=wide).matrix.shape[1]
        > gaia_xp.load_projection("bp", config=ModelConfig()).matrix.shape[1]
    )
    with pytest.raises(ValueError):
        gaia_xp.load_projection("bp", config=ModelConfig(xp_range_bp_nm=(100.0, 101.0)))
