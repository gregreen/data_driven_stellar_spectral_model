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
    "kind,window", [("bp", (330.0, 680.0)), ("rp", (600.0, 1160.0))]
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


def test_the_restricted_matrix_is_the_requested_column_slice():
    """``load_projection`` trims the stored model-grid operator, not a new matrix."""
    data = _stored()
    lam = data["lam_model_angstrom"] / 10.0
    start, stop = (int(v) for v in data["model_slice"])
    for kind, window in (("bp", (330.0, 680.0)), ("rp", (600.0, 1160.0))):
        p = gaia_xp.load_projection(kind, config=ModelConfig())
        lam_nm = lam[start:stop]
        inside = np.flatnonzero((lam_nm >= window[0]) & (lam_nm <= window[1]))
        first, last = int(inside[0]), int(inside[-1]) + 1
        full = data[f"{kind}_matrix"]
        assert np.array_equal(p.matrix, full[:, first:last])
        assert p.start == start + first and p.stop == start + last


@pytest.mark.parametrize(
    "kind,old_window,tolerance",
    [("bp", (300.0, 700.0), 1.0e-3), ("rp", (640.0, 1050.0), 2.0e-1)],
)
def test_trimming_changes_the_prediction_by_a_documented_amount(
    kind, old_window, tolerance
):
    """The current window is a deliberate forward-model choice.

    BP is nearly unaffected by widening to 300-700; RP is restored to 600-1160
    because truncating to 640-1050 changes smooth-spectrum predictions by
    7-16% (see notes/xp_projection_window.md).
    """
    new = gaia_xp.load_projection(kind, config=ModelConfig())
    old = gaia_xp.load_projection(
        kind, config=ModelConfig(**{f"xp_range_{kind}_nm": old_window})
    )
    lam = _stored()["lam_model_angstrom"]
    for teff in (3500.0, 5000.0, 7000.0, 12000.0, 25000.0):
        x = 1.4388e8 / (lam * teff)  # hc / (lambda k T), lambda in Angstrom
        flux = 1.0 / (lam**5 * np.expm1(x))
        flux /= flux.max()
        a = old.matrix @ flux[old.start : old.stop]
        b = new.matrix @ flux[new.start : new.stop]
        assert np.linalg.norm(a - b) / np.linalg.norm(a) < tolerance


def test_the_window_is_configurable():
    wide = ModelConfig(xp_range_bp_nm=(300.0, 1000.0))
    assert (
        gaia_xp.load_projection("bp", config=wide).matrix.shape[1]
        > gaia_xp.load_projection("bp", config=ModelConfig()).matrix.shape[1]
    )
    with pytest.raises(ValueError):
        gaia_xp.load_projection("bp", config=ModelConfig(xp_range_bp_nm=(100.0, 101.0)))
