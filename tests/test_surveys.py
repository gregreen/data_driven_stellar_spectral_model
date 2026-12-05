"""Per-band quality: partial and negative photometry must survive.

These tests use small synthetic tables, so they do not touch the network.  The
rule they encode: quality flags judge individual measurements, never whole rows
and never the sign of the flux.
"""

from __future__ import annotations

import numpy as np

from ssm.surveys import twomass, unwise
from ssm.surveys.base import any_band_valid


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------
def test_any_band_valid_keeps_partial_rows():
    values = {
        "a": (np.array([1.0, np.nan, np.nan, -0.5]), np.array([0.1, np.nan, np.nan, 1.0])),
        "b": (np.array([np.nan, np.nan, 2.0, np.nan]), np.array([np.nan, np.nan, 0.2, np.nan])),
    }
    assert list(any_band_valid(values)) == [True, False, True, True]


def test_any_band_valid_empty():
    assert any_band_valid({}).shape == (0,)


# ---------------------------------------------------------------------------
# unWISE
# ---------------------------------------------------------------------------
def _unwise_table():
    return {
        "qf_1": np.array([1, 1, 9], dtype=np.int16),
        "qf_2": np.array([0, 1, 1], dtype=np.int16),
        "nm_1": np.array([3, 5, 4], dtype=np.int16),
        "nm_2": np.array([0, 4, 3], dtype=np.int16),
        "fracflux_1": np.array([0.9, 0.8, 0.7]),
        "fracflux_2": np.array([np.nan, 0.6, 0.6]),
        # A negative flux is a measurement, not a missing value.
        "flux_1": np.array([-0.5, 10.0, 3.0]),
        "dflux_1": np.array([1.2, 0.5, 0.4]),
        "flux_2": np.array([np.nan, 5.0, 2.0]),
        "dflux_2": np.array([np.nan, 0.5, 0.3]),
    }


def test_unwise_does_not_require_positive_flux():
    masks = unwise.band_masks(_unwise_table())
    assert masks["W1"][0], "a negative W1 flux with clean flags must be kept"


def test_unwise_keeps_w1_when_w2_is_missing():
    raw = _unwise_table()
    masks = unwise.band_masks(raw)
    assert not masks["W2"][0]
    values = unwise.band_values(raw)
    assert np.isfinite(values["W1"][0][0]) and values["W1"][0][0] == -0.5
    assert np.isnan(values["W2"][0][0]) and np.isnan(values["W2"][1][0])
    # A bad W1 flag does not poison W2.
    assert np.isnan(values["W1"][0][2]) and values["W2"][0][2] == 2.0


def test_unwise_bad_flags_still_reject_that_band():
    masks = unwise.band_masks(_unwise_table())
    assert not masks["W1"][2], "qf != 1 must be rejected in that band"
    assert not masks["W2"][0], "nm == 0 must be rejected in that band"


# ---------------------------------------------------------------------------
# 2MASS
# ---------------------------------------------------------------------------
def _twomass_table():
    return {
        "ph_qual": np.array(["AAA", "UAA", "AAA"]),
        "j_m": np.array([12.0, 15.5, 13.0]),
        "j_cmsig": np.array([0.02, 0.30, 0.03]),
        "h_m": np.array([11.5, 14.0, 12.5]),
        "h_cmsig": np.array([0.02, 0.05, 0.03]),
        "k_m": np.array([11.4, 13.8, 12.4]),
        "k_cmsig": np.array([0.02, 0.05, 0.03]),
        "j_snr": np.array([50.0, 2.0, 20.0]),
        "h_snr": np.array([60.0, 20.0, 15.0]),
        "k_snr": np.array([60.0, 18.0, 1.5]),
    }


def test_twomass_keeps_bands_individually():
    raw = _twomass_table()
    masks = twomass.band_masks(raw)
    assert not masks["J"][1], "an upper limit (U) rejects J only"
    assert masks["H"][1] and masks["Ks"][1]
    values = twomass.band_values(raw)
    assert np.isnan(values["J"][0][1])
    assert np.isfinite(values["H"][0][1]) and np.isfinite(values["Ks"][0][1])


def test_twomass_snr_cut_is_per_band():
    raw = _twomass_table()
    masks = twomass.band_masks(raw)
    # Row 2: clean flags everywhere, but Ks has S/N < 3.
    assert masks["J"][2] and masks["H"][2]
    assert not masks["Ks"][2]


def test_plots_only_reads_the_prepared_table_and_contacts_no_archive(monkeypatch, tmp_path):
    """--plots-only must redraw from disk: no TAP client, no block store, no fetch."""
    from ssm import prepare

    calls = {}
    monkeypatch.setattr(prepare, "survey_path", lambda key: tmp_path / f"{key}.h5")

    import numpy as np
    from ssm import io

    io.write_h5(tmp_path / "sdss.h5", {"star_index": np.arange(3), "ra": np.zeros(3)})
    monkeypatch.setattr(prepare, "_make_overview",
                        lambda key, spec, table, priors: calls.update(key=key, rows=len(table["ra"])))
    monkeypatch.setattr(prepare, "TAPClient", lambda *a, **k: calls.setdefault("tap", True))

    class _Priors(dict):
        pass

    monkeypatch.setattr(prepare, "load_priors", lambda path=None: {"source_id": np.arange(10)})
    prepare.prepare_survey("sdss", plots_only=True)

    assert calls["key"] == "sdss" and calls["rows"] == 3
    assert "tap" not in calls, "plots-only must not build a TAP client"


def test_plots_only_explains_itself_when_nothing_is_prepared(monkeypatch, tmp_path):
    import pytest

    from ssm import prepare

    monkeypatch.setattr(prepare, "survey_path", lambda key: tmp_path / f"{key}.h5")
    monkeypatch.setattr(prepare, "load_priors", lambda path=None: {"source_id": []})
    with pytest.raises(RuntimeError, match="ssm prepare sdss"):
        prepare.prepare_survey("sdss", plots_only=True)
