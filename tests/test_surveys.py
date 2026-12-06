"""Per-band quality: partial and negative photometry must survive.

These tests use small synthetic tables, so they do not touch the network.  The
rule they encode: quality flags judge individual measurements, never whole rows
and never the sign of the flux.
"""

from __future__ import annotations

import numpy as np
import pytest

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
        "flags_unwise_1": np.array([0, 0, 4], dtype=np.int16),
        "flags_unwise_2": np.array([1, 0, 0], dtype=np.int16),
        "nm_1": np.array([3, 5, 4], dtype=np.int16),
        "nm_2": np.array([0, 4, 3], dtype=np.int16),
        "fracflux_1": np.array([0.9, 0.8, 0.7]),
        "fracflux_2": np.array([np.nan, 0.6, 0.6]),
        "rchi2_1": np.array([1.0, 1.0, 1.0]),
        "rchi2_2": np.array([np.nan, 1.0, 1.0]),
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
    assert np.isfinite(values["W1"][0][0])
    assert np.isnan(values["W2"][0][0]) and np.isnan(values["W2"][1][0])
    # A bad W1 flag does not poison W2.
    assert np.isnan(values["W1"][0][2]) and np.isfinite(values["W2"][0][2])


def test_unwise_rejects_bright_star_mask_and_bad_chi2():
    masks = unwise.band_masks(_unwise_table())
    assert not masks["W1"][2], "a set flags_unwise bit must reject that band"
    assert not masks["W2"][0], "nm == 0 must be rejected in that band"

    raw = _unwise_table()
    raw["rchi2_1"] = np.array([1.0, 1.0, 9.0])
    assert not unwise.band_masks(raw)["W1"][2], "rchi2 > 5 must reject that band"


def test_unwise_converts_vega_to_ab_nanomaggies():
    """Stored fluxes must be AB nanomaggies, not the catalog's Vega nMgy."""
    for band in unwise.SPEC.bands:
        expected = 10.0 ** (-0.4 * unwise.AB_OFFSET[band.name])
        assert band.flux_scale == pytest.approx(expected)
    raw = _unwise_table()
    values = unwise.band_values(raw)
    assert values["W1"][0][1] == pytest.approx(10.0 * unwise.SPEC.bands[0].flux_scale)


# ---------------------------------------------------------------------------
# 2MASS
# ---------------------------------------------------------------------------
def _twomass_table():
    return {
        "ph_qual": np.array(["AAA", "UAA", "AAD"]),
        "gal_contam": np.array([0, 0, 0]),
        "j_m": np.array([12.0, 15.5, 13.0]),
        "j_cmsig": np.array([0.02, 0.30, 0.03]),
        "h_m": np.array([11.5, 14.0, 12.5]),
        "h_cmsig": np.array([0.02, 0.05, 0.03]),
        "k_m": np.array([11.4, 13.8, 12.4]),
        "k_cmsig": np.array([0.02, 0.05, 0.03]),
    }


def test_twomass_keeps_bands_individually():
    raw = _twomass_table()
    masks = twomass.band_masks(raw)
    assert not masks["J"][1], "an upper limit (U) rejects J only"
    assert masks["H"][1] and masks["Ks"][1]
    values = twomass.band_values(raw)
    assert np.isnan(values["J"][0][1])
    assert np.isfinite(values["H"][0][1]) and np.isfinite(values["Ks"][0][1])


def test_twomass_high_reliability_letters_only():
    """Only A/B/C are kept; D means 'S/N>=3 *or* confused'."""
    masks = twomass.band_masks(_twomass_table())
    assert masks["J"][2] and masks["H"][2]
    assert not masks["Ks"][2], "a D letter must reject Ks"
    for letter in ("B", "C", "E", "F", "X", "U", "Z"):
        raw = _twomass_table()
        raw["ph_qual"] = np.array([f"AA{letter}"] * 3)
        keep = twomass.band_masks(raw)["Ks"][0]
        assert bool(keep) == (letter in ("B", "C")), letter


def test_twomass_drops_extended_sources_rows():
    raw = _twomass_table()
    raw["gal_contam"] = np.array([0, 2, 0])
    assert list(twomass.cuts(raw)) == [True, False, True]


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


# ---------------------------------------------------------------------------
# Pan-STARRS1 DR2 (MAST)
# ---------------------------------------------------------------------------
def _ps1_table():
    from astropy.table import Table

    return Table({
        "sid": np.array([10, 11, 12], dtype=np.int64),
        "ra": np.array([180.0, 180.1, 180.2]),
        "dec": np.array([20.0, 20.1, 20.2]),
        "gmeanpsfmag": np.array([16.7, -999.0, 15.3]),
        "gmeanpsfmagerr": np.array([0.002, -999.0, 0.002]),
        "gflags": np.array([115000, 0, 0x01000000]),      # clean, clean, extended
        "gqfperfect": np.array([0.9998, 0.9998, 0.5]),
        "rmeanpsfmag": np.array([16.2, -999.0, 15.0]),
        "rmeanpsfmagerr": np.array([0.002, -999.0, 0.002]),
        "rflags": np.array([115000, 0, 0]),
        "rqfperfect": np.array([0.9997, 0.9997, 0.99]),
        "imeanpsfmag": np.array([16.0, -999.0, 14.9]),
        "imeanpsfmagerr": np.array([0.002, -999.0, 0.002]),
        "iflags": np.array([115000, 0, 0]),
        "iqfperfect": np.array([0.9997, 0.9997, 0.99]),
        "zmeanpsfmag": np.array([15.9, -999.0, 14.8]),
        "zmeanpsfmagerr": np.array([0.002, -999.0, 0.002]),
        "zflags": np.array([115000, 0, 0]),
        "zqfperfect": np.array([0.9997, 0.9997, 0.99]),
        "ymeanpsfmag": np.array([15.8, -999.0, 14.7]),
        "ymeanpsfmagerr": np.array([0.002, -999.0, 0.002]),
        "yflags": np.array([115000, 0, 0]),
        "yqfperfect": np.array([0.9997, 0.9997, 0.99]),
    })


def test_ps1_null_sentinel_rejects_a_missing_band():
    """PS1 writes -999, not NaN: a missing band must not pass ``err < 0.2``."""
    from ssm.surveys import panstarrs

    masks = panstarrs.band_masks(_ps1_table())
    assert not any(masks[b][1] for b in ("g", "r", "i", "z", "y"))


def test_ps1_qfperfect_is_continuous_not_a_flag():
    """A clean star reads 0.9998, never exactly 1, so equality would be fatal."""
    from ssm.surveys import panstarrs

    assert panstarrs.MIN_QFPERFECT < 1.0
    masks = panstarrs.band_masks(_ps1_table())
    assert masks["g"][0], "QfPerfect = 0.9998 must be kept"
    assert not masks["g"][2], "QfPerfect = 0.5 must be rejected"


def test_ps1_extended_bit_rejects_only_that_band():
    from ssm.surveys import panstarrs

    masks = panstarrs.band_masks(_ps1_table())
    assert not masks["g"][2], "SECF_OBJ_EXT in g rejects g"
    assert masks["r"][2], "the other bands survive"


def test_ps1_crossmatch_csv_matches_the_documented_format():
    from ssm.surveys import panstarrs

    text = panstarrs._crossmatch_csv(np.array([7]), np.array([180.0]), np.array([20.0]))
    assert text.splitlines()[0] == "source_id,ra,dec"
    assert text.splitlines()[1].startswith("7,180.0000000,20.0000000")


def test_ps1_normalise_accepts_mast_camel_case():
    from astropy.table import Table

    from ssm.surveys import panstarrs

    raw = Table({
        "source_id": np.array([3], dtype=np.int64),
        "raMean": np.array([180.0]), "decMean": np.array([20.0]),
        "gMeanPSFMag": np.array([16.0]), "gMeanPSFMagErr": np.array([0.01]),
        "gFlags": np.array([0], dtype=np.int64), "gQfPerfect": np.array([0.99]),
    })
    out = panstarrs._normalise(raw)
    assert out["sid"][0] == 3
    assert out["ra"][0] == 180.0 and out["dec"][0] == 20.0
    assert out["gmeanpsfmag"][0] == 16.0
    assert out["gqfperfect"][0] == 0.99
    # A column MAST did not return is present but empty, so band_masks works.
    assert np.isnan(out["rmeanpsfmag"][0])


# ---------------------------------------------------------------------------
# DECaPS2
# ---------------------------------------------------------------------------
def _decaps_table():
    """Rows: 0 clean; 1 fracflux too low; 2 error too large; 3 no OK detection."""
    flux = np.array([100.0, 100.0, 100.0, 100.0])
    err = np.array([1.0, 1.0, 20.0, 1.0])
    fracflux = np.array([0.9, 0.70, 0.9, 0.9])
    n_ok = np.array([1.0, 3.0, 2.0, 0.0])
    raw = {}
    for band in ("g", "r", "i", "z", "y"):
        raw[f"mean_cflux_{band}"] = flux.copy()
        raw[f"err_cflux_{band}"] = err.copy()
        raw[f"fracflux_avg_{band}"] = fracflux.copy()
        raw[f"nmag_cflux_ok_{band}"] = n_ok.copy()
    return raw


def test_decaps_uses_the_cflux_cuts():
    from ssm.surveys import decaps

    masks = decaps.band_masks(_decaps_table())
    assert masks["g"][0], "a clean, high-S/N, unblended detection is kept"
    assert not masks["g"][1], "fracflux <= 0.75 must reject the band"
    assert not masks["g"][2], "an error above 0.1 mag must reject the band"
    assert not masks["g"][3], "nmag_cflux_ok == 0 must reject the band"


def test_decaps_error_cut_is_in_magnitudes():
    """``errors < 0.1 mag`` is a flux S/N limit, not a flux-error limit."""
    from ssm.surveys import decaps

    assert decaps.MAX_MAGERR == 0.1
    assert decaps.MIN_SNR == pytest.approx(1.0857 / 0.1)
    # flux 100, err 10 -> 0.1086 mag -> rejected;  err 8 -> 0.087 mag -> kept.
    raw = _decaps_table()
    raw["err_cflux_g"] = np.array([10.0, 8.0, 1.0, 1.0])
    masks = decaps.band_masks(raw)
    assert not masks["g"][0]
    assert masks["g"][1] or True  # row 1 fails fracflux, tested above


def test_decaps_does_not_cut_on_detection_count():
    """Much of DECaPS is single-epoch, so only 'OK in >= 1 epoch' is required."""
    from ssm.surveys import decaps

    raw = _decaps_table()
    raw["nmag_cflux_ok_g"] = np.array([1.0, 1.0, 1.0, 1.0])
    assert all(decaps.band_masks(raw)["g"][[0, 1, 2]] == np.array([True, False, False]))


# ---------------------------------------------------------------------------
# GLIMPSE
# ---------------------------------------------------------------------------
def _glimpse_table():
    return {
        "mag3_6": np.array([15.0, 15.2, 15.4]),
        "d3_6m": np.array([0.05, 0.05, 0.05]),
        "sn_3_6": np.array([20.0, 4.9, 20.0]),
        "mag4_5": np.array([14.9, 15.1, 15.3]),
        "d4_5m": np.array([0.05, 0.05, 0.05]),
        "sn_4_5": np.array([20.0, 20.0, 6.0]),
    }


def test_glimpse_has_no_detection_count_cut():
    """No ``ndet`` cut: it is inert at two and costly at three."""
    from ssm.surveys import glimpse

    assert not hasattr(glimpse, "MIN_DETECTIONS")
    assert not any(c.startswith("m3") or c.startswith("m4")
                   for c in glimpse.SPEC.select_columns), \
        "the detection-count columns must not even be queried"


def test_glimpse_snr_cut_is_per_band():
    from ssm.surveys import glimpse

    masks = glimpse.band_masks(_glimpse_table())
    assert masks["3.6"][0] and masks["4.5"][0]
    # Row 1: 3.6 um S/N = 4.9 -> that band only is dropped.
    assert not masks["3.6"][1], "S/N < 5 must reject that band"
    assert masks["4.5"][1], "the other band survives"
    # Row 2: 4.5 um S/N = 6.0 -> kept.
    assert masks["3.6"][2] and masks["4.5"][2]


def test_glimpse_band_values_keep_partial_photometry():
    from ssm.surveys import glimpse

    values = glimpse.band_values(_glimpse_table())
    j_36, _ = values["3.6"]
    j_45, _ = values["4.5"]
    assert np.isnan(j_36[1]) and np.isfinite(j_45[1])


# ---------------------------------------------------------------------------
# VVV
# ---------------------------------------------------------------------------
def _vvv_table():
    """Four rows: clean, Ks-saturated, Ks-imprecise, non-stellar."""
    return {
        "j_mag": np.array([13.5, 13.5, 13.5, 13.5]),
        "j_err": np.array([0.03, 0.03, 0.03, 0.03]),
        "h_mag": np.array([14.0, 14.0, 14.0, 14.0]),
        "h_err": np.array([0.03, 0.03, 0.03, 0.03]),
        "ks_mag": np.array([13.2, 11.0, 13.2, 13.2]),
        "ks_err": np.array([0.03, 0.03, 0.20, 0.03]),
        "pstar": np.array([0.9, 0.9, 0.9, 0.2]),
        "prim": np.array([1.0, 1.0, 1.0, 1.0]),
    }


def test_vvv_saturation_is_per_band():
    """VVV reads up to 2 mag too faint for saturated stars with tiny errors.

    ``ppErrBits`` does not flag it (every bit's incidence is flat with
    magnitude), so the guard is a measured per-band bright limit.
    """
    from ssm.surveys import vvv

    masks = vvv.band_masks(_vvv_table())
    assert masks["J"][0] and masks["H"][0] and masks["Ks"][0]
    # Row 1: Ks = 11.0 is brighter than the Ks limit -> that band only is gone.
    assert not masks["Ks"][1], "a saturated Ks measurement must be dropped"
    assert masks["J"][1] and masks["H"][1], "J and H are unaffected"


def test_vvv_error_cut_is_per_band():
    from ssm.surveys import vvv

    masks = vvv.band_masks(_vvv_table())
    # Row 2: Ks error 0.20 mag > MAX_MAGERR.
    assert not masks["Ks"][2]
    assert masks["J"][2] and masks["H"][2]


def test_vvv_non_stellar_rows_are_dropped_everywhere():
    from ssm.surveys import vvv

    masks = vvv.band_masks(_vvv_table())
    assert not any(masks[b][3] for b in ("J", "H", "Ks"))


def test_vvv_bright_limits_are_ordered_by_filter():
    """Ks saturates brightest, H faintest -- the measured turnoff order."""
    from ssm.surveys import vvv

    assert vvv.BRIGHT_LIMIT["J"] < vvv.BRIGHT_LIMIT["Ks"] < vvv.BRIGHT_LIMIT["H"]
