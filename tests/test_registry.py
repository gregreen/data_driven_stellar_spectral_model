"""Metadata-only checks of the survey contract."""

from __future__ import annotations

from ssm import registry
from ssm.surveys.base import BandSpec, SurveySpec


def test_every_survey_is_well_formed():
    for spec in registry.SURVEYS:
        assert isinstance(spec, SurveySpec)
        assert spec.bands
        assert spec.tap_url.startswith("http")
        for band in spec.bands:
            assert isinstance(band, BandSpec)
            assert band.svo_id.count("/") >= 1
            if band.nanomaggie:
                assert band.flux_col and band.flux_err_col
            else:
                assert band.mag_col and band.err_col


def test_survey_keys_unique():
    keys = [s.key for s in registry.SURVEYS]
    assert len(keys) == len(set(keys))


def test_gaia_bands_present():
    names = registry.band_names()
    assert "gaia_G" in names
    assert "gaia_BP" in names
    assert "gaia_RP" in names
