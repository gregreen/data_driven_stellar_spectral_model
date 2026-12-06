"""Metadata-only checks of the survey contract."""

from __future__ import annotations

from ssm import registry
from ssm.surveys.base import BandSpec, SurveySpec


def spec_module(spec):
    """The module implementing ``spec`` (its ``module`` field, or its key)."""
    return __import__(f"ssm.surveys.{spec.module or spec.key}", fromlist=["__name__"])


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
                # A survey may report a magnitude without a magnitude error
                # (Gaia gives a flux S/N, so its module derives sigma itself).
                assert band.mag_col and (band.err_col or band.mag_index is not None
                                         or hasattr(spec_module(spec), "band_values"))


def test_survey_keys_unique():
    keys = [s.key for s in registry.SURVEYS]
    assert len(keys) == len(set(keys))


def test_gaia_id_route_uploads_ids_instead_of_using_an_in_list():
    """``WHERE source_id IN (...)`` is forbidden: it is re-parsed on every call."""
    from ssm import prepare

    for spec in registry.SURVEYS:
        if not spec.gaia_id_col:
            continue
        adql = prepare.gaia_id_adql(spec)
        assert " IN (" not in adql.upper(), f"{spec.key} builds an IN list"
        assert "TAP_UPLOAD.ids" in adql, f"{spec.key} does not upload its ids"
        # The join on the uploaded id is the first predicate; a survey may add
        # its own link/where clauses after it.
        predicates = adql.split("WHERE", 1)[1]
        assert f"{spec.gaia_id_col} = u.source_id" in predicates


def test_dr4_tables_are_matched_on_dr4_ids():
    """Gaia renumbers sources between releases, so the id column matters.

    Gaia's own DR4 table must be joined on ``source_id_dr4``; the crossmatch
    tables that were built against a DR3 release must use the DR3 id.
    """
    assert registry.survey("gaia").gaia_id_field == "source_id_dr4"
    for key in ("decaps", "jplus"):
        assert registry.survey(key).gaia_id_field == "source_id"


def test_gaia_bands_present():
    names = registry.band_names()
    assert "gaia_G" in names
    assert "gaia_BP" in names
    assert "gaia_RP" in names
