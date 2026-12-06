"""The ordered registry of surveys and photometric bands.

Two orders are frozen here and must never be changed without retraining:

* the order of :data:`SURVEYS` (it is the survey index in diagnostics), and
* the order of :func:`all_bands` (it is the *band index* in ``filters.h5`` and
  in every observation table).

Adding a survey appends to both; inserting renumbers everything.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

from .surveys import (
    decaps,
    gaia_phot_astrometry,
    glimpse,
    jplus,
    panstarrs,
    sdss,
    twomass,
    unwise,
    vvv,
)
from .surveys.base import BandSpec, SurveySpec, band_space

#: DO NOT REORDER.  Append only.
SURVEYS: Tuple[SurveySpec, ...] = (
    sdss.SPEC,
    panstarrs.SPEC,
    twomass.SPEC,
    unwise.SPEC,
    jplus.SPEC,
    decaps.SPEC,
    vvv.SPEC,
    glimpse.SPEC,
    # Gaia is last, where its bands have always been: appending it here keeps
    # the emitted band order identical to the old ``GAIA_BANDS`` block.
    gaia_phot_astrometry.SPEC,
)

SURVEY_INDEX: Dict[str, int] = {spec.key: i for i, spec in enumerate(SURVEYS)}


def surveys() -> Dict[str, SurveySpec]:
    return {spec.key: spec for spec in SURVEYS}


def survey(key: str) -> SurveySpec:
    try:
        return surveys()[key]
    except KeyError:
        raise KeyError(
            f"unknown survey {key!r}; known: {', '.join(surveys())}"
        ) from None


def all_bands() -> List[Tuple[str, str, str, int, float]]:
    """``(survey, band, svo_id, space, ab_offset)`` in the frozen band order.

    ``space`` is the native space in which the band's likelihood is evaluated:
    0 flux, 1 AB magnitude, 2 Vega magnitude.  ``ab_offset`` is ``AB - Vega``
    and is used only for Vega-magnitude bands.
    """
    bands: List[Tuple[str, str, str, int, float]] = []
    for spec in SURVEYS:
        for band in spec.bands:
            bands.append(
                (spec.key, band.name, band.svo_id, band_space(band), band.ab_offset)
            )
    return bands


def band_names() -> Tuple[str, ...]:
    return tuple(f"{survey}_{name}" for survey, name, *_ in all_bands())


def band_index() -> Dict[Tuple[str, str], int]:
    return {
        (survey, name): i
        for i, (survey, name, *_) in enumerate(all_bands())
    }
