"""J-PLUS DR4 twelve-band photometry from CEFCA's TAP service.

Reference: Cenarro et al. (2019), A&A 622, A176 (survey description);
Lopez-Sanjuan et al. (2024), A&A 683, A29 (DR4 calibration).

J-PLUS images the northern sky through 12 filters with the JAST/T80 telescope:
the broad *ugriz*-like bands plus seven narrow/medium bands (J0378, J0395,
J0410, J0430, J0515, J0660, J0861) that sample the 3700-8700 A range.  The
narrow bands are what makes J-PLUS interesting for stellar spectra: they pin
down the Balmer break region and the Ca II H+K lines, which the broadbands
cannot resolve.

The DR4 dual-mode catalogue ``jplus.MagABDualObj`` is detected in rSDSS and
measured in all 12 filters, so every object has one row and one value per band.
Magnitudes are AB, already corrected to the DR4 absolute zero point (the
``jplus.Filter.abs_zp_offset`` values are applied to the data, not to us).

Two API quirks shape this module:

* the 12 magnitudes live in single array columns (``mag_auto``,
  ``mag_err_auto``, ``flags``, ``mask_flags``), and ADQL cannot index an array.
  We therefore select the whole vectors and slice client-side with
  ``BandSpec.mag_index``; the filter order is frozen in ``jplus.Filter``
  (filter_id 1..12).
* the Gaia DR3 id lives in a separate crossmatch table, joined on
  ``(tile_id, number)``, so ``SurveySpec.gaia_id_from``/``gaia_id_link`` are
  used instead of a plain ``WHERE source_id IN (...)``.
"""

from __future__ import annotations

from typing import Dict

import numpy as np

from .base import BandSpec, SurveySpec, to_band_values

TAP_URL = "https://archive.cefca.es/catalogues/vo/tap/jplus-dr4"

#: ``jplus.Filter`` order (filter_id 1..12), i.e. the order of the array
#: columns.  Frozen by the survey; do not sort it.
FILTER_ORDER = (
    "rSDSS",
    "gSDSS",
    "iSDSS",
    "zSDSS",
    "uJAVA",
    "J0378",
    "J0395",
    "J0410",
    "J0430",
    "J0515",
    "J0660",
    "J0861",
)

#: SExtractor FLAGS bits we refuse, per band: 1 = neighbour/bad pixels in the
#: aperture, 4 = saturation, 8 = truncated, 16 = incomplete aperture.
#: Bit 2 (deblended) is accepted: it is the normal case in crowded fields.
_BAD_SEXTRACTOR_BITS = 1 | 4 | 8 | 16


def _band(name: str) -> BandSpec:
    return BandSpec(
        name,
        f"OAJ/JPLUS.{name}",
        mag_col="mag_auto",
        err_col="mag_err_auto",
        mag_index=FILTER_ORDER.index(name),
    )


SPEC = SurveySpec(
    key="jplus",
    label="J-PLUS (DR4)",
    tap_url=TAP_URL,
    tap_table="jplus.MagABDualObj",
    bands=tuple(_band(name) for name in FILTER_ORDER),
    ra_col="alpha_j2000",
    dec_col="delta_j2000",
    # The Gaia id is in the crossmatch table, not in the photometry table.
    gaia_id_col="source",
    gaia_id_alias="x",
    gaia_id_from="jplus.xmatch_gaia_dr3 AS x, jplus.MagABDualObj AS t",
    gaia_id_link="x.tile_id = t.tile_id AND x.number = t.number",
    max_separation_arcsec=1.0,
    extra_columns=("flags", "mask_flags", "class_star"),
    reference="Cenarro et al. 2019, A&A 622, A176; Lopez-Sanjuan et al. 2024",
    notes=(
        "Dual-mode AB magnitudes (mag_auto) in 12 filters, one per band of the "
        "frozen jplus.Filter order; quality flags are applied per band."
    ),
)


def cuts(raw, spec=SPEC):
    """Row-level: keep point sources.

    ``class_star`` is a single SExtractor/MuMax star-galaxy score per object
    (not per band), so it cannot discriminate between bands and belongs here.
    The threshold matches the ``pstar > 0.5`` cut used for VVV; the training set
    is already matched to Gaia stars, so this is a safety net rather than the
    main star-galaxy separation.
    """
    class_star = np.asarray(raw["class_star"], dtype=float)
    return np.isfinite(class_star) & (class_star > 0.5)


def band_masks(raw, spec=SPEC) -> Dict[str, np.ndarray]:
    """Per-band SExtractor and mask flags, judged band by band."""
    flags = np.asarray(raw["flags"], dtype=float)
    mask_flags = np.asarray(raw["mask_flags"], dtype=float)
    masks: Dict[str, np.ndarray] = {}
    for band in spec.bands:
        i = band.mag_index
        f = np.nan_to_num(flags[:, i], nan=1.0).astype(np.int64)
        m = np.nan_to_num(mask_flags[:, i], nan=1.0).astype(np.int64)
        masks[band.name] = ((f & _BAD_SEXTRACTOR_BITS) == 0) & (m == 0)
    return masks


def band_values(raw, spec=SPEC):
    return to_band_values(raw, spec, masks=band_masks(raw, spec))
