"""Survey metadata and the conversion from a survey's own photometry to AB.

A survey module in ``ssm/surveys`` only has to declare a :class:`SurveySpec`
and, optionally, three small functions:

``cuts(raw)``
    Boolean mask of **rows** to keep: quality problems that disqualify the
    object itself (not a star, bad astrometry, unusably crowded).  A row cut
    throws away every band at once, so it must never encode a per-band
    property.
``band_masks(raw)``
    Boolean mask **per band**, judging each measurement on its own flags.  A
    band that fails is returned as ``nan`` while the remaining bands of the
    same row are kept, so partial photometry (say W1 without W2, or PS1 *gri*
    without *zy*) is used band by band.
``to_band_values(raw, spec)``
    The default implementation in this module is almost always enough: it reads
    magnitudes (Vega or AB) or nanomaggie fluxes and returns ``{band: (value,
    sigma)}`` **in the catalog's native space**.  Nothing is converted: a
    flux catalog stays in flux, an AB-magnitude catalog stays in AB, a Vega
    catalog stays in Vega.  The model predicts in the same space, so each band's
    likelihood is Gaussian in the quantity the catalog actually measured.

Positive flux is never a requirement.  Zero and negative fluxes are legitimate
measurements of a faint source; the flags (not the sign of the flux) separate
useful measurements from broken ones.

Everything else -- the ADQL, the block upload, the crossmatch, the HDF5 layout --
is generic and lives in ``ssm/prepare.py``.  Adding a survey therefore means
writing a ~40-line module plus a filter-bank entry in ``ssm/registry.py``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np

#: Nanomaggie zero point (AB): m = 22.5 - 2.5 log10(flux / nJy).
NANOMAGGIE_ZP = 22.5
#: 2.5 / ln(10), for converting flux S/N to magnitude sigma.
MAG_FROM_FLUX_RATIO = 2.5 / np.log(10.0)

#: The space in which a band's likelihood is evaluated.
SPACE_FLUX = 0
SPACE_AB = 1
SPACE_VEGA = 2
SPACE_NAMES = {SPACE_FLUX: "flux", SPACE_AB: "AB mag", SPACE_VEGA: "Vega mag"}


def band_space(band: "BandSpec") -> int:
    """The native space of a band, from how its columns are declared."""
    if band.nanomaggie:
        return SPACE_FLUX
    if band.ab_offset != 0.0:
        return SPACE_VEGA
    return SPACE_AB


@dataclass(frozen=True)
class BandSpec:
    """One photometric band of one survey."""

    name: str
    svo_id: str
    #: Column names for magnitude-style photometry.
    mag_col: Optional[str] = None
    err_col: Optional[str] = None
    #: Index into an array-valued ``mag_col``/``err_col`` (J-PLUS and J-PAS
    #: store all 12 filters as one vector column, and ADQL cannot index it).
    mag_index: Optional[int] = None
    #: AB - Vega (add to the reported Vega magnitude to get AB).
    ab_offset: float = 0.0
    #: Column names for flux-style photometry (nanomaggies).
    flux_col: Optional[str] = None
    flux_err_col: Optional[str] = None
    nanomaggie: bool = False
    #: Factor that converts the catalog's flux unit to nanomaggies.  DECaPS
    #: reports maggies (1 maggy = 3631 Jy = 1e9 nanomaggies), so 1e9 there.
    flux_scale: float = 1.0


@dataclass(frozen=True)
class SurveySpec:
    """Everything the generic driver needs to prepare one survey."""

    key: str
    label: str
    tap_url: str
    tap_table: str
    bands: Tuple[BandSpec, ...]
    #: Module under ``ssm.surveys`` implementing this survey's hooks.  Defaults
    #: to ``key``; set it when the file has a longer name (``gaia`` is
    #: ``gaia_phot_astrometry.py``, because ``gaia_xp.py`` will be separate).
    module: str = ""
    ra_col: str = "ra"
    dec_col: str = "dec"
    #: Set when the survey table carries a Gaia source id; the driver then
    #: joins an uploaded id table against it instead of uploading positions.
    gaia_id_col: Optional[str] = None
    #: Which *priors* column holds the id to upload and match on.  Gaia
    #: renumbers sources between releases, so a DR4 table must be queried with
    #: DR4 ids (``source_id_dr4``) while the crossmatch tables built against a
    #: DR3 release must be queried with DR3 ids (the default ``source_id``).
    gaia_id_field: str = "source_id"
    #: Alias of the table that holds ``gaia_id_col`` (default: the photometry
    #: table, aliased ``t``).  When the id lives in a separate crossmatch table
    #: this is that table's alias, e.g. ``"x"``.
    gaia_id_alias: str = "t"
    #: Full ``FROM`` clause for the Gaia-id route, aliasing the photometry table
    #: as ``t``.  Defaults to ``"<tap_table> AS t"``; set it to include a
    #: crossmatch table, e.g. ``"jplus.xmatch_gaia_dr3 AS x, jplus.MagABDualObj AS t"``.
    gaia_id_from: str = ""
    #: Extra join predicate for the Gaia-id route, e.g. ``"x.tile_id = t.tile_id"``.
    gaia_id_link: str = ""
    max_separation_arcsec: float = 1.0
    #: Extra ADQL constraints, applied server-side.
    where: str = ""
    reference: str = ""
    notes: str = ""
    #: Extra columns to fetch (quality flags used by ``cuts``).
    extra_columns: Tuple[str, ...] = field(default_factory=tuple)

    # ------------------------------------------------------------------
    @property
    def select_columns(self) -> Tuple[str, ...]:
        cols = []
        for band in self.bands:
            for col in (band.mag_col, band.err_col, band.flux_col, band.flux_err_col):
                if col and col not in cols:
                    cols.append(col)
        for col in self.extra_columns:
            if col not in cols:
                cols.append(col)
        return tuple(cols)


def to_band_values(
    raw, spec: SurveySpec, masks: Optional[Dict[str, np.ndarray]] = None
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Extract ``{band: (value, sigma)}`` in each catalog's **native** space.

    No conversion happens here.  A ``nanomaggie`` band returns the flux and its
    uncertainty; a magnitude band returns the magnitude as reported (Vega for a
    band with ``ab_offset != 0``, AB otherwise) and its uncertainty.  The
    observable predicts in the same space (see ``registry.all_bands``).

    ``masks`` optionally supplies a per-band quality mask (``{band: mask}``,
    normally from the module's ``band_masks``).  Bands that fail the mask, or
    that have a missing or non-positive uncertainty, come back as ``nan`` for
    that band only; the other bands of the same row survive.  Fluxes may be zero
    or negative: a low signal-to-noise detection is a measurement, not a
    missing value.
    """
    out: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for band in spec.bands:
        if band.nanomaggie:
            value = np.asarray(raw[band.flux_col], dtype=float)
            sigma = np.asarray(raw[band.flux_err_col], dtype=float)
            if band.mag_index is not None:
                value = value[:, band.mag_index]
                sigma = sigma[:, band.mag_index]
            if band.flux_scale != 1.0:
                value = value * band.flux_scale
                sigma = sigma * band.flux_scale
        else:
            value = np.asarray(raw[band.mag_col], dtype=float)
            sigma = np.asarray(raw[band.err_col], dtype=float)
            if band.mag_index is not None:
                value = value[:, band.mag_index]
                sigma = sigma[:, band.mag_index]
        bad = ~np.isfinite(value) | ~np.isfinite(sigma) | (sigma <= 0.0)
        if masks is not None and band.name in masks:
            bad = bad | ~np.asarray(masks[band.name], dtype=bool)
        out[band.name] = (
            np.where(bad, np.nan, value),
            np.where(bad, np.nan, sigma),
        )
    return out


def any_band_valid(values: Dict[str, Tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    """Rows with at least one usable band.

    Partial photometry is the norm, not an error: PS1 *gri* alone, or W1 without
    W2, still constrains the spectrum.  A row is therefore only dropped when
    every band failed, which means the catalog had nothing to say about it.
    """
    if not values:
        return np.zeros(0, dtype=bool)
    usable = np.vstack([np.isfinite(value) for value, _ in values.values()])
    return np.any(usable, axis=0)


def default_cuts(raw, spec: SurveySpec) -> np.ndarray:
    """Keep every row: ``raw`` is a dict of columns, so no per-row vetoes."""
    if not raw:
        return np.zeros(0, dtype=bool)
    return np.ones(len(next(iter(raw.values()))), dtype=bool)
