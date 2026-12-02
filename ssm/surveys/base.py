"""Survey metadata and the conversion from a survey's own photometry to AB.

A survey module in ``ssm/surveys`` only has to declare a :class:`SurveySpec`
and, optionally, two small functions:

``cuts(raw)``
    Boolean mask of rows to keep (quality flags that cannot be expressed in
    ADQL, or that are clearer in Python).
``to_band_values(raw, spec)``
    The default implementation in this module is almost always enough: it reads
    magnitudes (Vega or AB) or nanomaggie fluxes and returns ``{band: (mag,
    sigma)}`` on the AB system.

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


@dataclass(frozen=True)
class BandSpec:
    """One photometric band of one survey."""

    name: str
    svo_id: str
    #: Column names for magnitude-style photometry.
    mag_col: Optional[str] = None
    err_col: Optional[str] = None
    #: AB - Vega (add to the reported Vega magnitude to get AB).
    ab_offset: float = 0.0
    #: Column names for flux-style photometry (nanomaggies).
    flux_col: Optional[str] = None
    flux_err_col: Optional[str] = None
    nanomaggie: bool = False


@dataclass(frozen=True)
class SurveySpec:
    """Everything the generic driver needs to prepare one survey."""

    key: str
    label: str
    tap_url: str
    tap_table: str
    bands: Tuple[BandSpec, ...]
    ra_col: str = "ra"
    dec_col: str = "dec"
    #: Set when the survey table carries a Gaia DR3 source id; the driver then
    #: queries ``WHERE source_id IN (...))`` instead of uploading positions.
    gaia_id_col: Optional[str] = None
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


def to_band_values(raw, spec: SurveySpec) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Convert a raw survey table to ``{band: (AB magnitude, sigma)}``.

    Rows where the conversion is undefined (non-positive flux, missing column)
    come back as ``nan`` and are removed by the driver.
    """
    out: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for band in spec.bands:
        if band.nanomaggie:
            flux = np.asarray(raw[band.flux_col], dtype=float)
            dflux = np.asarray(raw[band.flux_err_col], dtype=float)
            with np.errstate(divide="ignore", invalid="ignore"):
                mag = NANOMAGGIE_ZP - 2.5 * np.log10(flux)
                err = MAG_FROM_FLUX_RATIO * dflux / flux
            bad = ~np.isfinite(flux) | (flux <= 0.0)
            mag = np.where(bad, np.nan, mag)
            err = np.where(bad, np.nan, err)
        else:
            mag = np.asarray(raw[band.mag_col], dtype=float) + band.ab_offset
            err = np.asarray(raw[band.err_col], dtype=float)
            bad = ~np.isfinite(mag) | ~np.isfinite(err) | (err <= 0.0)
            mag = np.where(bad, np.nan, mag)
            err = np.where(bad, np.nan, err)
        out[band.name] = (mag, err)
    return out


def default_cuts(raw, spec: SurveySpec) -> np.ndarray:
    return np.ones(len(raw), dtype=bool)
