"""GLIMPSE IRAC photometry (3.6 and 4.5 um) from IRSA's TAP service.

Reference: Churchwell et al. (2009), PASP 121, 213 (GLIMPSE);
Whitney et al. (2011) and Meade et al. (in prep.) for the later surveys.

Spitzer/IRAC mapped the Galactic plane repeatedly, and the products are split
over three catalogues with different depths and footprints:

``glimpse360c``
    GLIMPSE360: the full 360 deg of the plane, |b| < 1-2 deg (shallowest).
``glimpse3d_v1cat_tbl``
    GLIMPSE 3D: the inner Galaxy, |l| < 65 deg, with deeper coverage.
``deepglimpsec``
    Deep GLIMPSE: selected inner-Galaxy fields, the deepest of the three.

Only the 3.6 and 4.5 um channels are used.  The 5.8 and 8.0 um channels are
much shallower and are absent for almost every source in a bright-star sample
(3 of 105 matched stars had 8.0 um), so they add nothing but two nearly always
empty bands; the survey is defined by the two channels that carry information.

A star in the plane usually appears in several catalogues, so this module
merges them rather than treating them as separate surveys: for **each band**
the measurements are combined with an inverse-variance weighted mean, which
uses every measurement instead of keeping one of them and discarding the rest.
The three catalogues are reductions of overlapping IRAC data, so the combined
error is inflated by the Birge ratio when the catalogues disagree; a band
measured in only one catalogue passes through unchanged.

Every catalogue reports the IRAC bands in Vega magnitudes, with the 1-sigma
magnitude error (``d3_6m`` ...) and the signal-to-noise ratio (``sn_3_6`` ...).
Per band we require S/N >= 5 and nothing else: see the note on ``MIN_SNR`` for
why no detection-count cut is applied.  The per-band SQF bitmask is documented
only by reference, so it is not decoded here.

Like VVV, this survey only overlaps the Galactic-plane part of the training
sample, so stars outside the footprint are skipped without a query.
"""

from __future__ import annotations

import logging
from typing import Dict, List

import numpy as np
from astropy.table import Table

from ..tap import IRSA, position_upload
from .base import BandSpec, SurveySpec, to_band_values

log = logging.getLogger(__name__)

#: Catalogue table -> priority (only used to break exact ties).
CATALOGS = (
    ("deepglimpsec", 0),
    ("glimpse3d_v1cat_tbl", 1),
    ("glimpse360c", 2),
)

#: Band name -> IRSA column suffix.
_SUFFIX = {"3.6": "3_6", "4.5": "4_5"}

#: AB - Vega for the IRAC bands (IRAC instrument handbook).
_AB_OFFSET = {"3.6": 2.79, "4.5": 3.26}

#: Total footprint: |b| < 2 deg over the whole plane.
FOOTPRINT = dict(b_max=2.0)

#: Minimum signal-to-noise of a band's catalogue magnitude.  ``sn_*`` is
#: measured on the coadd, so it is not very discriminating: in ``glimpse360c``
#: the median 3.6 um S/N is 14.9 at 15-16 mag and still 10.3 at 16-17 mag.
MIN_SNR = 5.0

#: There is deliberately **no** cut on the number of detections (``m``).  On
#: 20,000 ``glimpse360c`` rows ``ndet >= 1`` holds for 100% of sources at every
#: magnitude, so a cut at two is inert and a cut at three would only discard
#: 11% (3.6 um) / 17% (4.5 um) of real measurements.  Faint sources are
#: confirmed instead by the requirement that the final sample be detected in
#: several independent surveys, so a marginal single-survey detection is not a
#: concern here and the ``m`` columns are not even queried.


def _band(name: str) -> BandSpec:
    s = _SUFFIX[name]
    return BandSpec(
        name,
        f"Spitzer/IRAC.I{list(_SUFFIX).index(name) + 1}",
        f"mag{s}",
        f"d{s}m",
        ab_offset=_AB_OFFSET[name],
    )


SPEC = SurveySpec(
    key="glimpse",
    label="GLIMPSE (360 + 3D + Deep, IRAC)",
    tap_url=IRSA,
    tap_table="glimpse360c",
    bands=tuple(_band(name) for name in _SUFFIX),
    max_separation_arcsec=1.0,
    # Only the signal-to-noise columns: there is no detection-count cut (see
    # the note above), so ``m`` is not fetched.
    extra_columns=tuple(f"sn_{s}" for s in _SUFFIX.values()),
    reference="Churchwell et al. 2009, PASP 121, 213; GLIMPSE360/3D/Deep at IRSA",
    notes=(
        "IRAC 3.6 and 4.5 um, merged across glimpse360c, glimpse3d_v1cat_tbl "
        "and deepglimpsec: the measurements are combined with an "
        "inverse-variance weighted mean.  Vega mags.  Per-band cut is S/N only."
    ),
)


# ---------------------------------------------------------------------------
# ADQL
# ---------------------------------------------------------------------------
def _select(band_names) -> str:
    cols = ["p.sid AS sid", "t.ra AS ra", "t.dec AS dec"]
    for name in band_names:
        s = _SUFFIX[name]
        cols += [
            f"t.mag{s} AS mag{s}",
            f"t.d{s}m AS d{s}m",
            f"t.sn_{s} AS sn_{s}",
        ]
    return ", ".join(cols)


def _adql(table: str, band_names) -> str:
    return (
        f"SELECT {_select(band_names)} FROM {table} AS t, TAP_UPLOAD.priors AS p "
        "WHERE CONTAINS(POINT('ICRS', t.ra, t.dec), "
        "CIRCLE('ICRS', p.ra, p.dec, p.radius)) = 1"
    )


# ---------------------------------------------------------------------------
# Footprint and merge
# ---------------------------------------------------------------------------
def in_footprint(ra, dec) -> np.ndarray:
    from astropy.coordinates import SkyCoord

    ra = np.asarray(ra, dtype=float)
    dec = np.asarray(dec, dtype=float)
    b = np.abs(SkyCoord(ra, dec, unit="deg", frame="icrs").galactic.b.deg)
    return b < FOOTPRINT["b_max"]


def _separation_arcsec(ra1, dec1, ra2, dec2) -> np.ndarray:
    from astropy.coordinates import angular_separation

    return np.degrees(
        angular_separation(
            np.radians(ra1), np.radians(dec1), np.radians(ra2), np.radians(dec2)
        )
    ) * 3600.0


def _merge(tables: List[Table], star_index, ra, dec, band_names) -> Table:
    """One row per star, merging the catalogues band by band.

    Each band is combined with an inverse-variance weighted mean, so two
    measurements of the same star become one measurement with a smaller error
    instead of one of them being thrown away.  The catalogues are not
    independent -- they are different reductions of overlapping IRAC data -- so
    the combined error is inflated by the Birge ratio
    ``sqrt(max(1, chi2 / (n - 1)))``; when the catalogues agree, that factor is
    one and the plain ``1 / sqrt(sum w)`` applies, and when they disagree the
    scatter, not the formal errors, sets the uncertainty.
    """
    n = len(star_index)
    pos = {int(s): i for i, s in enumerate(star_index)}
    # Weighted sums of m, m^2 and the number of contributions, per band.
    sw = {b: np.zeros(n) for b in band_names}
    swm = {b: np.zeros(n) for b in band_names}
    swmm = {b: np.zeros(n) for b in band_names}
    count = {b: np.zeros(n, dtype=np.int64) for b in band_names}
    snr = {b: np.full(n, np.nan) for b in band_names}
    sep = np.full(n, np.inf)
    out_ra = np.full(n, np.nan)
    out_dec = np.full(n, np.nan)

    for table in tables:
        if len(table) == 0:
            continue
        sid = np.asarray(table["sid"], dtype=np.int64)
        rows = np.array([pos.get(int(s), -1) for s in sid])
        keep = rows >= 0
        if not keep.any():
            continue
        sid, rows = sid[keep], rows[keep]
        table = table[keep]

        s = _separation_arcsec(table["ra"], table["dec"], ra[rows], dec[rows])
        better_pos = s < sep[rows]
        sep[rows[better_pos]] = s[better_pos]
        out_ra[rows[better_pos]] = np.asarray(table["ra"])[better_pos]
        out_dec[rows[better_pos]] = np.asarray(table["dec"])[better_pos]

        for band in band_names:
            sfx = _SUFFIX[band]
            v = np.asarray(table[f"mag{sfx}"], dtype=float)
            e = np.asarray(table[f"d{sfx}m"], dtype=float)
            sn = np.asarray(table[f"sn_{sfx}"], dtype=float)
            ok = np.isfinite(v) & np.isfinite(e) & (e > 0) & (sn >= MIN_SNR)
            if not ok.any():
                continue
            i = rows[ok]
            v, e = v[ok], e[ok]
            w = 1.0 / e**2
            np.add.at(sw[band], i, w)
            np.add.at(swm[band], i, w * v)
            np.add.at(swmm[band], i, w * v * v)
            np.add.at(count[band], i, 1)
            np.fmax.at(snr[band], i, sn[ok])

    value = {}
    error = {}
    for band in band_names:
        w = sw[band]
        mean = np.full(n, np.nan)
        sigma = np.full(n, np.nan)
        good = w > 0
        if good.any():
            m = swm[band][good] / w[good]
            chi2 = np.maximum(swmm[band][good] - swm[band][good] ** 2 / w[good], 0.0)
            dof = np.maximum(count[band][good] - 1, 1)
            birge = np.sqrt(np.maximum(1.0, chi2 / dof))
            mean[good] = m
            sigma[good] = birge / np.sqrt(w[good])
        value[band] = mean
        error[band] = sigma

    cols = {
        "sid": np.asarray(star_index, dtype=np.int64),
        "ra": out_ra,
        "dec": out_dec,
    }
    for band in band_names:
        sfx = _SUFFIX[band]
        cols[f"mag{sfx}"] = value[band]
        cols[f"d{sfx}m"] = error[band]
        cols[f"sn_{sfx}"] = snr[band]
    return Table(cols)


def fetch(client, star_index, ra, dec, spec=SPEC, *, force: bool = False) -> Table:
    inside = in_footprint(ra, dec)
    if not inside.any():
        return Table()

    idx = np.asarray(star_index)[inside]
    ra_in = np.asarray(ra)[inside]
    dec_in = np.asarray(dec)[inside]
    upload = position_upload(
        idx, ra_in, dec_in, spec.max_separation_arcsec / 3600.0
    )

    band_names = [band.name for band in spec.bands]
    tables = []
    for table_name, _ in CATALOGS:
        try:
            tables.append(
                client.query(_adql(table_name, band_names), uploads={"priors": upload}, force=force)
            )
        except Exception as exc:  # noqa: BLE001 - one catalogue may be offline
            log.warning("GLIMPSE catalogue %s failed: %s", table_name, exc)
    if not tables:
        return Table()
    return _merge(tables, idx, ra_in, dec_in, band_names)


def band_masks(raw, spec=SPEC) -> Dict[str, np.ndarray]:
    """Per-band quality: the catalogue's own signal-to-noise ratio.

    ``sn_*`` is the coadd signal-to-noise.  There is no detection-count cut --
    see the note on ``MIN_SNR`` -- so this is the only per-band criterion.
    """
    masks: Dict[str, np.ndarray] = {}
    for band in spec.bands:
        s = _SUFFIX[band.name]
        sn = np.asarray(raw[f"sn_{s}"], dtype=float)
        masks[band.name] = sn >= MIN_SNR
    return masks


def band_values(raw, spec=SPEC):
    return to_band_values(raw, spec, masks=band_masks(raw, spec))
