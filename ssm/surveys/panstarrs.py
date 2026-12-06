"""Pan-STARRS1 DR2 grizy photometry from MAST's TAP service.

Reference: Chambers et al. (2016), arXiv:1612.05560; Flewelling et al. (2020),
ApJS 251, 7.  Flag meanings: PS1's *Object Flags* page at MAST.

This uses the official PS1 DR2 realisation at MAST rather than GAVO's
``gps1.main`` value-added table.  Two reasons: ``gps1.main`` is a blind
Gaia x PS1 crossmatch that carries **no** quality columns at all, so every
per-band flag PS1 measures was being discarded; and the official catalog is a
better long-term source once the training set includes stars without a Gaia
counterpart.

We use ``MeanObjectView`` -- the mean of the single-epoch PSF photometry -- and
the mean PSF magnitudes.

Quality follows Green et al. (2021, ApJ 907, 57, arXiv:2006.16258), section 3.2:
photometry flagged as unphotometric, saturated or containing bad pixels is
excluded.  Per band that is

* ``<b>flags``, PS1's ObjectFilterFlags.  ``SECF_STAR_FEW`` (0x1) and
  ``SECF_STAR_POOR`` (0x2) mark measurements the release itself says to skip;
  ``SECF_USE_SYNTH`` (0x4) marks a *synthetic* magnitude, i.e. one not measured
  in this band at all -- the PS1 form of "unphotometric"; ``SECF_OBJ_EXT``
  (0x1000000) marks the object as extended in this band;
* ``<b>qfperfect``, the PSF-weighted fraction of unmasked pixels.  It is a
  continuous fraction, not a flag -- a clean bright star reads 0.9998, not 1.0
  -- so it is compared against 0.85 rather than tested for equality;
* ``<b>meanpsfmagerr``, with the usual 0.2 mag limit.

**Null sentinel.**  PS1 writes ``-999`` for a missing value rather than NaN, so
every numeric test needs an explicit ``> -900`` guard.  Without it a band with
no measurement would pass ``err < 0.2`` and be admitted as a detection.

The table carries no Gaia id, so the driver matches on position.  Note the epoch
difference: PS1 is 2010-2014 and Gaia DR4 is ~2016, so a fast nearby star can
sit most of an arcsecond away; the 1 arcsecond tolerance covers this for all but
the fastest stars.

PS1 grizy magnitudes are on the AB system.
"""

from __future__ import annotations

import hashlib
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from astropy.table import Table

from ..config import INTERIM_DIR
from ..tap import MAST_PS1
from .base import BandSpec, SurveySpec, to_band_values

log = logging.getLogger(__name__)

#: PS1 ``ObjectFilterFlags`` bits that disqualify one band's mean magnitude.
BAD_FLAGS = (
    0x00000001,  # SECF_STAR_FEW   - too few measurements; release says skip
    0x00000002,  # SECF_STAR_POOR  - poor measurement; release says skip
    0x00000004,  # SECF_USE_SYNTH  - synthetic magnitude, not measured here
    0x01000000,  # SECF_OBJ_EXT    - object is extended in this band
)

#: PS1's null sentinel in the numeric columns (it does not use NaN).
NULL = -900.0

#: Largest acceptable magnitude error (Green et al. treat >0.2 mag as unobserved).
MAX_MAGERR = 0.2

#: Least acceptable ``QfPerfect``.  It is the PSF-weighted fraction of unmasked
#: pixels, so it is continuous and only rarely exactly 1 (a good bright star
#: typically lands at 0.9995-0.9998).  An equality test would therefore reject
#: the entire catalogue; 0.85 is the usual threshold in PS1 work.
MIN_QFPERFECT = 0.85


def _band(name: str) -> BandSpec:
    return BandSpec(
        name,
        f"PAN-STARRS/PS1.{name}",
        f"{name}meanpsfmag",
        f"{name}meanpsfmagerr",
    )


SPEC = SurveySpec(
    key="panstarrs",
    label="Pan-STARRS1 (DR2, via MAST)",
    tap_url=MAST_PS1,
    tap_table="dbo.MeanObjectView",
    bands=tuple(_band(name) for name in ("g", "r", "i", "z", "y")),
    ra_col="ramean",
    dec_col="decmean",
    max_separation_arcsec=1.0,
    # Applied client-side in band_masks()/cuts(); see the note in sdss.py.
    where="",
    extra_columns=tuple(
        f"{name}{suffix}"
        for name in ("g", "r", "i", "z", "y")
        for suffix in ("flags", "qfperfect")
    ),
    reference="Chambers et al. 2016, arXiv:1612.05560; Flewelling et al. 2020, ApJS 251, 7",
    notes=(
        "Official PS1 DR2 MeanObjectView at MAST: mean PSF magnitudes.  "
        "Per-band ObjectFilterFlags, QfPerfect and error cuts follow "
        "Green et al. 2021 (arXiv:2006.16258) sec. 3.2.  PS1 writes -999 "
        "for missing values, which is excluded explicitly."
    ),
)


def band_masks(raw, spec=SPEC):
    """Per-band vetoes from PS1's ObjectFilterFlags and QfPerfect."""
    bad = 0
    for bit in BAD_FLAGS:
        bad |= bit

    masks = {}
    for band in spec.bands:
        name = band.name
        mag = np.asarray(raw[f"{name}meanpsfmag"], dtype=float)
        err = np.asarray(raw[f"{name}meanpsfmagerr"], dtype=float)
        flags = np.asarray(raw[f"{name}flags"], dtype=float)
        qf = np.asarray(raw[f"{name}qfperfect"], dtype=float)

        masks[name] = (
            (mag > NULL)                                  # a real measurement
            & (err > 0.0) & (err < MAX_MAGERR)            # usable uncertainty
            & ((flags.astype(np.int64) & bad) == 0)       # no bad flag bit
            & (qf > NULL) & (qf >= MIN_QFPERFECT)         # no bad pixels
        )
    return masks


def band_values(raw, spec=SPEC):
    return to_band_values(raw, spec, masks=band_masks(raw, spec))


# ---------------------------------------------------------------------------
# Fetch
# ---------------------------------------------------------------------------
#: MAST's PS1 TAP endpoint refuses ``TAP_UPLOAD`` tables (the ADQL translator
#: reports "Unknown table TAP_UPLOAD.<name>"), and its sync path is a GET, so a
#: long query dies with "414 Request-URI Too Large"; a cone is also capped at
#: 0.25 deg, far too coarse to batch by sky cell.  The supported way to send a
#: list of positions is the Catalogs API's crossmatch upload endpoint, which
#: takes the positions as a CSV file and returns the matches as CSV.
CROSSMATCH_URL = (
    "https://catalogs.mast.stsci.edu/api/v0.1/panstarrs/dr2/mean/crossmatch/upload.csv"
)

#: MAST spells these in camel case; the SPEC uses lower case throughout.
_MAST_COLUMN = {"ra": "raMean", "dec": "decMean"}
for _b in ("g", "r", "i", "z", "y"):
    _MAST_COLUMN[f"{_b}meanpsfmag"] = f"{_b}MeanPSFMag"
    _MAST_COLUMN[f"{_b}meanpsfmagerr"] = f"{_b}MeanPSFMagErr"
    _MAST_COLUMN[f"{_b}flags"] = f"{_b}Flags"
    _MAST_COLUMN[f"{_b}qfperfect"] = f"{_b}QfPerfect"

#: Positions per upload request.
CHUNK = 2000

#: Fallback path: per-star cone queries, used only when the crossmatch
#: endpoint is unavailable.  Cached on disk, so a retry costs nothing.
WORKERS = 8
CACHE_DIR_NAME = "ps1"


def _crossmatch_csv(star_index, ra, dec) -> str:
    """The positions file: ``source_id,ra,dec``, as the API expects."""
    import csv
    import io

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["source_id", "ra", "dec"])
    for sid, r, d in zip(star_index, ra, dec):
        writer.writerow([int(sid), f"{float(r):.7f}", f"{float(d):.7f}"])
    return buf.getvalue()


def _normalise(table, spec=SPEC):
    """Rename MAST's camel-case columns to the SPEC's lower-case names."""
    lower = {name.lower(): name for name in table.colnames}
    out = {}
    if "source_id" in lower:
        out["sid"] = np.asarray(table[lower["source_id"]], dtype=np.int64)
    for name in ("ra", "dec") + spec.select_columns:
        # MAST returns camel case (``gMeanPSFMag``); accept either spelling so
        # the parser survives a change in the API's casing.
        candidates = (_MAST_COLUMN.get(name, name).lower(), name.lower())
        source = next((lower[c] for c in candidates if c in lower), None)
        # A column MAST did not return becomes NaN, never 0: a zero magnitude
        # would read as an absurdly bright star.  NaN fails every quality test,
        # so the band is simply treated as missing.
        out[name] = (
            np.full(len(table), np.nan) if source is None
            else np.asarray(table[source])
        )
    return Table(out)


def _crossmatch(star_index, ra, dec, spec=SPEC):
    """One upload request for a whole block of positions."""
    import io

    import requests

    response = requests.post(
        CROSSMATCH_URL,
        data={
            "resolve": "false",
            "radius": f"{spec.max_separation_arcsec / 3600.0:.8f}",
            "header": "True",
            "columns": ",".join(
                _MAST_COLUMN[c] for c in ("ra", "dec") + spec.select_columns
            ),
        },
        files={
            "file": ("positions.csv", _crossmatch_csv(star_index, ra, dec), "text/csv")
        },
        timeout=900,
    )
    if response.status_code >= 500:
        raise RuntimeError(f"MAST crossmatch returned HTTP {response.status_code}")
    response.raise_for_status()
    if not response.content.strip():
        return Table(
            {"sid": np.zeros(0, dtype=np.int64)}
            | {name: np.zeros(0, dtype=float)
               for name in ("ra", "dec") + spec.select_columns}
        )
    return _normalise(
        Table.read(io.BytesIO(response.content), format="ascii.csv"), spec
    )


def _cache_path(ra: float, dec: float, radius_arcsec: float) -> Path:
    key = f"ps1|{ra:.6f}|{dec:.6f}|{radius_arcsec:.3f}"
    digest = hashlib.sha1(key.encode()).hexdigest()
    return INTERIM_DIR / CACHE_DIR_NAME / f"{digest}.fits"


def _adql(ra: float, dec: float, radius_deg: float, spec=SPEC) -> str:
    """One cone, selecting the same columns the upload join would."""
    cols = [f"{spec.ra_col} AS ra", f"{spec.dec_col} AS dec"]
    cols += [f"{c} AS {c}" for c in spec.select_columns]
    return (
        f"SELECT {', '.join(cols)} FROM {spec.tap_table} WHERE "
        f"CONTAINS(POINT('ICRS', {spec.ra_col}, {spec.dec_col}), "
        f"CIRCLE('ICRS', {ra:.6f}, {dec:.6f}, {radius_deg:.6f})) = 1"
    )


def _cone(client, ra: float, dec: float, radius_arcsec: float, force: bool = False):
    """Cached single-star cone; returns an astropy Table (possibly empty)."""
    path = _cache_path(ra, dec, radius_arcsec)
    if path.exists() and not force:
        return Table.read(path, format="fits")
    try:
        table = client.query(
            _adql(ra, dec, radius_arcsec / 3600.0),
            maxrec=100,
            use_cache=False,
        )
    except Exception as exc:  # noqa: BLE001 - one failed cone must not stop a block
        log.warning("PS1 cone at %.4f %+.4f failed: %s", ra, dec, exc)
        return Table()
    path.parent.mkdir(parents=True, exist_ok=True)
    if len(table):
        table.write(path, format="fits", overwrite=True)
    return table


def _cone_fetch(client, star_index, ra, dec, spec=SPEC, force: bool = False):
    """Fallback: one small cone per star, in parallel, cached on disk."""
    idx = np.asarray(star_index, dtype=np.int64)
    ra = np.asarray(ra, dtype=float)
    dec = np.asarray(dec, dtype=float)
    radius = spec.max_separation_arcsec

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        tables = list(
            pool.map(lambda p: _cone(client, p[0], p[1], radius, force=force),
                     zip(ra, dec))
        )

    cols = ("ra", "dec") + spec.select_columns
    out = {name: [] for name in cols}
    out["sid"] = []
    for sid, table in zip(idx, tables):
        if len(table) == 0:
            continue
        out["sid"].append(np.full(len(table), int(sid), dtype=np.int64))
        for name in cols:
            out[name].append(np.asarray(table[name]))

    if not out["sid"]:
        return Table({"sid": np.zeros(0, dtype=np.int64)}
                     | {name: np.zeros(0, dtype=float) for name in cols})
    return Table(
        {"sid": np.concatenate(out["sid"])}
        | {name: np.concatenate(out[name]) for name in cols}
    )


def fetch(client, star_index, ra, dec, spec=SPEC, *, force: bool = False):
    """Fetch PS1 DR2 for a block of stars.

    Positions go up as one CSV per :data:`CHUNK` stars through MAST's
    crossmatch endpoint.  If that endpoint is unavailable, each star falls back
    to its own cached cone query, which is slower but uses the same columns, so
    the result is interchangeable.

    The returned table carries ``sid``, ``ra`` and ``dec`` plus every column in
    ``spec.select_columns``, so the driver's nearest-match and quality cuts work
    unchanged.
    """
    from astropy.table import vstack

    idx = np.asarray(star_index, dtype=np.int64)
    ra = np.asarray(ra, dtype=float)
    dec = np.asarray(dec, dtype=float)

    pieces = []
    for start in range(0, len(idx), CHUNK):
        stop = min(start + CHUNK, len(idx))
        block = (idx[start:stop], ra[start:stop], dec[start:stop])
        try:
            pieces.append(_crossmatch(*block, spec))
        except Exception as exc:  # noqa: BLE001 - degrade instead of failing
            log.warning(
                "PS1 crossmatch upload failed (%s); falling back to per-star "
                "cones for %d stars", exc, stop - start,
            )
            pieces.append(_cone_fetch(client, *block, spec, force=force))
    if not pieces:
        return Table()
    if len(pieces) == 1:
        return pieces[0]
    return vstack(pieces)
