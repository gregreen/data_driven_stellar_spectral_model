"""VVV *JHKs* photometry from the VizieR ASU service.

Reference: Minniti et al. (2023), VVV DR4.2 (VizieR II/376);
Saito et al. (2012), A&A 537, A107 (survey description).

VVV is a VISTA/VIRCAM survey of the southern Galactic bulge and plane
(-65 < Dec < -17 deg, |b| < 2 deg) in Z, Y, J, H and Ks.  We use the J, H and
Ks point-source magnitudes (2 arcsec aperture, aperture-corrected), which are
the bands that overlap the rest of the training data.

**Why the ASU interface and not TAP.**  The VizieR TAP service
(``https://tapvizier.cds.unistra.fr/TAPVizieR/tap``) has been unreachable from
this machine, and so are the WFAU/VSA TAP and every other VizieR mirror except
``vizier.cfa.harvard.edu``.  The ASU/TSV endpoint of that mirror does serve
II/376, so this module queries it with one cone search per star and caches each
answer on disk.  Everything downstream (association, quality masks, native
space) is the generic machinery.

VVV reports Vega magnitudes; the AB-Vega offsets used here are the 2MASS ones,
since VISTA's JHKs filters were designed to match 2MASS.  Any residual is
absorbed by the per-band zero point the model learns.

**Saturated stars are the dominant defect.**  Comparing VVV to 2MASS for the
same stars, the VVV magnitudes are systematically *too faint* at the bright
end, by an amount that grows with brightness (+0.4 mag in J at J=11.5, +1.2 mag
at J=10.25) while the quoted errors stay at 2-5 mmag.  The colours are wrong in
the direction expected from a truncated (saturated) profile, and the
catalogue's `ppErrBits` do **not** mark it: the incidence of every bit is flat
with magnitude (see ``scripts/vvv_cc_analysis.py``).  Half of the stars in a
Gaia-XP-selected sample sit in this regime, so an unbounded VVV band is worse
than no VVV band: it carries 2 mmag errors and errors of 0.5 mag in value.
The per-band :data:`BRIGHT_LIMIT` values are the magnitudes at which the median
VVV-2MASS offset falls below ~0.05 mag, i.e. the saturation turnoff measured
from the data rather than assumed.

Only the survey footprint is queried: stars outside the (RA, Dec, b) box are
skipped without a request, which keeps a mostly-extragalactic training sample
from generating hundreds of empty queries.
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Dict

import numpy as np
from astropy.table import Table

from ..config import INTERIM_DIR
from .base import BandSpec, SurveySpec, to_band_values

log = logging.getLogger(__name__)

ASU_URL = "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv"
VIZIER_TABLE = "II/376/vvv4"

#: Coarse footprint of VVV DR4.2: the bulge/plane strip plus the disk tiles.
FOOTPRINT = dict(ra_min=173.5, ra_max=282.5, dec_min=-65.5, dec_max=-17.0, b_max=2.5)

#: VizieR cone radius (arcmin).  Deliberately small: the ASU server caps the
#: answer at ``-out.max`` rows and returns them in index order, so in a crowded
#: Galactic field a 1 arcmin cone is truncated before it reaches the star we
#: asked about (observed: the true 0.14 arcsec counterpart was missing from a
#: 100-row 1 arcmin answer).  Six arcsec is wide enough to absorb the astrometric
#: difference and narrow enough that the answer is never truncated.
CONE_ARCMIN = 0.1
MAX_ROWS = 50

#: Faintest usable magnitude per band: a measurement must be *fainter* than this
#: (``mag > BRIGHT_LIMIT``).  Above these limits the stars are saturated in the
#: VVV stacks and the aperture magnitudes come out up to 2 mag too faint, while
#: the pipeline still quotes millimagnitude errors.  Measured by comparing VVV
#: with 2MASS for the same stars as a function of magnitude; the value is where
#: the median offset drops below ~0.05 mag.
BRIGHT_LIMIT = {"J": 12.0, "H": 13.0, "Ks": 12.5}

#: Largest acceptable magnitude error.  Adopted for the same reason as Zucker
#: et al. cut at 0.05 mag for VVV/2MASS/unWISE -- those uncertainties are
#: underestimated in crowded fields -- but relaxed to 0.15 mag, as elsewhere in
#: this project, so that faint-but-usable stars are not thrown away.
MAX_MAGERR = 0.15

#: VizieR column -> local column.  ``PriOrSec`` is not selectable through the
#: ASU endpoint (it silently empties the answer); ``Prim`` marks the primary
#: detection of a source that straddles a tile seam.
_COLUMNS = {
    "RAJ2000": "ra",
    "DEJ2000": "dec",
    "J1ap3": "j_mag",
    "e_J1ap3": "j_err",
    "H1ap3": "h_mag",
    "e_H1ap3": "h_err",
    "Ks1ap3": "ks_mag",
    "e_Ks1ap3": "ks_err",
    "pStar": "pstar",
    "Prim": "prim",
}


def _band(name: str, col: str, err: str, ab: float) -> BandSpec:
    return BandSpec(name, f"Paranal/VISTA.{name}", col, err, ab_offset=ab)


SPEC = SurveySpec(
    key="vvv",
    label="VVV (DR4.2, VizieR II/376)",
    tap_url=ASU_URL,
    tap_table=VIZIER_TABLE,
    bands=(
        _band("J", "j_mag", "j_err", 0.91),
        _band("H", "h_mag", "h_err", 1.39),
        _band("Ks", "ks_mag", "ks_err", 1.85),
    ),
    max_separation_arcsec=1.0,
    extra_columns=("pstar", "prim"),
    reference="Minniti et al. 2023 (VVV DR4.2, II/376); Saito et al. 2012",
    notes=(
        "Vega JHKs point-source magnitudes via the VizieR ASU endpoint "
        "(VizieR TAP is unreachable from here); one cached cone search per "
        "star, only inside the survey footprint."
    ),
)


# ---------------------------------------------------------------------------
# Fetch
# ---------------------------------------------------------------------------
def _cache_path(ra: float, dec: float) -> Path:
    key = f"vvv|{ra:.6f}|{dec:.6f}|{CONE_ARCMIN}"
    digest = hashlib.sha1(key.encode()).hexdigest()
    return INTERIM_DIR / "vizier" / f"{digest}.fits"


def _parse_tsv(text: str, columns) -> Table:
    """Rows of a VizieR ASU/TSV answer, mapped onto the requested columns.

    The answer carries a comment block, a blank line, the header names, a units
    line and a ``----`` separator before the data, so the columns are taken
    positionally from the ``-out`` list instead of being re-parsed from the
    header.
    """
    lines = text.splitlines()
    start = None
    for i, line in enumerate(lines):
        if line.startswith("---"):
            start = i + 1
            break
    if start is None:
        return Table()
    body = [line for line in lines[start:] if line.strip()]
    if not body:
        return Table()
    rows = [line.split("\t") for line in body]
    valid = [r for r in rows if len(r) >= len(columns)]
    if not valid:
        return Table()
    cols = {}
    for j, name in enumerate(columns):
        values = [r[j].strip() for r in valid]
        cleaned = [np.nan if v in ("", "--", "null") else v for v in values]
        try:
            cols[_COLUMNS[name]] = np.array(cleaned, dtype=float)
        except ValueError:
            cols[_COLUMNS[name]] = np.array([str(v) for v in cleaned])
    return Table(cols)


def _cone(ra: float, dec: float, force: bool = False) -> Table:
    import requests

    path = _cache_path(ra, dec)
    if path.exists() and not force:
        return Table.read(path, format="fits")

    params = {
        "-source": VIZIER_TABLE,
        "-c": f"{ra:.6f}{dec:+.6f}",
        "-c.rm": f"{CONE_ARCMIN}",
        "-out": ",".join(_COLUMNS),
        "-out.max": str(MAX_ROWS),
    }
    table = Table()
    try:
        response = requests.get(ASU_URL, params=params, timeout=60)
        response.raise_for_status()
        table = _parse_tsv(response.text, list(_COLUMNS))
    except Exception as exc:  # noqa: BLE001 - a single failed cone must not stop the block
        log.warning("VVV cone at %.4f %+.4f failed: %s", ra, dec, exc)
        return Table()

    path.parent.mkdir(parents=True, exist_ok=True)
    if table.colnames:
        table.write(path, format="fits", overwrite=True)
    return table


def in_footprint(ra: np.ndarray, dec: np.ndarray) -> np.ndarray:
    """Coarse VVV footprint: a Dec/RA box and |b| < b_max."""
    from astropy.coordinates import SkyCoord

    ra = np.asarray(ra, dtype=float)
    dec = np.asarray(dec, dtype=float)
    b = np.abs(SkyCoord(ra, dec, unit="deg", frame="icrs").galactic.b.deg)
    return (
        (ra > FOOTPRINT["ra_min"])
        & (ra < FOOTPRINT["ra_max"])
        & (dec > FOOTPRINT["dec_min"])
        & (dec < FOOTPRINT["dec_max"])
        & (b < FOOTPRINT["b_max"])
    )


def fetch(client, star_index, ra, dec, spec=SPEC, *, force: bool = False) -> Table:
    """One cached cone search per star inside the footprint.

    ``client`` is unused (the ASU endpoint is not TAP); the signature matches
    the hook documented in :mod:`ssm.surveys.base`.
    """
    inside = in_footprint(ra, dec)
    rows = []
    for sid, r, d in zip(star_index[inside], ra[inside], dec[inside]):
        table = _cone(float(r), float(d), force=force)
        if len(table) == 0:
            continue
        table["sid"] = np.full(len(table), int(sid), dtype=np.int64)
        rows.append(table)
    if not rows:
        return Table()
    return _stack_tables(rows)


def _stack_tables(tables) -> Table:
    from astropy.table import vstack

    keys = set(tables[0].colnames)
    for t in tables[1:]:
        keys &= set(t.colnames)
    return vstack([t[list(keys)] for t in tables])


def band_masks(raw, spec=SPEC) -> Dict[str, np.ndarray]:
    """Per-band quality: unsaturated, precise, stellar and primary.

    ``pstar``/``prim`` are object-level (one value per row), so they are the
    same for every band; the brightness and error tests are per band, because
    a star can be saturated in Ks and fine in J.
    """
    pstar = np.asarray(raw["pstar"], dtype=float)
    prim = np.asarray(raw["prim"], dtype=float)
    star = (pstar > 0.5) & (prim == 1.0)

    masks: Dict[str, np.ndarray] = {}
    for band in spec.bands:
        mag = np.asarray(raw[band.mag_col], dtype=float)
        err = np.asarray(raw[band.err_col], dtype=float)
        masks[band.name] = (
            star
            & np.isfinite(mag)
            & np.isfinite(err)
            & (mag > BRIGHT_LIMIT[band.name])
            & (err < MAX_MAGERR)
        )
    return masks


def band_values(raw, spec=SPEC):
    return to_band_values(raw, spec, masks=band_masks(raw, spec))
