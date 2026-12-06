"""ADQL / TAP access with on-disk caching.

Every remote query in this project goes through :class:`TAPClient`.  Two
conventions matter:

* **Block-wise queries.**  We never ask a survey for a sky region.  The driver
  is always a block of training stars (their Gaia source ids, or their
  positions).  A survey is then queried for *those stars* -- either
  ``WHERE source_id IN (...)`` when the survey carries Gaia ids, or with a
  standard TAP table upload joined by ``CONTAINS(POINT(...), CIRCLE(...))``.
* **Caching.**  A query hash (service + ADQL + upload contents) names a FITS
  file under ``data/interim/tap``.  Re-running a preparation step is free, and
  a failed download can never silently change the training set.

The default Gaia service is GAVO's ``gaia.dr3lite`` table, which is reliable
and carries positions, parallaxes and integrated G/BP/RP magnitudes.  The Gaia
Archive itself is down while DR4 is being released; :data:`GAIA_ARCHIVE` and
:data:`GAIA_MIRROR` are kept here so switching is a one-line change.
"""

from __future__ import annotations

import hashlib
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import numpy as np
from astropy.table import Table

from .config import TAP_CACHE_DIR

log = logging.getLogger(__name__)

GAVO = "https://dc.g-vo.org/tap"
IRSA = "https://irsa.ipac.caltech.edu/TAP"
#: The official Pan-STARRS1 DR2 release at MAST.  The catalog name is part of
#: the URL (``ps1dr2``); MAST routes it to the PS1 schema.
MAST_PS1 = "https://mast.stsci.edu/vo-tap/api/v0.1/ps1dr2"
#: The Gaia archive, which serves DR4 (``gaiadr4.*``) and accepts TAP uploads.
GAIA_ARCHIVE = "https://gea.esac.esa.int/tap-server/tap"
#: A mirror of the full Gaia DR3 tables (used only if GAVO fails).
GAIA_MIRROR = "https://gaia.aip.de/tap"

#: GAVO's DR3 "lite" table: source_id, ra, dec, parallax, pm, G/BP/RP mags.
#: Nothing in the pipeline reads observables from it any more -- Gaia's
#: astrometry and photometry come from DR4 via ``gaia_phot_astrometry``.
GAVO_GAIA_TABLE = "gaia.dr3lite"
GAIA_ARCHIVE_TABLE = "gaiadr3.gaia_source"


def _table_digest(table: Table) -> str:
    h = hashlib.sha1()
    for name in table.colnames:
        h.update(name.encode())
        h.update(np.ascontiguousarray(table[name]).tobytes())
    return h.hexdigest()


def query_digest(url: str, adql: str, uploads: Optional[Dict[str, Table]] = None) -> str:
    h = hashlib.sha1()
    h.update(url.encode())
    h.update(adql.encode())
    for name in sorted((uploads or {})):
        h.update(name.encode())
        h.update(_table_digest(uploads[name]).encode())
    return h.hexdigest()


def _fits_safe(table: Table) -> Table:
    """Return a copy whose columns FITS can actually store.

    TAP services return variable-length strings (``ph_qual``, flags) as object
    columns, which astropy writes as the invalid ``P3A()`` format.  Fixed-width
    bytes are enough for the short flag columns we fetch.
    """
    out = Table()
    for name in table.colnames:
        col = table[name]
        if isinstance(col, np.ma.MaskedArray):
            if col.dtype.kind == "f":
                col = col.filled(np.nan)
            elif col.dtype.kind in "iu":
                col = col.filled(0)
            else:
                col = col.filled("")
        arr = np.asarray(col)
        if arr.dtype.kind == "U":
            arr = np.char.encode(arr, "utf-8")
        elif arr.dtype == object:
            strings = [str(v) for v in arr]
            width = max(1, max((len(s) for s in strings), default=1))
            arr = np.asarray(strings, dtype=f"S{width}")
        out[name] = arr
    return out


@dataclass
class TAPClient:
    """A thin, cached wrapper around :mod:`pyvo`.

    Parameters
    ----------
    url
        TAP endpoint.
    cache_dir
        Where to keep the FITS cache.  ``None`` disables caching.
    maxrec
        Row limit handed to the service (``None`` lets the service decide).
    """

    url: str
    cache_dir: Path | None = TAP_CACHE_DIR
    maxrec: int | None = None
    retries: int = 3
    retry_wait: float = 5.0

    # ------------------------------------------------------------------
    def service(self):
        import pyvo

        return pyvo.dal.TAPService(self.url)

    # ------------------------------------------------------------------
    def query(
        self,
        adql: str,
        uploads: Optional[Dict[str, Table]] = None,
        *,
        maxrec: int | None = None,
        use_cache: bool = True,
        force: bool = False,
        async_fallback: bool = True,
    ) -> Table:
        """Run ``adql`` and return an :class:`astropy.table.Table`."""
        cache_path: Path | None = None
        if use_cache and self.cache_dir is not None:
            digest = query_digest(self.url, adql, uploads)
            cache_path = Path(self.cache_dir) / f"{digest}.fits"
            if cache_path.exists() and not force:
                log.info("TAP cache hit %s", cache_path.name)
                return Table.read(cache_path, format="fits")

        last_error: Exception | None = None
        for attempt in range(1, self.retries + 1):
            try:
                table = self._run_sync(adql, uploads, maxrec)
                break
            except Exception as exc:  # noqa: BLE001 - the TAP stack raises many types
                last_error = exc
                log.warning("TAP sync attempt %d/%d failed: %s", attempt, self.retries, exc)
                if attempt < self.retries:
                    time.sleep(self.retry_wait * attempt)
        else:
            if not async_fallback:
                raise RuntimeError(f"TAP query failed: {last_error}") from last_error
            log.warning("Falling back to TAP async mode")
            table = self._run_async(adql, uploads, maxrec)

        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            _fits_safe(table).write(cache_path, format="fits", overwrite=True)
            log.info("TAP query cached at %s", cache_path.name)
        return table

    # ------------------------------------------------------------------
    def _run_sync(self, adql: str, uploads, maxrec) -> Table:
        result = self.service().run_sync(
            adql,
            uploads=uploads,
            maxrec=maxrec if maxrec is not None else self.maxrec,
        )
        return result.to_table()

    def _run_async(self, adql: str, uploads, maxrec) -> Table:
        # pyvo polls the job status with a 10 s read timeout, which NOIRLab's
        # Data Lab (large and busy) routinely exceeds; the very first status
        # request then raises ReadTimeout and the query never runs.
        from pyvo.dal import tap as pyvo_tap

        pyvo_tap.DEFAULT_JOB_POLL_TIMEOUT = max(
            pyvo_tap.DEFAULT_JOB_POLL_TIMEOUT, 120.0
        )

        job = self.service().submit_job(
            adql,
            uploads=uploads,
            maxrec=maxrec if maxrec is not None else self.maxrec,
        )
        job.run()
        job.wait(phases=["COMPLETED", "ERROR", "ABORT"], timeout=3600)
        if job.phase != "COMPLETED":
            detail = getattr(job, "error", None) or getattr(job, "message", "")
            raise RuntimeError(f"TAP async job ended in phase {job.phase}: {detail}")
        return job.fetch_result().to_table()


# ---------------------------------------------------------------------------
# Upload helpers
# ---------------------------------------------------------------------------
def position_upload(
    star_index: np.ndarray,
    ra: np.ndarray,
    dec: np.ndarray,
    radius_deg: float,
) -> Table:
    """Build the standard TAP upload table used by positional crossmatches.

    The server joins it with ``CONTAINS(POINT(...), CIRCLE(p.ra, p.dec, p.radius))``
    and echoes ``p.sid`` back, so the association needs no second crossmatch.
    """
    return Table(
        {
            "sid": np.asarray(star_index, dtype=np.int64),
            "ra": np.asarray(ra, dtype=float),
            "dec": np.asarray(dec, dtype=float),
            "radius": np.full(len(star_index), float(radius_deg)),
        }
    )
