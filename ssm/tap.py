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
* **Authenticated, asynchronous.**  The Gaia Archive caps a *synchronous* query
  at 60 s of server execution -- 32 000 ids fit, 64 000 do not, however fast
  the client is -- and gives anonymous clients a lower priority still.  Logged
  in, larger requests run as UWS jobs, which have no such cap.  Both are wired
  in here so a survey never has to think about it: the archive is queried with
  the session cookie of the project's Gaia account (see
  :func:`gaia_session`), and anything above :data:`TAP_SYNC_MAX_ROWS` goes
  through an asynchronous job.

The default Gaia service is GAVO's ``gaia.dr3lite`` table, which is reliable
and carries positions, parallaxes and integrated G/BP/RP magnitudes.  The Gaia
Archive itself is down while DR4 is being released; :data:`GAIA_ARCHIVE` and
:data:`GAIA_MIRROR` are kept here so switching is a one-line change.
"""

from __future__ import annotations

import hashlib
import logging
import threading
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

#: Above this many uploaded rows a query must go asynchronous: the archive
#: aborts a synchronous query at 60 s of server execution, which is reached
#: somewhere between 32 000 (comfortably inside) and 64 000 ids (aborted).
#: The value is a margin below the measured cliff, not a promise about it.
TAP_SYNC_MAX_ROWS = 30_000

#: Host whose TAP service accepts the project's Gaia account login.
_GAIA_HOST = "gea.esac.esa.int"

#: Cached logged-in session for the Gaia Archive (module-level, one login).
_gaia_session: object = None
_gaia_login_lock = threading.Lock()


def gaia_session(url: str = GAIA_ARCHIVE):
    """A ``requests`` session logged in to the Gaia Archive, or ``None``.

    The archive answers faster for a logged-in user, and -- more importantly --
    only lets a logged-in one run a query that takes longer than 60 s of server
    time, which a block of 128 000 ids does.  Queries made anonymously are not
    an error, just slower and capped, so a missing credential file logs a
    warning instead of stopping the pipeline.

    The login itself goes through ``astroquery``, which is the implementation
    already proven by the XP downloader (:mod:`ssm.gaia_xp`): it knows that the
    archive's ``/login`` endpoint wants form-encoded credentials and that the
    reply carries the ``JSESSIONID`` cookie the TAP service then honours.
    Re-implementing that by hand returns HTTP 500.

    The credentials are read, used, and never logged or returned.
    """
    global _gaia_session
    if _gaia_session is not None:
        return _gaia_session
    if _GAIA_HOST not in url:
        return None

    # Parallel block workers each ask for a session; logging in more than once
    # is not merely wasteful, it can invalidate the cookie the other threads are
    # already using.
    with _gaia_login_lock:
        if _gaia_session is not None:
            return _gaia_session
        return _gaia_login()


def _gaia_login():
    """Log in once and cache the session (called under :data:`_gaia_login_lock`)."""
    global _gaia_session

    import requests

    from .gaia_xp import credentials_path

    found = credentials_path()
    if found is None:
        log.warning(
            "no Gaia Archive credentials: queries run anonymous, are capped at "
            "60 s of server execution, and blocks above %d ids will fail.  "
            "Store username and password, two lines, in ~/.config/ssm/gaia_cred",
            TAP_SYNC_MAX_ROWS,
        )
        return None

    from astroquery.gaia import Gaia

    Gaia.login(credentials_file=str(found))
    handler = Gaia._TapPlus__getconnhandler()
    raw = getattr(handler, "_TapConn__cookie", None) or ""
    name, _, value = raw.partition("=")
    if not name or not value:
        log.warning("Gaia login returned no session cookie; continuing anonymous")
        return None

    session = requests.Session()
    session.cookies.set(name, value, domain=_GAIA_HOST, path="/")
    _gaia_session = session
    log.info("logged in to the Gaia Archive (queries run authenticated)")
    return session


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
        """The TAP service, authenticated when credentials allow it.

        Logging in is not an optimisation we can skip: it is what removes the
        archive's 60 s ceiling on a synchronous query.  See
        :func:`gaia_session`.
        """
        import pyvo

        return pyvo.dal.TAPService(self.url, session=gaia_session(self.url))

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
        async_mode: bool | None = None,
    ) -> Table:
        """Run ``adql`` and return an :class:`astropy.table.Table`.

        ``async_mode`` is chosen from the size of the upload when not given:
        a block wider than :data:`TAP_SYNC_MAX_ROWS` is submitted as a UWS job,
        because a synchronous query over it is aborted by the server rather
        than slowed down.
        """
        cache_path: Path | None = None
        if use_cache and self.cache_dir is not None:
            digest = query_digest(self.url, adql, uploads)
            cache_path = Path(self.cache_dir) / f"{digest}.fits"
            if cache_path.exists() and not force:
                log.info("TAP cache hit %s", cache_path.name)
                return Table.read(cache_path, format="fits")

        if async_mode is None:
            rows = max((len(t) for t in (uploads or {}).values()), default=0)
            async_mode = rows > TAP_SYNC_MAX_ROWS

        if async_mode:
            table = self._run_async(adql, uploads, maxrec)
        else:
            last_error: Exception | None = None
            for attempt in range(1, self.retries + 1):
                try:
                    table = self._run_sync(adql, uploads, maxrec)
                    break
                except Exception as exc:  # noqa: BLE001 - TAP raises many types
                    last_error = exc
                    log.warning(
                        "TAP sync attempt %d/%d failed: %s", attempt, self.retries, exc
                    )
                    if attempt < self.retries:
                        time.sleep(self.retry_wait * attempt)
            else:
                if not async_fallback:
                    raise RuntimeError(
                        f"TAP query failed: {last_error}"
                    ) from last_error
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

    def _run_async(self, adql: str, uploads, maxrec, timeout: float = 3600.0) -> Table:
        # pyvo polls the job status with a 10 s read timeout, which NOIRLab's
        # Data Lab (large and busy) routinely exceeds; the very first status
        # request then raises ReadTimeout and the query never runs.
        from pyvo.dal import tap as pyvo_tap

        pyvo_tap.DEFAULT_JOB_POLL_TIMEOUT = max(
            pyvo_tap.DEFAULT_JOB_POLL_TIMEOUT, 120.0
        )

        service = self.service()
        job = service.submit_job(
            adql,
            uploads=uploads,
            maxrec=maxrec if maxrec is not None else self.maxrec,
        )
        try:
            job.run()
            table = self._await_job(job, timeout)
        finally:
            # Leftover phases count against the account's job quota, and a
            # finished job's result space is not needed once it is in memory.
            try:
                job.delete()
            except Exception as exc:  # noqa: BLE001 - quota hygiene only
                log.debug("could not delete TAP job %s: %s", job.job_id, exc)
        return table

    @staticmethod
    def _await_job(job, timeout: float) -> Table:
        """Poll a UWS job to completion and return its rows.

        pyvo's ``job.wait`` refuses to run unless the job is already in one of
        its *active* phases, and ``PENDING`` is not one of them -- so a job that
        has been submitted but not yet scheduled raises "Job is not active!"
        instead of waiting.  Polling the phase ourselves sidesteps the whole
        question.
        """
        deadline = time.monotonic() + timeout
        interval = 2.0
        phase = "UNKNOWN"
        while time.monotonic() < deadline:
            try:
                phase = job.phase
            except Exception as exc:  # noqa: BLE001 - transient status timeout
                log.debug("job status poll failed (%s); retrying", exc)
            if phase in ("COMPLETED", "ERROR", "ABORT", "ABORTED"):
                break
            time.sleep(interval)
            interval = min(interval * 1.2, 20.0)
        if phase != "COMPLETED":
            detail = getattr(job, "error", None) or getattr(job, "message", "")
            raise RuntimeError(f"TAP async job ended in phase {phase}: {detail}")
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
