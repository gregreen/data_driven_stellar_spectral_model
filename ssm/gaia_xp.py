"""Gaia BP/RP spectra through the AIP Data Delivery Service.

Workflow (Gaia@AIP "Download data" guide)
-----------------------------------------
1. **TAP job.**  Run an ADQL query returning a ``source_id`` column for the
   stars you want on ``https://gaia.aip.de/tap``, with the token in the session
   header.  At most 1000 source ids per request.
2. **Delivery job.**  ``POST https://gaia.aip.de/uws/data-delivery`` with
   ``job_id=<TAP job id>`` and ``table_name=xp_continuous_mean_spectrum``.  The
   answer is a UWS job URL, driven with :class:`pyvo.dal.AsyncTAPJob`; when it
   finishes, ``fetch_result()`` returns the spectra.
3. **Store.**  One HDF5 table per release at ``data/raw/gaia_xp/<release>.h5``.

What the archive returns
------------------------
``xp_continuous_mean_spectrum`` is the **continuous representation** of the two
spectra: per band, 55 coefficients with their 1-sigma errors and the
coefficient correlation matrix, plus the bookkeeping (relevant bases, reduced
chi-squared, flags).  Keeping the coefficients is the right choice for the
model, because the forward projection ``c = P f_lambda`` is then a direct
comparison in the space where the archive quotes its uncertainties.

Authentication
--------------
An API token from ``https://gaia.aip.de`` is required.  Keep it **outside the
repository**; the lookup order is

1. the ``--token PATH`` argument,
2. ``$AIP_TOKEN``,
3. ``~/.config/ssm/aip_token``  (recommended, ``chmod 600``),
4. ``data/secrets/aip_token``   (git-ignored as a safety net).

Around a data release the service is busy: gateway timeouts (502/504) and rate
limits (429) are normal, so every step is retried with a backoff.
"""

from __future__ import annotations

import html
import io
import logging
import os
import hashlib
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np

from . import io as ssm_io
from .config import PROJECT_ROOT, RAW_DIR

log = logging.getLogger(__name__)

#: Gaia@AIP services.
TAP_URL = "https://gaia.aip.de/tap"
UWS_URL = "https://gaia.aip.de/uws/data-delivery"

#: The DDS accepts at most 1000 source ids per request.
MAX_ROWS = 1000

#: Data product requested from the delivery service.
DELIVERY_TABLE = "xp_continuous_mean_spectrum"

#: Environment variable that may hold the token.
TOKEN_ENV = "AIP_TOKEN"

#: Where to look for the token, in order.
TOKEN_CANDIDATES = (
    Path("~/.config/ssm/aip_token").expanduser(),
    PROJECT_ROOT / "data" / "secrets" / "aip_token",
)

DEFAULT_RELEASE = "gaiadr4"

#: The two data sources this module knows how to talk to.
SOURCE_AIP = "aip"
SOURCE_ARCHIVE = "archive"

#: The Gaia Archive retrieval type that carries the mean XP spectra.
ARCHIVE_RETRIEVAL = "MEAN_SPECTRUM_XP"
#: One file for all requested sources, arrays preserved (not one file per star).
ARCHIVE_STRUCTURE = "DATAMODEL_GAIA"
#: Release label used by the archive's data server.
ARCHIVE_RELEASE = "Gaia DR4"

#: Credentials for the Gaia Archive: two lines, username then password.
CREDENTIALS_ENV = "GAIA_CRED"
CREDENTIALS_CANDIDATES = (
    Path("~/.config/ssm/gaia_cred").expanduser(),
    PROJECT_ROOT / "data" / "secrets" / "gaia_cred",
)

#: Table mapping Gaia DR4 source ids to their DR3 counterparts.
NEIGHBOURHOOD_TABLE = "gaiadr4.dr3_neighbourhood"

#: UWS phases that end a job.
_TERMINAL_PHASES = ("COMPLETED", "ERROR", "ABORT", "ABORTED", "SKIPPED", "UNKNOWN")
#: UWS phases before a job has started executing.
_ACTIVE_PHASES = ("PENDING", "QUEUED", "HELD", "SUSPENDED", "EXECUTING")


def _job_age_minutes(created: str) -> Optional[float]:
    """Minutes since a UWS ``creationTime`` (ISO-8601); ``None`` if unparsable."""
    text = (created or "").strip()
    if not text:
        return None
    try:
        stamp = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=timezone.utc)
    return (datetime.now(timezone.utc) - stamp).total_seconds() / 60.0

#: ``<uws:jobref id=...><uws:phase>...</uws:phase>...<uws:creationTime>...``
_JOBREF_RE = re.compile(
    r'<uws:jobref id="([0-9a-zA-Z-]+)".*?<uws:phase>(\w+)</uws:phase>'
    r".*?<uws:creationTime>([^<]*)</uws:creationTime>",
    re.S,
)
#: The ADQL text a job was submitted with.
_QUERY_PARAM_RE = re.compile(r'<uws:parameter id="query">(.*?)</uws:parameter>', re.S)
#: The jobId of a submission reply.
_JOB_ID_RE = re.compile(r"<uws:jobId>([0-9a-zA-Z-]+)</uws:jobId>")


def _job_id_from_response(response) -> Optional[str]:
    """Job id from a UWS ``POST`` reply: the ``Location`` redirect or the XML."""
    location = response.headers.get("Location") or ""
    match = _JOB_ID_RE.search(response.text or "")
    if match:
        return match.group(1)
    tail = location.rstrip("/").rsplit("/", 1)[-1] if location else ""
    return tail or None


def _error_summary(job_document: str) -> str:
    """The ``errorSummary`` text of a UWS job document, for messages."""
    match = re.search(r"<uws:errorSummary.*?</uws:errorSummary>", job_document, re.S)
    return html.unescape(re.sub(r"<[^>]+>", " ", match.group(0))).strip() if match else ""


# ---------------------------------------------------------------------------
# Gaia Archive credentials (username and password, two lines)
# ---------------------------------------------------------------------------
def credentials_path(path: Optional[Path] = None) -> Optional[Path]:
    """First credential file that exists: ``path``, ``$GAIA_CRED``, candidates."""
    if path is not None:
        return Path(path).expanduser()
    env = os.environ.get(CREDENTIALS_ENV)
    if env:
        return Path(env).expanduser()
    for candidate in CREDENTIALS_CANDIDATES:
        if candidate.exists():
            return candidate
    return None


def _require_credentials(path: Optional[Path] = None) -> Path:
    """The credential file, checked for two non-empty lines.  Never logged."""
    found = credentials_path(path)
    if found is None or not found.exists():
        raise RuntimeError(
            "no Gaia Archive credentials found.  Create an account at "
            "https://gea.esac.esa.int/ and store two lines, username then "
            "password, outside the repository:\n"
            "  mkdir -p ~/.config/ssm\n"
            "  printf '%s\\n%s\\n' 'USERNAME' 'PASSWORD' > ~/.config/ssm/gaia_cred\n"
            "  chmod 600 ~/.config/ssm/gaia_cred\n"
            f"or set ${CREDENTIALS_ENV}.  Looked in: "
            + ", ".join(str(p) for p in CREDENTIALS_CANDIDATES)
        )
    lines = [line for line in found.read_text().splitlines() if line.strip()]
    if len(lines) < 2:
        raise RuntimeError(
            f"{found} must hold two lines (username, then password); found {len(lines)}"
        )
    # Never log or return the contents.
    return found


# ---------------------------------------------------------------------------
# Token handling
# ---------------------------------------------------------------------------
def token_path(path: Optional[Path] = None) -> Optional[Path]:
    """First token file that exists, or ``None``."""
    if path is not None:
        return Path(path).expanduser()
    for candidate in TOKEN_CANDIDATES:
        if candidate.exists():
            return candidate
    return None


def load_token(path: Optional[Path] = None) -> str:
    """Token from ``path``, then ``$AIP_TOKEN``, then the candidate files."""
    if path is not None:
        text = Path(path).expanduser().read_text().strip()
        if not text:
            raise RuntimeError(f"token file {path} is empty")
        return text

    env = os.environ.get(TOKEN_ENV)
    if env:
        return env.strip()

    found = token_path()
    if found is None:
        raise RuntimeError(
            "no Gaia API token found.  Create one at https://gaia.aip.de and "
            "store it outside the repository:\n"
            "  mkdir -p ~/.config/ssm\n"
            "  printf '%s' 'YOUR_TOKEN' > ~/.config/ssm/aip_token\n"
            "  chmod 600 ~/.config/ssm/aip_token\n"
            f"or set ${TOKEN_ENV}.  Looked in: "
            + ", ".join(str(p) for p in TOKEN_CANDIDATES)
        )
    return found.read_text().strip()


# ---------------------------------------------------------------------------
# The client
# ---------------------------------------------------------------------------
@dataclass
class GaiaDDS:
    """Minimal client for the AIP Data Delivery Service.

    ``submit`` posts an ADQL query and gets a job link back; ``wait`` polls
    that link until the payload is ready and returns it.
    """

    token: str
    release: str = DEFAULT_RELEASE
    #: Short tag used when naming kept delivery files.
    name: str = "aip"
    #: Data product requested from the delivery service.
    table_name: str = DELIVERY_TABLE
    #: ADQL table queried for the source ids (must expose ``source_id``).
    source_table: str = "{release}.gaia_source"
    #: Name the uploaded id table is given in the query (``TAP_UPLOAD.<name>``).
    upload_table: str = "ids"
    #: Name of the multipart field that carries the uploaded VOTable.
    upload_field: str = "upload_ids"
    tap_url: str = TAP_URL
    uws_url: str = UWS_URL
    #: The archive answers 429/502/504 routinely around a data release.  These
    #: govern the retry of a *single request* (``wait * attempt`` seconds of
    #: backoff); they never resubmit a job that may already be running.
    attempts: int = 8
    wait: float = 15.0
    #: Per-request read timeout, and the pause between phase polls.
    poll_timeout: float = 120.0
    poll_interval: float = 10.0
    #: How long to wait for a job to reach a terminal phase.
    max_wait: float = 3600.0
    #: Extra parameters for the delivery POST (file format, structure, ...).
    delivery_parameters: Dict[str, str] = field(default_factory=dict)
    #: A job that has waited this long for a slot is treated as abandoned.  Each
    #: unfinished job holds one of the server's ten database connections, so a
    #: run killed mid-poll otherwise blocks every later submission.
    stale_minutes: float = 15.0
    #: The same, but for jobs that did start: those are doing real work, so only
    #: give up on them when they look hung rather than merely slow.
    hanging_minutes: float = 90.0
    #: Seconds between backlog sweeps inside :meth:`submit_query`.
    drain_interval: float = 120.0
    #: Finished jobs older than this are deleted from the server.  The account
    #: may hold only 20 GB of results, and every job that lingers keeps its
    #: delivery there, so freeing them is part of pulling data efficiently.
    keep_minutes: float = 30.0
    session: object = None
    _last_drain: float = 0.0

    def __post_init__(self):
        import requests

        self.source_table = self.source_table.format(release=self.release)
        if self.session is None:
            self.session = requests.Session()
        self.session.headers["Authorization"] = f"Token {self.token}"

    # -- one HTTP request, retried without side effects ----------------
    def _request(self, what: str, method: str, url: str, **kwargs):
        """Issue ``method url`` and retry 5xx/429/transport failures.

        Only a *single request* is retried here.  Resubmitting a job on a
        timeout is what used to leave a queue full of ``PENDING`` jobs that
        then exhausted the archive's connection pool, so job submission is
        handled separately (see :meth:`submit_query`).
        """
        import requests

        kwargs.setdefault("timeout", self.poll_timeout)
        last: str = ""
        for attempt in range(1, self.attempts + 1):
            try:
                response = self.session.request(method, url, **kwargs)
            except requests.RequestException as exc:
                last = f"{type(exc).__name__}: {exc}"
            else:
                if response.status_code < 500 and response.status_code != 429:
                    return response
                last = f"HTTP {response.status_code}"
            if attempt == self.attempts:
                break
            pause = self.wait * attempt
            log.warning("%s failed (%s); retrying in %.0f s", what, last, pause)
            time.sleep(pause)
        raise RuntimeError(f"{what} failed after {self.attempts} attempts: {last}")

    # -- UWS helpers ---------------------------------------------------
    def _tap_job_url(self, job_id: str) -> str:
        return f"{self.tap_url}/async/{job_id}"

    def job_phase(self, job_url: str) -> str:
        """The UWS phase of ``job_url`` (a tiny request, easy to retry)."""
        response = self._request("polling a job phase", "GET", f"{job_url}/phase")
        return response.text.strip().splitlines()[0].strip() if response.text.strip() else ""

    def wait_until_done(self, job_url: str, what: str) -> str:
        """Poll ``job_url`` until it reaches a terminal phase; return the phase."""
        deadline = time.monotonic() + self.max_wait
        announced = 0.0
        while True:
            phase = self.job_phase(job_url)
            if phase in _TERMINAL_PHASES:
                return phase
            if time.monotonic() > deadline:
                raise RuntimeError(
                    f"{what} at {job_url} was still {phase} after "
                    f"{self.max_wait:.0f} s"
                )
            if time.monotonic() - announced > 60.0:
                announced = time.monotonic()
                log.info("%s is %s; waiting", what, phase)
            time.sleep(self.poll_interval)

    def run_job(self, job_url: str, what: str) -> str:
        """``POST phase=RUN``, then wait; returns the terminal phase."""
        self._request("starting a job", "POST", f"{job_url}/phase", data={"PHASE": "RUN"})
        return self.wait_until_done(job_url, what)

    def abort_job(self, job_url: str) -> bool:
        """Best-effort abort of a job that is not needed any more."""
        try:
            response = self._request(
                "aborting a job", "POST", f"{job_url}/phase", data={"PHASE": "ABORT"}
            )
        except RuntimeError as exc:
            log.warning("could not abort %s: %s", job_url, exc)
            return False
        return response.status_code < 400

    def jobs(self) -> List[Dict[str, str]]:
        """``[{"id", "phase", "creation"}, ...]`` for our token, oldest first."""
        text = self._request("listing the TAP jobs", "GET", self.tap_url + "/async").text
        found = _JOBREF_RE.findall(text)
        return [{"id": jid, "phase": phase, "creation": created} for jid, phase, created in found]

    def cancel_pending(self) -> List[str]:
        """Abort every job of ours that has not finished; returns their ids.

        This is the blunt version, for when a run is known to be gone.  During a
        normal run :meth:`drain_stale_jobs` is the one that keeps the queue clear,
        because it only gives up on jobs that have waited long enough to be
        abandoned.
        """
        aborted = []
        for job in self.jobs():
            if job["phase"] in _TERMINAL_PHASES:
                continue
            if self.abort_job(self._tap_job_url(job["id"])):
                aborted.append(job["id"])
                log.info("aborted %s job %s", job["phase"], job["id"])
        return aborted

    def drain_stale_jobs(self) -> List[str]:
        """Abort our own jobs that have been waiting for a slot for too long.

        Every unfinished job holds one of the server's ten database connections.
        A run that dies while polling therefore leaves a backlog that makes every
        later submission answer 504, which is exactly what happened here: 168
        jobs sat ``PENDING`` and no new query could be submitted.  Sweeping the
        backlog before submitting means the submission that needs a connection is
        the one that frees it, and no external watchdog has to exist.

        Only jobs that have waited ``stale_minutes`` are touched, so the batch
        another worker submitted seconds ago is never a candidate, and one that
        is already executing gets the more generous ``hanging_minutes``.

        Finished jobs older than ``keep_minutes`` are deleted as well: the
        account may hold only 20 GB of results, and a delivery that has already
        been read is pure ballast.
        """
        aborted: List[str] = []
        try:
            jobs = self.jobs()
        except Exception as exc:  # noqa: BLE001 - the sweep must not block a submit
            log.warning("could not list the jobs to clear the backlog: %s", exc)
            return aborted
        for job in jobs:
            age = _job_age_minutes(job.get("creation", ""))
            if age is None:
                continue
            if job["phase"] in _TERMINAL_PHASES:
                # Only jobs that actually produced a result hold result space.
                # ABORTED jobs are deliberately kept: they are the record of what
                # went wrong, and are archived rather than swept away.
                if (
                    job["phase"] in ("COMPLETED", "ERROR")
                    and age >= self.keep_minutes
                    and self.destroy_job(job["id"])
                ):
                    aborted.append(job["id"])
                continue
            limit = (
                self.hanging_minutes
                if job["phase"] in ("EXECUTING", "RUNNING")
                else self.stale_minutes
            )
            if age < limit:
                continue
            if self.abort_job(self._tap_job_url(job["id"])):
                aborted.append(job["id"])
                log.info(
                    "aborted a %s job that had waited %.0f min", job["phase"], age
                )
        if aborted:
            log.info("freed %d job(s) from the backlog", len(aborted))
        return aborted

    def destroy_job(self, job_id: str) -> bool:
        """Delete a job from the server; returns whether it is gone.

        Aborting a job leaves it in the list forever, and a finished delivery
        keeps occupying the account's result space until it is removed.
        """
        try:
            response = self.session.delete(
                f"{self.tap_url}/async/{job_id}", timeout=self.poll_timeout
            )
        except Exception as exc:  # noqa: BLE001 - best effort, never fatal
            log.warning("could not delete job %s: %s", job_id, exc)
            return False
        return response.status_code < 400 or response.status_code == 404

    def _maybe_drain(self) -> None:
        """Run :meth:`drain_stale_jobs`, but not on every single submission."""
        now = time.monotonic()
        if now - self._last_drain < self.drain_interval:
            return
        self._last_drain = now
        self.drain_stale_jobs()

    def find_job(self, query: str, phases: Sequence[str] = ("COMPLETED",)) -> Optional[str]:
        """Id of our most recent job whose ADQL text is exactly ``query``.

        Only useful for self-contained queries: an upload join reads the same for
        every batch, so matching on its text says nothing about which stars it
        covered.
        """
        wanted = " ".join(query.split())
        for job in reversed(self.jobs()):
            if job["phase"] not in phases:
                continue
            detail = self._request(
                "reading a job description", "GET", self._tap_job_url(job["id"])
            ).text
            match = _QUERY_PARAM_RE.search(detail)
            if match and " ".join(html.unescape(match.group(1)).split()) == wanted:
                return job["id"]
        return None

    # -- step 1: the TAP job that lists the sources -------------------
    def adql(self, source_ids: Sequence[int]) -> str:
        """The query whose result tells the delivery service which stars to ship.

        The ids are **not** written into the query: uploading them as a table and
        joining is what the TAP upload mechanism is for, and an ``IN`` list of a
        thousand ids is a 20 KB string that the server has to parse for every
        job.  :meth:`upload` puts them in ``TAP_UPLOAD.ids``.
        """
        return (
            f"SELECT g.source_id FROM TAP_UPLOAD.{self.upload_table} AS u "
            f"JOIN {self.source_table} AS g ON g.source_id = u.source_id"
        )

    def upload(self, source_ids: Sequence[int]) -> Dict[str, object]:
        """Multipart fields that hand ``source_ids`` to the service as a table.

        Gaia@AIP advertises ``upload-inline`` but rejects ``data:`` URIs and has
        no ``/upload`` endpoint; the form it does accept is a multipart POST with
        ``UPLOAD=<name>,param=<field>`` naming a file part that carries the
        VOTable.  That was established by probing every documented variant.
        """
        from astropy.table import Table

        table = Table({"source_id": np.asarray(source_ids, dtype=np.int64)})
        buffer = io.BytesIO()
        table.write(buffer, format="votable")
        return {
            "data": {
                "UPLOAD": f"{self.upload_table},param:{self.upload_field}",
            },
            "files": {
                self.upload_field: (
                    "ids.vot",
                    buffer.getvalue(),
                    "application/x-votable+xml",
                )
            },
        }

    def submit_query(self, query: str, upload: Optional[Dict[str, object]] = None) -> str:
        """Submit ``query`` as a TAP job and return its id (``run`` not called).

        A gateway timeout on the POST does not mean the job was not created, so
        after a failed submission the job list is scanned for a matching job
        before the error is reported.

        ``upload`` carries the multipart fields from :meth:`upload`; without it
        the query is sent as an ordinary form POST.
        """
        self._maybe_drain()
        last: Optional[Exception] = None
        for attempt in range(1, self.attempts + 1):
            try:
                form = {
                    "REQUEST": "doQuery",
                    "LANG": "ADQL",
                    "FORMAT": "votable",
                    "QUERY": query,
                    **(upload or {}).get("data", {}),
                }
                files = (upload or {}).get("files")
                response = self._request(
                    "submitting a TAP job",
                    "POST",
                    self.tap_url + "/async",
                    data=form,
                    **({"files": files} if files else {}),
                    allow_redirects=False,
                )
                job_id = _job_id_from_response(response)
                if job_id:
                    return job_id
                last = RuntimeError(f"no job id in the submission reply: {response.text[:200]}")
            except RuntimeError as exc:
                last = exc
            existing = self.find_job(query, phases=_ACTIVE_PHASES + _TERMINAL_PHASES)
            if existing:
                log.info("adopting TAP job %s created by an earlier attempt", existing)
                return existing
            if attempt < self.attempts:
                log.warning("TAP submission failed (%s); retrying", last)
                time.sleep(self.wait * attempt)
        raise RuntimeError(f"could not submit the TAP job: {last}")

    def tap_query(self, source_ids: Sequence[int]) -> str:
        """Id of a finished TAP job listing ``source_ids``.

        The ids travel as an uploaded table joined against ``gaia_source``, not
        as an ``IN`` list in the query text, so the query is short and identical
        for every batch -- which is why no earlier job may be adopted here: a
        completed job with this text refers to a *different* batch of stars.
        """
        query = self.adql(source_ids)
        upload = self.upload(source_ids)
        job_id = self.submit_query(query, upload=upload)
        log.info("submitted TAP job %s for %d uploaded sources", job_id, len(source_ids))
        url = self._tap_job_url(job_id)
        phase = self.job_phase(url)
        if phase not in _TERMINAL_PHASES:
            phase = self.run_job(url, f"TAP job {job_id}")
        if phase != "COMPLETED":
            detail = self._request("reading the job", "GET", url).text
            raise RuntimeError(f"TAP job {job_id} ended {phase}: {_error_summary(detail)}")
        return job_id

    # -- step 2: the data-delivery job --------------------------------
    def delivery_job(self, tap_job_id: str) -> str:
        """Ask the DDS to package the TAP result; returns the delivery job URL."""
        response = self._request(
            "data-delivery request",
            "POST",
            self.uws_url,
            data={
                "job_id": str(tap_job_id),
                "table_name": self.table_name,
                **self.delivery_parameters,
            },
            allow_redirects=False,
        )
        url = response.headers.get("Location") or response.url
        if not url or "/uws/" not in url:
            raise RuntimeError(
                "the data-delivery service returned no job URL: " + response.text[:200]
            )
        phase = self.job_phase(url)
        if phase not in _TERMINAL_PHASES:
            phase = self.run_job(url, f"delivery job for {tap_job_id}")
        if phase != "COMPLETED":
            detail = self._request("reading the job", "GET", url).text
            raise RuntimeError(f"delivery job ended {phase}: {_error_summary(detail)}")
        return url

    def delivery_table(self, job_url: str):
        """The delivered VOTable as an ``astropy`` table."""
        from astropy.table import Table

        response = self._request("fetching the delivery result", "GET", f"{job_url}/results/result")
        return Table.read(io.BytesIO(response.content), format="votable")

    # -- both steps ---------------------------------------------------
    def fetch_block(self, source_ids: Sequence[int]):
        """``(table, tap_job_id)`` for one block of at most 1000 sources."""
        job_id = self.tap_query(source_ids)
        table = self.delivery_table(self.delivery_job(job_id))
        log.info(
            "delivered %d spectra with %d columns", len(table), len(table.colnames)
        )
        return table, job_id


# ---------------------------------------------------------------------------
# The Gaia Archive (authenticated TAP + DataLink retrieval)
# ---------------------------------------------------------------------------
@dataclass
class GaiaArchive:
    """Fetch XP spectra from the ESA Gaia Archive instead of the AIP DDS.

    Two steps, both over TAP with a logged-in session:

    1. :meth:`map_ids`: ``gaiadr4.dr3_neighbourhood`` turns the DR3 ``source_id``
       of the harmonized catalog into a DR4 ``source_id``.  The id is **not**
       stable between releases -- in the pilot sample one DR3 id has a DR4 row
       155 arcsec away with ``probable_match = False`` -- so the mapping decides,
       and ids without a probable match are dropped.
    2. :meth:`fetch_block`: the archive's DataLink service with
       ``retrieval_type='MEAN_SPECTRUM_XP'`` and
       ``data_structure='DATAMODEL_GAIA'``, which returns one table for all
       requested sources, with the same columns as the AIP product (51/55
       coefficients, their errors, packed correlations).

    The archive limits how much result space an account may hold, so any
    asynchronous job is deleted as soon as its rows have been read.
    ``launch_job`` is synchronous and stores nothing.
    """

    #: Short tag used when naming kept delivery files.
    name: str = "archive"

    credentials: Optional[Path] = None
    release: str = ARCHIVE_RELEASE
    retrieval_type: str = ARCHIVE_RETRIEVAL
    data_structure: str = ARCHIVE_STRUCTURE
    neighbourhood_table: str = NEIGHBOURHOOD_TABLE
    #: Sources per neighbourhood query; the id list goes into the ADQL text.
    map_block: int = 200
    attempts: int = 6
    wait: float = 20.0
    #: Present so ``download_xp`` records it the same way as the AIP client.
    table_name: str = ARCHIVE_RETRIEVAL
    #: Largest retrieval the gateway has not dropped yet.  A DataLink call is a
    #: single request in which the service synthesises one spectrum per source,
    #: so its duration grows with the number of ids until the gateway cuts the
    #: connection (~5 minutes).  Once one is dropped the client shrinks and
    #: splits rather than losing the batch, and keeps the smaller size.
    batch_cap: Optional[int] = None
    gaia: object = None
    logged_in: bool = False

    def __post_init__(self):
        if self.gaia is None:
            from astroquery.gaia import Gaia

            self.gaia = Gaia

    # -- plumbing ------------------------------------------------------
    def _retry(self, what: str, fn, attempts: Optional[int] = None):
        budget = self.attempts if attempts is None else attempts
        last: Optional[Exception] = None
        for attempt in range(1, budget + 1):
            try:
                return fn()
            except Exception as exc:  # noqa: BLE001 - the archive raises many types
                last = exc
                if attempt == budget:
                    break
                pause = self.wait * attempt
                log.warning("%s failed (%s); retrying in %.0f s", what, exc, pause)
                time.sleep(pause)
        raise RuntimeError(f"{what} failed after {budget} attempts: {last}")

    def login(self) -> None:
        """Log the TAP *and* the data-server sessions in; safe to call repeatedly.

        The two are separate sessions in ``astroquery``: ``TapPlus.login`` on the
        ``Gaia`` object authenticates TAP queries only, while ``load_data`` goes
        through ``Gaia``'s private data-server client.  Logging in just the first
        left every DataLink retrieval running as ``user='anonymous'`` -- which is
        throttled, and answers 500 (``Could not retrieve data from table
        dl_auxiliary_schema.join_tap_aux``) under moderate load.
        """
        if self.logged_in:
            return
        found = _require_credentials(self.credentials)
        self._retry("Gaia Archive login", lambda: self._login_both(found))
        self.logged_in = True
        log.info(
            "logged in to the Gaia Archive and its data server "
            "(anonymous retrievals are throttled)"
        )

    def _login_both(self, credentials: Path) -> None:
        """TAP first, then the data server with the same credentials."""
        from astroquery.utils.tap.core import TapPlus

        TapPlus.login(self.gaia, credentials_file=str(credentials))
        data_server = getattr(self.gaia, "_GaiaClass__gaiadata", None)
        if data_server is None:  # name mangled differently by another astroquery
            return
        TapPlus.login(
            data_server,
            user=getattr(self.gaia, "_TapPlus__user", None),
            password=getattr(self.gaia, "_TapPlus__pwd", None),
        )
        if not getattr(data_server, "_TapPlus__isLoggedIn", True):
            raise RuntimeError(
                "the Gaia data server did not accept the session; DataLink "
                "retrievals would run as anonymous and be throttled"
            )

    def tap(self, adql: str):
        """Run a synchronous query; free the result space if a job was created."""
        self.login()
        job = self._retry("TAP query", lambda: self.gaia.launch_job(adql))
        try:
            return job.get_results()
        finally:
            jobid = getattr(job, "jobid", None)
            if jobid:
                try:
                    self.gaia.remove_jobs([str(jobid)])
                except Exception as exc:  # noqa: BLE001 - quota hygiene only
                    log.warning("could not delete job %s: %s", jobid, exc)

    # -- step 1: DR3 -> DR4 --------------------------------------------
    def map_ids(self, dr3_ids: Sequence[int]) -> Dict[str, np.ndarray]:
        """DR4 ids for these DR3 ids, with the match quality.

        Returns ``{'dr3_source_id', 'source_id', 'angular_distance',
        'probable_match'}`` keeping, for each DR3 id, the probable match with the
        smallest separation -- or the nearest row when none is flagged probable.
        Rows follow the order of ``dr3_ids``; ids with no row are dropped.
        """
        wanted = [int(i) for i in dr3_ids]
        rows: List[Tuple[int, int, float, bool]] = []
        for begin in range(0, len(wanted), self.map_block):
            block = wanted[begin : begin + self.map_block]
            ids = ",".join(str(i) for i in block)
            table = self.tap(
                "SELECT source_id, dr3_source_id, angular_distance, probable_match "
                f"FROM {self.neighbourhood_table} WHERE dr3_source_id IN ({ids})"
            )
            for row in table:
                rows.append(
                    (
                        int(row["dr3_source_id"]),
                        int(row["source_id"]),
                        float(row["angular_distance"]),
                        bool(row["probable_match"]),
                    )
                )
            log.info(
                "mapped %d/%d DR3 ids",
                min(begin + len(block), len(wanted)),
                len(wanted),
            )

        best: Dict[int, Tuple[int, float, bool]] = {}
        for dr3, dr4, separation, probable in rows:
            current = best.get(dr3)
            key = (not probable, separation)  # prefer probable, then nearest
            if current is None or key < (not current[2], current[1]):
                best[dr3] = (dr4, separation, probable)

        columns: Dict[str, List] = {
            "dr3_source_id": [],
            "source_id": [],
            "angular_distance": [],
            "probable_match": [],
        }
        for dr3 in wanted:
            if dr3 not in best:
                continue
            dr4, separation, probable = best[dr3]
            columns["dr3_source_id"].append(dr3)
            columns["source_id"].append(dr4)
            columns["angular_distance"].append(separation)
            columns["probable_match"].append(probable)

        result = {key: np.asarray(value) for key, value in columns.items()}
        result["source_id"] = result["source_id"].astype(np.int64)
        dropped = len(wanted) - len(result["source_id"])
        if dropped:
            log.info("%d/%d DR3 ids have no DR4 counterpart", dropped, len(wanted))
        improbable = int((~result["probable_match"]).sum())
        if improbable:
            log.info("%d matches are not flagged probable", improbable)
        return result

    # -- step 2: the spectra -------------------------------------------
    def fetch_block(self, source_ids: Sequence[int]):
        """``(table, label)`` from the archive's DataLink service.

        The requested ids are split into ``batch_cap``-sized retrievals, and a
        retrieval the gateway drops is halved and retried, so asking for more
        than the service tolerates costs one slow failure rather than the whole
        batch.
        """
        from astropy.table import vstack

        self.login()
        ids = [int(i) for i in source_ids]
        cap = min(self.batch_cap or len(ids), len(ids))
        tables: List = []
        for start in range(0, len(ids), cap):
            tables.extend(self._retrieve(ids[start : start + cap]))

        if not tables:
            raise RuntimeError("the archive returned no table")
        table = tables[0] if len(tables) == 1 else vstack(tables)
        log.info("archive delivered %d spectra for %d ids", len(table), len(ids))
        return table, "archive"

    def _retrieve(self, ids: Sequence[int]) -> List:
        """One DataLink call, halved and retried when the gateway drops it."""
        try:
            return self._one_retrieval(ids)
        except Exception as exc:  # noqa: BLE001 - a dropped connection, a 5xx
            if len(ids) < 2:
                raise
            cap = max(1, len(ids) // 2)
            self.batch_cap = min(self.batch_cap or cap, cap)
            log.warning(
                "the archive dropped a retrieval of %d sources (%s); "
                "retrying as %d + %d and keeping the smaller size",
                len(ids),
                exc,
                cap,
                len(ids) - cap,
            )
            tables: List = []
            for piece in (ids[:cap], ids[cap:]):
                tables.extend(self._retrieve(piece))
            return tables

    def _one_retrieval(self, ids: Sequence[int]) -> List:
        """The DataLink request itself, with a short retry budget on purpose.

        Retrying a request that is simply too large only wastes the gateway's
        time, so this is tried twice; :meth:`_retrieve` does the splitting.
        """

        def fetch():
            bundle = self.gaia.load_data(
                ids=[int(i) for i in ids],
                retrieval_type=self.retrieval_type,
                data_structure=self.data_structure,
                data_release=self.release,
                verbose=False,
            )
            return [
                element.to_table() for group in bundle.values() for element in group
            ]

        return self._retry(
            f"archive retrieval for {len(ids)} sources", fetch, attempts=min(2, self.attempts)
        )

    # -- extras --------------------------------------------------------
    def parallaxes(self, source_ids: Sequence[int]):
        """``parallax`` and ``parallax_error`` for these DR4 ids."""
        ids = ",".join(str(int(i)) for i in source_ids)
        return self.tap(
            "SELECT source_id, parallax, parallax_error, parallax_over_error, "
            "ra, dec, phot_g_mean_mag FROM gaiadr4.gaia_source "
            f"WHERE source_id IN ({ids})"
        )


# ---------------------------------------------------------------------------
# Delivered table -> arrays
# ---------------------------------------------------------------------------
#: Column-name candidates, resolved by pattern so a rename between releases
#: shows up as a warning rather than a crash.
_COLUMNS = {
    "bp_coefficients": ("bp_coefficients", "bp_coefficient"),
    "bp_errors": ("bp_coefficient_errors", "bp_coefficient_error"),
    "bp_correlations": ("bp_coefficient_correlations", "bp_correlations"),
    "bp_n_bases": ("bp_n_relevant_bases", "bp_n_bases"),
    "rp_coefficients": ("rp_coefficients", "rp_coefficient"),
    "rp_errors": ("rp_coefficient_errors", "rp_coefficient_error"),
    "rp_correlations": ("rp_coefficient_correlations", "rp_correlations"),
    "rp_n_bases": ("rp_n_relevant_bases", "rp_n_bases"),
}

#: Scalar columns worth keeping for bookkeeping.
_SCALARS = (
    "solution_id",
    "bp_basis_function_id",
    "rp_basis_function_id",
    "bp_chi_squared",
    "rp_chi_squared",
    "bp_standard_deviation",
    "rp_standard_deviation",
    "bp_n_rejected_measurements",
    "rp_n_rejected_measurements",
    "bp_relative_shrinking",
    "rp_relative_shrinking",
    "spec_proc_flag",
)


def _to_array(column) -> np.ndarray:
    """Dense array from a column that may hold variable-length arrays.

    Gaia@AIP delivers the coefficient columns as VOTable *variable-length*
    arrays, which astropy reads as an object column of masked arrays; a plain
    ``np.asarray(column, dtype=float)`` fails on those.  Ragged rows are padded
    with NaN rather than dropped.
    """
    if getattr(column, "dtype", None) != object:
        return np.asarray(np.ma.filled(np.ma.asarray(column, dtype=float), np.nan))
    rows = [
        np.ma.filled(np.ma.asarray(value, dtype=float), np.nan).ravel() for value in column
    ]
    lengths = {len(row) for row in rows}
    if len(lengths) <= 1:
        return np.vstack(rows) if rows else np.empty((0, 0))
    width = max(lengths)
    out = np.full((len(rows), width), np.nan)
    for i, row in enumerate(rows):
        out[i, : len(row)] = row
    return out


def _scalar_array(column) -> np.ndarray:
    """A 1-D array without changing the column's dtype."""
    values = np.ma.filled(np.ma.asarray(column))
    return np.asarray(values)


def _pick(table, candidates) -> Optional[str]:
    """First column whose name matches a candidate, case-insensitively."""
    lowered = {name.lower(): name for name in table.colnames}
    for candidate in candidates:
        if candidate in lowered:
            return lowered[candidate]
    for candidate in candidates:
        for name in lowered:
            if candidate in name:
                return lowered[name]
    return None


def table_to_arrays(table) -> Dict[str, np.ndarray]:
    """Normalise the delivered table into the arrays this project stores.

    Coefficients and errors arrive as ``(n, 55)``; the correlations arrive flat
    and are squared up to ``(n, 55, 55)`` when the element count allows.
    """
    out: Dict[str, np.ndarray] = {}

    id_name = _pick(table, ("source_id", "sourceid"))
    if id_name is None:
        raise RuntimeError(
            "no source_id column in the delivered table: " + ", ".join(table.colnames)
        )
    out["source_id"] = np.asarray(table[id_name], dtype=np.int64)

    for key, candidates in _COLUMNS.items():
        name = _pick(table, candidates)
        if name is None:
            log.warning("column %s not found in the delivery", key)
            continue
        out[key] = _to_array(table[name])

    for kind in ("bp", "rp"):
        corr = out.get(f"{kind}_correlations")
        if corr is None:
            continue
        coefficients = out.get(f"{kind}_coefficients")
        side = (
            coefficients.shape[1]
            if coefficients is not None
            else int(round(np.sqrt(corr.shape[-1])))
        )
        out[f"{kind}_correlations"] = _unpack_correlations(corr, side)

    for extra in _SCALARS:
        name = _pick(table, (extra,))
        if name is not None:
            out[extra] = _scalar_array(table[name])
    return out


def _unpack_correlations(corr: np.ndarray, side: int) -> np.ndarray:
    """Square up the correlation column into ``(n, side, side)`` matrices.

    Gaia@AIP hands the correlation matrix over *packed*: the flat list is the
    row-major lower triangle below the (unit) diagonal, ``side*(side-1)/2``
    values per source.  A full ``side**2`` block is also accepted.  That reading
    was checked by requiring the reconstructed matrix to be positive definite;
    the upper-triangle reading is not.
    """
    if corr.ndim == 1:
        corr = corr[None, :]
    n, width = corr.shape
    if width == side * side:
        return corr.reshape(n, side, side)

    if width == side * (side - 1) // 2:
        rows, columns = np.tril_indices(side, -1)
        out = np.tile(np.eye(side), (n, 1, 1))
        out[:, rows, columns] = corr
        out[:, columns, rows] = corr
        return out

    if width == side * (side + 1) // 2:
        rows, columns = np.tril_indices(side)
        out = np.zeros((n, side, side))
        out[:, rows, columns] = corr
        out[:, columns, rows] = corr
        return out

    log.warning(
        "%d correlation values per source do not match a %dx%d matrix; keeping "
        "them flat (the covariance will then be diagonal)",
        width, side, side,
    )
    return corr


# ---------------------------------------------------------------------------
# Download driver
# ---------------------------------------------------------------------------
def _chunks(values: Sequence[int], size: int) -> List[Sequence[int]]:
    return [values[i : i + size] for i in range(0, len(values), size)]


def write_delivery(path: Path, table, compression: str = "gzip") -> Path:
    """Store a delivered table as HDF5, column for column.

    The service already sends binary (a VOTable with base64 float32 arrays), so
    re-serializing it as *text* VOTable inflated the kept copies by ~5x -- 62 KB
    per spectrum where the wire had 13.  Two things are done differently here:

    * array columns keep the shape and width the service used.  ``astropy``'s own
      HDF5 writer refuses these object columns outright, and ``table_to_arrays``
      squares the packed correlations into an ``n x n`` float64 matrix, doubles
      the delivered bytes and turns 1275 numbers into 2601;
    * ``compression`` (gzip, shuffled) is cheap and the correlations compress well.

    Columns whose rows are arrays of differing length cannot share one dataset;
    those are padded and accompanied by an ``<name>.lengths`` dataset.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as handle:
        handle.attrs["n_rows"] = len(table)
        handle.attrs["columns"] = np.asarray(list(table.colnames), dtype="S")
        for name in table.colnames:
            values, masked = _column_values(table[name])
            if masked is not None:
                _dataset(handle, f"{name}.masked", masked, compression)
            if values.ndim == 1 and values.dtype == object:
                rows = [np.asarray(v) for v in values]
                lengths = np.array([r.size for r in rows], dtype="i4")
                if rows and (lengths == lengths[0]).all():
                    stacked = np.stack([r.reshape(-1) for r in rows])
                    _dataset(handle, name, stacked, compression)
                else:  # ragged: pad with NaN and keep the true lengths
                    width = int(lengths.max()) if lengths.size else 0
                    dtype = np.result_type(*[r.dtype for r in rows]) if rows else "f4"
                    padded = np.full((len(rows), width), np.nan, dtype=dtype)
                    for i, row in enumerate(rows):
                        padded[i, : row.size] = row.reshape(-1)
                    _dataset(handle, name, padded, compression)
                    _dataset(handle, f"{name}.lengths", lengths, compression)
            else:
                _dataset(handle, name, values, compression)
    return path


def _column_values(column) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """A column as a plain array, plus the mask that had to be filled in.

    Integer columns cannot hold NaN, so masked entries take the column's own
    ``fill_value`` and the mask is kept beside them.
    """
    values = column
    mask = getattr(values, "mask", None)
    if mask is not None and np.any(mask):
        fill = getattr(values, "fill_value", 0)
        return np.asarray(values.filled(fill)), np.asarray(mask, dtype=bool)
    return np.asarray(values), None


def _dataset(handle, name: str, array: np.ndarray, compression: str | None):
    array = np.asarray(array)
    if array.dtype.kind == "U":
        array = array.astype("S")
    elif array.dtype == object:
        array = array.astype(h5py.special_dtype(vlen=str))
    elif array.dtype == np.float64 and np.array_equal(
        array.astype("f4"), array, equal_nan=True
    ):
        # the service sends float32; the VOTable reader widens array columns to
        # float64.  Narrow back when nothing is lost -- it halves the file.
        array = array.astype("f4")
    kwargs = {"compression": compression, "shuffle": True} if compression else {}
    if array.ndim == 0:
        kwargs.pop("compression", None)
        kwargs.pop("shuffle", None)
    return handle.create_dataset(name, data=array, **kwargs)


def _block_source_ids(path: Path) -> np.ndarray:
    """The source ids held by one cached block, read as cheaply as possible."""
    sidecar = path.with_name(path.stem + ".ids.npy")
    if sidecar.exists():
        return np.load(sidecar)
    try:
        import h5py

        with h5py.File(path, "r") as handle:
            if "source_id" in handle:
                return np.asarray(handle["source_id"][:], dtype=np.int64)
    except Exception:  # noqa: BLE001 - a damaged cache is simply not a cache
        log.warning("could not read the source ids of %s", path)
    return np.zeros(0, dtype=np.int64)


def _subset(piece: Dict[str, np.ndarray], mask: np.ndarray) -> Dict[str, np.ndarray]:
    """Rows of a piece selected by a boolean mask (ignoring scalar columns)."""
    out = {}
    for key, value in piece.items():
        if getattr(value, "shape", ()) and value.shape[0] == len(mask):
            out[key] = value[mask]
        else:
            out[key] = value
    return out


def _read_piece(path: Path) -> Optional[Dict[str, np.ndarray]]:
    """A stored XP file as a plain dict, or ``None`` when it is absent."""
    path = Path(path)
    if not path.exists():
        return None
    piece = ssm_io.read_h5(path)
    piece.pop("__attrs__", None)
    return piece


def cached_pieces(
    cache_dir: Path, wanted: Sequence[int]
) -> List[Dict[str, np.ndarray]]:
    """Cached blocks that hold at least one of ``wanted``, trimmed to those rows.

    This is what makes a re-run incremental: spectra downloaded by an earlier,
    differently-blocked run are reused instead of requested again.
    """
    wanted_set = set(int(i) for i in wanted)
    pieces: List[Dict[str, np.ndarray]] = []
    if not cache_dir.exists() or not wanted_set:
        return pieces
    for path in sorted(cache_dir.glob("block_*.h5")):
        ids = _block_source_ids(path)
        if not ids.size or not wanted_set.intersection(ids.tolist()):
            continue
        piece = _read_piece(path)
        if piece is None or "source_id" not in piece:
            continue
        mask = np.isin(np.asarray(piece["source_id"]), list(wanted_set))
        pieces.append(_subset(piece, mask))
    return pieces


def stored_source_ids(path: Path, column: str = "source_id") -> np.ndarray:
    """Ids already written to an XP file (empty when it does not exist).

    ``column`` selects which id space to read: ``source_id`` is the DR4 id, while
    ``dr3_source_id`` lets an archive run compare against the DR3 ids it was
    asked for.
    """
    piece = _read_piece(path)
    if piece is None or column not in piece:
        return np.zeros(0, dtype=np.int64)
    return np.asarray(piece[column], dtype=np.int64)


def download_xp(
    source_ids: Sequence[int],
    *,
    release: str = DEFAULT_RELEASE,
    out: Optional[Path] = None,
    token: Optional[str] = None,
    max_rows: int = MAX_ROWS,
    force: bool = False,
    keep_raw: bool = True,
    cancel_pending: bool = False,
    source: str = SOURCE_AIP,
    credentials: Optional[Path] = None,
    map_ids: bool = False,
    plan: Optional[str] = None,
    client_factory=None,
    client: object = None,
) -> Path:
    """Download the XP continuous-mean-spectrum product for ``source_ids``.

    ``source`` picks the service: ``'aip'`` (the data delivery service, needs an
    API token) or ``'archive'`` (the ESA Gaia Archive, needs an account; see
    :class:`GaiaArchive`).  With the archive, ``map_ids`` runs the DR3 -> DR4
    translation first and the output carries ``dr3_source_id`` alongside the DR4
    ``source_id``.

    **The download is incremental.**  ``out`` and the per-block caches next to it
    are one store: whatever is already there is kept, and only the requested
    sources that are absent are requested from the service.  So running this
    again after an interruption, or asking for a larger sample later, fetches
    just the gap -- and asking for a set that is already complete does nothing at
    all.  ``force`` throws that away and re-downloads everything.

    ``token`` is the token itself; when it is ``None`` :func:`load_token` runs.
    Blocks are cut at ``max_rows``.  A block that fails is logged and skipped, so
    one busy moment does not throw away the rest; every successful block is
    cached in ``<out>_blocks/block_XXXX_<hash>.h5`` (with a ``.ids.npy`` sidecar
    so the next inventory is a directory scan).
    """
    out = Path(out) if out is not None else RAW_DIR / "gaia_xp" / f"{release}.h5"

    ids = np.asarray(sorted({int(i) for i in source_ids}), dtype=np.int64)
    if client is None:
        if source == SOURCE_ARCHIVE:
            client = GaiaArchive(credentials=credentials, release=ARCHIVE_RELEASE)
        else:
            # ``token`` is the token *value*; see ``load_token`` for the lookup.
            client = GaiaDDS(token or load_token(), release=release)

    # ------------------------------------------------------------------
    # What do we already have?  The output file and the block caches are one
    # store: between them they hold every spectrum ever downloaded for this
    # sample, whatever blocking was used at the time.
    # ------------------------------------------------------------------
    existing = None if force else _read_piece(out)
    cache_dir = out.parent / f"{out.stem}_blocks"
    known = set() if existing is None else set(np.asarray(existing["source_id"]).tolist())
    # With the archive the request is in DR3 ids, so the gap must be measured in
    # that space; the numeric id is often the same in both releases, but not
    # always, and confusing the two is exactly the bug this guards against.
    known_dr3 = (
        set(stored_source_ids(out, column="dr3_source_id").tolist()) if map_ids else set()
    )
    log.info("%d spectra already in %s", len(known), out.name)

    wanted = set(int(i) for i in ids) - (known_dr3 if map_ids else known)
    log.info("%d of the requested sources are not on disk yet", len(wanted))

    mapping: Optional[Dict[str, np.ndarray]] = None
    map_path = out.parent / f"{out.stem}_map.npz"
    if map_ids:
        # The DR3 -> DR4 translation is a long series of TAP queries, so it is
        # cached next to the output and reused whenever it covers what we need.
        stored: Dict[str, np.ndarray] = {}
        if map_path.exists() and not force:
            with np.load(map_path) as cached_map:
                stored = {k: cached_map[k] for k in cached_map.files if k != "fingerprint"}
        covered = bool(stored) and np.isin(
            np.asarray(sorted(wanted)), np.asarray(stored["dr3_source_id"])
        ).all()
        if covered:
            mapping = stored
            log.info("reused the DR3 -> DR4 mapping from %s", map_path)
        else:
            fresh = client.map_ids(np.asarray(sorted(wanted), dtype=np.int64))
            if stored:
                # Keep the union, so the cache only ever grows.
                known_dr3 = set(np.asarray(stored["dr3_source_id"]).tolist())
                keep = ~np.isin(np.asarray(fresh["dr3_source_id"]), list(known_dr3))
                fresh = {
                    key: np.concatenate([np.asarray(stored[key]), np.asarray(fresh[key])[keep]])
                    for key in ("dr3_source_id", "source_id", "angular_distance", "probable_match")
                }
            mapping = fresh
            map_path.parent.mkdir(parents=True, exist_ok=True)
            fingerprint = hashlib.sha1(
                ",".join(str(int(i)) for i in ids).encode()
            ).hexdigest()[:12]
            np.savez(map_path, fingerprint=np.array(fingerprint), **mapping)
        if not len(mapping["source_id"]):
            raise RuntimeError("no DR4 counterparts were found for these DR3 ids")
        ids = np.asarray(sorted({int(i) for i in mapping["source_id"]}), dtype=np.int64)
        wanted = set(int(i) for i in ids) - known
        log.info("%d DR3 ids -> %d DR4 ids, %d still to fetch",
                 len(mapping["dr3_source_id"]), len(ids), len(wanted))

    if cancel_pending and hasattr(client, "cancel_pending"):
        aborted = client.cancel_pending()
        log.info("aborted %d unfinished job(s)", len(aborted))

    # Blocks from earlier runs count as data too.
    pieces: List[Dict[str, np.ndarray]] = []
    if existing is not None:
        pieces.append(existing)

    # Optional: fill the cache from several providers at once.  The recovery step
    # below then finds those batches like any other cached block, so what is left
    # for this process to fetch sequentially is only what every provider failed
    # to deliver.
    if plan and wanted:
        from .xp_dispatch import prefetch_parallel

        prefetch_parallel(
            sorted(wanted),
            plan=plan,
            cache_dir=cache_dir,
            release=release,
            credentials=credentials,
            map_path=map_path if map_ids else None,
            client_factory=client_factory,
        )

    if wanted and not force:
        reused = cached_pieces(cache_dir, sorted(wanted))
        if reused:
            recovered = set(
                np.concatenate([np.asarray(p["source_id"]) for p in reused]).tolist()
            ) & wanted
            log.info("recovered %d spectra from cached blocks", len(recovered))
            pieces.extend(reused)
            wanted -= recovered

    # ------------------------------------------------------------------
    # Fetch what is genuinely missing.
    # ------------------------------------------------------------------
    to_fetch = np.asarray(sorted(wanted), dtype=np.int64)
    blocks = _chunks(to_fetch, max_rows) if len(to_fetch) else []
    for i, block in enumerate(blocks):
        digest = hashlib.sha1(",".join(str(int(s)) for s in block).encode()).hexdigest()[:8]
        cached = cache_dir / f"block_{i:04d}_{digest}.h5"
        if cached.exists() and not force:
            piece = _read_piece(cached)
            if piece is not None:
                log.info("%s block %d/%d reused from %s", release, i + 1, len(blocks), cached)
                pieces.append(piece)
                continue

        log.info(
            "%s block %d/%d (%d sources)", release, i + 1, len(blocks), len(block)
        )
        try:
            table, tap_job_id = client.fetch_block(block)
        except Exception as exc:  # noqa: BLE001 - keep the other blocks
            log.error("block %d failed: %s", i + 1, exc)
            continue
        if keep_raw:
            raw_dir = RAW_DIR / "gaia_xp" / release
            raw_dir.mkdir(parents=True, exist_ok=True)
            provider = getattr(client, "name", "") or type(client).__name__.lstrip(
                "_"
            ).lower()
            path = raw_dir / f"delivery_{provider}_{i:04d}_{digest}.h5"
            write_delivery(path, table)
            log.info("kept the delivered table at %s", path)
        try:
            piece = table_to_arrays(table)
        except Exception as exc:  # noqa: BLE001
            log.error("could not normalise block %d: %s", i + 1, exc)
            continue
        if mapping is not None and len(piece.get("source_id", [])):
            # Carry the DR3 id through, so downstream code can join on either.
            lookup = dict(zip(mapping["source_id"].tolist(), mapping["dr3_source_id"].tolist()))
            piece["dr3_source_id"] = np.asarray(
                [lookup.get(int(s), -1) for s in piece["source_id"]], dtype=np.int64
            )
        if piece.get("source_id") is not None and len(piece["source_id"]):
            cache_dir.mkdir(parents=True, exist_ok=True)
            ssm_io.write_h5(
                cached,
                piece,
                attrs={"release": release, "source": source, "job": str(tap_job_id)},
            )
            # A tiny sidecar makes the next run's inventory a directory scan
            # instead of reading many megabytes of coefficients.
            np.save(cached.with_name(cached.stem + ".ids.npy"), piece["source_id"])
        pieces.append(piece)

    if not pieces:
        raise RuntimeError(
            f"no Gaia XP spectra were delivered for {release}; see the log"
        )

    data = _stack(pieces)
    data = {k: v for k, v in data.items() if v is not None}

    ssm_io.write_h5(
        out,
        data,
        attrs={
            "release": release,
            "source": source,
            "table_name": client.table_name,
            "n_sources": int(len(data["source_id"])),
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
    )
    fetched = len(data["source_id"]) - len(known)
    log.info(
        "wrote %s: %d sources (%d new, %d were already there)",
        out, len(data["source_id"]), fetched, len(known),
    )
    return out


def _stack(pieces: List[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    keys = set(pieces[0])
    for piece in pieces[1:]:
        keys &= set(piece)
    out = {}
    for key in sorted(keys):
        out[key] = np.concatenate([np.atleast_1d(piece[key]) for piece in pieces])
    # Deterministic order, whatever order the blocks were delivered in.
    source_id = out.get("source_id")
    if source_id is not None and len(source_id):
        order = np.argsort(source_id)
        out = {
            key: (value[order] if getattr(value, "shape", (0,))[0] == len(order) else value)
            for key, value in out.items()
        }
    return out


#: Nominal wavelength coverage of the two XP bands (nm).  The continuous
#: representation is a set of basis coefficients, not samples, so this is only
#: used to lay out the model projection and to plot spectra.  The delivered
#: width is 51 coefficients for BP and 55 for RP in DR4; always read the width
#: off the data (``data[kind + "_coefficients"].shape[1]``).
XP_RANGE_NM = {"bp": (336.0, 1020.0), "rp": (630.0, 1050.0)}
XP_N_COEFFICIENTS = 55


def coefficient_wavelengths(kind: str, n: int = XP_N_COEFFICIENTS) -> np.ndarray:
    """Evenly spaced wavelengths across the band, for plotting and the
    placeholder projection matrix."""
    lo, hi = XP_RANGE_NM[kind]
    return np.linspace(lo, hi, n)


def coefficient_covariance(data: Dict[str, np.ndarray], kind: str, row: int):
    """Covariance of the coefficients from the stored errors and correlations.

    The archive quotes the 1-sigma error vector and the correlation matrix, so
    ``C = diag(sigma) corr diag(sigma)``.
    """
    errors = np.asarray(data[f"{kind}_errors"][row], dtype=float)
    corr = data.get(f"{kind}_correlations")
    if corr is None:
        return np.diag(errors**2)
    corr = np.asarray(corr[row], dtype=float)
    if corr.ndim == 1:  # kept flat
        side = len(errors)
        if corr.size == side * side:
            corr = corr.reshape(side, side)
        else:
            return np.diag(errors**2)
    return corr * np.outer(errors, errors)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_xp(path: Optional[Path] = None, release: str = DEFAULT_RELEASE) -> Dict[str, np.ndarray]:
    path = Path(path) if path is not None else RAW_DIR / "gaia_xp" / f"{release}.h5"
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist; run `ssm download-xp`")
    data = ssm_io.read_h5(path)
    data.pop("__attrs__", None)
    return data


# ---------------------------------------------------------------------------
# Sharded runs and merging
# ---------------------------------------------------------------------------
def merge_xp_files(paths: Sequence[Path], out: Path, *, force: bool = False) -> Path:
    """Concatenate several XP files (e.g. parallel shards) into one.

    Shards are downloaded independently so that several processes can work in
    parallel without sharing a session; the rows are sorted by ``source_id`` and
    duplicates are dropped, so a re-run of a shard cannot double-count a star.
    """
    out = Path(out)
    if out.exists() and not force:
        log.info("%s exists; use force to rebuild", out)
        return out

    pieces = []
    for path in paths:
        data = ssm_io.read_h5(Path(path))
        data.pop("__attrs__", None)
        if not len(data.get("source_id", [])):
            continue
        pieces.append(data)
    if not pieces:
        raise RuntimeError("no non-empty XP files to merge")

    data = _stack(pieces)
    order = np.argsort(data["source_id"], kind="stable")
    _, first = np.unique(data["source_id"][order], return_index=True)
    keep = order[np.sort(first)]
    n_rows = len(data["source_id"])
    data = {key: value[keep] if getattr(value, "shape", (0,))[0] == n_rows else value
            for key, value in data.items()}

    ssm_io.write_h5(
        out,
        data,
        attrs={
            "n_sources": int(len(data["source_id"])),
            "n_shards": len(pieces),
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
    )
    log.info("merged %d shards into %s (%d stars)", len(pieces), out, len(data["source_id"]))
    return out
