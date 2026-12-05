"""Resolve every harmonized-catalog DR3 id to its DR4 ``source_id``.

The catalog identifies stars by DR3 id; the XP products, and therefore
``star_id``, use DR4 ids, and the ids are not stable between releases.  The map
comes from ``gaiadr4.dr3_neighbourhood``.

Two hard rules shape this script:

* the ids are **never** written into the query text.  They are uploaded as a
  table and joined, because an ``IN`` list of thousands of ids is a query the
  server has to parse and plan for no reason;
* an uploaded table is **deleted in a ``finally`` block**.  Uploads count against
  the account's ESA storage quota, so a failed query must not leave one behind.
  The deletion is attempted on the resource URL the upload returns and then on
  the documented fallbacks, and the outcome is logged either way.

The result is a resumable ``dr3_to_dr4`` map: it is rewritten after every batch,
so a crash, an archive outage or a restart costs one batch.  ``-1`` records "no
probable DR4 counterpart", which is a real answer and keeps the star from being
queried for ever.

    setsid nohup .venv/bin/python scripts/map_dr3_to_dr4.py \\
        > /tmp/map_dr3_dr4.log 2>&1 < /dev/null &
"""

from __future__ import annotations

import argparse
import logging
import time
import uuid
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / "data" / "priors" / "harmonized_catalog.h5"
#: The harvest map is the same format; keeping one file means every consumer
#: (priors, prepare, gaia_xp) reads a single source of truth.
MAP_PATH = ROOT / "data" / "raw" / "gaia_xp" / "dr3_to_dr4.npz"

log = logging.getLogger("map_dr3_to_dr4")

DEAD_ACTIONS = ("DROP", "DELETE", "REMOVE")


def load_map(path: Path = MAP_PATH) -> Dict[int, int]:
    if not path.exists():
        return {}
    with np.load(path) as stored:
        return dict(
            zip(stored["dr3_source_id"].tolist(), stored["source_id"].tolist())
        )


def save_map(mapping: Dict[int, int], path: Path = MAP_PATH) -> None:
    keys = np.fromiter(mapping.keys(), dtype=np.int64, count=len(mapping))
    values = np.fromiter(mapping.values(), dtype=np.int64, count=len(mapping))
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, dr3_source_id=keys, source_id=values)
    tmp.replace(path)


class InlineQuery:
    """Run a TAP query whose id set travels as an **inline** uploaded table.

    Gaia's archive advertises only ``upload-inline`` (no ``upload-post``), and its
    persistent upload store is currently broken -- ``upload_table`` reports
    success while the database logs ``UploadDBException``, so the join then fails
    with "Unknown table TAP_UPLOAD.<name>".  The form it does accept is the same
    one Gaia@AIP accepts: a multipart POST whose ``UPLOAD`` parameter names the
    table and a ``param:`` field carrying the VOTable.

    Inline tables live only for the request, so there is nothing to delete and no
    storage quota can be consumed -- which is the property that matters here.
    Async is used because a 20 000-id join does not fit in a synchronous query.
    """

    ENDPOINT = "https://gea.esac.esa.int/tap-server/tap/async"
    FIELD = "upload_ids"
    TABLE = "ids"

    def __init__(self, session=None):
        import requests

        self.session = session or requests.Session()

    def run(self, ids: np.ndarray, query: str, poll: float = 6.0, timeout: float = 1800.0):
        """Submit, poll to completion, return the result VOTable text."""
        import io
        import time

        from astropy.table import Table

        buffer = io.BytesIO()
        Table({"source_id": np.asarray(ids, dtype=np.int64)}).write(buffer, format="votable")
        response = self.session.post(
            self.ENDPOINT,
            data={
                "REQUEST": "doQuery",
                "LANG": "ADQL",
                "FORMAT": "votable",
                "QUERY": query,
                "UPLOAD": f"{self.TABLE},param:{self.FIELD}",
            },
            files={self.FIELD: ("ids.vot", buffer.getvalue(), "application/x-votable+xml")},
            timeout=180,
            allow_redirects=False,
        )
        if response.status_code not in (200, 303):
            raise RuntimeError(
                f"submit failed: HTTP {response.status_code}: {' '.join(response.text.split())[:200]}"
            )
        location = response.headers.get("Location", "")
        job = location.rstrip("/").rsplit("/", 1)[-1]
        if not job:
            raise RuntimeError("no job location in the submit reply")

        deadline = time.time() + timeout
        while time.time() < deadline:
            phase = self.session.get(f"{location}/phase", timeout=60).text.strip()
            if phase == "COMPLETED":
                return self.session.get(f"{location}/results/result", timeout=300).text
            if phase in ("ERROR", "ABORTED", "UNKNOWN"):
                raise RuntimeError(f"job ended {phase}")
            time.sleep(poll)
        raise RuntimeError("job did not finish in time")



def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=20000, help="ids per upload")
    parser.add_argument("--catalog", type=Path, default=CATALOG)
    parser.add_argument("--map", type=Path, default=MAP_PATH)
    parser.add_argument("--limit", type=int, default=0, help="stop after this many stars")
    parser.add_argument("--hours", type=float, default=48.0)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )

    import h5py

    with h5py.File(args.catalog, "r") as handle:
        catalog = np.sort(np.asarray(handle["data"]["gdr3_source_id"][:], dtype=np.int64))
    mapping = load_map(args.map)
    log.info("%d catalog ids, %d already resolved", len(catalog), len(mapping))

    pending = np.asarray([i for i in catalog if int(i) not in mapping], dtype=np.int64)
    if args.limit:
        pending = pending[: args.limit]
    log.info("%d ids to resolve", len(pending))

    query = (
        "SELECT n.dr3_source_id, n.source_id, n.probable_match "
        "FROM TAP_UPLOAD.ids AS u "
        "JOIN gaiadr4.dr3_neighbourhood AS n ON n.dr3_source_id = u.source_id"
    )
    uploader = InlineQuery()
    deadline = time.time() + 3600.0 * args.hours

    for start in range(0, len(pending), args.batch):
        if time.time() > deadline:
            log.info("time limit reached")
            break
        chunk = pending[start : start + args.batch]
        found = 0
        for attempt in range(1, 7):
            try:
                import io as _io

                from astropy.table import Table as _Table

                text = uploader.run(chunk, query)
                rows = _Table.read(_io.BytesIO(text.encode()), format="votable")
                for row in rows:
                    dr3 = int(row["dr3_source_id"])
                    mapping[dr3] = int(row["source_id"]) if bool(row["probable_match"]) else -1
                for star in chunk.tolist():
                    mapping.setdefault(int(star), -1)
                found = len(chunk)
                break
            except Exception as exc:  # noqa: BLE001 - archive outage, retry the batch
                log.warning("batch at %d failed (%s): %s", start, type(exc).__name__, exc)
                time.sleep(min(600.0, 30.0 * 2 ** (attempt - 1)))
        if not found:
            log.error("giving up on the batch at %d after 6 attempts", start)
            continue
        save_map(mapping, args.map)
        done = start + len(chunk)
        log.info("%d/%d resolved (%d mapped, %d without a DR4 match)",
                 done, len(pending), sum(1 for v in mapping.values() if v > 0),
                 sum(1 for v in mapping.values() if v <= 0))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
