"""Fetch the per-band quality flags for stars already matched against a survey.

Why a separate pass: ``prepare`` selects only the columns its ``SurveySpec``
declares, so the SDSS blocks on disk carry magnitudes, mode, class and ``clean``
but not ``flags``.  Re-running the whole crossmatch just to add a column would
re-download twenty million catalogue rows.  This asks the service again for the
same positions, in blocks, and keeps only what was missing.

The column is ``flags``, **per band** (five words per object in
``sdssdr16.main``), not ``photo_flags``, which is a single object-level word.
Per-band is what the stripes need: in a ``g-r`` (x) versus ``r-i`` (y) diagram a
horizontal stripe implicates ``g``, a vertical one ``i``, and the diagonal
one ``r``.

The ids travel as an uploaded table joined geometrically by the service -- never
as a list in the query text -- and every block is written as soon as it arrives,
so a restart costs one block.

    .venv/bin/python scripts/sdss_flags.py --table data/training_xp232k/sdss/sdss.h5 \\
        --out data/interim/sdss_flags/xp232k
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
log = logging.getLogger("sdss_flags")

#: The columns this pass adds.  ``flags`` is array-valued (one word per band).
EXTRA = ("mode", "class", "clean", "flags")


def _chunks(n: int, size: int):
    for start in range(0, n, size):
        yield start, min(start + size, n)


def fetch_block(client, spec, positions, radius_arcsec: float):
    """One upload-join: the catalogue rows within ``radius`` of these positions."""
    from astropy.table import Table

    from ssm.prepare import positional_adql
    from ssm.surveys import sdss

    upload = Table(
        {
            "sid": np.asarray(positions["sid"], dtype=np.int64),
            "ra": np.asarray(positions["ra"], dtype=float),
            "dec": np.asarray(positions["dec"], dtype=float),
            "radius": np.full(len(positions["sid"]), radius_arcsec / 3600.0),
        }
    )
    # Ask only for what we are missing: the bands and the per-band flags.
    wanted = dataclasses.replace(
        spec,
        bands=(),                     # no photometry: it is already on disk
        extra_columns=EXTRA,
        where="",
    )
    adql = positional_adql(wanted, upload="priors")
    return client.query(adql, uploads={"priors": upload}, maxrec=2_000_000)


def nearest_per_sid(rows, spec, positions) -> dict:
    """The nearest acceptable row for every ``sid`` (same rule as ``prepare``).

    ``prepare`` keeps the closest match within the search radius, so the same
    choice is reproduced here rather than taking whichever row the service
    happened to return first: with the photometry already on disk, a mismatch in
    this step would attach one object's flags to another's magnitudes.
    """
    import numpy as np

    from ssm.surveys import sdss

    sid = np.asarray(rows["sid"], dtype=np.int64)
    if not len(sid):
        return {"sid": np.zeros(0, np.int64), "flags": np.zeros((0, 5), np.int64),
                "clean": np.zeros(0, np.int16), "mode": np.zeros(0, np.int16),
                "class": np.zeros(0, np.int16)}

    keep = sdss.cuts(rows, spec)
    ra = np.radians(np.asarray(rows["ra"], float))
    dec = np.radians(np.asarray(rows["dec"], float))
    # Separation from the star each row was returned for.
    pos = {int(s): (np.radians(r), np.radians(d))
           for s, r, d in zip(positions["sid"], positions["ra"], positions["dec"])}
    star_ra = np.array([pos[int(s)][0] for s in sid])
    star_dec = np.array([pos[int(s)][1] for s in sid])
    cos_sep = (np.sin(star_dec) * np.sin(dec)
               + np.cos(star_dec) * np.cos(dec) * np.cos(ra - star_ra))
    sep = np.arccos(np.clip(cos_sep, -1.0, 1.0))

    out = {"sid": [], "flags": [], "clean": [], "mode": [], "class": []}
    for star in np.unique(sid[keep]):
        sel = np.flatnonzero(keep & (sid == star))
        best = sel[np.argmin(sep[sel])]
        out["sid"].append(int(star))
        out["flags"].append(np.asarray(rows["flags"][best], dtype=np.int64))
        out["clean"].append(int(rows["clean"][best]))
        out["mode"].append(int(rows["mode"][best]))
        out["class"].append(int(rows["class"][best]))
    return {
        "sid": np.asarray(out["sid"], dtype=np.int64),
        "flags": np.vstack(out["flags"]),
        "clean": np.asarray(out["clean"], dtype=np.int16),
        "mode": np.asarray(out["mode"], dtype=np.int16),
        "class": np.asarray(out["class"], dtype=np.int16),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--table", default="data/training_xp232k/sdss/sdss.h5",
                        help="prepared survey table whose positions to ask about")
    parser.add_argument("--out", default="data/interim/sdss_flags/xp232k")
    parser.add_argument("--chunk", type=int, default=20000)
    parser.add_argument("--radius", type=float, default=1.0, help="arcsec")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--hours", type=float, default=48.0)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%H:%M:%S")

    import h5py

    from ssm.tap import TAPClient
    from ssm.surveys import sdss

    spec = sdss.SPEC
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    with h5py.File(args.table, "r") as handle:
        sid = np.asarray(handle["star_index"][:], dtype=np.int64)
        ra = np.asarray(handle["ra"][:], dtype=float)
        dec = np.asarray(handle["dec"][:], dtype=float)
    if args.limit:
        sid, ra, dec = sid[: args.limit], ra[: args.limit], dec[: args.limit]
    log.info("%d positions to ask about -> %s", len(sid), out_dir)

    client = TAPClient(spec.tap_url)
    deadline = time.time() + 3600.0 * args.hours
    for index, (start, stop) in enumerate(_chunks(len(sid), args.chunk)):
        path = out_dir / f"flags_{index:05d}.h5"
        if path.exists():
            continue
        if time.time() > deadline:
            log.info("time limit reached at chunk %d", index)
            break
        positions = {"sid": sid[start:stop], "ra": ra[start:stop], "dec": dec[start:stop]}
        for attempt in range(1, 6):
            try:
                rows = fetch_block(client, spec, positions, args.radius)
                break
            except Exception as exc:  # noqa: BLE001 - the service is flaky
                log.warning("chunk %d attempt %d failed: %s", index, attempt, exc)
                time.sleep(min(300.0, 20.0 * attempt))
        else:
            log.error("chunk %d gave up", index)
            continue
        block = nearest_per_sid(rows, spec, positions)
        with h5py.File(path, "w") as handle:
            for key, value in block.items():
                handle.create_dataset(key, data=value, compression="gzip")
            handle.attrs["chunk"] = index
            handle.attrs["rows_in"] = int(stop - start)
        log.info("chunk %d: %d/%d stars flagged (rows returned %d)",
                 index, len(block["sid"]), stop - start, len(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
