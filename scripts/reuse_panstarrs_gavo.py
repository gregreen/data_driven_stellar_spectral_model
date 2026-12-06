"""Reuse the Pan-STARRS1 table already on disk instead of refetching it.

The prepared PS1 table in ``data/training_xp232k`` came from GAVO's
``gps1.main``, before the move to MAST, and carries no per-band quality
columns.  MAST's crossmatch endpoint is currently returning HTTP 500, so the new
sample cannot be fetched; this copies the existing photometry into the new
training directory and re-points ``star_index`` at the new priors file by
joining on ``source_id``.

The consequence is documented: PS1 enters this dataset with **no per-band
quality cuts** (the old row-level ``d_ps1``/``n_obsps1`` cut is already baked in
from when the table was made).

    .venv/bin/python scripts/reuse_panstarrs_gavo.py \\
        --old-table data/training_xp232k/panstarrs/panstarrs.h5 \\
        --old-priors data/priors/priors_xp232k.h5
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

log = logging.getLogger("reuse_panstarrs")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--old-table", default="data/training_xp232k/panstarrs/panstarrs.h5")
    parser.add_argument("--old-priors", default="data/priors/priors_xp232k.h5")
    parser.add_argument("--key", default="panstarrs")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%H:%M:%S")
    from ssm import io
    from ssm.config import PRIORS_PATH, survey_path
    from ssm.priors import load_priors

    out_path = Path(survey_path(args.key))
    if out_path.exists() and not args.force:
        log.info("%s exists; use --force to overwrite", out_path)
        return 0

    old = io.read_h5(Path(args.old_table))
    old.pop("__attrs__", None)
    old_priors = np.asarray(load_priors(Path(args.old_priors))["source_id"], dtype=np.int64)
    new_priors = np.asarray(load_priors(Path(PRIORS_PATH))["source_id"], dtype=np.int64)
    log.info("old priors %d stars, new priors %d stars", len(old_priors), len(new_priors))

    # old row -> DR3 source_id -> new priors index
    source_id = old_priors[np.asarray(old["star_index"], dtype=np.int64)]
    pos = np.clip(np.searchsorted(new_priors, source_id), 0, len(new_priors) - 1)
    keep = new_priors[pos] == source_id
    log.info("%d of %d rows survive into the new sample", int(keep.sum()), len(keep))
    if not keep.any():
        raise SystemExit("no overlap between the old PS1 table and the new priors")

    table = {name: np.asarray(value)[keep] for name, value in old.items()}
    table["star_index"] = pos[keep].astype(np.int64)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    io.write_h5(
        out_path,
        table,
        attrs={
            "source": "GAVO gps1.main (copied from an earlier preparation)",
            "reused_from": str(args.old_table),
            "quality_cuts": "row-level d_ps1/n_obsps1 only; no per-band flags",
            "note": "MAST PS1 DR2 crossmatch endpoint was unavailable",
        },
    )
    log.info("wrote %s (%d stars)", out_path, len(table["star_index"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
