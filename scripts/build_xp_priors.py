"""Build priors for every star whose Gaia XP spectrum has been harvested.

The harvest stores spectra keyed by **Gaia DR4** ``source_id``, while the
harmonized catalog (and therefore every priors file) is keyed by **DR3** ids.
``data/raw/gaia_xp/dr3_to_dr4.npz`` is the bridge; this script inverts it to go
DR4 -> DR3, keeps the ids that exist in the harmonized catalog, and hands them to
``ssm.priors.build_priors``, which fetches positions, parallaxes and integrated
Gaia photometry from GAVO.

    .venv/bin/python scripts/build_xp_priors.py --out data/priors/priors_xp318k.h5
"""

from __future__ import annotations

import argparse
import glob
import logging
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BLOCKS = ROOT / "data" / "raw" / "gaia_xp" / "harvest_blocks"
MAP = ROOT / "data" / "raw" / "gaia_xp" / "dr3_to_dr4.npz"

log = logging.getLogger("build_xp_priors")


def harvested_dr3_ids() -> np.ndarray:
    """The DR3 ids of every star with a stored XP spectrum."""
    import h5py

    paths = sorted(glob.glob(str(BLOCKS / "*.h5")))
    if not paths:
        raise SystemExit(f"no harvest blocks in {BLOCKS}")
    stored = []
    for path in paths:
        with h5py.File(path, "r") as handle:
            stored.append(np.asarray(handle["source_id"][:], dtype=np.int64))
    dr4 = np.unique(np.concatenate(stored))
    log.info("%d blocks, %d distinct DR4 ids", len(paths), len(dr4))

    mapping = np.load(MAP)
    dr3 = np.asarray(mapping["dr3_source_id"], dtype=np.int64)
    mapped = np.asarray(mapping["source_id"], dtype=np.int64)
    # -1 marks "no DR4 counterpart"; those stars have no spectrum to keep.
    keep = mapped > 0
    order = np.argsort(mapped[keep])
    by_dr4, by_dr3 = mapped[keep][order], dr3[keep][order]

    pos = np.clip(np.searchsorted(by_dr4, dr4), 0, len(by_dr4) - 1)
    hit = by_dr4[pos] == dr4
    log.info("%d/%d DR4 ids are in the mapping", int(hit.sum()), len(dr4))
    return np.unique(by_dr3[pos[hit]])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/priors/priors_xp318k.h5")
    parser.add_argument("--block-size", type=int, default=2000)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--harmonized", default="data/priors/harmonized_catalog.h5")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    import h5py

    from ssm.priors import build_priors

    ids = harvested_dr3_ids()
    with h5py.File(ROOT / args.harmonized, "r") as handle:
        catalog = np.asarray(handle["data"]["gdr3_source_id"][:], dtype=np.int64)
    pos = np.clip(np.searchsorted(catalog, ids), 0, len(catalog) - 1)
    in_catalog = catalog[pos] == ids
    log.info("%d of %d harvested DR3 ids are in the harmonized catalog",
             int(in_catalog.sum()), len(ids))
    ids = ids[in_catalog]

    path = build_priors(
        block_size=args.block_size,
        force=args.force,
        out=ROOT / args.out,
        harmonized=ROOT / args.harmonized,
        source_ids=ids,
    )
    log.info("wrote %s", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
