"""Fold a supplementary XP file into the main one, keeping the DR3 ids.

The overnight AIP run lost its first two blocks to gateway timeouts, so the
missing stars are fetched separately.  That second file is requested by DR4 id and
therefore carries no ``dr3_source_id``; this script looks the DR3 ids up in the
cached mapping and then merges, so the final table joins on either id.

    python scripts/fold_xp.py --main data/raw/gaia_xp/xp_sample_16384.h5 \
                             --extra data/raw/gaia_xp/xp_sample_16384_missing.h5
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ssm import io as ssm_io
from ssm.gaia_xp import load_xp, merge_xp_files

MAP_PATH = Path("data/raw/gaia_xp/xp_sample_16384_map.npz")


def attach_dr3_ids(path: Path, map_path: Path) -> int:
    """Return the number of rows whose DR3 id had to be looked up."""
    with np.load(map_path) as mapping:
        lookup = dict(zip(mapping["source_id"].tolist(), mapping["dr3_source_id"].tolist()))
    data = ssm_io.read_h5(path)
    data.pop("__attrs__", None)
    if "dr3_source_id" in data:
        return 0
    data["dr3_source_id"] = np.asarray(
        [lookup.get(int(s), -1) for s in data["source_id"]], dtype=np.int64
    )
    ssm_io.write_h5(path, data, attrs={"dr3_mapped": True})
    return int((data["dr3_source_id"] == -1).sum())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--main", type=Path, required=True)
    parser.add_argument("--extra", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--map", type=Path, default=MAP_PATH)
    args = parser.parse_args()

    if not args.extra.exists():
        print(f"{args.extra} does not exist; nothing to fold in")
        return 1

    if args.map.exists():
        unmapped = attach_dr3_ids(args.extra, args.map)
        print(f"attached DR3 ids to {args.extra.name} ({unmapped} unmapped)")

    before = len(load_xp(args.main)["source_id"])
    extra = len(load_xp(args.extra)["source_id"])
    out = merge_xp_files([args.main, args.extra], args.out or args.main, force=True)
    after = len(load_xp(out)["source_id"])
    print(f"{before} + {extra} -> {after} stars in {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
