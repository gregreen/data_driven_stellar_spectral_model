"""Re-index the prepared surveys onto a different sample of stars.

A prepared survey table stores magnitudes keyed by ``star_index``, a position in
the *priors* file it was downloaded against.  The catalog-wide run produced
photometry for all 10.6 million stars, so the 232k stars that now have XP spectra
are already covered -- but their positions in that 10.6-million-star sample are
not their positions in the XP sample, and ``build_observations`` would happily
attach one star's magnitudes to another's spectrum.

This rewrites each survey onto the XP sample's index space: same columns, same
values, ``star_index`` translated through the catalog ``source_id``.  Rows for
stars that are not in the target sample are dropped.

    python scripts/reindex_surveys.py --priors data/priors/priors_all.h5 \\
        --target data/priors/priors_xp232k.h5 --out data/training_xp232k

Nothing is downloaded and nothing is recomputed: it is a join on ids.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _ids(path: Path) -> np.ndarray:
    with h5py.File(path, "r") as handle:
        return np.asarray(handle["source_id"][:], dtype=np.int64)


def reindex(source: Path, out: Path, from_ids: np.ndarray, to_ids: np.ndarray) -> dict:
    """Rewrite one survey table onto ``to_ids``' index space."""
    out.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(source, "r") as src:
        star_index = np.asarray(src["star_index"][:], dtype=np.int64)
        row_ids = from_ids[star_index]
        wanted = np.clip(np.searchsorted(to_ids, row_ids), 0, len(to_ids) - 1)
        keep = to_ids[wanted] == row_ids

        with h5py.File(out, "w") as dst:
            for key, value in src.attrs.items():
                dst.attrs[key] = value
            for key in src.keys():
                data = np.asarray(src[key][:])
                if key == "star_index":
                    dst.create_dataset(key, data=wanted[keep])
                elif data.ndim and data.shape[0] == len(keep):
                    dst.create_dataset(key, data=data[keep])
                else:
                    dst.create_dataset(key, data=data)
            dst.attrs["reindexed_from"] = str(source)
            dst.attrs["n_matched"] = int(keep.sum())
            dst.attrs["n_sample"] = int(len(to_ids))
    return {"rows": int(keep.sum()), "of": int(len(star_index))}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--priors", default="data/priors/priors_all.h5",
                        help="the sample the surveys were prepared against")
    parser.add_argument("--target", default="data/priors/priors_xp232k.h5",
                        help="the sample to translate them onto")
    parser.add_argument("--from-dir", default="data/training_all")
    parser.add_argument("--out", default="data/training_xp232k")
    args = parser.parse_args()

    from_ids = _ids(Path(args.priors))
    to_ids = _ids(Path(args.target))
    print(f"from {len(from_ids):,} stars to {len(to_ids):,} stars")

    out_root = Path(args.out)
    for survey in sorted(Path(args.from_dir).glob("*/*.h5")):
        key = survey.parent.name
        result = reindex(survey, out_root / key / f"{key}.h5", from_ids, to_ids)
        print(f"  {key:10s} kept {result['rows']:>7,} of {result['of']:>9,} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
