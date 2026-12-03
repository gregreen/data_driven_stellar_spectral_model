"""Per-block storage that makes a long download resumable.

A survey run over the whole harmonized catalog is tens of thousands of TAP
queries.  Holding them all in memory and writing one file at the end means a crash
at query 20 000 loses the run, and a run that has to be restarted from scratch
twice never finishes.  Instead each block's result is written to its own small
HDF5 file as soon as it arrives, so

* "how far did we get" is answered by listing a directory,
* a restart skips every block whose file exists, and
* the expensive part (the network) is never repeated.

Blocks are deliberately kept at the *raw* stage -- whatever the query returned --
so the reduction (crossmatch, quality cuts, band calibration) can be changed and
re-run without touching the archive again.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

from . import io as ssm_io

log = logging.getLogger(__name__)

#: Name of the marker dataset written for a block that legitimately held no rows.
EMPTY = "block_empty"


class BlockStore:
    """One HDF5 file per block, keyed by block index."""

    def __init__(self, root: Path, key: str, width: int = 5):
        self.root = Path(root) / key / "blocks"
        self.key = key
        self.width = width

    # -- paths ---------------------------------------------------------
    def path(self, index: int) -> Path:
        return self.root / f"block_{index:0{self.width}d}.h5"

    def done(self, index: int) -> bool:
        return self.path(index).exists()

    def indices(self) -> List[int]:
        if not self.root.exists():
            return []
        found = []
        for path in self.root.glob("block_*.h5"):
            try:
                found.append(int(path.stem.split("_")[1]))
            except (IndexError, ValueError):
                continue
        return sorted(found)

    def count(self) -> int:
        return len(self.indices())

    # -- reading and writing -------------------------------------------
    def write(self, index: int, arrays: Dict[str, np.ndarray], **attrs) -> Path:
        """Store one block; an empty block is recorded too, so it is not retried."""
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.path(index)
        payload = dict(arrays) if arrays else {EMPTY: np.zeros(0, dtype=np.int8)}
        ssm_io.write_h5(
            path, payload, attrs={"block": index, "n_rows": _n_rows(payload), **attrs}
        )
        return path

    def read(self, index: int) -> Dict[str, np.ndarray]:
        data = ssm_io.read_h5(self.path(index))
        data.pop("__attrs__", None)
        return data

    def iter_blocks(self, indices: Optional[Sequence[int]] = None) -> Iterable[Dict[str, np.ndarray]]:
        for index in self.indices() if indices is None else sorted(indices):
            piece = self.read(index)
            if EMPTY in piece:
                continue
            yield piece

    def stack(self, indices: Optional[Sequence[int]] = None) -> Dict[str, np.ndarray]:
        """Concatenate the blocks, keeping only the columns they all share."""
        pieces = list(self.iter_blocks(indices))
        if not pieces:
            return {}
        keys = set(pieces[0])
        for piece in pieces[1:]:
            keys &= set(piece)
        out = {}
        for key in sorted(keys):
            arrays = [np.asarray(piece[key]) for piece in pieces]
            try:
                out[key] = np.concatenate(arrays)
            except ValueError:
                # A column with a varying dtype (a padded string, say) is kept as
                # an object array rather than dropping the whole run.
                out[key] = np.concatenate([a.astype(object) for a in arrays])
        return out

    def drop(self, indices: Iterable[int]) -> int:
        removed = 0
        for index in indices:
            try:
                self.path(index).unlink()
                removed += 1
            except FileNotFoundError:
                pass
        return removed


def _n_rows(payload: Dict[str, np.ndarray]) -> int:
    for value in payload.values():
        shape = getattr(value, "shape", ())
        if shape:
            return int(shape[0])
    return 0
