"""Tiny HDF5 helpers.

The project stores everything as hierarchical HDF5: nested dicts become groups
and arrays become datasets.  This is deliberately minimal -- ``astropy``'s HDF5
writer needs ``pytables`` and is slow for the volumes we handle here.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Mapping

import h5py
import numpy as np


def _write(group: h5py.Group, data: Mapping[str, Any]) -> None:
    for key, value in data.items():
        if isinstance(value, Mapping):
            _write(group.create_group(str(key)), value)
        elif isinstance(value, str):
            group.create_dataset(key, data=value)
        elif isinstance(value, (list, tuple)) and value and isinstance(value[0], str):
            arr = np.asarray(value, dtype=object)
            group.create_dataset(
                key, data=arr, dtype=h5py.special_dtype(vlen=str)
            )
        else:
            arr = np.asarray(value)
            if arr.dtype.kind == "U":
                arr = arr.astype("S")
            if arr.dtype == object:
                arr = np.asarray(value, dtype=h5py.special_dtype(vlen=str))
            group.create_dataset(key, data=arr)


def write_h5(path: Path, data: Mapping[str, Any], attrs: Mapping[str, Any] | None = None) -> None:
    """Write ``data`` (possibly nested dicts) to ``path``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        _write(f, data)
        for key, value in (attrs or {}).items():
            f.attrs[key] = value


def _read(group: h5py.Group) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, item in group.items():
        if isinstance(item, h5py.Group):
            out[key] = _read(item)
        else:
            value = item[()]
            if isinstance(value, bytes):
                value = value.decode()
            elif isinstance(value, np.ndarray) and value.dtype.kind == "S":
                value = np.char.decode(value)
            elif isinstance(value, np.ndarray) and value.dtype == object:
                value = np.asarray(
                    [v.decode() if isinstance(v, bytes) else v for v in value]
                )
            out[key] = value
    return out


def read_h5(path: Path) -> Dict[str, Any]:
    with h5py.File(path, "r") as f:
        data = _read(f)
        data["__attrs__"] = {k: f.attrs[k] for k in f.attrs}
    return data


def decode(arr: np.ndarray) -> np.ndarray:
    """Decode a fixed-width byte array of strings into ``str``."""
    if isinstance(arr, np.ndarray) and arr.dtype.kind == "S":
        return np.char.decode(arr)
    if isinstance(arr, np.ndarray) and arr.dtype == object:
        return np.asarray(
            [v.decode() if isinstance(v, bytes) else v for v in arr]
        )
    return arr
