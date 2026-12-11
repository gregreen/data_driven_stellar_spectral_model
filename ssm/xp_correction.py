"""The Gaia XP input correction, and a usable inverse for it.

What the correction is
----------------------
GaiaXPy adds a bundled per-source correction to BP/RP coefficients before
delivering them, and the correction is chosen by a bin index that depends on the
**first coefficient itself**::

    c_corr = c_raw + corr[k],      k = bin(c_raw[0])

with ``k`` selected from a table of intervals of ``c_raw[0]``.  This is why
``c = P f`` is only linear in the *pre-correction* coefficients: the published
vector carries a bin-dependent additive constant.

Why the inverse needs a table of its own
----------------------------------------
Inverting that map means reading off ``k`` from ``c_corr[0]``, and the map is not
always one-to-one.  Writing ``d_k = corr[k][0]``, bin ``k`` images the raw
interval ``[l_k, h_k]`` onto ``[l_k + d_k, h_k + d_k]``.  Because ``d`` changes
between neighbouring bins, consecutive images either overlap (where ``d``
decreases) or leave a gap (where ``d`` increases).  Measured on the shipped
table: 10 overlaps and 32 gaps for BP, 11 and 32 for RP.

So this module builds the inverse explicitly as a partition of the *corrected*
axis, with breakpoints at every image endpoint:

===========================  =======================================
coverage of the interval     correction applied
===========================  =======================================
one forward bin              that bin's correction
two forward bins (overlap)   the mean of the two
nothing (gap)                the mean of the two bracketing bins
===========================  =======================================

The result is monotone by construction -- ``searchsorted`` is valid and there is
no ambiguity to resolve -- at the price of a bounded approximation in the
transition intervals, which occupy ~1.4e-4 of the corrected range (roughly 45
stars of 318,290 per band).  Their ``corr`` error is at most half the step
between neighbours: 0.134 for BP, 0.201 for RP, in coefficient units.

Nothing here is wired into the likelihood or the plots; it is a self-contained
tool with its own tests.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from .config import DATA_DIR

log = logging.getLogger(__name__)

#: Where the extracted table lives.  Written once, then read forever after.
CORRECTION_PATH = DATA_DIR / "gaia_xp" / "input_correction.npz"

#: Photometers the correction covers, in the order used everywhere here.
XP_KINDS = ("bp", "rp")


@dataclass(frozen=True)
class CorrectionTable:
    """The forward correction table and the inverse built from it."""

    kind: str
    raw_edges: np.ndarray     # (n_bin + 1,) bin boundaries on c_raw[0]
    corr: np.ndarray          # (n_bin, n_coeff) additive corrections
    breaks: np.ndarray        # (n_interval + 1,) boundaries on c_corr[0]
    applied: np.ndarray       # (n_interval, n_coeff) correction to subtract
    coverage: np.ndarray      # (n_interval,) how many forward bins cover it

    @property
    def n_coeff(self) -> int:
        return self.corr.shape[1]

    @property
    def n_interval(self) -> int:
        return int(self.applied.shape[0])

    def summary(self) -> dict:
        """Counts and error bounds, for logging and for the tests."""
        widths = np.diff(self.breaks)
        span = float(self.breaks[-1] - self.breaks[0])
        transition = self.coverage != 1
        steps = np.array([
            np.linalg.norm(self.corr[k + 1] - self.corr[k])
            for k in range(len(self.corr) - 1)
        ])
        return {
            "kind": self.kind,
            "n_bin": int(self.corr.shape[0]),
            "n_interval": self.n_interval,
            "n_overlap": int(np.sum(self.coverage == 2)),
            "n_gap": int(np.sum(self.coverage == 0)),
            "transition_measure": float(widths[transition].sum()),
            "transition_fraction": float(widths[transition].sum() / span),
            "max_step": float(steps.max()) if steps.size else 0.0,
            "max_c0_error": float(0.5 * steps.max()) if steps.size else 0.0,
        }


# ---------------------------------------------------------------------------
# Building the table from GaiaXPy
# ---------------------------------------------------------------------------
def _gaiaxpy_table():
    """``{kind: prepared corrections}`` straight from the installed GaiaXPy."""
    from gaiaxpy.input_reader import input_correction as ic

    return ic.prepare_corrections(ic.read_correction_file())


def _gaiaxpy_version() -> str:
    try:
        from gaiaxpy import __version__
    except Exception:  # pragma: no cover - only when GaiaXPy is absent
        return "unknown"
    return str(__version__)


def _build_arrays(kind: str, entry: dict) -> Tuple[np.ndarray, np.ndarray]:
    """``(raw_edges, corr)`` from one band's prepared GaiaXPy entry."""
    raw_edges = np.concatenate([entry["mag_min"], entry["mag_max"][-1:]]).astype(float)
    corr = np.asarray(entry["corr"], dtype=float)
    if corr.ndim != 2 or corr.shape[0] != raw_edges.size - 1:
        raise ValueError(
            f"{kind}: {corr.shape[0]} corrections for {raw_edges.size - 1} bins"
        )
    if not np.all(np.diff(raw_edges) > 0):
        raise ValueError(f"{kind}: the forward bin edges are not increasing")
    return raw_edges, corr


def _invert(raw_edges: np.ndarray, corr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build the inverse partition: ``(breaks, applied, coverage)``.

    Bin ``k`` images ``[l_k, h_k]`` onto ``[l_k + d_k, h_k + d_k]``.  The sorted
    union of those image endpoints partitions the corrected axis, and a short
    interval is covered by one, two or no forward bins.
    """
    n_bin, n_coeff = corr.shape
    d = corr[:, 0]
    low = raw_edges[:-1] + d
    high = raw_edges[1:] + d

    breaks = np.unique(np.concatenate([low, high]))
    centres = 0.5 * (breaks[:-1] + breaks[1:])

    inside = (low[:, None] <= centres[None, :]) & (centres[None, :] <= high[:, None])
    coverage = inside.sum(axis=0).astype(np.int64)

    applied = np.zeros((centres.size, n_coeff), dtype=float)
    covered = coverage > 0
    applied[covered] = (inside[:, covered].T @ corr) / coverage[covered, None]

    # A gap has no covering bin, so anchor it to the two it sits between.  Its
    # first component is then exactly halfway, which is the whole point.
    if np.any(~covered):
        below = np.searchsorted(high, centres[~covered], side="left") - 1
        below = np.clip(below, 0, n_bin - 2)
        applied[~covered] = 0.5 * (corr[below] + corr[below + 1])

    return breaks, applied, coverage


def build_table(path: Optional[Path] = None, *, force: bool = False) -> Path:
    """Extract the correction from GaiaXPy and write ``input_correction.npz``.

    Run once; :func:`load_correction` calls this automatically when the file is
    missing.  Nothing at runtime needs GaiaXPy.
    """
    path = Path(path) if path is not None else CORRECTION_PATH
    if path.exists() and not force:
        return path

    prepared = _gaiaxpy_table()
    payload = {
        "gaiaxpy_version": np.array(_gaiaxpy_version()),
        "created_utc": np.array(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())),
    }
    digest = hashlib.sha256()
    for kind in XP_KINDS:
        if kind not in prepared:
            raise KeyError(f"GaiaXPy has no correction entry for {kind!r}")
        raw_edges, corr = _build_arrays(kind, prepared[kind])
        breaks, applied, coverage = _invert(raw_edges, corr)
        for name, array in (
            ("raw_edges", raw_edges), ("corr", corr), ("breaks", breaks),
            ("applied", applied), ("coverage", coverage),
        ):
            payload[f"{kind}_{name}"] = array
            digest.update(np.ascontiguousarray(array, dtype="<f8").tobytes())
    payload["table_hash"] = np.array(digest.hexdigest())

    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **payload)
    log.info("wrote %s", path)
    return path


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
_CACHE: dict = {}


def load_correction(kind: str, path: Optional[Path] = None) -> CorrectionTable:
    """This band's table, read from the cache, generating it if absent."""
    source = Path(path) if path is not None else CORRECTION_PATH
    key = (kind, str(source))
    if key in _CACHE:
        return _CACHE[key]
    if kind not in XP_KINDS:
        raise KeyError(f"unknown photometer {kind!r}; expected one of {XP_KINDS}")

    if not source.exists():
        log.info("%s is missing; extracting it from GaiaXPy", source)
        build_table(source)

    with np.load(source) as data:
        table = CorrectionTable(
            kind=kind,
            raw_edges=np.asarray(data[f"{kind}_raw_edges"], dtype=float),
            corr=np.asarray(data[f"{kind}_corr"], dtype=float),
            breaks=np.asarray(data[f"{kind}_breaks"], dtype=float),
            applied=np.asarray(data[f"{kind}_applied"], dtype=float),
            coverage=np.asarray(data[f"{kind}_coverage"], dtype=np.int64),
        )
    if not np.all(np.diff(table.breaks) > 0):
        raise ValueError(f"{kind}: the inverse breakpoints are not strictly increasing")
    if table.applied.shape != (table.breaks.size - 1, table.corr.shape[1]):
        raise ValueError(f"{kind}: the inverse table has inconsistent shape")
    _CACHE[key] = table
    return table


# ---------------------------------------------------------------------------
# The vectorised operations
# ---------------------------------------------------------------------------
def bin_index(table: CorrectionTable, c0_corrected: np.ndarray) -> np.ndarray:
    """Interval index of a **published** first coefficient, clipped to the ends."""
    c0 = np.asarray(c0_corrected, dtype=float)
    if np.any(~np.isfinite(c0)):
        raise ValueError("the first coefficient must be finite to select a correction")
    index = np.searchsorted(table.breaks, c0, side="right") - 1
    return np.clip(index, 0, table.n_interval - 1)


def anti_correct(
    table: CorrectionTable, coefficients: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """``(raw, interval)`` from published coefficients, vectorised over leading axes.

    ``interval`` indexes the **inverse** partition, not the forward bins; the two
    have different lengths and are not interchangeable.  Use it with
    :func:`coverage_at` or to look up ``table.applied``.
    """
    coeffs = np.asarray(coefficients, dtype=float)
    if coeffs.shape[-1] != table.n_coeff:
        raise ValueError(
            f"{table.kind}: expected {table.n_coeff} coefficients, got {coeffs.shape[-1]}"
        )
    interval = bin_index(table, coeffs[..., 0])
    return coeffs - table.applied[interval], interval


def correct(table: CorrectionTable, raw: np.ndarray, bins: np.ndarray) -> np.ndarray:
    """Apply the forward correction for known **forward bin** indices.

    ``bins`` indexes ``table.corr``, not the inverse partition; passing an
    interval index from :func:`anti_correct` is a bug and raises.
    """
    raw = np.asarray(raw, dtype=float)
    bins = np.asarray(bins, dtype=np.int64)
    if bins.size and (bins.min() < 0 or bins.max() >= table.corr.shape[0]):
        raise ValueError(
            f"{table.kind}: bin indices must lie in [0, {table.corr.shape[0] - 1}]; "
            "these look like inverse interval indices"
        )
    return raw + table.corr[bins]


def raw_bin(table: CorrectionTable, coefficients: np.ndarray) -> np.ndarray:
    """Forward bin a **pre-correction** first coefficient falls in."""
    c0 = np.asarray(coefficients, dtype=float)
    index = np.searchsorted(table.raw_edges, c0, side="right") - 1
    return np.clip(index, 0, table.corr.shape[0] - 1)


def coverage_at(table: CorrectionTable, c0_corrected: np.ndarray) -> np.ndarray:
    """How many forward bins cover the interval each value falls in."""
    return table.coverage[bin_index(table, c0_corrected)]


def describe(path: Optional[Path] = None) -> None:
    """Print the summary of both bands."""
    for kind in XP_KINDS:
        summary = load_correction(kind, path).summary()
        print(
            f"{kind.upper()}: {summary['n_bin']} forward bins -> "
            f"{summary['n_interval']} inverse intervals "
            f"({summary['n_overlap']} overlaps, {summary['n_gap']} gaps); "
            f"transition fraction {summary['transition_fraction']:.2e}, "
            f"max |corr| error {summary['max_step'] / 2:.3f}"
        )
