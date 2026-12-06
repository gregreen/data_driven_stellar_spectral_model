"""Assemble the Gaia XP coefficients into the joint observation table.

Storage
-------
The archive publishes, for every source, the BP and RP coefficient vector, the
per-coefficient errors, and the **full correlation matrix** of the coefficients.
The correlation is a property of the *measurement*, not of the instrument: it
depends on the source's brightness, on how the sampling falls across the
dispersion, and on which basis functions were used.  Treating the coefficients
as independent -- keeping only the diagonal -- is therefore not a simplification,
it is a different and wrong model: the off-diagonal structure is large and it is
what decides how much a given spectral shape is actually constrained.

So the full covariance is kept, per star, as a **lower Cholesky factor**, packed
to its lower triangle:

    C_i = diag(sigma) rho_i diag(sigma),      C_i = L_i L_i^T,
    stored as the 51*52/2 = 1326 (BP) and 55*56/2 = 1540 (RP) entries of L_i.

That is 11.5 kB per star in float32 -- 3.6 GB for the 318 k sample, against 6.6
GB for the full matrices, and the whitening in the likelihood is then a
triangular solve rather than an explicit inverse.  A factor is stored rather
than the covariance itself because the whole point is to *use* it: solving with
``L`` is numerically stable where inverting ``C`` is not, and by construction no
downstream code can quietly fall back to the diagonal.

Layout in the observation file
------------------------------
``xp/`` holds one row per star that has XP, plus the mapping back to the sample:

    star_index  (n_xp,)        index into the observation table
    c_bp        (n_xp, 51)     coefficients
    chol_bp     (n_xp, 1326)   packed lower Cholesky of the covariance
    c_rp        (n_xp, 55)
    chol_rp     (n_xp, 1540)

:func:`load_xp` scatters these into dense ``(n_star, ...)`` arrays with a
``has_xp`` mask, which is what the batched likelihood gathers from.
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from .config import RAW_DIR
from .xp_projection import XP_N_COEFFICIENTS

log = logging.getLogger(__name__)

#: Instrument order used by ``GlobalParams.xp_zp`` and every array here.
XP_KINDS = ("bp", "rp")

#: Rows per batch when factorising.  A 51x51 batched Cholesky over the whole
#: sample at once would need 6.6 GB; batch at a few thousand stars instead.
CHUNK = 4096


def _factor_batch(cov: np.ndarray):
    """Lower Cholesky factors of ``(n, k, k)`` covariances.

    Returns ``(factors, ok)``.  A covariance that the archive delivers as
    indefinite is repaired by inflating its diagonal by the smallest amount that
    restores definiteness -- a few parts in 1e10, rising to at most 1e-4 -- which
    is *conservative*: it adds uncertainty, it never invents information.  If
    even that fails the row is reported not ``ok`` and the caller drops the
    star's XP rather than fabricate a factor for it.  Both counts are logged, so
    a change in the archive's product would be visible.
    """
    n, k, _ = cov.shape
    out = np.empty_like(cov)
    ok = np.ones(n, bool)
    try:
        out[:] = np.linalg.cholesky(cov)
        return out, ok
    except np.linalg.LinAlgError:
        pass

    repaired = 0
    diag = np.diagonal(cov, axis1=1, axis2=2)
    for tau in (1e-12, 1e-10, 1e-8, 1e-6, 1e-4):
        pending = np.flatnonzero(ok)
        if pending.size == 0:
            break
        boosted = cov[pending].copy()
        rows = np.arange(k)
        boosted[:, rows, rows] += tau * np.abs(diag[pending])
        try:
            out[pending] = np.linalg.cholesky(boosted)
            repaired += pending.size
            ok[:] = True
            break
        except np.linalg.LinAlgError:
            for i in pending:
                try:
                    boosted_one = cov[i].copy()
                    boosted_one[np.diag_indices(k)] += tau * np.abs(diag[i])
                    out[i] = np.linalg.cholesky(boosted_one)
                    repaired += 1
                except np.linalg.LinAlgError:
                    ok[i] = False
    log.info(
        "xp: %d of %d covariances needed up to 1e-4 of variance inflation; "
        "%d could not be factored at all",
        repaired, n, int((~ok).sum()),
    )
    return out, ok


def covariance(errors: np.ndarray, correlations: np.ndarray) -> np.ndarray:
    """``C = diag(sigma) rho diag(sigma)`` for a batch ``(n, k)``."""
    return correlations * errors[:, :, None] * errors[:, None, :]


def _pack_lower(factor: np.ndarray) -> np.ndarray:
    k = factor.shape[-1]
    rows, cols = np.tril_indices(k)
    return factor[:, rows, cols]


def pack_lower_indices(k: int):
    """The ``(row, col)`` indices that :func:`_pack_lower` keeps, in order."""
    return np.tril_indices(k)


def unpack_lower(packed: np.ndarray, k: int) -> np.ndarray:
    """Inverse of the packing: ``(n, 1326)`` -> ``(n, k, k)`` lower factors."""
    out = np.zeros((packed.shape[0], k, k), dtype=packed.dtype)
    rows, cols = np.tril_indices(k)
    out[:, rows, cols] = packed
    return out


# ---------------------------------------------------------------------------
# Reading the harvest blocks
# ---------------------------------------------------------------------------
def harvest_files(root: Optional[Path] = None) -> list[Path]:
    root = Path(root) if root is not None else RAW_DIR / "gaia_xp" / "harvest_blocks"
    return sorted(root.glob("*.h5"))


def read_harvest(paths) -> Dict[str, np.ndarray]:
    """Concatenate the harvest blocks into flat per-coefficient arrays."""
    import h5py

    ids, bp_c, bp_e, bp_r, rp_c, rp_e, rp_r = [], [], [], [], [], [], []
    for path in paths:
        with h5py.File(path, "r") as handle:
            if "source_id" not in handle:
                continue
            ids.append(np.asarray(handle["source_id"][:], np.int64))
            bp_c.append(np.asarray(handle["bp_coefficients"][:], np.float32))
            bp_e.append(np.asarray(handle["bp_errors"][:], np.float32))
            bp_r.append(np.asarray(handle["bp_correlations"][:], np.float32))
            rp_c.append(np.asarray(handle["rp_coefficients"][:], np.float32))
            rp_e.append(np.asarray(handle["rp_errors"][:], np.float32))
            rp_r.append(np.asarray(handle["rp_correlations"][:], np.float32))
    if not ids:
        raise RuntimeError("no harvest blocks with a source_id column were found")
    return {
        "source_id": np.concatenate(ids),
        "bp_coefficients": np.concatenate(bp_c),
        "bp_errors": np.concatenate(bp_e),
        "bp_correlations": np.concatenate(bp_r),
        "rp_coefficients": np.concatenate(rp_c),
        "rp_errors": np.concatenate(rp_e),
        "rp_correlations": np.concatenate(rp_r),
    }


def _fingerprint(paths, sample_ids: np.ndarray) -> str:
    h = hashlib.sha1()
    for path in paths:
        stat = Path(path).stat()
        h.update(f"{Path(path).name}:{stat.st_size}".encode())
    h.update(np.ascontiguousarray(sample_ids).tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Writing and reading the observation group
# ---------------------------------------------------------------------------
def write_xp_group(
    observations_path: Path,
    sample_ids: np.ndarray,
    *,
    root: Optional[Path] = None,
    force: bool = False,
) -> Dict[str, int]:
    """Build ``xp/`` inside the observation file.  Returns per-instrument counts.

    ``sample_ids`` are the DR4 source ids of the observation table's stars, in
    table order; the harvest rows are matched against them, which is also what
    produces ``star_index``.
    """
    import h5py

    paths = harvest_files(root)
    if not paths:
        raise RuntimeError("no XP harvest blocks found; run `ssm download-xp`")

    sample_ids = np.asarray(sample_ids, np.int64)
    fingerprint = _fingerprint(paths, sample_ids)

    with h5py.File(observations_path, "r") as handle:
        if "xp" in handle and not force:
            existing = handle["xp"].attrs.get("fingerprint", "")
            if existing == fingerprint:
                log.info("xp: group is up to date")
                return {
                    "bp": len(handle["xp"]["c_bp"]),
                    "rp": len(handle["xp"]["c_rp"]),
                }

    order = np.argsort(sample_ids)
    sorted_ids = sample_ids[order]

    blocks = read_harvest(paths)

    # The harvest overlaps itself: the same star can appear in several blocks
    # (the run is resumable, and the shards were not disjoint).  Keep the first
    # occurrence of each id, and drop rows the archive delivered without usable
    # numbers rather than inventing one.
    unique, first = np.unique(blocks["source_id"], return_index=True)
    if len(unique) != len(blocks["source_id"]):
        log.info(
            "xp: %d duplicate harvest rows collapsed to %d unique ids",
            len(blocks["source_id"]) - len(unique), len(unique),
        )
        blocks = {key: value[first] for key, value in blocks.items()}

    usable = np.ones(len(blocks["source_id"]), bool)
    for kind in XP_KINDS:
        usable &= np.isfinite(blocks[f"{kind}_coefficients"]).all(axis=1)
        usable &= np.isfinite(blocks[f"{kind}_errors"]).all(axis=1)
        usable &= (blocks[f"{kind}_errors"] > 0).all(axis=1)
        usable &= np.isfinite(blocks[f"{kind}_correlations"]).all(axis=(1, 2))
    if not usable.all():
        log.warning(
            "xp: dropping %d rows with non-finite or zero-error coefficients",
            int((~usable).sum()),
        )
        blocks = {key: value[usable] for key, value in blocks.items()}

    pos = np.searchsorted(sorted_ids, blocks["source_id"])
    pos = np.clip(pos, 0, len(sorted_ids) - 1)
    keep = sorted_ids[pos] == blocks["source_id"]
    if not keep.any():
        raise RuntimeError(
            "none of the harvested XP ids are in the observation table; the "
            "harvest and the sample disagree (DR3 vs DR4 ids?)"
        )

    star_index = order[pos[keep]].astype(np.int64)
    log.info(
        "xp: %d of %d stars have XP (%.1f%%)",
        int(keep.sum()), len(sample_ids), 100.0 * keep.sum() / len(sample_ids),
    )

    with h5py.File(observations_path, "a") as handle:
        if "xp" in handle:
            del handle["xp"]
        group = handle.create_group("xp")
        group.attrs["fingerprint"] = fingerprint
        group.create_dataset("star_index", data=star_index)

        for kind in XP_KINDS:
            n_coeff = XP_N_COEFFICIENTS[kind]
            coeff = blocks[f"{kind}_coefficients"][keep].astype(np.float32)
            errors = blocks[f"{kind}_errors"][keep].astype(np.float32)
            corr = blocks[f"{kind}_correlations"][keep].astype(np.float32)

            usable = np.ones(coeff.shape[0], bool)
            packed = np.zeros(
                (coeff.shape[0], n_coeff * (n_coeff + 1) // 2), np.float32
            )
            for start in range(0, coeff.shape[0], CHUNK):
                stop = min(start + CHUNK, coeff.shape[0])
                cov = covariance(errors[start:stop], corr[start:stop])
                factors, ok = _factor_batch(cov)
                packed[start:stop] = _pack_lower(factors)
                usable[start:stop] = ok
            if not usable.all():
                log.warning(
                    "xp: dropping %d %s rows whose covariance would not factor",
                    int((~usable).sum()), kind,
                )
            coeff = coeff[usable]
            packed = packed[usable]
            group.create_dataset(f"c_{kind}", data=coeff)
            group.create_dataset(f"chol_{kind}", data=packed)
            group.create_dataset(f"index_{kind}", data=star_index[usable])
            log.info("xp: wrote %s (%d stars x %d)", kind, coeff.shape[0], n_coeff)

    return {"bp": int(keep.sum()), "rp": int(keep.sum())}


def load_xp(observations_path: Path, n_star: int) -> Dict[str, np.ndarray]:
    """Dense arrays for the batched likelihood, plus per-instrument masks.

    The masks are per instrument, not per star: a source can appear in BP and
    not RP (different basis-function selections), and a zero factor would make
    the triangular solve meaningless for it.
    """
    import h5py

    out: Dict[str, np.ndarray] = {}
    with h5py.File(observations_path, "r") as handle:
        if "xp" not in handle:
            return out
        group = handle["xp"]
        for kind in XP_KINDS:
            n_coeff = XP_N_COEFFICIENTS[kind]
            index = np.asarray(group[f"index_{kind}"][:], np.int64)
            coeff = np.zeros((n_star, n_coeff), np.float32)
            packed = np.zeros(
                (n_star, n_coeff * (n_coeff + 1) // 2), np.float32
            )
            coeff[index] = np.asarray(group[f"c_{kind}"][:], np.float32)
            packed[index] = np.asarray(group[f"chol_{kind}"][:], np.float32)
            present = np.zeros(n_star, bool)
            present[index] = True
            out[f"c_{kind}"] = coeff
            out[f"chol_{kind}"] = packed
            out[f"has_xp_{kind}"] = present
    return out
