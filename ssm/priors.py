"""Reading and subsampling the harmonized stellar-parameter catalog.

The catalog produced by ``merge_coordinates`` contains one row per Gaia DR3
source with a 4-parameter estimate and a 4x4 covariance, but no positions.  This
module samples a number of stars, fetches their positions from Gaia **in blocks
of source ids** (never by sky region), and writes ``data/priors/priors.h5``.

The output is the training set's spine: every survey is cross-matched to these
rows, and the per-star Gaussian prior on theta comes from ``params_cov``.

Positions are the *only* Gaia quantity fetched here.  Parallaxes and the
G/BP/RP magnitudes are observables, not priors, and belong to
:mod:`ssm.surveys.gaia_phot_astrometry`, which queries Gaia DR4 directly.  This
module used to carry them from DR3, which meant a DR4-based dataset took its
distances from DR3.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Optional

import numpy as np

from . import io
from .config import (
    ERROR_FLOORS,
    HARMONIZED_CATALOG,
    N_PARAMS,
    PRIORS_PATH,
    RAW_DIR,
)
from .surveys.gaia_phot_astrometry import TAP_TABLE as GAIA_TABLE
from .surveys.gaia_phot_astrometry import TAP_URL as GAIA_TAP
from .tap import TAPClient

log = logging.getLogger(__name__)

#: Only positions: the Gaia observables (parallax, G/BP/RP) are fetched by
#: ``ssm/surveys/gaia_phot_astrometry.py``, from DR4.
GAIA_COLUMNS = (
    "source_id",
    "ra",
    "dec",
)


def dr4_source_ids(dr3_ids: np.ndarray) -> np.ndarray:
    """DR4 source id for every DR3 id, or ``-1`` where there is no counterpart.

    Gaia **renumbers sources between releases**: a DR3 id is not a DR4 id, and
    querying ``gaiadr4.gaia_source`` with the former silently returns nothing
    for about 2.4 % of our sample.  ``dr3_to_dr4.npz`` (built during the XP
    harvest) holds the correspondence; it resolves all 318 290 of ours.
    """
    path = RAW_DIR / "gaia_xp" / "dr3_to_dr4.npz"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is needed to translate DR3 ids into DR4 ids; rebuild it "
            "with the XP harvest"
        )
    mapping = np.load(path)
    dr3, dr4 = mapping["dr3_source_id"], mapping["source_id"]
    keep = dr4 > 0
    order = np.argsort(dr3[keep])
    sorted_dr3, sorted_dr4 = dr3[keep][order], dr4[keep][order]

    ids = np.asarray(dr3_ids, dtype=np.int64)
    pos = np.clip(np.searchsorted(sorted_dr3, ids), 0, max(len(sorted_dr3) - 1, 0))
    found = sorted_dr3[pos] == ids
    out = np.full(len(ids), -1, dtype=np.int64)
    out[found] = sorted_dr4[pos[found]]
    return out


def _read_harmonized_ids(path: Path = HARMONIZED_CATALOG) -> np.ndarray:
    import h5py

    with h5py.File(path, "r") as f:
        ids = f["data"]["gdr3_source_id"][:]
    return np.asarray(ids, dtype=np.int64)


def _read_harmonized_rows(path: Path, indices: np.ndarray) -> dict:
    """Read the requested rows of the compound ``data`` dataset."""
    import h5py

    with h5py.File(path, "r") as f:
        dataset = f["data"]
        block = dataset[np.sort(indices)]
    block = block[np.argsort(np.argsort(indices))]  # restore requested order
    return {
        "source_id": np.asarray(block["gdr3_source_id"], dtype=np.int64),
        "x": np.asarray(block["params_est"], dtype=np.float64),
        "cov_x": np.asarray(block["params_cov"], dtype=np.float64),
        "measured": np.asarray(block["params_measured"], dtype=bool),
        "params_source": np.asarray(block["params_source"], dtype=np.int64),
        "n_estimates": np.asarray(block["n_estimates"], dtype=np.int16),
    }


def _gaia_query() -> str:
    """Positions/parallax/photometry for an uploaded block of source ids.

    The ids travel as a TAP upload table and are joined server-side, never
    written into the query text as ``WHERE source_id IN (...)``: an IN list
    grows with the block size, is parsed by the server on every call, and for a
    sample of this size would be the dominant cost.
    """
    cols = ", ".join(f"g.{c}" for c in GAIA_COLUMNS)
    return (
        f"SELECT {cols} FROM {GAIA_TABLE} AS g, TAP_UPLOAD.ids AS u "
        "WHERE g.source_id = u.source_id"
    )


def _fetch_gaia(
    ids: np.ndarray, block_size: int, force: bool
) -> dict:
    """Query Gaia for positions, block by block.

    A block that fails is logged and skipped rather than aborting the whole
    sample; the caller drops ids that did not come back.  Each successful block
    is cached on disk by :class:`~ssm.tap.TAPClient`, so re-running after a
    failure only refetches what is missing.
    """
    from astropy.table import Table, vstack

    client = TAPClient(GAIA_TAP)
    adql = _gaia_query()
    chunks = [
        np.asarray(ids[i : i + block_size], dtype=np.int64)
        for i in range(0, len(ids), block_size)
    ]
    rows = []
    for i, chunk in enumerate(chunks):
        log.info("Gaia block %d/%d (%d ids)", i + 1, len(chunks), len(chunk))
        try:
            table = client.query(
                adql,
                uploads={"ids": Table({"source_id": chunk})},
                force=force,
            )
        except Exception as exc:  # noqa: BLE001 - one bad block must not stop 600
            log.warning("Gaia block %d failed: %s", i + 1, exc)
            continue
        if len(table):
            rows.append(table)
    if not rows:
        raise RuntimeError("the Gaia service returned nothing for any block")
    table = vstack(rows) if len(rows) > 1 else rows[0]

    # A TAP service is free to return the uploaded rows in any order, and the
    # ESA archive does.  Everything downstream assumes the arrays line up with
    # ``ids``, so realign here by source_id rather than trusting the order.
    #
    # Ids that do not come back are **kept, as NaN**, rather than dropped: the
    # priors row set is the spine every survey's ``star_index`` refers to, so a
    # row disappearing here silently invalidates every prepared table.  About
    # 2.4 % of our DR3 ids have no ``gaiadr4.gaia_source`` row.
    out = {name: np.asarray(table[name]) for name in table.colnames}
    returned = np.asarray(out["source_id"], dtype=np.int64)
    requested = np.asarray(ids, dtype=np.int64)
    order = np.argsort(returned)
    sorted_ids = returned[order]
    pos = np.clip(np.searchsorted(sorted_ids, requested), 0, max(len(sorted_ids) - 1, 0))
    found = sorted_ids[pos] == requested
    if not np.all(found):
        log.warning(
            "%d of %d requested ids have no Gaia DR4 row; their positions stay NaN",
            int((~found).sum()),
            len(requested),
        )

    aligned = {}
    for name, values in out.items():
        template = np.full((len(requested),) + values.shape[1:], np.nan, dtype=float)
        if values.dtype.kind in "iub":
            template = np.full((len(requested),) + values.shape[1:], -1, dtype=np.int64)
        template[found] = values[order][pos[found]]
        aligned[name] = template
    aligned["has_dr4"] = found
    return aligned


def _prior_covariance(cov: np.ndarray, measured: np.ndarray) -> np.ndarray:
    """Symmetrize, add floors, and regularize unmeasured axes."""
    cov = np.array(cov, dtype=np.float64)
    cov = 0.5 * (cov + np.swapaxes(cov, 1, 2))
    cov += np.diag(ERROR_FLOORS**2)[None, :, :]
    # Unmeasured axes arrive with sigma = 1e9; make sure the block stays
    # positive definite after the floor was added.
    eye = np.eye(N_PARAMS)[None, :, :]
    for i in range(len(cov)):
        diag = np.diag(cov[i])
        if not np.all(np.isfinite(cov[i])) or np.any(diag <= 0):
            cov[i] = np.diag(np.where(measured[i], ERROR_FLOORS**2, 1e18))
    # A small jitter guards against near-singular input covariances.
    cov += 1e-10 * eye
    return cov


def sample_harmonized_ids(
    n_stars: int, seed: int = 0, harmonized: Path = HARMONIZED_CATALOG
) -> np.ndarray:
    """``n_stars`` random DR3 source ids from the harmonized catalog.

    The draw is without replacement and sorted, so a given ``(n_stars, seed)``
    always gives the same stars -- that is what lets the XP download, the survey
    photometry and the parallaxes share one sample.
    """
    ids = _read_harmonized_ids(harmonized)
    rng = np.random.default_rng(seed)
    n = int(min(n_stars, len(ids)))
    coin = rng.choice(len(ids), size=n, replace=False)
    coin.sort()
    return np.asarray(ids[coin], dtype=np.int64)


def harmonized_order(seed: int = 0, harmonized: Path = HARMONIZED_CATALOG) -> np.ndarray:
    """Every catalog id, in a deterministic pseudorandom order.

    Sorting would put the whole catalog in sky order, and downloading a prefix of
    that would bias any partial result towards one region of the sky.  A fixed
    permutation instead means that *any* prefix is a uniform random sample, so a
    half-finished download is usable as-is.  ``np.random.default_rng(seed)`` is
    reproducible across releases of numpy, so the order is a stable property of
    the seed rather than of the machine.
    """
    ids = _read_harmonized_ids(harmonized)
    rng = np.random.default_rng(seed)
    return np.asarray(ids[rng.permutation(len(ids))], dtype=np.int64)


def build_priors(
    n_stars: int = 2000,
    block_size: int = 500,
    seed: int = 0,
    force: bool = False,
    out: Path = PRIORS_PATH,
    harmonized: Path = HARMONIZED_CATALOG,
    n_plane: int = 0,
    plane_b_max: float = 2.0,
    source_ids: Optional[np.ndarray] = None,
) -> Path:
    """Sample stars, attach Gaia positions/parallaxes, and write ``priors.h5``.

    ``n_plane`` asks for that many additional stars with ``|b| < plane_b_max``.
    Galactic-plane surveys (VVV, GLIMPSE) cover only a few per cent of the sky,
    so a purely random sample of a mostly high-latitude catalog contains almost
    none of their sources; the plane stars are drawn from an enlarged candidate
    pool and kept in addition to the ``n_stars`` field stars.
    """
    out = Path(out)
    if out.exists() and not force:
        log.info("%s exists; use --force to rebuild", out)
        return out

    t0 = time.time()
    ids = _read_harmonized_ids(harmonized)
    rng = np.random.default_rng(seed)
    if source_ids is not None:
        # An explicit sample (e.g. the stars whose XP spectra were downloaded).
        wanted = np.asarray(sorted({int(i) for i in source_ids}), dtype=np.int64)
        coin = np.searchsorted(ids, wanted)
        coin = np.clip(coin, 0, len(ids) - 1)
        missing = ids[coin] != wanted
        if missing.any():
            log.warning("%d ids are not in the harmonized catalog", int(missing.sum()))
        coin = coin[~missing]
        n_draw = len(coin)
        sampled_ids = ids[coin]
    else:
        # Plane stars are rare in the catalog, so the candidate pool is enlarged.
        n_draw = min(n_stars + (6 * n_plane if n_plane else 0), len(ids))
        coin = rng.choice(len(ids), size=n_draw, replace=False)
        coin.sort()
        sampled_ids = ids[coin]

    log.info("Querying Gaia for %d stars in blocks of %d", n_draw, block_size)
    dr4 = dr4_source_ids(sampled_ids)
    log.info(
        "%d/%d of the sample have a DR4 counterpart",
        int((dr4 > 0).sum()),
        len(dr4),
    )
    gaia = _fetch_gaia(
        np.where(dr4 > 0, dr4, -1), block_size=block_size, force=force
    )

    # Ids with no DR4 row are kept with NaN positions (see ``_fetch_gaia``):
    # dropping them would renumber the whole sample and invalidate every
    # prepared survey table, whose ``star_index`` refers to these rows.
    log.info(
        "Gaia returned %d/%d stars", int(np.sum(gaia["has_dr4"])), len(sampled_ids)
    )

    if n_plane > 0:
        from astropy.coordinates import SkyCoord

        gal_b = np.abs(
            SkyCoord(gaia["ra"], gaia["dec"], unit="deg").galactic.b.deg
        )
        plane = np.where(gal_b < plane_b_max)[0]
        n_take = int(min(n_plane, len(plane)))
        chosen_plane = (
            rng.choice(plane, size=n_take, replace=False)
            if n_take
            else np.array([], dtype=np.int64)
        )
        rest = np.setdiff1d(np.arange(len(sampled_ids)), chosen_plane)
        n_field = int(min(n_stars, len(rest)))
        chosen_field = rng.choice(rest, size=n_field, replace=False)
        keep = np.sort(np.concatenate([chosen_plane, chosen_field]).astype(np.int64))
        log.info(
            "keeping %d plane stars (|b| < %.1f) and %d field stars",
            n_take,
            plane_b_max,
            n_field,
        )
        sampled_ids = sampled_ids[keep]
        coin = coin[keep]
        for key in gaia:
            gaia[key] = np.asarray(gaia[key])[keep]

    rows = _read_harmonized_rows(harmonized, coin)
    assert np.array_equal(rows["source_id"], sampled_ids)

    cov = _prior_covariance(rows["cov_x"], rows["measured"])

    data = {
        "source_id": sampled_ids,
        #: The id every DR4 table is keyed on.  Surveys that match on a Gaia id
        #: declare which column they mean via ``SurveySpec.gaia_id_field``.
        "source_id_dr4": dr4,
        "ra": np.asarray(gaia["ra"], dtype=np.float64),
        "dec": np.asarray(gaia["dec"], dtype=np.float64),
        "has_dr4": np.asarray(gaia["has_dr4"], dtype=bool),
        "x": rows["x"],
        "cov_x": cov,
        "measured": rows["measured"],
        "params_source": rows["params_source"],
        "n_estimates": rows["n_estimates"],
    }
    io.write_h5(
        out,
        data,
        attrs={
            "n_stars": len(sampled_ids),
            "n_requested": int(n_stars),
            "n_plane_requested": int(n_plane),
            "plane_b_max": float(plane_b_max),
            "seed": int(seed),
            "gaia_service": GAIA_TAP,
            "gaia_table": GAIA_TABLE,
            "harmonized_catalog": str(harmonized),
            "error_floors": ERROR_FLOORS.tolist(),
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
    )
    meta = {
        "n_stars": int(len(sampled_ids)),
        "n_requested": int(n_stars),
        "n_plane_requested": int(n_plane),
        "plane_b_max": float(plane_b_max),
        "seed": int(seed),
        "seconds": round(time.time() - t0, 1),
    }
    with open(out.with_suffix(".json"), "w") as f:
        json.dump(meta, f, indent=2)
    log.info("Wrote %s (%d stars)", out, len(sampled_ids))
    return out


def load_priors(path: Path = PRIORS_PATH) -> dict:
    data = io.read_h5(path)
    data.pop("__attrs__", None)
    return data
