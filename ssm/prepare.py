"""Download a survey and cross-match it to the training stars.

This is the generic driver; the survey modules only supply metadata.  Two
crossmatch routes exist, chosen by ``SurveySpec.gaia_id_col``:

* **Gaia id available.**  The survey is queried in blocks of source ids, which
  travel as a TAP **upload** joined server-side on the id.  Never as
  ``WHERE source_id IN (...)``: an IN list is re-parsed on every call, grows
  with the block, and is the slowest way to ask.  Rows are matched back on
  whichever priors column the survey names in ``gaia_id_field`` -- DR4 tables
  need the DR4 id, tables crossmatched against a DR3 release need the DR3 one.
* **No Gaia id.**  A standard TAP upload of the block's ``(sid, ra, dec,
  radius)`` is joined server-side with
  ``CONTAINS(POINT(...), CIRCLE(...))``.  The returned ``sid`` already carries
  the association; we only keep the nearest match within the tolerance and
  apply the survey's own quality cuts.

Quality is split in two.  ``cuts`` vetoes whole rows (not a star, bad
astrometry, unusable crowding).  ``band_masks`` vetoes individual bands, so a
star measured in *gri* only, or in W1 but not W2, still contributes the
measurements it does have.  A row is dropped only when every band failed.

Photometry is written in the space the catalog reports (see
``surveys.base.to_band_values``): flux for a flux catalog, AB magnitudes for an
AB catalog, Vega magnitudes for a Vega catalog.  The likelihood is evaluated in
that same space.

Nothing here queries a sky region: the driver is always a block of training
stars, which keeps the download proportional to the training set instead of to
the survey.
"""

from __future__ import annotations

import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List

import numpy as np
from astropy.table import Table

from . import io, registry
from .config import INTERIM_DIR, PRIORS_PATH, survey_meta_path, survey_path
from .blocks import BlockStore
from .priors import load_priors
from .surveys.base import SurveySpec, any_band_valid, default_cuts
from .tap import TAPClient, position_upload

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# ADQL construction
# ---------------------------------------------------------------------------
def positional_adql(spec: SurveySpec, upload: str = "priors") -> str:
    cols = [
        f"p.sid AS sid",
        f"t.{spec.ra_col} AS ra",
        f"t.{spec.dec_col} AS dec",
    ]
    cols += [f"t.{c} AS {c}" for c in spec.select_columns]
    where = (
        f"CONTAINS(POINT('ICRS', t.{spec.ra_col}, t.{spec.dec_col}), "
        f"CIRCLE('ICRS', p.ra, p.dec, p.radius)) = 1"
    )
    if spec.where:
        where += f" AND ({spec.where})"
    return f"SELECT {', '.join(cols)} FROM {spec.tap_table} AS t, TAP_UPLOAD.{upload} AS p WHERE {where}"


def gaia_id_adql(spec: SurveySpec) -> str:
    """Crossmatch by id, with the ids travelling as a TAP **upload**.

    Never as ``WHERE source_id IN (...)``: an IN list is re-parsed by the server
    on every call, grows with the block, and is the slowest way to ask the
    question.  The upload table is always called ``ids`` and its single column
    ``source_id``.
    """
    cols = [
        f"{spec.gaia_id_alias}.{spec.gaia_id_col} AS gaia_id",
        f"t.{spec.ra_col} AS ra",
        f"t.{spec.dec_col} AS dec",
    ]
    cols += [f"t.{c} AS {c}" for c in spec.select_columns]
    where = f"{spec.gaia_id_alias}.{spec.gaia_id_col} = u.source_id"
    if spec.gaia_id_link:
        where += f" AND {spec.gaia_id_link}"
    if spec.where:
        where += f" AND ({spec.where})"
    frm = spec.gaia_id_from or f"{spec.tap_table} AS t"
    return f"SELECT {', '.join(cols)} FROM {frm}, TAP_UPLOAD.ids AS u WHERE {where}"


# ---------------------------------------------------------------------------
# Table plumbing
# ---------------------------------------------------------------------------
def _plain(table) -> Dict[str, np.ndarray]:
    """VOTable -> dict of plain numpy arrays (masked values become nan/'')."""
    out: Dict[str, np.ndarray] = {}
    for name in table.colnames:
        col = table[name]
        if isinstance(col, np.ma.MaskedArray):
            if col.dtype.kind == "f":
                col = col.filled(np.nan)
            elif col.dtype.kind in "iu":
                col = col.filled(0)
            else:
                col = col.filled("")
        arr = np.asarray(col)
        if arr.dtype.kind == "S":
            arr = np.char.decode(arr)
        out[name] = arr
    return out


def _stack(tables: List) -> Dict[str, np.ndarray]:
    from astropy.table import vstack

    rows = [_plain(t) for t in tables if len(t) > 0]
    if not rows:
        return {}
    keys = set(rows[0])
    for r in rows[1:]:
        keys &= set(r)
    return {k: np.concatenate([np.asarray(r[k]) for r in rows]) for k in keys}


def _separation_arcsec(ra1, dec1, ra2, dec2):
    from astropy.coordinates import angular_separation

    return np.degrees(
        angular_separation(
            np.radians(ra1), np.radians(dec1), np.radians(ra2), np.radians(dec2)
        )
    ) * 3600.0


def _nearest_per_star(star_index: np.ndarray, sep: np.ndarray) -> np.ndarray:
    """Indices of the nearest row for every distinct ``star_index``."""
    order = np.lexsort((sep, star_index))
    sid = star_index[order]
    first = np.r_[True, sid[1:] != sid[:-1]]
    return order[first]


# ---------------------------------------------------------------------------
# The driver
# ---------------------------------------------------------------------------
def _apply_band_masks(key: str, spec, table: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """``table`` with the survey's own per-band mask applied.

    A survey can veto bands that were not vetoable when its table was written
    -- SDSS gained per-band ``flags`` cuts after its table already existed.  The
    figure is supposed to show what the cuts keep, so the mask is applied here
    as well, from the columns ``prepare`` stored (``extra_columns``).  It is a
    no-op on a table prepared with the current module, and is skipped entirely
    when the needed columns are absent, so an older table still plots.
    """
    import importlib

    try:
        module = _survey_module(key)
    except ImportError:
        return table
    mask_fn = getattr(module, "band_masks", None)
    if mask_fn is None:
        return table
    if not set(spec.extra_columns).issubset(table):
        return table
    try:
        masks = mask_fn(table, spec)
    except Exception as exc:  # noqa: BLE001 - a stale table must still plot
        log.warning("%s: could not re-apply band masks for the figure: %s", key, exc)
        return table

    out = dict(table)
    for band, keep in masks.items():
        for prefix in ("value", "error"):
            name = f"{prefix}_{band}"
            if name in out:
                out[name] = np.where(np.asarray(keep, dtype=bool), out[name], np.nan)
    return out


def _make_overview(key: str, spec, table: Dict[str, np.ndarray], priors: Dict[str, np.ndarray]) -> str | None:
    """Render ``plots/<key>/overview.png``; never raise."""
    table = _apply_band_masks(key, spec, table)
    try:
        from .config import FILTERS_PATH, diagnostic_dir

        bandset = None
        if Path(FILTERS_PATH).exists():
            from .filters import load_band_set

            bandset = load_band_set()
        from .diagnostics import survey_overview

        path = survey_overview(
            key,
            table,
            priors,
            bandset=bandset,
            path=diagnostic_dir(key) / "overview.png",
            label=spec.label,
        )
        return str(path) if path is not None else None
    except Exception as exc:  # noqa: BLE001 - plotting must never fail preparation
        log.warning("could not draw diagnostics for %s: %s", key, exc)
        return None


def _query_fingerprint(priors, spec: SurveySpec, block_size: int) -> str:
    """Digest of everything that decides what a block's query returns.

    Blocks are stored by block *index*, so a rebuilt priors file -- or a survey
    that starts matching on a different id column, or one re-run with a
    different block size -- would otherwise reuse answers fetched for the
    previous sample, silently.  That is exactly what happened when Gaia's ids
    moved from DR3 to DR4: 622 of 637 blocks were reused and 2.4 % of the stars
    quietly vanished.  ``block_size`` changes which ids each index covers, so it
    is part of the identity of a block, not a performance setting.
    """
    import hashlib

    field = spec.gaia_id_field if spec.gaia_id_col else "source_id"
    ids = np.asarray(priors.get(field, priors["source_id"]))
    h = hashlib.sha1()
    h.update(f"{field}|{int(block_size)}".encode())
    h.update(np.ascontiguousarray(ids).tobytes())
    if not spec.gaia_id_col:
        # The positional route also sends (ra, dec, radius).
        h.update(np.ascontiguousarray(priors["ra"]).tobytes())
        h.update(np.ascontiguousarray(priors["dec"]).tobytes())
    return h.hexdigest()


def prepare_survey(
    key: str,
    *,
    block_size: int = 500,
    max_blocks: int | None = None,
    force: bool = False,
    make_plots: bool = True,
    plots_only: bool = False,
    priors_path: Path = PRIORS_PATH,
    workers: int = 1,
) -> Path:
    spec = registry.survey(key)
    priors = load_priors(priors_path)
    n_star = len(priors["source_id"])

    if plots_only:
        # Nothing is fetched and no block store is touched: the figure is drawn
        # from the table this survey already produced.  Useful when the figure is
        # wanted for a sample whose blocks belong to another run, where a normal
        # `prepare` would start downloading a different sample's blocks.
        path = survey_path(key)
        if not path.exists():
            raise RuntimeError(
                f"{path} does not exist; run `ssm prepare {key}` first"
            )
        table = io.read_h5(path)
        table.pop("__attrs__", None)
        log.info("%s: drawing the overview from %s", key, path)
        _make_overview(key, spec, table, priors)
        return path

    client = TAPClient(spec.tap_url)

    blocks = [
        np.arange(i, min(i + block_size, n_star))
        for i in range(0, n_star, block_size)
    ]
    if max_blocks is not None:
        blocks = blocks[:max_blocks]

    # Every block's raw answer is written to its own file as soon as it arrives,
    # so a crash at block 20000 of 21254 costs one block, not the run -- and a
    # restart does not touch the archive again for the blocks already done.
    # The blocks are indexed against *this* priors sample, so they cannot be
    # shared between samples: resuming the 232k-star run from blocks written for
    # the 10.6M-star one indexes straight past the end of the array.  The sample's
    # name goes into the path for that reason.
    sample = Path(priors_path).stem
    store_dir = INTERIM_DIR / "surveys" / sample / key
    fingerprint = _query_fingerprint(priors, spec, block_size)
    marker = store_dir / "_priors.txt"
    if marker.exists() and marker.read_text().strip() != fingerprint:
        moved = store_dir.with_name(f"{key}.stale-{int(time.time())}")
        store_dir.rename(moved)
        log.warning(
            "%s: the priors or the id column changed since these blocks were "
            "fetched; moved them to %s and refetching",
            key,
            moved,
        )
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(fingerprint + "\n")
    store = BlockStore(INTERIM_DIR / "surveys" / sample, key)
    fetch = _survey_fetch(key)
    already = store.count()
    if already and not force:
        log.info("%s: resuming with %d/%d blocks already on disk", key, already, len(blocks))

    adql = gaia_id_adql(spec) if spec.gaia_id_col else positional_adql(spec)

    def block_table(idx):
        """One block's rows, by whichever route this survey uses."""
        if fetch is not None:
            return fetch(client, idx, priors["ra"][idx], priors["dec"][idx], spec, force=force)
        if spec.gaia_id_col:
            if spec.gaia_id_field not in priors:
                raise KeyError(
                    f"survey {key!r} matches on priors['{spec.gaia_id_field}'], "
                    "which this priors file does not have; rebuild the priors"
                )
            ids = np.asarray(priors[spec.gaia_id_field], dtype=np.int64)[idx]
            ids = ids[ids > 0]
            if len(ids) == 0:
                return Table()
            # The join cannot return more rows than we uploaded, so ask for
            # exactly that many.  Leaving MAXREC to the service means the
            # service's own default (commonly 2000) decides, and a block larger
            # than it comes back short with no error -- indistinguishable from
            # stars that are genuinely absent.
            return client.query(
                adql,
                uploads={"ids": Table({"source_id": ids})},
                maxrec=len(ids),
                force=force,
            )
        upload = position_upload(
            idx,
            priors["ra"][idx],
            priors["dec"][idx],
            spec.max_separation_arcsec / 3600.0,
        )
        return client.query(adql, uploads={"priors": upload}, force=force)

    pending = [i for i in range(len(blocks)) if force or not store.done(i)]
    started = time.time()
    state = {"done": 0}

    def keep(i: int, table) -> None:
        store.write(i, _plain(table) if len(table) else {}, n_stars=len(blocks[i]))
        state["done"] += 1
        if state["done"] % 25 == 0 or state["done"] == len(pending):
            elapsed = time.time() - started
            rate = state["done"] / elapsed if elapsed > 0 else 0.0
            left = (len(pending) - state["done"]) / rate if rate > 0 else float("inf")
            log.info(
                "%s: %d/%d new blocks done, %.2f blocks/s, ~%.1f min left",
                key, state["done"], len(pending), rate, left / 60.0,
            )

    if workers > 1 and len(pending) > 1:
        # The blocks are independent queries and the archive runs UWS jobs in
        # parallel, so a handful of large blocks take one block's wall time
        # rather than one block's wall time each.
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(block_table, blocks[i]): i for i in pending}
            for future in as_completed(futures):
                keep(futures[future], future.result())
    else:
        for i in pending:
            keep(i, block_table(blocks[i]))

    raw = store.stack()
    n_downloaded = len(next(iter(raw.values()))) if raw else 0
    log.info("%s: %d rows downloaded over %d blocks", key, n_downloaded, store.count())

    if n_downloaded == 0:
        raise RuntimeError(
            f"survey {key!r} returned no rows; check the TAP service and the "
            "quality cuts"
        )

    # --- associate rows with training stars ------------------------------
    if spec.gaia_id_col:
        gid = np.asarray(raw["gaia_id"], dtype=np.int64)
        key_ids = np.asarray(priors[spec.gaia_id_field], dtype=np.int64)
        order = np.argsort(key_ids)
        sorted_ids = key_ids[order]
        pos = np.clip(np.searchsorted(sorted_ids, gid), 0, len(sorted_ids) - 1)
        valid = sorted_ids[pos] == gid
        star_index = np.full(len(gid), -1, dtype=np.int64)
        star_index[valid] = order[pos[valid]]
        sep = np.where(valid, 0.0, np.inf)
    else:
        star_index = np.asarray(raw["sid"], dtype=np.int64)
        sep = _separation_arcsec(
            raw["ra"], raw["dec"], priors["ra"][star_index], priors["dec"][star_index]
        )

    keep = (
        (star_index >= 0)
        & np.isfinite(sep)
        & (sep <= spec.max_separation_arcsec)
        & np.asarray(spec_cuts(key)(raw, spec), dtype=bool)
    )

    # State the match rate against the sample, not just the row count.  A survey
    # that quietly reaches 97 % of the stars looks fine in a row count; the same
    # number next to the sample size is a question worth answering.
    n_matched = int(np.unique(star_index[keep]).size)
    log.info(
        "%s: %d of %d stars have a usable match (%.1f%%)",
        key,
        n_matched,
        n_star,
        100.0 * n_matched / max(n_star, 1),
    )

    # one row per star: the nearest match
    sub = {"star_index": star_index[keep], "sep": sep[keep]}
    sub_raw = {k: v[keep] for k, v in raw.items()}

    # --- photometry, in the catalog's native space ------------------------
    # Bands are judged individually (see ``surveys.base.band_masks``): a star
    # with gri but no zy, or W1 but no W2, is still useful.  Only rows where
    # *every* band failed are dropped, and only then do we pick the nearest
    # match, so that a duplicate row with usable photometry wins over a closer
    # row without any.
    values = spec_band_values(key)(sub_raw, spec)
    usable = any_band_valid(values)
    if not np.any(usable):
        raise RuntimeError(
            f"survey {key!r} matched stars but no band survived the quality "
            "cuts; check band_masks/cuts against the catalog flags"
        )
    sub = {k: v[usable] for k, v in sub.items()}
    sub_raw = {k: v[usable] for k, v in sub_raw.items()}
    values = {band: (v[usable], e[usable]) for band, (v, e) in values.items()}

    nearest = _nearest_per_star(sub["star_index"], sub["sep"])
    sub = {k: v[nearest] for k, v in sub.items()}
    sub_raw = {k: v[nearest] for k, v in sub_raw.items()}
    values = {band: (v[nearest], e[nearest]) for band, (v, e) in values.items()}

    out = {
        "star_index": sub["star_index"],
        "ra": np.asarray(sub_raw["ra"], dtype=np.float64),
        "dec": np.asarray(sub_raw["dec"], dtype=np.float64),
        "sep_arcsec": sub["sep"],
    }
    # Store the quality columns the cuts were made from, so that the mask can
    # be re-derived (and re-applied in the overview figure) without refetching.
    for col in spec.extra_columns:
        if col in sub_raw:
            out[col] = np.asarray(sub_raw[col])
    for band, (value, err) in values.items():
        good = np.isfinite(value) & np.isfinite(err) & (err > 0)
        out[f"value_{band}"] = np.where(good, value, np.nan)
        out[f"error_{band}"] = np.where(good, err, np.nan)

    path = survey_path(key)
    io.write_h5(
        path,
        out,
        attrs={
            "key": key,
            "label": spec.label,
            "tap_url": spec.tap_url,
            "tap_table": spec.tap_table,
            "reference": spec.reference,
            "n_downloaded": int(n_downloaded),
            "n_matched": int(len(out["star_index"])),
            "max_separation_arcsec": float(spec.max_separation_arcsec),
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
    )

    meta = {
        "key": key,
        "label": spec.label,
        "tap_url": spec.tap_url,
        "tap_table": spec.tap_table,
        "reference": spec.reference,
        "where": spec.where,
        "bands": [b.name for b in spec.bands],
        "n_downloaded": int(n_downloaded),
        "n_matched": int(len(out["star_index"])),
        "n_unique_stars": int(len(np.unique(out["star_index"]))),
        "n_stars_any_band": int(
            np.sum(
                np.any(
                    [
                        np.isfinite(out[f"value_{band}"])
                        for band in values
                    ],
                    axis=0,
                )
            )
        ),
        "median_sep_arcsec": (
            float(np.median(out["sep_arcsec"])) if len(out["sep_arcsec"]) else None
        ),
        "complete_bands": {
            band: int(
                np.sum(
                    np.isfinite(out[f"value_{band}"])
                    & np.isfinite(out[f"error_{band}"])
                )
            )
            for band in values
        },
    }

    if make_plots:
        meta["plot"] = _make_overview(key, spec, out, priors)

    meta_path = survey_meta_path(key)
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    log.info(
        "%s: %d/%d stars matched (median separation %.2f arcsec)",
        key,
        meta["n_unique_stars"],
        n_star,
        meta["median_sep_arcsec"] or 0.0,
    )
    return path


# ---------------------------------------------------------------------------
# Survey-module dispatch
# ---------------------------------------------------------------------------
def _survey_module(key: str):
    """The module that implements a survey's hooks.

    Usually ``ssm.surveys.<key>``, but a survey may live in a file with a
    longer name: the Gaia broadband+astrometry module is ``gaia`` in the band
    order and ``gaia_phot_astrometry.py`` on disk, because a separate
    ``gaia_xp.py`` will handle the spectra.
    """
    spec = registry.survey(key)
    name = spec.module or spec.key
    return __import__(f"ssm.surveys.{name}", fromlist=["__name__"])


def spec_cuts(key: str):
    return getattr(_survey_module(key), "cuts", None) or default_cuts


def spec_band_values(key: str):
    from .surveys.base import to_band_values

    return getattr(_survey_module(key), "band_values", to_band_values)


def _survey_fetch(key: str):
    """A module's ``fetch`` hook, when it does not speak TAP."""
    return getattr(_survey_module(key), "fetch", None)


def prepare_all(
    *,
    block_size: int = 500,
    max_blocks: int | None = None,
    force: bool = False,
    make_plots: bool = True,
    plots_only: bool = False,
    workers: int = 1,
):
    out = {}
    for spec in registry.SURVEYS:
        try:
            out[spec.key] = prepare_survey(
                spec.key,
                block_size=block_size,
                max_blocks=max_blocks,
                force=force,
                make_plots=make_plots,
                plots_only=plots_only,
                workers=workers,
            )
        except Exception as exc:  # noqa: BLE001 - one bad survey must not stop the rest
            log.error("survey %s failed: %s", spec.key, exc)
            out[spec.key] = None
    return out
