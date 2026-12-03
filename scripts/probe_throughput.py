"""Measure how fast each provider actually delivers XP spectra.

The harvest has been running at ~1200 spectra/hour, which is far below what a
network link allows: the limit is not our side but how many 1000-source requests
AIP will serve at once, and how slowly the archive synthesises one spectrum.
This script answers both questions with numbers instead of guesses.

It asks each provider for real, still-missing stars from the catalog order (so
the probe does useful work and keeps the downloaded prefix unbiased), one
configuration per run:

    # how long does a single 1000-star AIP job take?
    python scripts/probe_throughput.py aip --batch 1000 --concurrency 1

    # and how many of them in parallel before the gateway gives up?
    python scripts/probe_throughput.py aip --batch 1000 --concurrency 6

    # is the archive's cost per star or per request?
    python scripts/probe_throughput.py archive --batch 25 --concurrency 2

Every configuration is appended to ``data/raw/gaia_xp/throughput_probe.jsonl``
so the numbers can be compared later.  Results are written into the harvest
cache only when ``--store`` is given; by default the spectra are thrown away, so
repeated probes do not leave a trail of half-empty blocks.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ORDER_PATH = ROOT / "data" / "raw" / "gaia_xp" / "harmonized_order.npy"
CACHE_DIR = ROOT / "data" / "raw" / "gaia_xp" / "harvest_blocks"
RESULTS_PATH = ROOT / "data" / "raw" / "gaia_xp" / "throughput_probe.jsonl"

#: Bytes the wire carries per spectrum (measured on a real delivery).
BYTES_PER_SPECTRUM = 12_800


def missing_ids(count: int, skip: int = 0) -> np.ndarray:
    """``count`` stars from the catalog order that are not yet on disk."""
    sys.path.insert(0, str(ROOT))
    from scripts.xp_harvest import stored_ids

    order = np.load(ORDER_PATH) if ORDER_PATH.exists() else None
    if order is None:
        from ssm.priors import harmonized_order

        order = harmonized_order(0)
    have = stored_ids(CACHE_DIR)
    pending = order[~np.isin(order, list(have))] if have else order
    return np.asarray(pending[skip : skip + count], dtype=np.int64)


def _aip_job(ids, queue, store, attempts, wait):
    """Fetch one block from AIP in a child process; report on ``queue``."""
    sys.path.insert(0, str(ROOT))
    from ssm.gaia_xp import GaiaDDS, load_token, table_to_arrays

    started = time.time()
    try:
        client = GaiaDDS(token=load_token(), attempts=attempts, wait=wait)
        table, _ = client.fetch_block(list(ids))
        rows = len(table)
        if store:
            _store(table_to_arrays(table))
        queue.put({"rows": rows, "seconds": time.time() - started, "error": ""})
    except Exception as exc:  # noqa: BLE001 - a failed probe is a data point
        queue.put({"rows": 0, "seconds": time.time() - started,
                   "error": f"{type(exc).__name__}: {exc}"[:300]})


def _store(piece) -> None:
    sys.path.insert(0, str(ROOT))
    from ssm.xp_dispatch import _write_piece

    _write_piece(piece, CACHE_DIR, "probe", 0)


def run_aip(batch: int, concurrency: int, store: bool, attempts: int, wait: float):
    """``concurrency`` simultaneous 1000-star jobs, each with distinct stars."""
    context = multiprocessing.get_context("spawn")
    ids = missing_ids(batch * concurrency)
    if len(ids) < batch * concurrency:
        raise SystemExit("not enough missing stars left to probe")
    queue = context.Queue()
    started = time.time()
    processes = [
        context.Process(
            target=_aip_job,
            args=(ids[i * batch : (i + 1) * batch], queue, store, attempts, wait),
        )
        for i in range(concurrency)
    ]
    for process in processes:
        process.start()
    results = [queue.get() for _ in processes]
    for process in processes:
        process.join()
    return results, time.time() - started


def _archive_job(ids, queue, store, attempts, wait, structure=None):
    """One DataLink retrieval in a child process; report on ``queue``."""
    sys.path.insert(0, str(ROOT))
    from ssm.gaia_xp import GaiaArchive, table_to_arrays

    started = time.time()
    extra = {"data_structure": structure} if structure else {}
    try:
        client = GaiaArchive(attempts=attempts, wait=wait, **extra)
        table, _ = client.fetch_block(list(ids))
        rows = len(table)
        if store:
            _store(table_to_arrays(table))
        queue.put({"rows": rows, "seconds": time.time() - started, "error": ""})
    except Exception as exc:  # noqa: BLE001
        queue.put({"rows": 0, "seconds": time.time() - started,
                   "error": f"{type(exc).__name__}: {exc}"[:300]})


def run_archive(batch: int, concurrency: int, store: bool, attempts: int, wait: float,
                structure=None):
    """``concurrency`` simultaneous DataLink retrievals, distinct stars each."""
    context = multiprocessing.get_context("spawn")
    ids = missing_ids(batch * concurrency)
    if len(ids) < batch * concurrency:
        raise SystemExit("not enough missing stars left to probe")
    queue = context.Queue()
    started = time.time()
    processes = [
        context.Process(
            target=_archive_job,
            args=(ids[i * batch : (i + 1) * batch], queue, store, attempts, wait,
                  structure),
        )
        for i in range(concurrency)
    ]
    for process in processes:
        process.start()
    results = [queue.get() for _ in processes]
    for process in processes:
        process.join()
    return results, time.time() - started


def report(provider: str, batch: int, concurrency: int, results, wall: float,
           structure=None) -> None:
    rows = sum(r["rows"] for r in results)
    ok = sum(1 for r in results if not r["error"])
    per_request = [r["seconds"] for r in results if not r["error"]]
    record = {
        "provider": provider,
        "batch": batch,
        "concurrency": concurrency,
        "structure": structure,
        "rows": rows,
        "requests": len(results),
        "ok": ok,
        "wall_s": round(wall, 1),
        "roles_per_s": round(rows / wall, 2) if wall else 0.0,
        "mb_per_s": round(rows * BYTES_PER_SPECTRUM / 1e6 / wall, 2) if wall else 0.0,
        "median_request_s": round(float(np.median(per_request)), 1) if per_request else None,
        "errors": [r["error"] for r in results if r["error"]][:3],
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with RESULTS_PATH.open("a") as handle:
        handle.write(json.dumps(record) + "\n")
    print(json.dumps(record, indent=2), flush=True)
    if per_request:
        print(
            f"  -> {record['roles_per_s'] * 3600:.0f} spectra/hour, "
            f"{record['mb_per_s']:.2f} MB/s, {rows / ok:.0f} spectra per request",
            flush=True,
        )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("provider", choices=("aip", "archive"))
    parser.add_argument("--batch", type=int, default=1000)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--store", action="store_true", help="keep what comes back")
    parser.add_argument("--attempts", type=int, default=2)
    parser.add_argument("--wait", type=float, default=15.0)
    parser.add_argument("--structure", default=None,
                        help="archive data_structure, e.g. DATAMODEL_GAIA")
    args = parser.parse_args()

    runner = run_aip if args.provider == "aip" else run_archive
    if args.provider == "aip":
        results, wall = runner(args.batch, args.concurrency, args.store,
                               args.attempts, args.wait)
    else:
        results, wall = runner(args.batch, args.concurrency, args.store,
                               args.attempts, args.wait, args.structure)
    report(args.provider, args.batch, args.concurrency, results, wall, args.structure)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
