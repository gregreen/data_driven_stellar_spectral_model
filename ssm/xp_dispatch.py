"""Fetch XP spectra from several providers at once.

The two services are wildly different: the Gaia@AIP delivery service hands over a
thousand spectra in about a minute, while the ESA archive's DataLink endpoint
costs 30-60 s *per spectrum*.  A single stream therefore either waits on AIP's
504 spells or crawls on the archive.  This module supervises one worker process
per provider slot, all pulling source ids from one shared queue, and writes what
they get into the same block cache ``download-xp`` already uses -- so the ordinary
``download_xp`` call that follows finds everything already present and only has to
merge (and mop up whatever failed, sequentially, with its own retries).

Why processes and not threads: ``astroquery`` keeps one module-level ``Gaia``
object with one HTTP session, and the AIP client keeps one ``requests.Session``;
sharing either between threads invites crossed cookies and half-read responses.
A child process gets a clean copy of both.

Load balancing falls out of the shared queue rather than a split: whoever is
faster simply takes more work -- an AIP worker grabs up to ``block_size`` ids at a
time, the archive worker takes its six, and neither waits for the other.  A chunk
that fails is reported and left missing; it is not requeued, because the next
``download-xp`` run finds it in the inventory anyway.
"""

from __future__ import annotations

import logging
import multiprocessing
import queue as queue_module
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import io as ssm_io
from .gaia_xp import (
    DEFAULT_RELEASE,
    SOURCE_AIP,
    SOURCE_ARCHIVE,
    table_to_arrays,
)

log = logging.getLogger(__name__)

#: Provider plan: ``name:workers:block_size`` per provider, comma separated.
#: AIP is given most of the slots because it is two orders of magnitude faster;
#: the archive slot costs nothing to keep busy and absorbs some of the load.
DEFAULT_PLAN = "aip:3:1000,archive:1:6"

#: How long a worker waits for new work before concluding the run is over.
IDLE_TIMEOUT = 120.0


@dataclass(frozen=True)
class ProviderPlan:
    """How many requests a provider runs at once, and how big each is."""

    name: str
    workers: int = 1
    block_size: int = 100

    def __post_init__(self):
        if self.workers < 1:
            raise ValueError(f"{self.name}: workers must be >= 1")
        if self.block_size < 1:
            raise ValueError(f"{self.name}: block_size must be >= 1")


def parse_plan(text: str = DEFAULT_PLAN) -> Tuple[ProviderPlan, ...]:
    """``"aip:3:1000,archive:1:6"`` -> the plans, in order."""
    plans: List[ProviderPlan] = []
    for item in str(text).split(","):
        item = item.strip()
        if not item:
            continue
        parts = item.split(":")
        name = parts[0].strip()
        if name not in (SOURCE_AIP, SOURCE_ARCHIVE):
            raise ValueError(f"unknown provider {name!r}; use {SOURCE_AIP} or {SOURCE_ARCHIVE}")
        workers = int(parts[1]) if len(parts) > 1 else 1
        default_block = 1000 if name == SOURCE_AIP else 6
        block = int(parts[2]) if len(parts) > 2 else default_block
        plans.append(ProviderPlan(name, workers, block))
    if not plans:
        raise ValueError("the provider plan is empty")
    return tuple(plans)


def make_client(provider: str, *, release: str = DEFAULT_RELEASE, credentials=None, **kwargs):
    """A fresh client for one provider (imported lazily, cheap in a child).

    ``kwargs`` go to the client constructor, which is how a long harvest keeps the
    retry budget short: a batch that is going to fail should fail in minutes, not
    hours, so the caller can back off and try again later.
    """
    from .gaia_xp import ARCHIVE_RELEASE, GaiaArchive, GaiaDDS, load_token

    if provider == SOURCE_ARCHIVE:
        return GaiaArchive(credentials=credentials, release=ARCHIVE_RELEASE, **kwargs)
    return GaiaDDS(token=load_token(), release=release, **kwargs)


def _load_mapping(path: Optional[Path]) -> Optional[Dict[str, np.ndarray]]:
    if path is None or not Path(path).exists():
        return None
    with np.load(path) as stored:
        return {key: stored[key] for key in stored.files if key != "fingerprint"}


def _write_piece(piece: Dict[str, np.ndarray], cache_dir: Path, provider: str, worker: int):
    """Store one fetched batch where ``download-xp`` will find it."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    name = f"block_par_{provider}_{worker}_{uuid.uuid4().hex[:8]}"
    path = cache_dir / f"{name}.h5"
    ssm_io.write_h5(
        path,
        piece,
        attrs={"provider": provider, "worker": worker, "source": "parallel"},
    )
    np.save(cache_dir / f"{name}.ids.npy", piece["source_id"])
    return path


def worker(
    worker_id: int,
    provider: str,
    block_size: int,
    work_queue,
    cache_dir: Path,
    release: str = DEFAULT_RELEASE,
    credentials=None,
    map_path: Optional[Path] = None,
    idle_timeout: float = IDLE_TIMEOUT,
    client_factory=None,
    client_kwargs: Optional[Dict] = None,
    verbose: bool = True,
) -> int:
    """Pull ids from ``work_queue`` in batches and store what comes back.

    Runs inside a child process (or directly, in tests).  Returns the number of
    spectra stored.
    """
    if verbose:
        logging.basicConfig(
            level=logging.INFO,
            format=f"%(asctime)s [%(process)d {provider}#{worker_id}] "
            "%(levelname)s %(message)s",
            datefmt="%H:%M:%S",
        )
    client = (client_factory or make_client)(
        provider, release=release, credentials=credentials, **(client_kwargs or {})
    )
    mapping = _load_mapping(map_path)
    lookup = (
        dict(zip(mapping["source_id"].tolist(), mapping["dr3_source_id"].tolist()))
        if mapping is not None
        else None
    )

    stored = 0
    while True:
        try:
            first = work_queue.get(timeout=idle_timeout)
        except queue_module.Empty:
            break
        if first is None:
            break
        batch = [int(first)]
        while len(batch) < block_size:
            try:
                nxt = work_queue.get_nowait()
            except queue_module.Empty:
                break
            if nxt is None:
                work_queue.put(None)   # pass the stop signal along
                break
            batch.append(int(nxt))

        try:
            table, _ = client.fetch_block(batch)
            piece = table_to_arrays(table)
        except Exception as exc:  # noqa: BLE001 - one bad batch, not the run
            log.error("batch of %d failed: %s", len(batch), exc)
            continue
        if not len(piece.get("source_id", [])):
            continue
        if lookup is not None and "dr3_source_id" not in piece:
            piece["dr3_source_id"] = np.asarray(
                [lookup.get(int(s), -1) for s in piece["source_id"]], dtype=np.int64
            )
        _write_piece(piece, Path(cache_dir), provider, worker_id)
        stored += len(piece["source_id"])
        log.info("%d/%d stored", stored, len(batch))
    return stored


def prefetch_parallel(
    ids: Sequence[int],
    *,
    plan: str = DEFAULT_PLAN,
    cache_dir: Path,
    release: str = DEFAULT_RELEASE,
    credentials=None,
    map_path: Optional[Path] = None,
    idle_timeout: float = IDLE_TIMEOUT,
    client_factory=None,
    client_kwargs: Optional[Dict] = None,
    progress=None,
    report_every: float = 60.0,
) -> int:
    """Fill ``cache_dir`` with these ids using every provider at once.

    Returns the number of distinct ids present in the cache afterwards.  The
    caller then runs :func:`ssm.gaia_xp.download_xp`, which finds them cached and
    only merges.

    ``progress`` is called with the number of ids cached so far every
    ``report_every`` seconds while the workers run.  A batch can take hours (the
    archive serves ten spectra per call), so a caller that only hears about the
    batch when it ends looks stalled for most of the run.
    """
    ids = np.asarray(sorted({int(i) for i in ids}), dtype=np.int64)
    plans = parse_plan(plan)
    if not len(ids):
        return 0

    total_workers = sum(p.workers for p in plans)
    log.info(
        "prefetching %d spectra with %d workers (%s)",
        len(ids),
        total_workers,
        ", ".join(f"{p.name}x{p.workers}/{p.block_size}" for p in plans),
    )

    started = time.time()
    if total_workers == 1 and client_factory is not None:
        # Tests drive a single worker inline; avoids process start-up entirely.
        import queue as _q

        work = _q.Queue()
        for i in ids:
            work.put(int(i))
        work.put(None)
        worker(
            0, plans[0].name, plans[0].block_size, work, Path(cache_dir),
            release=release, credentials=credentials, map_path=map_path,
            idle_timeout=idle_timeout, client_factory=client_factory,
            client_kwargs=client_kwargs, verbose=False,
        )
        if progress is not None:
            progress(count_cached(Path(cache_dir), ids))
    else:
        context = multiprocessing.get_context("spawn")
        work = context.Queue()
        for i in ids:
            work.put(int(i))
        for _ in range(total_workers):
            work.put(None)

        processes = []
        worker_id = 0
        for item in plans:
            for _ in range(item.workers):
                process = context.Process(
                    target=worker,
                    args=(
                        worker_id,
                        item.name,
                        item.block_size,
                        work,
                        Path(cache_dir),
                        release,
                        credentials,
                        map_path,
                        idle_timeout,
                        None,
                        client_kwargs,
                    ),
                )
                process.start()
                processes.append(process)
                worker_id += 1
        # Wait, reporting as the sidecars appear: a batch is often hours long and
        # the caller needs to know it is making progress, not stuck.
        while True:
            alive = [p for p in processes if p.is_alive()]
            if not alive:
                break
            alive[0].join(timeout=report_every)
            if progress is not None and any(p.is_alive() for p in processes):
                progress(count_cached(Path(cache_dir), ids))

    log.info("prefetch finished in %.1f s", time.time() - started)
    return count_cached(Path(cache_dir), ids)

def count_cached(cache_dir: Path, ids: Sequence[int]) -> int:
    """How many of ``ids`` are present in ``cache_dir`` (sidecar scan only)."""
    wanted = set(int(i) for i in ids)
    found = set()
    directory = Path(cache_dir)
    if not directory.exists():
        return 0
    for sidecar in directory.glob("block_*.ids.npy"):
        try:
            found.update(int(i) for i in np.load(sidecar))
        except Exception:  # noqa: BLE001 - a damaged sidecar just tells us less
            continue
    return len(wanted & found)
