"""Download XP spectra for every harmonized star, in pseudorandom order.

Why a harvester rather than plain ``ssm download-xp``: the catalog has 10.6
million stars, each spectrum costs about 44 KB, so the finished store is ~0.5 TB.
``download-xp`` merges into one HDF5 file, which at that size means rewriting
hundreds of gigabytes after every restart.  Here each batch lands in its own
cached block (the format ``download-xp`` already writes) and progress is read
back from the block sidecars, so a restart costs nothing and no enormous file is
ever rewritten.  ``ssm download-xp`` can still merge blocks later, in slices.

Order matters.  ``harmonized_order(seed)`` is a fixed pseudorandom permutation, so
at every moment the set already downloaded is a uniform random sample of the
catalog -- never the sky-ordered or brightness-ordered head of it -- and the run
can be stopped at any point with an unbiased partial dataset in hand.

    nohup python scripts/xp_harvest.py --hours 168 > /tmp/xp_harvest.log 2>&1 &

It is safe to stop and restart at any time: the next invocation recomputes the
missing set from the block sidecars and continues from the same place in the
order.  Guards: it pauses when the archive gives nothing for a while, and it stops
if free disk falls below ``--min-free-gb``.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "data" / "raw" / "gaia_xp" / "harvest_blocks"
ORDER_PATH = ROOT / "data" / "raw" / "gaia_xp" / "harmonized_order.npy"
PROGRESS_PATH = ROOT / "data" / "raw" / "gaia_xp" / "harvest_progress.json"
#: DR3 -> DR4 id map.  The harmonized catalog is DR3, the XP products are DR4,
#: and the ids are **not** stable between releases: asking AIP for a DR3 id
#: matches a DR4 row only for the small fraction of stars whose id happened to
#: survive (measured: 17 of 400), which is why a harvest without this map found
#: about 1% of what it asked for.
MAP_PATH = ROOT / "data" / "raw" / "gaia_xp" / "dr3_to_dr4.npz"


def stored_ids(cache_dir: Path) -> set:
    """Every id already in the cache, from the small sidecar files."""
    found = set()
    if not cache_dir.exists():
        return found
    for sidecar in cache_dir.glob("block_*.ids.npy"):
        try:
            found.update(int(i) for i in np.load(sidecar))
        except Exception:  # noqa: BLE001 - a damaged sidecar just means less known
            continue
    return found


def free_gb(path: Path) -> float:
    return shutil.disk_usage(path).free / 1e9


def load_map(path: Path = MAP_PATH) -> dict:
    """DR3 id -> DR4 id, with ``-1`` for stars that have no DR4 counterpart.

    A ``-1`` is a real answer and is kept: it records that the star was looked
    at, so it is never mapped twice and the frontier advances past it.
    """
    if not path.exists():
        return {}
    with np.load(path) as stored:
        return dict(
            zip(stored["dr3_source_id"].tolist(), stored["source_id"].tolist())
        )


def save_map(mapping: dict, path: Path = MAP_PATH) -> None:
    keys = np.fromiter(mapping.keys(), dtype=np.int64, count=len(mapping))
    values = np.fromiter(mapping.values(), dtype=np.int64, count=len(mapping))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, dr3_source_id=keys, source_id=values)


def map_batch(batch, mapping: dict, map_block: int = 200) -> int:
    """Resolve **DR3 -> DR4** for these catalog ids, extending ``mapping``.

    Only probable matches are kept; a DR4 row that merely happens to be nearby
    belongs to a different star, and requesting it would quietly store somebody
    else's spectrum under our id.
    """
    from ssm.gaia_xp import GaiaArchive

    archive = GaiaArchive()
    found = archive.map_ids(list(batch))
    for dr3, dr4, probable in zip(
        found["dr3_source_id"].tolist(),
        found["source_id"].tolist(),
        found["probable_match"].tolist(),
    ):
        mapping[int(dr3)] = int(dr4) if probable else -1
    for star in batch:
        mapping.setdefault(int(star), -1)
    return sum(1 for star in batch if mapping[int(star)] > 0)


def write_progress(done: int, total: int, baseline: int, started: float,
                   batch_size: int, gained: int, resolved: Optional[int] = None) -> None:
    """Record where the harvest stands, so a watcher never has to guess.

    Called both when a batch finishes and, through ``prefetch_parallel``'s
    progress hook, every minute while it runs: a batch of 4000 ids can take hours
    because the archive serves ten spectra per call, and a file that only changes
    at batch boundaries looks exactly like a dead harvest.
    """
    elapsed = time.time() - started
    PROGRESS_PATH.parent.mkdir(parents=True, exist_ok=True)
    PROGRESS_PATH.write_text(
        json.dumps(
            {
                "updated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "stored": done,
                "total": int(total),
                "fraction": done / total,
                "missing": int(total - done),
                "elapsed_hours": elapsed / 3600.0,
                "rate_per_hour": (done - baseline) / (elapsed / 3600.0) if elapsed else 0.0,
                "last_batch": batch_size,
                "last_batch_gained": gained,
                "resolved": resolved,
                "free_gb": free_gb(ROOT),
            },
            indent=2,
        )
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0, help="seed of the catalog order")
    parser.add_argument("--batch", type=int, default=10000, help="ids per iteration")
    parser.add_argument("--plan", default="aip:3:1000,archive:1:6")
    parser.add_argument("--hours", type=float, default=168.0, help="give up after this long")
    parser.add_argument("--pause", type=float, default=30.0, help="seconds between batches")
    parser.add_argument("--min-free-gb", type=float, default=100.0)
    parser.add_argument("--max-empty", type=int, default=6, help="empty batches before backing off")
    parser.add_argument("--attempts", type=int, default=3, help="retries per request, short on purpose")
    parser.add_argument("--retry-wait", type=float, default=20.0)
    args = parser.parse_args()

    from ssm.priors import harmonized_order
    from ssm.xp_dispatch import prefetch_parallel

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if ORDER_PATH.exists():
        order = np.load(ORDER_PATH)
    else:
        print(f"{time.strftime('%H:%M:%S')} building the pseudorandom order (seed {args.seed})", flush=True)
        order = harmonized_order(args.seed)
        np.save(ORDER_PATH, order)
    total = len(order)
    print(f"{time.strftime('%H:%M:%S')} {total} stars in the catalog order", flush=True)

    baseline = len(stored_ids(CACHE_DIR))
    if baseline:
        print(f"{time.strftime('%H:%M:%S')} resuming with {baseline} stars already stored", flush=True)

    # Seed the map from what is already on disk before mapping anything: a stored
    # id is its own DR4 id, so the finished prefix can be marked resolved without
    # a single query.  Without this the harvest re-walks those positions at 4000
    # ids per slow batch instead of starting at the frontier.
    mapping = load_map()
    if baseline:
        stored_mask = np.isin(order, np.fromiter(stored_ids(CACHE_DIR), dtype=np.int64,
                                                 count=baseline))
        seeded = 0
        for star in order[stored_mask]:
            if int(star) not in mapping:
                mapping[int(star)] = int(star)
                seeded += 1
        if seeded:
            save_map(mapping)
            print(f"{time.strftime('%H:%M:%S')} seeded {seeded} stored ids into the map",
                  flush=True)

    preflight(order, mapping)

    deadline = time.time() + 3600.0 * args.hours
    empty_streak = 0
    started = time.time()

    while time.time() < deadline:
        if free_gb(ROOT) < args.min_free_gb:
            print(f"{time.strftime('%H:%M:%S')} stopping: free space below {args.min_free_gb} GB", flush=True)
            break

        have = stored_ids(CACHE_DIR)
        # ``mapping`` carries over between batches; it is the frontier.
        # The frontier is the *mapping*, not the block store: blocks hold DR4 ids
        # while the catalog holds DR3 ones, so intersecting them would keep every
        # star "missing" and ask for it again for ever.
        pending = np.asarray(
            [int(i) for i in order if int(i) not in mapping], dtype=np.int64
        )
        if not len(pending):
            print(f"{time.strftime('%H:%M:%S')} complete: all {total} stars are on disk", flush=True)
            break

        batch = pending[: args.batch]
        before = len(have)

        try:
            # A catalog id that is already on disk needs no lookup: we hold its
            # spectrum under that very id (that is how it got there).  Seeding the
            # map this way skips the re-walk over the finished prefix entirely,
            # which was 91k of the first 95k positions.
            for star in batch:
                if int(star) in have:
                    mapping[int(star)] = int(star)
            unresolved = np.asarray(
                [int(i) for i in batch if int(i) not in mapping], dtype=np.int64
            )
            mapped = map_batch(unresolved, mapping) if len(unresolved) else 0
            save_map(mapping)
        except Exception as exc:  # noqa: BLE001 - mapping must not end the harvest
            print(f"{time.strftime('%H:%M:%S')} mapping failed: {type(exc).__name__}: {exc}", flush=True)
            time.sleep(min(600.0, args.pause * 2))
            continue

        targets = [
            int(mapping[int(i)])
            for i in batch
            if mapping[int(i)] > 0 and int(mapping[int(i)]) not in have
        ]
        print(
            f"{time.strftime('%H:%M:%S')} mapped {mapped}/{len(unresolved)} new ids "
            f"of this batch of {len(batch)} "
            f"({len(mapping)}/{total} resolved so far)",
            flush=True,
        )
        if not targets:
            continue

        def report(cached: int) -> None:
            """Mid-batch progress: how many of this batch have landed so far."""
            write_progress(
                before + cached,
                total,
                baseline,
                started,
                len(batch),
                cached,
                resolved=len(load_map()),
            )

        try:
            prefetch_parallel(
                targets,
                plan=args.plan,
                cache_dir=CACHE_DIR,
                idle_timeout=90.0,
                map_path=MAP_PATH,
                client_kwargs={"attempts": args.attempts, "wait": args.retry_wait},
                progress=report,
            )
        except Exception as exc:  # noqa: BLE001 - a batch must not end the harvest
            # The supervisor restarts this script if it ever dies; this keeps the
            # common cases (no credentials, archive refusing, a worker crash) from
            # needing that, so the run keeps making progress on its own.
            print(f"{time.strftime('%H:%M:%S')} batch failed: {type(exc).__name__}: {exc}", flush=True)
            empty_streak += 1
            time.sleep(min(600.0, args.pause * (2 ** empty_streak)))
            if empty_streak >= args.max_empty:
                print(f"{time.strftime('%H:%M:%S')} stopping after repeated batch failures", flush=True)
                break
            continue
        have = stored_ids(CACHE_DIR)
        gained = len(have) - before
        done = len(have)
        elapsed = time.time() - started

        write_progress(done, total, baseline, started, len(batch), gained,
                       resolved=len(load_map()))
        rate = (done - baseline) / (elapsed / 3600.0) if elapsed else 0.0
        if yield_is_suspicious(gained, len(targets)):
            print(
                f"{time.strftime('%H:%M:%S')} WARNING: only {gained} of "
                f"{len(targets)} requested spectra came back "
                f"({100.0 * gained / max(1, len(targets)):.0f}%).  If every batch "
                "looks like this, the ids are not mapped into the release the "
                "provider serves.",
                flush=True,
            )
        eta = (total - done) / rate if rate > 0 else float("inf")
        print(
            f"{time.strftime('%H:%M:%S')} {done}/{total} stored "
            f"({100.0 * done / total:.3f}%), this batch +{gained}/{len(batch)}, "
            f"{rate:.0f}/h, eta {eta:.1f} h, free {free_gb(ROOT):.0f} GB",
            flush=True,
        )

        if gained == 0:
            empty_streak += 1
            backoff = min(600.0, args.pause * (2 ** empty_streak))
            print(f"{time.strftime('%H:%M:%S')} nothing came back; backing off {backoff:.0f} s", flush=True)
            time.sleep(backoff)
            if empty_streak >= args.max_empty:
                print(f"{time.strftime('%H:%M:%S')} providers are down; stopping for now", flush=True)
                break
        else:
            empty_streak = 0
            time.sleep(args.pause)

    return 0


if __name__ == "__main__":
    sys.exit(main())


#: A batch that returns less than this fraction of what it asked for means the ids
#: do not exist in the release the provider serves -- the DR3/DR4 trap that cost a
#: night of harvesting.  Small batches are exempt: they are queue remainders.
MIN_YIELD = 0.5
MIN_YIELD_SAMPLE = 100


def yield_is_suspicious(gained: int, asked: int) -> bool:
    """True when far less came back than was asked for."""
    return asked >= MIN_YIELD_SAMPLE and gained < MIN_YIELD * asked


def preflight(order, mapping: dict, sample: int = 200) -> None:
    """Refuse to run unless catalog ids actually resolve into the XP release.

    The harvest spent a night asking AIP for DR3 ids, which match DR4 rows only
    for the few percent of stars whose id survived the release.  Nothing failed:
    batches were submitted, a trickle of spectra arrived, and the store grew.  A
    single check of the request-to-return ratio would have caught it on the first
    batch, so it is now checked before any work starts.
    """
    trial = [int(i) for i in order[:sample]]
    if not trial:
        return
    scratch = dict(mapping)
    resolved = map_batch(trial, scratch)
    if resolved < MIN_YIELD * len(trial):
        print(
            f"preflight failed: only {resolved}/{len(trial)} catalog ids resolve to "
            "DR4.  The harvest would ask for ids that cannot match -- refusing to "
            "run.  Check the DR3 -> DR4 mapping before restarting.",
            flush=True,
        )
        raise SystemExit(2)
    print(
        f"{time.strftime('%H:%M:%S')} preflight ok: {resolved}/{len(trial)} catalog "
        "ids resolve into the XP release",
        flush=True,
    )
