"""Download the photometric surveys for every harmonized star, resumably.

Stages, in order:

1. **priors** -- Gaia positions, parallaxes and integrated photometry for every id
   in the harmonized catalog, into ``data/priors/priors_all.h5``.  Every survey
   crossmatch is defined against these rows (``star_index`` indexes them), so this
   has to come first.
2. **surveys** -- ``prepare_survey`` for each of the eight surveys, into
   ``data/training_all/<survey>/``.

Each stage is resumable, but at different granularities.  A survey block is its
own file (``data/interim/surveys/<key>/blocks/block_NNNNN.h5``), written the
moment it arrives, so a survey restarts at the block it stopped on.  The priors
stage is resumable through the per-query TAP cache (``data/interim/tap/``): a
restart replays finished queries from disk instead of the network.

    nohup python scripts/survey_harvest.py --hours 336 > /tmp/survey_harvest.log 2>&1 &

Progress is written to ``data/interim/survey_harvest.json`` after every stage and
every survey, so the state of the run is visible without reading the log.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

#: Where the all-star priors and survey products go.  These must be set before
#: ``ssm.config`` is imported, because it reads them at import time.
PRIORS_ALL = ROOT / "data" / "priors" / "priors_all.h5"
TRAINING_ALL = ROOT / "data" / "training_all"
PROGRESS = ROOT / "data" / "interim" / "survey_harvest.json"

os.environ.setdefault("SSM_PRIORS", str(PRIORS_ALL))
os.environ.setdefault("SSM_TRAINING_DIR", str(TRAINING_ALL))


def free_gb() -> float:
    return shutil.disk_usage(ROOT).free / 1e9


def write_progress(**fields) -> None:
    PROGRESS.parent.mkdir(parents=True, exist_ok=True)
    fields.setdefault("updated", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    existing = {}
    if PROGRESS.exists():
        try:
            existing = json.loads(PROGRESS.read_text())
        except Exception:  # noqa: BLE001
            existing = {}
    existing.update(fields)
    PROGRESS.write_text(json.dumps(existing, indent=2))


def stage_priors(force: bool = False, block_size: int = 5000) -> bool:
    """Priors for every harmonized star."""
    from ssm.priors import build_priors, _read_harmonized_ids

    if PRIORS_ALL.exists() and not force:
        print(f"{time.strftime('%H:%M:%S')} priors already at {PRIORS_ALL}", flush=True)
        return True
    ids = _read_harmonized_ids()
    print(
        f"{time.strftime('%H:%M:%S')} priors for {len(ids)} stars "
        f"({-(-len(ids) // block_size)} TAP blocks of {block_size}, cached per query)",
        flush=True,
    )
    started = time.time()
    build_priors(
        source_ids=ids,
        out=PRIORS_ALL,
        block_size=block_size,
        force=force,
    )
    print(
        f"{time.strftime('%H:%M:%S')} priors done in {(time.time() - started) / 60:.1f} min",
        flush=True,
    )
    return True


def stage_survey(key: str, block_size: int, force: bool, plots: bool) -> bool:
    from ssm.config import survey_path
    from ssm.prepare import prepare_survey

    target = survey_path(key)
    if target.exists() and not force:
        print(f"{time.strftime('%H:%M:%S')} {key}: already prepared at {target}", flush=True)
        return True

    print(f"{time.strftime('%H:%M:%S')} {key}: preparing", flush=True)
    started = time.time()
    prepare_survey(key, block_size=block_size, force=force, make_plots=plots)
    print(
        f"{time.strftime('%H:%M:%S')} {key}: done in {(time.time() - started) / 60:.1f} min",
        flush=True,
    )
    return True


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hours", type=float, default=336.0)
    parser.add_argument("--block-size", type=int, default=5000,
                    help="stars per survey query")
    parser.add_argument("--priors-block-size", type=int, default=20000,
                    help="stars per Gaia query; the ADQL overhead dominates, so bigger is cheaper")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--plots", action="store_true", help="draw overview plots (slow at this size)")
    parser.add_argument("--min-free-gb", type=float, default=200.0)
    parser.add_argument("--parallel", action="store_true", default=True,
                    help="run the surveys side by side (they use different services)")
    parser.add_argument("--no-parallel", dest="parallel", action="store_false")
    parser.add_argument("--only", default=None, help="one survey key, or 'priors'")
    parser.add_argument("--retries", type=int, default=5, help="attempts per stage")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    from ssm import registry

    deadline = time.time() + 3600.0 * args.hours
    stages = []
    if args.only in (None, "priors"):
        stages.append("priors")
    keys = [spec.key for spec in registry.SURVEYS]
    if args.only and args.only != "priors":
        keys = [args.only]
    if args.only != "priors":
        stages.extend(keys)

    # Priors first and alone: every survey crossmatch indexes into that table.
    if "priors" in stages:
        stage = "priors"
        for attempt in range(1, args.retries + 1):
            write_progress(stage=stage, attempt=attempt)
            try:
                started = time.time()
                stage_priors(force=args.force and attempt == 1, block_size=args.priors_block_size)
                write_progress(stage=stage, attempt=attempt, ok=True,
                               finished=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                               minutes=round((time.time() - started) / 60.0, 1))
                break
            except Exception as exc:  # noqa: BLE001
                print(f"{time.strftime('%H:%M:%S')} priors attempt {attempt} failed: "
                      f"{type(exc).__name__}: {exc}", flush=True)
                write_progress(stage=stage, attempt=attempt, error=str(exc)[:400])
                time.sleep(min(900.0, 60.0 * attempt))
        stages = [s for s in stages if s != "priors"]

    # Then the surveys, each against its own service and its own block store.
    if stages and args.parallel:
        import subprocess

        running = {}
        for key in stages:
            log_path = ROOT / "data" / "interim" / f"log_{key}.txt"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            handle = open(log_path, "a")
            command = [sys.executable, "-c",
                       "import logging; logging.basicConfig(level=logging.INFO, "\
                       "format='%(asctime)s %(levelname)s %(message)s', datefmt='%H:%M:%S'); "\
                       "from ssm.prepare import prepare_survey; "
                       f"prepare_survey({key!r}, block_size={args.block_size}, "
                       f"force={bool(args.force)}, make_plots={bool(args.plots)})"]
            running[key] = (subprocess.Popen(command, stdout=handle, stderr=handle), handle, attempt_count := 1)
            print(f"{time.strftime('%H:%M:%S')} started {key} (pid {running[key][0].pid})", flush=True)
        while running and time.time() < deadline:
            for key, (process, handle, tries) in list(running.items()):
                code = process.poll()
                if code is None:
                    continue
                handle.close()
                if code == 0:
                    print(f"{time.strftime('%H:%M:%S')} {key}: finished", flush=True)
                    write_progress(**{f"{key}_finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
                    running.pop(key)
                elif tries < args.retries:
                    print(f"{time.strftime('%H:%M:%S')} {key}: crashed ({code}), restarting", flush=True)
                    log_path = ROOT / "data" / "interim" / f"log_{key}.txt"
                    handle = open(log_path, "a")
                    command = [sys.executable, "-c",
                               "import logging; logging.basicConfig(level=logging.INFO, "\
                       "format='%(asctime)s %(levelname)s %(message)s', datefmt='%H:%M:%S'); "\
                       "from ssm.prepare import prepare_survey; "
                               f"prepare_survey({key!r}, block_size={args.block_size}, "
                               f"force=False, make_plots={bool(args.plots)})"]
                    running[key] = (subprocess.Popen(command, stdout=handle, stderr=handle), handle, tries + 1)
                else:
                    print(f"{time.strftime('%H:%M:%S')} {key}: giving up after {tries} attempts", flush=True)
                    write_progress(**{f"{key}_failed": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
                    running.pop(key)
            time.sleep(20)
        for key, (process, handle, _) in running.items():
            print(f"{time.strftime('%H:%M:%S')} {key}: still running at the deadline", flush=True)
            handle.close()
        return 0

    for stage in stages:
        if time.time() > deadline:
            print(f"{time.strftime('%H:%M:%S')} out of time", flush=True)
            break
        if free_gb() < args.min_free_gb:
            print(f"{time.strftime('%H:%M:%S')} low on space ({free_gb():.0f} GB)", flush=True)
            break

        for attempt in range(1, args.retries + 1):
            write_progress(stage=stage, attempt=attempt)
            try:
                started = time.time()
                if stage == "priors":
                    stage_priors(force=args.force and attempt == 1, block_size=args.priors_block_size)
                else:
                    stage_survey(stage, args.block_size, args.force and attempt == 1, args.plots)
                write_progress(
                    stage=stage,
                    attempt=attempt,
                    ok=True,
                    finished=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    minutes=round((time.time() - started) / 60.0, 1),
                )
                break
            except Exception as exc:  # noqa: BLE001 - a stage must not end the run
                print(
                    f"{time.strftime('%H:%M:%S')} {stage} attempt {attempt} failed: "
                    f"{type(exc).__name__}: {exc}",
                    flush=True,
                )
                write_progress(stage=stage, attempt=attempt, error=str(exc)[:400])
                if attempt == args.retries:
                    print(f"{time.strftime('%H:%M:%S')} {stage}: giving up for now", flush=True)
                time.sleep(min(900.0, 60.0 * attempt))

    print(f"{time.strftime('%H:%M:%S')} run finished; see {PROGRESS}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
