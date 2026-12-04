#!/usr/bin/env bash
# Keep the XP harvest running until the catalog is exhausted.
#
# The harvester is resumable: every batch lands in its own block, and progress is
# recomputed from the block sidecars, so a restart costs nothing but the spectra
# that were in flight.  That is what makes a dumb restart loop the right
# supervisor -- no lock files, no state to reconcile, and an out-of-memory kill or
# a dropped connection costs a couple of minutes rather than the night.
#
#     setsid nohup scripts/harvest_supervisor.sh "aip:5:1000,archive:2:10" \
#         > /tmp/xp_harvest_supervised.log 2>&1 < /dev/null &
#
# It stops only when the harvester itself reports that every star is on disk.

set -u

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PLAN="${1:-aip:5:1000,archive:2:10}"
HOURS="${2:-336}"
LOG=/tmp/xp_harvest_supervised.log

cd "$ROOT" || exit 1

restarts=0
while true; do
    echo "$(date -u +%H:%M:%S) starting the harvest (plan $PLAN, restart $restarts)"
    .venv/bin/python scripts/xp_harvest.py \
        --batch 4000 \
        --plan "$PLAN" \
        --hours "$HOURS" \
        --pause 20 \
        --min-free-gb 200 \
        --attempts 3 \
        --retry-wait 30

    status=$?
    # Exit 2 is the harvest refusing to run (preflight: ids do not resolve into
    # the release).  Restarting would only repeat the refusal, so stop and shout.
    if [ "$status" -eq 2 ]; then
        echo "$(date -u +%H:%M:%S) preflight refused to run; supervisor stopping"
        break
    fi

    # A clean exit after a "complete" line means there is nothing left to fetch.
    if [ "$status" -eq 0 ] && grep -q "complete: all" "$LOG" 2>/dev/null; then
        echo "$(date -u +%H:%M:%S) catalog exhausted; supervisor stopping"
        break
    fi

    restarts=$((restarts + 1))
    echo "$(date -u +%H:%M:%S) harvester exited with $status; restarting in 60 s"
    sleep 60
done
