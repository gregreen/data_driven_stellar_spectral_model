#!/usr/bin/env bash
# Build a training dataset from every star whose Gaia XP spectrum we have.
#
#   scripts/build_xp_dataset.sh
#
# Environment (all optional):
#   SSM_PRIORS        default data/priors/priors_xp318k.h5
#   SSM_TRAINING_DIR  default data/training_xp318k
#   SSM_OBSERVATIONS  default data/observations_xp318k.h5
#   BLOCK             positions per TAP upload (default 2000)
#   LOG               log file (default /tmp/build_xp_dataset.log)
#   SURVEYS           space-separated list to prepare
#
# Pan-STARRS1 is *not* fetched: MAST's crossmatch endpoint is returning HTTP 500,
# so the GAVO table already on disk is reused (scripts/reuse_panstarrs_gavo.py).
# Every other survey is re-downloaded, because the quality cuts live in the
# survey modules and the fetched columns they need were not stored before.
set -u
cd "$(dirname "$0")/.."

export SSM_PRIORS=${SSM_PRIORS:-data/priors/priors_xp318k.h5}
export SSM_TRAINING_DIR=${SSM_TRAINING_DIR:-data/training_xp318k}
export SSM_OBSERVATIONS=${SSM_OBSERVATIONS:-data/observations_xp318k.h5}
BLOCK=${BLOCK:-2000}
LOG=${LOG:-/tmp/build_xp_dataset.log}
SURVEYS=${SURVEYS:-"sdss twomass unwise jplus decaps glimpse vvv"}

say() { echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*" | tee -a "$LOG"; }
run() { say "$*"; if "$@" >>"$LOG" 2>&1; then say "  ok: $1 $2"; else say "  FAILED ($?): $*"; fi; }

mkdir -p "$SSM_TRAINING_DIR"
say "priors=$SSM_PRIORS training=$SSM_TRAINING_DIR observations=$SSM_OBSERVATIONS"

# 1. Priors: positions, parallaxes and Gaia photometry for the harvested stars.
if [ -f "$SSM_PRIORS" ]; then
  say "priors exist, not rebuilding: $SSM_PRIORS"
else
  run .venv/bin/python -u scripts/build_xp_priors.py --out "$SSM_PRIORS" --block-size "$BLOCK" --force
fi

# 2. Pan-STARRS1 from the table already on disk.
if [ -f "$SSM_TRAINING_DIR/panstarrs/panstarrs.h5" ]; then
  say "panstarrs exists, not reusing again"
else
  run .venv/bin/python -u scripts/reuse_panstarrs_gavo.py --force
fi

# 3. Every other survey, with the current quality cuts.
for key in $SURVEYS; do
  if [ -f "$SSM_TRAINING_DIR/$key/$key.h5" ]; then
    say "$key exists, skipping"
    continue
  fi
  run .venv/bin/ssm prepare "$key" --block-size "$BLOCK"
done

# 4. Overview figure for the reused PS1 table (prepare did not run for it).
run .venv/bin/ssm prepare panstarrs --plots-only

# 5. The joint observation table.
run .venv/bin/ssm build-observations --force

say "done"
