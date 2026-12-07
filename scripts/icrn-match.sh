#!/bin/bash
# Full-song match on the ICRN GPU slice. Results go to the persistent home folder; the
# search checkpoints every 100 images, so rerunning this resumes it.
# Usage: scripts/icrn-match.sh [sources file] [output dir] [samples per band]
set -eu
cd "$(dirname "$0")/.."
SOURCES_FILE=${1:-sources-diverse.json}
OUT=${2:-$HOME/pa-out/full-song-colour}
SAMPLES=${3:-16384}
mkdir -p "$OUT"
export PATHAPPLE_SOURCES=$PWD/$SOURCES_FILE PATHAPPLE_PLANES=overview PATHAPPLE_STRETCH=1.6
echo "== $(date) match $SOURCES_FILE samples=$SAMPLES"
.venv/bin/python -u -m pathapple match --start 0 --seconds 232 --fps 30 --samples "$SAMPLES" \
  --device cuda --workers 12 --output "$OUT"
echo "== $(date) done"
