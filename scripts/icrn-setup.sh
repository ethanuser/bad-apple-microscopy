#!/bin/bash
# Bank inputs on ICRN's local scratch disk (/tmp, wiped when the server stops), checked
# against the Mac's micrographs.json. Usage: scripts/icrn-setup.sh [sources file]
set -eu
cd "$(dirname "$0")/.."
SOURCES_FILE=${1:-sources-diverse.json}
mkdir -p /tmp/pa/assets
[ -e assets ] || ln -s /tmp/pa/assets assets
cp data/micrographs.json data/micrographs.mac.json
export PATHAPPLE_SOURCES=$PWD/$SOURCES_FILE PATHAPPLE_PLANES=overview
echo "== $(date) overviews and video"
.venv/bin/python -c "from pathapple.inputs import fetch; fetch()"
echo "== $(date) micrographs"
.venv/bin/python scripts/build_micrographs.py --em-slices 6
# A few conversions round differently on x86: carry the Mac's hashes (checked, bounded).
.venv/bin/python scripts/sync_micrograph_hashes.py data/micrographs.json data/micrographs.mac.json
sha256sum data/micrographs.json data/micrographs.mac.json
echo "== $(date) planes, pen marks and colourfulness"
.venv/bin/python -c "from pathapple.geometry import load_slides; print(len(load_slides()), 'images ready')"
echo "== $(date) setup done"
