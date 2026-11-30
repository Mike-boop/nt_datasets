#!/bin/bash
# Copy a Zenodo record from the woody mirror (never from Zenodo: this server is blocked) into R/<d>/run2/download (or
# $DOWNLOAD), check md5 (MD5SUMS in the record), and extract its archives in place (fetch_tools.py; archives are kept
# until the dataset has validated, then pruned with the raw data).
# usage: [PER_ZIP=1] [RECURSIVE=1] [DOWNLOAD=dir] fetch_woody.sh <dataset> <record> [archive names to skip...]
# Settings: CNSP_WOODY_HOST, CNSP_WOODY_ROOT (record folder = $ROOT/<dataset>/<record>/; machine-specific, README.md).
# PER_ZIP=1 extracts each archive into a folder named after it; RECURSIVE=1 also extracts archives found inside.
set -e
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
[ $# -ge 2 ] || { echo "usage: fetch_woody.sh <dataset> <record> [skip...]" >&2; exit 2; }
d=$1; rec=$2; shift 2
out=${DOWNLOAD:-$R/$d/$CNSP_RUN/download}
mkdir -p "$out"
rsync -a -4 -e "ssh -4 -o BatchMode=yes" "$CNSP_WOODY_HOST:$CNSP_WOODY_ROOT/$d/$rec/" "$out/"
(cd "$out" && md5sum -c --quiet MD5SUMS)
args=(); [ "$PER_ZIP" = 1 ] && args+=(--per-zip); [ "$RECURSIVE" = 1 ] && args+=(--recursive)
[ $# -gt 0 ] && args+=(--skip "$@")
"$CNSP_PY" -I "$HERE/fetch_tools.py" extract "$out" "${args[@]}"
echo "fetch ok $(date)"
