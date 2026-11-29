#!/bin/bash
# Fetch from a user's local copy (read-only: only ever read) into the tmp download dir: archives are extracted from the
# user folder straight into <out dir>, other files copied. Never extracts into the user folder.
# usage: [FLATTEN=1] fetch_usercopy.sh <user copy dir> <out dir>      (FLATTEN=1: every file by its basename)
set -e
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
[ $# -eq 2 ] || { echo "usage: fetch_usercopy.sh <user copy dir> <out dir>" >&2; exit 2; }
args=(); [ "$FLATTEN" = 1 ] && args+=(--flatten)
"$CNSP_PY" -I "$HERE/fetch_tools.py" usercopy "$1" "$2" "${args[@]}"
echo "fetch ok $(date)"
