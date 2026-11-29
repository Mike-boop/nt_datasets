#!/bin/bash
# fetch_registry.sh, repeated (up to 4 passes, 5 min apart, WORKERS=1 after the first) until no file's last entry in
# download_log.tsv is 'failed' (the downloader can return success with failed files, e.g. OSF HTTP 429).
# Exits non-zero when files still fail: stdq.sh then writes FAILED_fetch.txt (a terminal marker for valq and prune).
# usage: fetch_reg_check.sh <download dir> <key> [<key> ...]
out=$1
for pass in 1 2 3 4; do
  "$(dirname "${BASH_SOURCE[0]}")/fetch_registry.sh" "$@" || exit 1
  [ -f "$out/download_log.tsv" ] || { echo "no download_log.tsv in $out"; exit 1; }
  n=$(awk -F'\t' 'NR>1 {last[$3]=$2} END {for (f in last) if (last[f]=="failed") n++; print n+0}' "$out/download_log.tsv")
  echo "pass $pass: $n files failed"
  [ "$n" -eq 0 ] && exit 0
  export WORKERS=1; sleep "${RETRY_PAUSE:-300}"
done
echo "still failing after 4 passes"; exit 1
