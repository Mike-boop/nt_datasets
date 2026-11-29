#!/bin/bash
# Download registry entries (dataset.json "downloads" keys; never Zenodo keys: those come from woody, fetch_woody.sh)
# into one directory with the repo downloader (resumable, checksums verified where the source gives them, archives
# extracted). Each key is tried 4 times. INCLUDE / EXCLUDE: space-separated glob patterns on the file names (as placed),
# applied on top of the registry entry's own filters, e.g. a pilot subset INCLUDE="sub-01/* stimuli/* participants.tsv".
# usage: [WORKERS=n] [READ_TIMEOUT=s] [INCLUDE=..] [EXCLUDE=..] fetch_registry.sh <download dir> <key> [<key> ...]
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
out=$1; shift
for key in "$@"; do
  "$CNSP_PY" -I - "$key" <<'PY'
import glob, json, os, sys
for f in glob.glob(os.environ["CNSP_REPO"] + "/cnsp_datasets/datasets/*/dataset.json"):
    d = json.load(open(f)).get("downloads", {}).get(sys.argv[1])
    if d and d.get("source") == "zenodo":
        sys.exit(0)
sys.exit(1)
PY
  case $? in 0) echo "refusing Zenodo key $key (use fetch_woody.sh)"; exit 2;; 1) ;; *) echo "registry check failed"; exit 1;; esac
  ok=0
  for attempt in 1 2 3 4; do
    echo "=== $key attempt $attempt $(date)"
    "$CNSP_PY" -I -u - "$key" "$out" <<'PY' && { ok=1; break; }
import os, sys
sys.path.insert(0, os.environ["CNSP_REPO"])
from cnsp_datasets.download import download_dataset
timeout = os.environ.get("READ_TIMEOUT")
download_dataset(dataset_name=sys.argv[1], download_dir=sys.argv[2], max_workers=int(os.environ.get("WORKERS", 2)),
                 retries=5, skip_existing=True, extract_archives=True, verify_checksum=True,
                 read_timeout=float(timeout) if timeout else None,
                 include=os.environ.get("INCLUDE", "").split(), exclude=os.environ.get("EXCLUDE", "").split())
PY
    sleep 60
  done
  [ $ok = 1 ] || { echo "=== $key FAILED"; exit 1; }
done
echo "fetch ok $(date)"
