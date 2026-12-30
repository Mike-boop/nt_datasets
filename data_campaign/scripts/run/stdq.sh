#!/bin/bash
# Standardisation queue. For each spec line (README.md): claim the dataset, wait for the size gate, optionally fetch,
# standardise with $CNSP_REPO's code (default sink) into R/<d>/run2/standardised, run the completeness check, and write
# the terminal marker: STANDARDISED.ok, or FAILED_fetch.txt / FAILED_standardise.txt (log tail). Validation is valq.py.
# usage: stdq.sh <spec file> [pid to wait for first]
# Resumable: rerun the same command (markers and claims skip finished/claimed datasets; the sink skips written trials).
# Stop after the current dataset: touch $CNSP_REVIEW/STOP_QUEUES (remove it before restarting).
# Env: LIMIT_GB (size gate, default 930), CNSP_CHECK_COUNTS (completeness command, default check_counts.py).
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
SPEC=$1; LIMIT_GB=${LIMIT_GB:-930}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-2} MKL_NUM_THREADS=${MKL_NUM_THREADS:-2} MNE_DONTWRITE_HOME=true
[ -f "$SPEC" ] || { echo "usage: stdq.sh <spec file> [pid]" >&2; exit 2; }
if [ -n "$2" ]; then while kill -0 "$2" 2>/dev/null; do sleep 30; done; fi
tail_fail() { tail -n 40 "$1" > "$2"; }  # tail_fail <log> <marker>
record_size() {
  SZ record "$1" > /dev/null || {
    echo "=== $1 size measurement failed: stopping queue" >&2
    RL release "$1"
    exit 1
  }
}
while IFS=$'\x1f' read -r d src fetch std vonly stdargs <&3; do
  stop_requested && { echo "=== STOP_QUEUES present: stopping before $d"; break; }
  [ "$vonly" = 1 ] && continue
  run=$R/$d/$CNSP_RUN; mkdir -p "$run"
  if [ -f "$run/STANDARDISED.ok" ] || [ -f "$run/STANDARDISED" ]; then
    echo "=== $d already standardised"; continue
  fi
  RL claim "$d" --pid $$
  case $? in
    0) ;;
    3) echo "=== $d claimed by another queue: skipped"; continue ;;
    *) echo "=== $d claim failed" >&2; exit 1 ;;
  esac
  rm -f "$run/FAILED_fetch.txt" "$run/FAILED_standardise.txt"
  echo "$src" > "$run/DOWNLOAD_DIR"
  # shared download: wait for the earlier spec line that fetches it (or inherit its failure)
  while :; do
    dep=$(RL dep-state "$SPEC" "$d")
    [ "$dep" = wait ] && { stop_requested && break 2; sleep 60; continue; }
    [ "$dep" = ready ] || [ "$dep" = failed ] || { echo "dep-state error for $d" >&2; exit 1; }
    break
  done
  if [ "$dep" = failed ]; then
    echo "shared download failed (see the fetching dataset's FAILED_fetch.txt)" > "$run/FAILED_fetch.txt"
    echo "=== $d shared download failed"; RL release "$d"; continue
  fi
  while :; do
    SZ gate --limit "$LIMIT_GB" > "$run/.gate" 2>&1; g=$?
    [ $g -eq 0 ] && break
    [ $g -ne 1 ] && { echo "=== size gate error: $(cat "$run/.gate")" >&2; RL release "$d"; exit 1; }
    echo "=== $d: $(cat "$run/.gate"): waiting (prune) $(date)"; sleep 600
    stop_requested && { RL release "$d"; break 2; }
  done
  if [ -n "$fetch" ]; then
    echo "=== $d fetch start $(date)"
    if bash -c "$fetch" >> "$run/fetch.log" 2>&1; then
      touch "$run/FETCHED"; record_size "$d"
      echo "=== $d fetch done $(date)"
    else
      tail_fail "$run/fetch.log" "$run/FAILED_fetch.txt"   # terminal marker: valq and prune treat it as settled
      echo "=== $d fetch FAILED $(date)"; RL release "$d"; continue
    fi
  fi
  echo "=== $d standardise start $(date)"
  read -r -a std_extra <<< "$stdargs"  # spec option std_args (e.g. --layout continuous), split on whitespace
  run_module "$CNSP_REPO" nt_datasets.standardise.format_dataset "$d" "$src" "$run/standardised" "${std_extra[@]}" \
    >> "$run/standardise.log" 2>&1
  rc=$?
  record_size "$d"
  echo "=== $d standardise exit $rc $(date)"
  if [ $rc -eq 0 ]; then
    if [ -n "$CNSP_CHECK_COUNTS" ]; then $CNSP_CHECK_COUNTS "$d" "$src" "$run/standardised" > "$run/counts.txt" 2>&1
    else "$CNSP_PY" -I "$HERE/check_counts.py" "$d" "$src" "$run/standardised" > "$run/counts.txt" 2>&1; fi
    c=$(tail -n 1 "$run/counts.txt"); echo "=== $c"
    if echo "$c" | grep -q -- "-> OK"; then touch "$run/STANDARDISED.ok"; else echo "$c" > "$run/FAILED_standardise.txt"; fi
  else
    tail_fail "$run/standardise.log" "$run/FAILED_standardise.txt"
  fi
  RL release "$d"
done 3< <(RL spec-lines "$SPEC")  # fd 3: commands inside the loop must not eat the spec
echo "=== queue done $(date)"
