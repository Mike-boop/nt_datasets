#!/bin/bash
# Validate one standardised dir with $CNSP_VALIDATOR_REPO's validator (--save-trfs); started by valq.py, also usable alone.
# usage: validate_one.sh <dataset> <standardised dir> <out dir> [validator args...]
# Not resumable inside a run (one process per dataset and montage); rerun the same command to redo it.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
d=$1; std=$2; out=$3; shift 3
mkdir -p "$out"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MNE_DONTWRITE_HOME=true
echo "=== validate start $(date) $d $std $* (validator $(git -C "$CNSP_VALIDATOR_REPO" rev-parse --short HEAD 2>/dev/null))"
run_module "$CNSP_VALIDATOR_REPO" cnsp_datasets.validate "$d" --standardised-dir "$std" --save-trfs \
    --json "$out/validation.json" --fig-dir "$out" "$@"
rc=$?
echo "=== validate exit $rc $(date)"
exit $rc
