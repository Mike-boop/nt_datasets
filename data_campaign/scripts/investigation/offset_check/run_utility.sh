#!/bin/bash
# Utility study: --update-offset ('trf' offset) on COPIES of run-2 validation.json, one dataset at a time (resumable).
# usage: CNSP_REVIEW=<scratch review root> [PY="<python> -I"] run_utility.sh <dataset> ...
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
R=${CNSP_REVIEW:?set CNSP_REVIEW to the scratch review root}
U=$R/phase_offsets/utility
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-python -I}
cd "$HERE/../../../.."  # repository root
for d in "$@"; do
  sd=$R/$d/run2/standardised; [ -d $sd ] || sd=$R/$d/standardised
  extra=""; [ $d = fuglsang2020 ] && extra="--ns-type eeg"
  mkdir -p $U/$d
  if [ -f $U/$d/validation.json ] && grep -q '"offset_update"' $U/$d/validation.json; then echo "skip $d"; continue; fi
  cp $R/$d/run2/validation/validation.json $U/$d/validation.json
  echo "== $d $(date +%T) $sd"
  /usr/bin/time -v $PY "$HERE/val.py" $d --standardised-dir $sd --picks eeg --reference average \
     $extra --n-jobs 4 --json $U/$d/validation.json --update-offset > $U/$d/run.log 2>&1
  echo "   exit $? $(date +%T) $(grep -E 'Elapsed|User time|System time|Maximum resident' $U/$d/run.log | tr -s ' ' | tr '\n' ';')"
done
echo UDONE
