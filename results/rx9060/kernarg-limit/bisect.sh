#!/usr/bin/env bash
# bisect.sh <lo> <hi> <step>: <lo> bytes works, <hi> does not; find the largest working size, a multiple of <step>, by building and launching
# one scratch executable per probe (one launch each, only while no CI job runs). Each probe is logged in bisect.log.
set -u
K=/home/cudeiro/rocm-fkl-benchmarks/tmp/kernarg-limit; cd $K
probe() {
  local n=$1 rc out
  bash build.sh $n > log/probe_build_$n.txt 2>&1
  [ -x bin/kernarg_$n ] || { echo "COMPILE-FAIL"; return; }
  while ps -eo args | grep -q '^[^ ]*Runner\.Worker'; do sleep 30; done
  timeout 120 bin/kernarg_$n > run/run_$n.txt 2>&1; rc=$?
  out=$(head -c 400 run/run_$n.txt)
  if [ $rc = 0 ]; then echo "OK"
  elif [ $rc = 139 ]; then echo "CRASH(SIGSEGV)"
  elif echo "$out" | grep -q 'values WRONG'; then echo "WRONG(rc=$rc)"
  else echo "ERROR(rc=$rc): $out"; fi
}
lo=$1; hi=$2; step=$3
echo "=== bisect lo=$lo hi=$hi step=$step $(date -u +%T)" >> bisect.log
while [ $((hi - lo)) -gt $step ]; do
  mid=$(( (lo + hi) / 2 / step * step )); [ $mid -le $lo ] && mid=$((lo + step))
  r=$(probe $mid)
  echo "$mid $r" | tee -a bisect.log
  case "$r" in OK) lo=$mid;; *) hi=$mid;; esac
done
echo "largest working: $lo bytes (kernarg segment $((lo + 8))); smallest failing: $hi bytes (kernarg segment $((hi + 8)))" | tee -a bisect.log
