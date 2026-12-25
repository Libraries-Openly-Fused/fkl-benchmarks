#!/usr/bin/env bash
# rerun.sh: the four runs of 2026-11-09 with HSA_KERNARG_POOL_SIZE = 64 MiB whose exit status was not recorded that day, three times each,
# with the executables of that day (binaries.sha256). Not a timing.
set -u
K=/home/cudeiro/rocm-fkl-benchmarks/tmp/kernarg-limit; O=$(cd "$(dirname "$0")" && pwd)/run-2026-12-25; mkdir -p $O
ulimit -c 0   # no core dumps
echo "host stack limit: $(ulimit -s) KB; kernel $(uname -r); amdgpu $(cat /sys/module/amdgpu/version)"
echo "runtime: $(sha256sum $(readlink -f /opt/rocm/core-10.1/lib/libamdhip64.so.7))"
for rep in 1 2 3; do
  for exe in kernarg_4194304 multi_3932152_x2 multi_1048576_x16 kernarg_16777216; do
    while ps -eo args | grep -q '^[^ ]*Runner\.Worker'; do sleep 30; done   # no launch while a CI job runs
    HSA_KERNARG_POOL_SIZE=67108864 timeout 120 $K/bin/$exe > $O/pool64M_${exe}_rep$rep.txt 2>&1; rc=$?
    echo "$(date -u +%FT%TZ) pool 64 MiB, $exe, rep $rep: exit $rc :: $(cat $O/pool64M_${exe}_rep$rep.txt)"
  done
done
