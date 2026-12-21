#!/bin/bash
# E21-NCU: the two TVM profiles, after run_all.sh stopped at tvm N=10 (ncu's LD_LIBRARY_PATH; ncu_one.sh now starts e21_tvm.py through
# /usr/bin/env, which sets LD_LIBRARY_PATH back to the toolkit's lib64). The failed attempt is kept in profiles-failed/tvm-tvm-10-ldpath.
set -u
S=/home/oscar/tfkl-bench/scratch/e21ncu; O=$S/profiles
exec 9> /home/oscar/tfkl-bench/scratch/gpu-window.lock
flock -n 9 || { echo "another GPU window holds the lock: not starting"; exit 1; }
echo "# $(date -Iseconds) E21-NCU TVM profiles start; ncu_one.sh sha256 $(sha256sum < $S/ncu_one.sh | cut -c1-64)"
for n in 10 150; do
  bash $S/ncu_one.sh tvm tvm $n 2 $O/tvm-tvm-$n 9>&- || { echo "# $(date -Iseconds) STOPPED at tvm $n"; exit 1; }
done
echo "# $(date -Iseconds) E21-NCU TVM profiles end: 2/2"
