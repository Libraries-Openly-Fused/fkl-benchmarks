#!/bin/bash
# E21-OCV-NPP: the 4 ncu profiles from PR head cd26c2b (coordinator GO 2026-12-21): opencv_percrop K = 70 / 1050, npp K = 81 / 1201 (N = 10 /
# 150; from nsys_k.sh). Holds the GPU lock; stops at the first failed profile.
set -u
T=/home/oscar/tfkl-bench; D=$T/scratch/e21ocv/ncu
exec 9> $T/scratch/gpu-window.lock; flock -n 9 || { echo "the GPU lock is held: not starting"; exit 1; }
exec > >(tee -a $D/run_ncu.console.txt 9>&-) 2>&1
echo "# $(date -Iseconds) run_ncu starts; ncu_one.sh sha256 $(sha256sum < $D/ncu_one.sh | cut -c1-64); this script $(sha256sum < $0 | cut -c1-64)"
mkdir -p $D/profiles
for x in opencv_percrop:10:70 opencv_percrop:150:1050 npp:10:81 npp:150:1201; do
  IFS=: read -r row n k <<< "$x"
  $D/ncu_one.sh $row $n $k $D/profiles/cpp-$row-$n 9>&- || { echo "# $(date -Iseconds) run_ncu STOPPED at $row N=$n"; exit 1; }
done
echo "# $(date -Iseconds) run_ncu ended (4/4)"
