#!/bin/bash
# E21-NCU: the 28 profiles (14 rows x N = 10, 150; P0; one call each) with ncu_one.sh, in this order; stops at the first failure.
# K (the kernels of one call) is the kernels column of the official windows' nsys data (results/rtx4090/e21-cross-library/analysis/nsys/
# nsys-run1-*-rows.csv for the 2026-12-04 rows, results/rtx4090/e21-cross-library-triton-halide/analysis/nsys/nsys-run1-*-rows.csv for halide
# and triton; min = max in each).
set -u
S=/home/oscar/tfkl-bench/scratch/e21ncu; O=$S/profiles
exec 9> /home/oscar/tfkl-bench/scratch/gpu-window.lock
flock -n 9 || { echo "another GPU window holds the lock: not starting"; exit 1; }
[ -e $O ] && { echo "$O exists: not starting"; exit 1; }
mkdir -p $O
echo "# $(date -Iseconds) E21-NCU profiles start; ncu_one.sh sha256 $(sha256sum < $S/ncu_one.sh | cut -c1-64)"
while read -r prog row n k; do
  [ -z "$prog" ] && continue
  bash $S/ncu_one.sh $prog $row $n $k $O/$prog-$row-$n 9>&- || { echo "# $(date -Iseconds) STOPPED at $prog $row $n"; exit 1; }
done <<'LIST'
cpp fkl 10 1
cpp fkl 150 1
cpp fkl_half_pixel 10 1
cpp fkl_half_pixel 150 1
cpp hand_cuda 10 1
cpp hand_cuda 150 1
cpp thrust_per_crop 10 10
cpp thrust_per_crop 150 150
cpp thrust_batch 10 1
cpp thrust_batch 150 1
cpp thrust_batch_table 10 1
cpp thrust_batch_table 150 1
halide halide 10 1
halide halide 150 1
triton triton 10 1
triton triton 150 1
torch torch_slices 10 8
torch torch_slices 150 10
torch torch_gather 10 13
torch torch_gather 150 13
torch compile_slices 10 3
torch compile_slices 150 4
torch compile_gather 10 2
torch compile_gather 150 2
jax jax 10 8
jax jax 150 8
tvm tvm 10 2
tvm tvm 150 2
LIST
echo "# $(date -Iseconds) E21-NCU profiles end: 28/28"
