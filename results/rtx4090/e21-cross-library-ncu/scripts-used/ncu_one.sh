#!/bin/bash
# E21-NCU (coordinator, 2026-12-21, Oscar's order): Nsight Compute profile of ONE call of one E21 row at one N, P0, from fkl-benchmarks main
# 721c9c9 (FKL ad1dbbb). PROFILING ONLY: ncu's durations are never used (ncu locks the clocks); no printed time is replaced.
#   ncu_one.sh <prog> <row> <N> <K> <out folder, new>
#     prog: cpp | halide | triton | torch | jax | tvm; row: the row's name (its NVTX range call:<row>:<N>:P0); K: the kernels of one call
#     (from the official window's nsys data), ncu's --launch-count.
# The process runs as in the E21 windows (results/rtx4090/e21-cross-library/window-script.sh, proc()): a clean environment (env -i) with HOME,
# PATH=/usr/bin:/bin, LANG, fresh caches in <out>/caches (TMPDIR, CUDA_CACHE_PATH, XDG_CACHE_HOME, and torch's and Triton's caches), the
# frame (E21_FRAME, E21_FRAME_SHA256), the GPU (CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1) and the program's own variables, cores
# 0-3,16-19; only this row (E21_ONLY, where the program has rows) and this N (E21_CROPS). The program runs its checks, its warm-up and its
# 100 timed calls as always; ncu profiles only the kernels inside the NVTX push/pop range call:<row>:<N>:P0, the first K of them, that is
# the first timed P0 call (warm-up and compile kernels are outside every such range). Graph kernels (JAX) are profiled as nodes.
# Sections LaunchStats and Occupancy plus the metrics named in METRICS. Stops at the first failure.
set -u
PROG=${1:?prog}; ROW=${2:?row}; N=${3:?N}; K=${4:?K}; O=${5:?out}
T=/home/oscar/tfkl-bench; W=$T/worktrees/fkl-benchmarks-e21ncu; X=$W/cross-library; S=$T/scratch/e21ncu
TK=$T/toolchains/cuda-13.4.3; CUDALIB=$TK/lib64; NCU=$TK/bin/ncu
BIN=$W/build/local-rtx4090/bin/e21_cross_library_cu; HBIN=$W/build/local-rtx4090/bin/e21_halide_cpp
VT=$T/venv-torch/bin/python; VJ=$T/venv-xlib-jax/bin/python; VV=$T/venv-xlib-tvm/bin/python
FRAME=$S/frame/e21_frame_3840x2160_u8c3.bin; FRAME_SHA=ccfcf63168c0ed8df0776f9004d7851e315dc7bcf70422cd0c948f8318a6ad82
MAIN=721c9c9c376af05078e8c3d4b0eb6234f8e9ed1b
METRICS=launch__grid_size,launch__block_size,launch__registers_per_thread,launch__shared_mem_per_block_static,launch__shared_mem_per_block_dynamic,sm__maximum_warps_per_active_cycle_pct,sm__warps_active.avg.pct_of_peak_sustained_active,launch__occupancy_limit_registers,launch__occupancy_limit_shared_mem,launch__occupancy_limit_warps,launch__occupancy_limit_blocks
fail() { echo "# $(date -Iseconds) STOP: $*"; exit 1; }
[ -e $O ] && { echo "$O exists: not starting"; exit 1; }
[[ $N =~ ^(10|150)$ ]] && [[ $K =~ ^[0-9]+$ ]] || fail "N or K"
[ "$(git -C $W rev-parse HEAD)" = $MAIN ] && [ -z "$(git -C $W status --porcelain --untracked-files=no)" ] || fail "the checkout is not a clean $MAIN"
[ "$(sha256sum < $FRAME | cut -c1-64)" = $FRAME_SHA ] || fail "the frame"
c=$O/caches; mkdir -p $c/tmp $c/cuda $c/xdg
envs=(HOME=$HOME PATH=/usr/bin:/bin LANG=C.UTF-8 TMPDIR=$c/tmp CUDA_CACHE_PATH=$c/cuda XDG_CACHE_HOME=$c/xdg E21_FRAME=$FRAME E21_FRAME_SHA256=$FRAME_SHA
      CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 E21_CROPS=$N)
case $PROG in
  cpp)    envs+=(LD_LIBRARY_PATH=$CUDALIB E21_ONLY=$ROW); cmd="$BIN"; done="E21 C++ rows: checks passed";;
  halide) envs+=(E21_ONLY=halide); cmd="$HBIN"; done="E21 Halide row: checks passed";;
  triton) mkdir -p $c/triton $c/triton-home; envs+=(TRITON_CACHE_DIR=$c/triton TRITON_HOME=$c/triton-home E21_ONLY=triton); cmd="$VT -u -I -B $X/e21_triton.py"; done="E21 Triton row: done";;
  torch)  mkdir -p $c/inductor $c/triton $c/triton-home; envs+=(TORCHINDUCTOR_CACHE_DIR=$c/inductor TRITON_CACHE_DIR=$c/triton TRITON_HOME=$c/triton-home E21_ONLY=$ROW)
          cmd="$VT -u -I -B $X/e21_torch.py"; done="E21 PyTorch rows: done";;
  jax)    envs+=(XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda); cmd="$VJ -u -I -B $X/e21_jax.py"; done="E21 JAX row: done";;
  tvm)    envs+=(LD_LIBRARY_PATH=$CUDALIB CUDA_PATH=$TK); cmd="/usr/bin/env LD_LIBRARY_PATH=$CUDALIB $VV -u -I -B $X/e21_tvm.py"; done="E21 TVM row: done";;
          # ncu prepends its own target folder to LD_LIBRARY_PATH, and e21_tvm.py (line 59) refuses any value but the toolkit's lib64:
          # /usr/bin/env sets it back for the Python process (a launcher only; the program is unchanged)
  *) fail "prog $PROG";;
esac
done="$done, timing done"
NCU_CMD=($NCU --target-processes all --nvtx --nvtx-include "call:$ROW:$N:P0/" --launch-count $K --graph-profiling node
         --section LaunchStats --section Occupancy --metrics $METRICS --export $O/report)
echo "# $(date -Iseconds) $PROG $ROW N=$N K=$K starts; compute apps on GPU 1: $(nvidia-smi -i 1 --query-compute-apps=pid,process_name --format=csv,noheader | tr '\n' ';')"
printf '%q ' env -i "${envs[@]}" taskset -c 0-3,16-19 "${NCU_CMD[@]}" $cmd > $O/command.txt; echo >> $O/command.txt
s0=$(date +%s)
( cd $O && exec env -i "${envs[@]}" taskset -c 0-3,16-19 "${NCU_CMD[@]}" $cmd > stdout.txt 2> stderr.txt ); rc=$?
echo "# $(date -Iseconds) $PROG $ROW N=$N exit $rc after $(( $(date +%s) - s0 )) s; final line: $(grep -c -x -F "$done" $O/stdout.txt)"
[ $rc = 0 ] || { tail -5 $O/stderr.txt; fail "exit $rc"; }
grep -q -x -F "$done" $O/stdout.txt || { tail -5 $O/stdout.txt; fail "no final line '$done'"; }
R=$O/report.ncu-repz; [ -f $R ] || fail "no report"
$NCU --import $R --page raw --csv > $O/raw.csv 2> $O/raw.err || fail "raw page"
$NCU --import $R --page details --print-details all > $O/details.txt 2> $O/details.err || fail "details page"
n=$(python3 -I -B -c 'import csv,sys; r=list(csv.reader(open(sys.argv[1]))); print(len(r)-2)' $O/raw.csv)
v=$(grep -c -E "^ +<[0-9]+,call:$ROW:$N:P0>\$" $O/details.txt)
echo "# profiled kernels: $n (K = $K); NVTX stacks call:$ROW:$N:P0 in the details: $v"
[ "$n" = "$K" ] && [ "$v" = "$K" ] || fail "profiled $n kernels, NVTX $v, not $K"
