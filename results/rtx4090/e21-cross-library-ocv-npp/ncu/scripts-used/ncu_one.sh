#!/bin/bash
# E21-OCV-NPP (coordinator GO 2026-12-21; Oscar's exception: the ncu profiles of the two new rows from the program PR head): Nsight Compute
# profile of ONE call of opencv_percrop or npp at one N, P0, from PR #117's head cd26c2b (FKL ad1dbbb), the binary built at that head
# (scratch/e21ocv/dev-compile-cd26c2b). E21-NCU's ncu_one.sh (results/rtx4090/e21-cross-library-ncu/scripts-used/ncu_one.sh) for the C++
# program only, with this checkout, binary and output folder. PROFILING ONLY: ncu's durations are never used; no printed time is replaced.
#   ncu_one.sh <row> <N> <K> <out folder, new>
#     K: the kernels of one call, from the nsys trace of the same binary (nsys_k.sh: opencv_percrop 7N, npp 8N+1), ncu's --launch-count.
# The process runs as in the E21 windows (proc()): env -i with HOME, PATH=/usr/bin:/bin, LANG, fresh caches in <out>/caches, the frame
# (E21_FRAME, E21_FRAME_SHA256), the GPU (CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1), LD_LIBRARY_PATH = the toolkit's lib64, cores
# 0-3,16-19; only this row (E21_ONLY) and this N (E21_CROPS). ncu profiles only the kernels inside the NVTX range call:<row>:<N>:P0, the
# first K of them: the first timed P0 call.
# Sections LaunchStats and Occupancy plus the metrics named in METRICS. Stops at the first failure.
set -u
PROG=cpp; ROW=${1:?row}; N=${2:?N}; K=${3:?K}; O=${4:?out}
T=/home/oscar/tfkl-bench; W=$T/worktrees/fkl-benchmarks-e21ocv; X=$W/cross-library; S=$T/scratch/e21ncu
TK=$T/toolchains/cuda-13.4.3; CUDALIB=$TK/lib64; NCU=$TK/bin/ncu
BIN=$W/build/local-rtx4090/bin/e21_cross_library_cu; BINSHA=be555ca20145619c44ac410d4ddd7cae2341dd0d85f49d46c9e4894ff69d1524
FRAME=$S/frame/e21_frame_3840x2160_u8c3.bin; FRAME_SHA=ccfcf63168c0ed8df0776f9004d7851e315dc7bcf70422cd0c948f8318a6ad82
MAIN=cd26c2bd77261ff3d4a3314892b64a4dde9b49c2   # PR #117 head
METRICS=launch__grid_size,launch__block_size,launch__registers_per_thread,launch__shared_mem_per_block_static,launch__shared_mem_per_block_dynamic,sm__maximum_warps_per_active_cycle_pct,sm__warps_active.avg.pct_of_peak_sustained_active,launch__occupancy_limit_registers,launch__occupancy_limit_shared_mem,launch__occupancy_limit_warps,launch__occupancy_limit_blocks
fail() { echo "# $(date -Iseconds) STOP: $*"; exit 1; }
[ -e $O ] && { echo "$O exists: not starting"; exit 1; }
[[ $N =~ ^(10|150)$ ]] && [[ $K =~ ^[0-9]+$ ]] || fail "N or K"
[ "$(git -C $W rev-parse HEAD)" = $MAIN ] && [ -z "$(git -C $W status --porcelain --untracked-files=no)" ] || fail "the checkout is not a clean $MAIN"
[ "$(sha256sum < $FRAME | cut -c1-64)" = $FRAME_SHA ] || fail "the frame"
[ "$(sha256sum < $BIN | cut -c1-64)" = $BINSHA ] && strings $BIN | grep -q -x $MAIN || fail "the binary is not $BINSHA built at $MAIN"
[[ $ROW =~ ^(opencv_percrop|npp)$ ]] || fail "row $ROW"
c=$O/caches; mkdir -p $c/tmp $c/cuda $c/xdg
envs=(HOME=$HOME PATH=/usr/bin:/bin LANG=C.UTF-8 TMPDIR=$c/tmp CUDA_CACHE_PATH=$c/cuda XDG_CACHE_HOME=$c/xdg E21_FRAME=$FRAME E21_FRAME_SHA256=$FRAME_SHA
      CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 E21_CROPS=$N)
case $PROG in
  cpp)    envs+=(LD_LIBRARY_PATH=$CUDALIB E21_ONLY=$ROW); cmd="$BIN"; done="E21 C++ rows: checks passed";;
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
