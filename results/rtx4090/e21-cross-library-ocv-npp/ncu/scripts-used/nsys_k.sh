#!/bin/bash
# E21-OCV-NPP (coordinator GO 2026-12-21, Oscar's exception: profiles from the program PR head): the kernels per call of opencv_percrop and
# npp, for ncu's --launch-count. ONE process of the binary built at PR head cd26c2b (scratch/e21ocv/dev-compile-cd26c2b), E21_ONLY=opencv_percrop,npp,
# N = 10 and 150, under nsys (as the E21 window's nsys runs: --trace=cuda,nvtx --cuda-graph-trace=node --sample=none --cpuctxsw=none), the
# environment of the E21 window's proc(); then the SQLite export and cross-library/e21_nsys_calls.py (the kernels of every timed call).
# Stops at the first failure.
set -u
T=/home/oscar/tfkl-bench; W=$T/worktrees/fkl-benchmarks-e21ocv; X=$W/cross-library; HEAD=cd26c2bd77261ff3d4a3314892b64a4dde9b49c2
BIN=$W/build/local-rtx4090/bin/e21_cross_library_cu; BINSHA=be555ca20145619c44ac410d4ddd7cae2341dd0d85f49d46c9e4894ff69d1524
TK=$T/toolchains/cuda-13.4.3; CUDALIB=$TK/lib64; NSYS=$TK/bin/nsys
FRAME=$T/scratch/e21ncu/frame/e21_frame_3840x2160_u8c3.bin; FRAME_SHA=ccfcf63168c0ed8df0776f9004d7851e315dc7bcf70422cd0c948f8318a6ad82
O=$T/scratch/e21ocv/ncu/nsys-k-${HEAD:0:7}
fail() { echo "# $(date -Iseconds) STOP: $*"; exit 1; }
exec 9> $T/scratch/gpu-window.lock; flock -n 9 || fail "the GPU lock is held"
source $T/scratch/blocked_programs.sh; refuse_blocked_binaries $BIN || exit 1
[ -e $O ] && fail "$O exists"
[ "$(git -C $W rev-parse HEAD)" = $HEAD ] && [ -z "$(git -C $W status --porcelain --untracked-files=no)" ] || fail "the checkout is not a clean $HEAD"
[ "$(sha256sum < $BIN | cut -c1-64)" = $BINSHA ] || fail "the binary is not $BINSHA"
strings $BIN | grep -q -x $HEAD || fail "the binary does not carry $HEAD"
[ "$(sha256sum < $FRAME | cut -c1-64)" = $FRAME_SHA ] || fail "the frame"
g=$(nvidia-smi -i 1 --query-compute-apps=pid,process_name --format=csv,noheader | grep -v -E ', /usr/'); [ -z "$g" ] || fail "GPU in use: $g"
mkdir -p $O/caches/tmp $O/caches/cuda $O/caches/xdg $O/run
exec > >(tee -a $O/console.txt 9>&-) 2>&1
echo "# $(date -Iseconds) nsys K trace starts; $BIN ($BINSHA, PR head $HEAD); script sha256 $(sha256sum < $0 | cut -c1-64)"
( cd $O/run && exec env -i HOME=$HOME PATH=/usr/bin:/bin LANG=C.UTF-8 TMPDIR=$O/caches/tmp CUDA_CACHE_PATH=$O/caches/cuda XDG_CACHE_HOME=$O/caches/xdg \
    E21_FRAME=$FRAME E21_FRAME_SHA256=$FRAME_SHA CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 LD_LIBRARY_PATH=$CUDALIB E21_ONLY=opencv_percrop,npp \
    timeout 900 taskset -c 0-3,16-19 $NSYS profile --trace=cuda,nvtx --cuda-graph-trace=node --sample=none --cpuctxsw=none --force-overwrite=false -o $O/k $BIN \
    > stdout.txt 2> stderr.txt 9>&- ); rc=$?
echo "# $(date -Iseconds) exit $rc; final line: $(tail -1 $O/run/stdout.txt)"
[ $rc = 0 ] && grep -q -x "E21 C++ rows: checks passed, timing done" $O/run/stdout.txt || { tail -5 $O/run/stderr.txt; fail "the process"; }
taskset -c 8-15,24-31 nice -n 19 $NSYS export --type sqlite --output $O/k.sqlite $O/k.nsys-rep > $O/export.log 2>&1 || fail "nsys export"
taskset -c 8-15,24-31 nice -n 19 python3 -I -B $X/e21_nsys_calls.py $O/k.sqlite --program cpp --calls-csv $O/calls.csv --rows-csv $O/rows.csv \
  --expect $O/run/e21_cpp_timing.csv > $O/nsys-calls.txt 2>&1 || { cat $O/nsys-calls.txt | tail -5; fail "e21_nsys_calls.py"; }
tail -3 $O/nsys-calls.txt
python3 -I -B - $O/calls.csv <<'PY'
import csv, sys, collections
rows = list(csv.DictReader(l for l in open(sys.argv[1]) if not l.startswith("#")))
k = collections.defaultdict(set)
for r in rows:
    k[(r["row"], r["n"], r["positions"])].add(int(r["kernels"]))
for key in sorted(k):
    print("kernels per call", key, sorted(k[key]))
PY
echo "# $(date -Iseconds) nsys K trace ended"
