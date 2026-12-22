#!/bin/bash
# Part E item 3 (coordinator, Oscar's GO and extension, 2026-12-21): Nsight Compute profile of ONE run of the 13: the launch statistics and the
# occupancy (theoretical, achieved, limiters) of the FKL kernels of the Part E TUs and of the library kernels they are compared with.
# PROFILING ONLY: ncu's durations are never used; no printed time is replaced. E21-NCU's options exactly (scratch/e21ncu/ncu_one.sh): no
# --clock-control and no --cache-control are passed, so ncu 2026.3.1's defaults apply: --clock-control boost (clocks locked to the boost
# clock) and --cache-control all (caches flushed before each replay pass), as `ncu --help` prints them. --rename-kernels is at its default (1):
# the printed kernel names are ncu's simplified demangled names, so the name checks below use substrings that the simplification keeps.
#   ncu_one.sh <run> <out folder, new>
# The runs (the program, its variables, the kernel selection, K = the kernels expected):
#   FKL, main 803d42cc (FKL ad1dbbb), scratch/part-e/compile/progs-build (SASS-identical to the gate build and to the printed builds):
#     e16_mma_raw, e16_mma_epilogue_fused, e16_mma_fp8kv_fused   e16_attention_cu, E16_PROFILE=1 (one call per configuration, not timed),
#         E16_VARIANTS=<the variant> (a prefix: it names this variant only), the 8 configurations E16_DIMS=64,128 E16_SEQS=512,8192
#         E16_CAUSAL=0,1 (in the program's loop order: D, then S, then causal), E16_ROTATE=0, E16_INPUT_DIR=e16-work/inputs; kernels: regex
#         FlashAttentionMmaDPP (demangled; the program's reference and preparation kernels have other names); K = 8
#     e19_fkl_batch_10, e19_fkl_batch_150   e19_crop_sweep_cu, E19_PROFILE=1 E19_ONLY=fkl_batch E19_CROPS=N E19_PROFILE_CALLS=1 (a warm-up call
#         outside any range, then one call in the range "fkl_batch:call" inside "fkl_batch"); kernels: NVTX "[fkl_batch/fkl_batch:call]"; K = 1
#     e20_fkl_10, e20_fkl_150   e20_reductions_cu, E20_PROFILE=1 E20_ONLY=fkl E20_CROPS=N E20_PROFILE_CALLS=1 (a warm-up call outside any range,
#         then one call in "fkl:call" inside "fkl:N"); kernels: NVTX "[fkl:N/fkl:call]"; K = 1
#   the libraries, #121's official build (d4e5f624, scratch/e16-compose/official/build, its manifest), E16_PROFILE=1, the same 8 configurations:
#     cudnn_sdpa         e16_cudnn_cu, E16_VARIANTS=cudnn_sdpa; regex cudnn_generated_fort_native_sdpa; K = 8
#     cudnn_fp8dequant   e16_cudnn_cu, E16_VARIANTS=cudnn_fp8dequant; regex cudnn_generated_pointwise (the dequantisation, one kernel per call
#                        for K and V: #121's nsys); K = 8
#     cudnn_epilogue     e16_cudnn_cu, E16_VARIANTS=cudnn_epilogue; regex ^graph_ (#121's filter; cuDNN's TensorIR affine kernel: the 13th run; #121 profiled
#                        it with --set full at base clock, its values stay in #121); K = 8
#     cutlass_fmha       e16_cutlass_cu, E16_VARIANTS=cutlass_fmha; regex attention_kernel_batched_impl (CUTLASS example 41's kernel); K = 8
#     cutlass_epilogue   e16_cutlass_cu, E16_VARIANTS=cutlass_epilogue; regex affineBf16x8; K = 8
#     cutlass_fp8dequant e16_cutlass_cu, E16_VARIANTS=cutlass_fp8dequant; regex dequantKVe4m3x16 (K and V in one kernel); K = 8
# The process runs as E21-NCU's did: a clean environment (env -i) with HOME, PATH=/usr/bin:/bin, LANG, fresh caches in <out>/caches (TMPDIR,
# CUDA_CACHE_PATH, XDG_CACHE_HOME), the GPU (CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1), the program's variables, and for the FKL
# programs LD_LIBRARY_PATH=<cuda-13.4.3 lib64> (the libraries the gate build loads; e16_cudnn_cu and e16_cutlass_cu need none: their rpath);
# cores 0-3,16-19; a timeout of 900 s.
# OPTIONS: --target-processes all --graph-profiling node --section LaunchStats --section Occupancy --metrics <E21-NCU's 11> --export, with
# --launch-count K+1 (so that one kernel more than expected is seen, not cut off) and the selection: --nvtx --nvtx-include <expr> (E19, E20)
# or --kernel-name-base demangled --kernel-name regex:<expr> (E16 and the libraries).
# Checks (the run fails at the first one that does not hold): exit 0; the program's own end (E16 programs: their CSV complete, 8 rows, none
# timed, no nan; E19/E20: the profile mode's last line); the report that ncu names on its last "==PROF== Report:" line is <out>/report.ncu-rep(z)
# and not empty; no "==ERROR==" and no "No kernels were profiled"; the raw page has exactly K kernels, each with the expected name (the regex,
# or for E19/E20 launchDPP_Kernel); for E19/E20 the details show both ranges of the NVTX stack once for each of the K kernels.
set -u
RUN=${1:?run}; O=${2:?out}
T=/home/oscar/tfkl-bench
TK=$T/toolchains/cuda-13.4.3; CUDALIB=$TK/lib64; NCU=$TK/bin/ncu; NVSMI=/usr/bin/nvidia-smi; GPU=1
PB=$T/scratch/part-e/compile/progs-build/bin; LB=$T/scratch/e16-compose/official/build/bin
INPUTS=$T/e16-work/inputs
METRICS=launch__grid_size,launch__block_size,launch__registers_per_thread,launch__shared_mem_per_block_static,launch__shared_mem_per_block_dynamic,sm__maximum_warps_per_active_cycle_pct,sm__warps_active.avg.pct_of_peak_sustained_active,launch__occupancy_limit_registers,launch__occupancy_limit_shared_mem,launch__occupancy_limit_warps,launch__occupancy_limit_blocks
CFG=(E16_DIMS=64,128 E16_SEQS=512,8192 E16_CAUSAL=0,1 E16_ROTATE=0 E16_INPUT_DIR=$INPUTS E16_PROFILE=1)
fail() { echo "# $(date -Iseconds) $RUN STOP: $*"; exit 1; }
[ -e $O ] && { echo "$O exists: not starting"; exit 1; }
SEL=(); CSVF=""; LAST=""; NVTXB=""; NVTXT=""; NAMERE=""; LIBPATH=1; VARS=()
case $RUN in
  e16_mma_raw|e16_mma_epilogue_fused|e16_mma_fp8kv_fused)
    BIN=$PB/e16_attention_cu; K=8; VARS=("${CFG[@]}" E16_VARIANTS=${RUN#e16_}); CSVF=e16_attention.csv; NAMERE='FlashAttentionMmaDPP';;
  e19_fkl_batch_10|e19_fkl_batch_150)
    BIN=$PB/e19_crop_sweep_cu; K=1; N=${RUN##*_}; VARS=(E19_PROFILE=1 E19_ONLY=fkl_batch E19_CROPS=$N E19_PROFILE_CALLS=1)
    LAST="profile mode: 1 calls per selected row, each in its NVTX range"; NVTXB=fkl_batch; NVTXT=fkl_batch:call;;
  e20_fkl_10|e20_fkl_150)
    BIN=$PB/e20_reductions_cu; K=1; N=${RUN##*_}; VARS=(E20_PROFILE=1 E20_ONLY=fkl E20_CROPS=$N E20_PROFILE_CALLS=1)
    LAST="profile mode: 1 calls per selected row and N, each in its NVTX range"; NVTXB=fkl:$N; NVTXT=fkl:call;;
  cudnn_sdpa)         BIN=$LB/e16_cudnn_cu; NAMERE='cudnn_generated_fort_native_sdpa';;
  cudnn_fp8dequant)   BIN=$LB/e16_cudnn_cu; NAMERE='cudnn_generated_pointwise';;
  cudnn_epilogue)     BIN=$LB/e16_cudnn_cu; NAMERE='^graph_';;
  cutlass_fmha)       BIN=$LB/e16_cutlass_cu; NAMERE='attention_kernel_batched_impl';;
  cutlass_epilogue)   BIN=$LB/e16_cutlass_cu; NAMERE='affineBf16x8';;
  cutlass_fp8dequant) BIN=$LB/e16_cutlass_cu; NAMERE='dequantKVe4m3x16';;
  *) fail "unknown run $RUN";;
esac
case $RUN in cudnn_*|cutlass_*) K=8; VARS=("${CFG[@]}" E16_VARIANTS=$RUN); CSVF=$(basename $BIN | sed 's/_cu$/.csv/'); LIBPATH=0;; esac
if [ -n "$NVTXB" ]; then SEL=(--nvtx --nvtx-include "[$NVTXB/$NVTXT]"); NAMERE='launchDPP_Kernel'
else SEL=(--kernel-name-base demangled --kernel-name "regex:$NAMERE"); fi
mkdir -p $O; c=$O/caches; mkdir -p $c/tmp $c/cuda $c/xdg
envs=(HOME=$HOME PATH=/usr/bin:/bin LANG=C.UTF-8 TMPDIR=$c/tmp CUDA_CACHE_PATH=$c/cuda XDG_CACHE_HOME=$c/xdg CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU)
[ $LIBPATH = 1 ] && envs+=(LD_LIBRARY_PATH=$CUDALIB)
envs+=("${VARS[@]}")
NCU_CMD=($NCU --target-processes all --graph-profiling node --section LaunchStats --section Occupancy --metrics $METRICS "${SEL[@]}"
         --launch-count $(( K + 1 )) --export $O/report)
echo "# $(date -Iseconds) $RUN starts (K = $K); compute apps on GPU 1: $($NVSMI -i 1 --query-compute-apps=pid,process_name --format=csv,noheader | tr '\n' ';')"
printf '%q ' env -i "${envs[@]}" timeout 900 taskset -c 0-3,16-19 "${NCU_CMD[@]}" $BIN > $O/command.txt; echo >> $O/command.txt
s0=$(date +%s)
( cd $O && exec env -i "${envs[@]}" timeout 900 taskset -c 0-3,16-19 "${NCU_CMD[@]}" $BIN > stdout.txt 2> stderr.txt 9>&- ); rc=$?
echo "$rc" > $O/exit_code.txt
echo "# $(date -Iseconds) $RUN exit $rc after $(( $(date +%s) - s0 )) s"
[ $rc = 0 ] || { tail -5 $O/stderr.txt; fail "exit $rc"; }
grep -q -E '==ERROR==|No kernels were profiled' $O/stdout.txt $O/stderr.txt && { grep -h -E '==ERROR==|No kernels were profiled' $O/stdout.txt $O/stderr.txt | head -3; fail "ncu error"; }
if [ -n "$CSVF" ]; then
  python3 -I -B - $O/$CSVF <<'PY' || fail "the program's CSV $CSVF"
import csv, math, sys
lines = open(sys.argv[1]).read().splitlines()
if any(l.startswith("# INCOMPLETE") for l in lines): sys.exit("INCOMPLETE")
rows = list(csv.DictReader(l for l in lines if not l.startswith("#")))
bad = [r for r in rows if any(v is not None and v.strip().lower() in ("nan", "+nan", "-nan") for v in r.values())]
timed = [r for r in rows if float(r["time_ms_median"]) > 0]
print(f"  {sys.argv[1].split('/')[-1]}: {len(rows)} rows, {len(timed)} timed, {len(bad)} with nan; configurations "
      + " ".join(f"{r['d']}/{r['seq']}/{r['causal']}" for r in rows))
sys.exit(0 if len(rows) == 8 and not timed and not bad else 1)
PY
else
  grep -q -x -F "$LAST" $O/stdout.txt || { tail -3 $O/stdout.txt; fail "no last line '$LAST'"; }
fi
p=$(grep -E '^==PROF== Report: ' $O/stdout.txt | tail -1 | sed 's/^==PROF== Report: //')
case $p in $O/report.ncu-rep|$O/report.ncu-repz) [ -s "$p" ] || fail "the report $p is empty";; *) fail "no report named (last: '$p')";; esac
$NCU --import $p --page raw --csv > $O/raw.csv 2> $O/raw.err || fail "raw page"
$NCU --import $p --page details --print-details all > $O/details.txt 2> $O/details.err || fail "details page"
python3 -I -B - $O/raw.csv "$NAMERE" $K <<'PY' || fail "the profiled kernels"
import csv, re, sys
rows = list(csv.DictReader(open(sys.argv[1])))[1:]   # the first row after the header holds the units
names = [r["Kernel Name"] for r in rows]
ok = [bool(re.search(sys.argv[2], n)) for n in names]
grids = [r.get("launch__grid_size", "?") + " blocks x " + r.get("launch__block_size", "?") for r in rows]
print(f"  profiled kernels: {len(rows)} (K = {sys.argv[3]}); names matching {sys.argv[2]!r}: {sum(ok)}; grid sizes: {'; '.join(grids)}")
sys.exit(0 if len(rows) == int(sys.argv[3]) and all(ok) else 1)
PY
if [ -n "$NVTXB" ]; then
  # the details list each kernel's push/pop stack, one range per line, as <level,name> (E21-NCU's: "<0,call:fkl:10:P0>"); counted at any level
  b=$(grep -c -x -E " +<[0-9]+,${NVTXB}>" $O/details.txt); t=$(grep -c -x -E " +<[0-9]+,${NVTXT}>" $O/details.txt)
  echo "  NVTX stack entries in the details: $NVTXB $b, $NVTXT $t (K = $K)"
  [ "$b" = $K ] && [ "$t" = $K ] || fail "NVTX stacks"
fi
echo "# $(date -Iseconds) $RUN ok"
