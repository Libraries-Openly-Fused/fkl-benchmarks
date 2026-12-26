#!/bin/bash
# The attention part of a day on a GPU with tensor memory (B300, sm_103a), after fetch.sh. Independent steps: each writes its own folder with its log, the state of the GPU and checksums,
# so the day can be cut after any step, and a step can be repeated (it gets a new folder; nothing is overwritten).
#   bash run.sh <work folder>                 all steps, in this order
#   bash run.sh <work folder> check timed     only these
# Steps: machine  what the machine has (no private values)
#        build    the programs (example 77 for sm_103a, the others for sm_103), with every log, and the precision of their kernels from the machine code: if it does not fit the rows, the
#                 script stops before any timed run
#        inputs   the input files, with their checksums
#        smoke    one small case of every program, with a check of its output (a minute)
#        b4test   FKL's attention on tensor memory: build, its machine code against the examined one, its two tests, on another GPU than the measured one if there is one. Send both outputs
#                 to AMD at once. Then the smoke programs again (CUTLASS's allocates tensor memory, FKL's does not): if one fails now, the script stops before any timed run
#        check    is another plan of the libraries faster than their own choice? The file of its choices (records/check*/plan-choices.tsv) adds rows *_alt to the later steps
#        timed    three rounds of all rows of the libraries
#        nsys     the same once under Nsight Systems: kernel times
#        ncu      once under Nsight Compute: registers, occupancy, instruction types
#        b4       FKL's attention on tensor memory: the first complete run, three rounds (b4-day-tuning.md says how to go on)
#        pack     one archive of all records so far, with its checksum
# records/day.log has every line of all steps. A step that fails does not stop the others; a row that a library refuses says so in its CSV and the run goes on. No root, nothing outside the work folder.
# Environment: GPU=0 (nvidia-smi index), TOKENS=262144, ARCH=103a, ROUNDS=3; for B4: B4_GPU (the GPU of its tests), B4_ROWS (other rows), B4_GO=1 (go on after a failed test, on AMD's word).
set -u; ulimit -c 0   # no core files: they are large and can hold anything
W=$(cd "${1:?usage: bash run.sh <work folder> [step ...]}" && pwd) || exit 1; shift
GPU=${GPU:-0}; TOKENS=${TOKENS:-262144}; ARCH=${ARCH:-103a}; ROUNDS=${ROUNDS:-3}; HERE=$(cd "$(dirname "$0")" && pwd)
ALL="machine build inputs smoke b4test check timed nsys ncu b4 pack"; STEPS=${*:-$ALL}
REC=$W/records; CUDA=$W/cuda-13.4.3; SRC=$W/fkl-benchmarks; SRC4=$W/fkl-benchmarks-b4; PLAIN=${ARCH%a}; BLD=$W/build-$ARCH; BLDP=$W/build-$PLAIN; PY=$W/venv/bin/python; CMAKE=$W/venv/bin/cmake; I16=$W/inputs-$TOKENS; I8=$W/inputs-fp8-$TOKENS
for s in $STEPS; do [[ " $ALL " == *" $s "* ]] || { echo "unknown step: $s (steps: $ALL)"; exit 1; }; done
[ -x $CUDA/bin/nvcc ] || { echo "no toolkit in $CUDA: run fetch.sh first"; exit 1; }
mkdir -p $REC $W/tmp $I16 $I8; export TMPDIR=$W/tmp CUOBJDUMP=$CUDA/bin/cuobjdump   # CUOBJDUMP: for cuda_code_record.py
exec 9> $W/run.lock; flock -n 9 || { echo "run.sh already runs on $W"; exit 1; }
SMI="nvidia-smi -i $GPU"; $SMI --query-gpu=name --format=csv,noheader > /dev/null 2>&1 || { echo "nvidia-smi finds no GPU $GPU"; exit 1; }
# the CPU cores next to this GPU (first 8), and build jobs
BUS=$($SMI --query-gpu=pci.bus_id --format=csv,noheader | tr 'A-Z' 'a-z' | sed 's/^0000//'); CPUS=$(cat /sys/bus/pci/devices/$BUS/local_cpulist 2> /dev/null)
CORES=$(taskset -pc $$ | awk '{ print $NF }' | awk -v near="${CPUS:-}" 'function list(t, a,   n, p, i, j, r) { n = split(t, p, ","); for (i = 1; i <= n; i++) { split(p[i], r, "-"); for (j = r[1]; j <= (r[2] == "" ? r[1] : r[2]); j++) a[j] = 1 } }
  { list($0, mine); if (near != "") list(near, close_); k = 0; for (c = 0; c < 1024 && k < 8; c++) if ((c in mine) && (near == "" || (c in close_))) { printf "%s%d", (k++ ? "," : ""), c } }'); [ -n "$CORES" ] || CORES=0
JOBS=$(( $(nproc) < 16 ? $(nproc) : 16 ))
say() { echo "$(date +%H:%M:%S) $*"; }
gpu_state() { $SMI --query-gpu=name,driver_version,pstate,clocks.sm,clocks.mem,power.draw,power.limit,temperature.gpu,memory.used,utilization.gpu,pcie.link.gen.current,pcie.link.width.current,mig.mode.current --format=csv; echo "other programs on this GPU: $($SMI --query-compute-apps=pid --format=csv,noheader | grep -c .)"; }
# go <folder> <timeout s> <command ...>: one program in its own folder and a clean environment, on the GPU's cores; stdout, stderr, exit code and time are kept
go() {
  local d=$1 t=$2 s0=$(date +%s) rc; shift 2; mkdir -p $d/cache/{home,cuda,xdg}; gpu_state > $d/gpu-before.csv 2>&1
  ( cd $d && exec env -i HOME=$d/cache/home PATH=$CUDA/bin:/usr/bin:/bin LANG=C.UTF-8 TMPDIR=$W/tmp CUDA_CACHE_PATH=$d/cache/cuda XDG_CACHE_HOME=$d/cache/xdg PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID \
    FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED=1 FLASH_ATTENTION_CUTE_DSL_CACHE_DIR=$W/fa4-cache \
    CUDA_VISIBLE_DEVICES=$GPU E16_TOKENS=$TOKENS E16_INPUT_DIR=$I16 E16_FP8_INPUT_DIR=$I8 timeout -k 30 $t taskset -c $CORES "$@" > stdout.txt 2> stderr.txt 9>&- ) & CHILD=$!; wait $CHILD; rc=$?; CHILD=""
  echo "$*" > $d/command.txt; echo $rc > $d/exit_code.txt; gpu_state > $d/gpu-after.csv 2>&1; rm -rf "$d/cache"
  say "  ${d#$OUT/}: exit $rc$([ $rc = 124 ] || [ $rc = 137 ] && echo " (STOPPED BY ITS TIME LIMIT)"), $(( $(date +%s) - s0 )) s$(for c in $d/*.csv; do case $c in *gpu-*) ;; *) [ -e $c ] && echo -n ", $(basename $c): $(grep -vc '^#' $c | awk '{ print $1 - 1 }') rows";; esac; done)"
  return $rc
}
need() { local p; for p in "$@"; do [ -e "$p" ] || { say "  needs $p: run the earlier steps first"; return 1; }; done; }
CHOICES=$(ls -td $REC/check*/plan-choices.tsv 2> /dev/null | head -1)
ROWSFKL=${FKL_ROWS:-fkl_bf16}   # e16_fp8_cu. Not fkl_fp8: without tensor memory these GPUs compute an FP8 product in fp16 (HMMA.16816.F32 in its machine code)
ROWS77=cutlass77_fp8,cutlass77_bf16,cutlass77_fp8_persistent,cutlass77_bf16_persistent   # both schedulers of the example
native() { echo "$PY -B $SRC/pytorch-attention/e16_fp8_baselines.py --out e16_native.csv --rows native --tokens $TOKENS --input-dir $I8 --bf16-input-dir $I16"; }
chosen() { [ -n "$CHOICES" ] && echo "--plan-choices $CHOICES"; }

do_machine() { bash $HERE/machine-check.sh > $OUT/machine.txt 2>&1; cp $W/versions.txt $OUT/ 2> /dev/null; tail -3 $OUT/machine.txt; }
configure() {   # configure <architecture> <folder>
  local N=$W/cudnn929/nvidia
  FKLB_CUDA_HOME=$CUDA $CMAKE -S $SRC -B $2 -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER=$CUDA/bin/nvcc -DFKLB_REQUIRED_NVCC=13.4 -DFKLB_CUDA_ARCH=$1 -DFKLB_BUILD_OPENCV_CUDA=OFF -DFKLB_BUILD_NPP=OFF \
    -DFKLB_BUILD_ATTENTION_LIBRARIES=ON -DFKLB_CUDNN_ROOT=$N/cudnn -DFKLB_CUDNN_FRONTEND_DIR=$W/cudnn-frontend-v1.35.1 -DFKLB_NVRTC_LIB=$N/cu13/lib/libnvrtc.so.13 -DFKLB_CUTLASS_DIR=$W/cutlass-v4.9.0 > $OUT/configure-$1.log 2>&1 \
    || { say "  configure failed for $1: $(tail -2 $OUT/configure-$1.log | head -1)"; return 1; }
}
precision() {   # precision <program> <type=instruction ...>: a program whose kernels compute in another precision than their rows say stops the day before the timed runs
  say "  $(basename $1): precision from the machine code"; $PY -I -B $HERE/precision.py $CUDA/bin/cuobjdump "$@" && return 0
  say "STOP: the machine code of $(basename $1) does not fit the names of its rows"; ABORT=1; return 1
}
do_build() {   # FKL's mma attention and the programs without tensor memory for sm_103: their kernels must not depend on what the library does with tensor memory
  need $CMAKE $SRC $W/cudnn929 $W/cutlass-v4.9.0 $W/cudnn-frontend-v1.35.1 || return 1
  local bad=0 t b; mkdir -p $OUT/bin; configure $PLAIN $BLDP && { [ $ARCH = $PLAIN ] || configure $ARCH $BLD; } || return 1
  for t in e16_attention_cu e16_fp8_cu e16_fp8_cudnn_cu e16_cutlass77_cu; do   # each on its own: one that does not build does not take the others with it
    b=$BLDP; [ $t = e16_cutlass77_cu ] && b=$BLD
    if make -C $b -j$JOBS $t VERBOSE=1 > $OUT/build-$t.log 2>&1; then
      cp $b/bin/$t $OUT/bin/; say "  built $t in $(basename $b), sha256 $(sha256sum < $b/bin/$t | cut -c1-16)"
    else say "  NOT BUILT: $t (build-$t.log)"; bad=1; fi
  done
  # e16_fp8_cu calls its FP8 row fkl_fp8 only on GPUs with an FP8 product outside tensor memory, elsewhere fkl_fp8in_fp16
  [ -x $BLDP/bin/e16_fp8_cu ] && { precision $BLDP/bin/e16_fp8_cu $(case $PLAIN in 89|12*) echo fp8=QMMA.16832.F32.E4M3.E4M3;; *) echo fp16=HMMA.16816.F32;; esac) bf16=HMMA.16816.F32.BF16 || bad=1; }
  # for the proof after a merge: the measured FKL program with its machine code, compiler and options
  [ -x $BLDP/bin/e16_fp8_cu ] && { $PY -I -B $SRC4/scripts/cuda_code_record.py record $BLDP/bin/e16_fp8_cu $OUT/code-e16_fp8 $OUT/build-e16_fp8_cu.log > $OUT/code-record.log 2>&1 || { say "  no code record of e16_fp8_cu (code-record.log)"; bad=1; }; }
  [ -x $BLD/bin/e16_cutlass77_cu ] && { precision $BLD/bin/e16_cutlass77_cu fp8=UTCQMMA bf16=UTCHMMA || bad=1; }
  return $bad
}
do_inputs() {   # written by FKL's E16 program, which runs no row here; the FP8 files by the cuDNN program
  need $BLDP/bin/e16_attention_cu $BLDP/bin/e16_fp8_cudnn_cu || return 1
  go $OUT/bf16 1200 env E16_VARIANTS=none $BLDP/bin/e16_attention_cu && go $OUT/fp8 1200 env E16_VARIANTS=none $BLDP/bin/e16_fp8_cudnn_cu || return 1
  ( cd $I16 && sha256sum *.bin ) > $OUT/inputs-bf16.sha256; ( cd $I8 && sha256sum *.bin ) > $OUT/inputs-fp8.sha256
  if [ $TOKENS = 262144 ]; then diff $OUT/inputs-bf16.sha256 $HERE/inputs-bf16-262144.sha256 > $OUT/inputs-diff.txt && say "  the bf16 files are the ones of the RTX 4090 record" || { say "  the bf16 files differ from the RTX 4090 record (inputs-diff.txt)"; return 1; }; fi
}
programs() {   # programs <folder> <rotate> <order: 0 or 1> <extra environment for the C++ programs> <extra options for Python> [prefix: a profiler with its options, %D = output path]
  local d=$1 r=$2 order=$3 e=$4 x=$5 pre=${6:-} bad=0 p; mkdir -p $d
  for p in $([ $order = 1 ] && echo "python cutlass77 cudnn fkl" || echo "fkl cudnn cutlass77 python"); do
    case $p in
      fkl) [ -x $BLDP/bin/e16_fp8_cu ] && { go $d/fkl 3600 env E16_ROTATE=$r E16_VARIANTS=$ROWSFKL $e ${pre//%D/$d/fkl/fkl} $BLDP/bin/e16_fp8_cu || bad=1; };;
      cudnn) [ -x $BLDP/bin/e16_fp8_cudnn_cu ] && { go $d/cudnn 3600 env E16_ROTATE=$r $e ${pre//%D/$d/cudnn/cudnn} $BLDP/bin/e16_fp8_cudnn_cu || bad=1; };;
      cutlass77) if [ -x $BLD/bin/e16_cutlass77_cu ]; then go $d/cutlass77 3600 env E16_ROTATE=$r E16_VARIANTS=$ROWS77 $e ${pre//%D/$d/cutlass77/cutlass77} $BLD/bin/e16_cutlass77_cu || bad=1; else say "  no e16_cutlass77_cu for $ARCH"; fi;;
      python) go $d/python 3600 ${pre//%D/$d/python/python} $(native) $(chosen) --rotate $r $x || bad=1;;
    esac
  done; return $bad
}
smoke() {   # smoke <folder>: one small case of every program; fails if a program fails, or if an output is wrong
  programs $1 0 0 "E16_DIMS=64 E16_SEQS=512 E16_CAUSAL=0 E16_ITERS=3" "--dims 64 --seqs 512 --causal 0 --iters 3"; local rc=$?
  $PY -I -B - $1 <<'PYEOF' | tee $1/summary.txt
import csv, glob, re, sys
bad = 0
for p in sorted(glob.glob(sys.argv[1] + '/*/e16_*.csv')):
    for x in csv.DictReader((l for l in open(p) if not l.startswith('#')), skipinitialspace=True):
        t = float(x['time_ms_median'] or 0); m = re.search(r'should be ([0-9.]+); got (\S+) to (\S+)', x['note'].replace(',', ';'))
        if t: e = float(x['mean_abs_err']); wrong = not e < 0.005; text = f"{t:8.4f} ms, mean error {e:.2e}, kernels {x['kernels']}"
        elif m: want, lo, hi = map(float, m.groups()); wrong = not (abs(lo - want) < 0.02 and abs(hi - want) < 0.02); text = f'check input: {lo} to {hi}, should be {want}'
        else: wrong = False; text = x['note'][:150]   # a row that the library refuses is not a failure of the machine
        bad += wrong; print(f"  {'WRONG ' if wrong else ''}{x['variant']:28s} D{x['d']} S{x['seq']} {text}")
print(f'OUTPUTS WRONG: {bad}' if bad else 'outputs right')
PYEOF
  grep -q '^outputs right' $1/summary.txt || rc=1; return $rc
}
do_smoke() { need $PY $I8/e16_fp8_d64_s512_bh$(( TOKENS / 512 )).bin || return 1; smoke $OUT; }
do_check() {   # no time of this step is a result. cuDNN from C++ needs no check: its program calls cuDNN's own autotune() (rows *_autotune)
  need $PY $I8/e16_fp8_d64_s512_bh$(( TOKENS / 512 )).bin || return 1; local bad=0 r
  for r in 0 1 2; do go $OUT/python-$r 5400 $(native) --plans all --iters 7 --warmup-ms 100 --rotate $r || bad=1; done
  $PY -I -B $SRC/scripts/e16_plan_choices.py -o $OUT/plan-choices.tsv $OUT/python-?/e16_native.csv > $OUT/plan-choices.txt 2>&1 || { bad=1; rm -f $OUT/plan-choices.tsv; }; tail -1 $OUT/plan-choices.txt
  CHOICES=$OUT/plan-choices.tsv; [ -e $CHOICES ] || CHOICES=""; return $bad
}
sampler() { $SMI --query-gpu=timestamp,clocks.sm,clocks.mem,pstate,utilization.gpu,power.draw,temperature.gpu,pcie.link.gen.current,pcie.link.width.current --format=csv,noheader -lms 100 > $OUT/gpu_clocks.csv 2> /dev/null 9>&- & SAMPLER=$!; }
do_timed() { need $PY || return 1; [ -n "$CHOICES" ] && cp $CHOICES $OUT/ || say "  no check yet: only the libraries' own choices are timed"; local r bad=0; sampler; for r in $(seq 0 $(( ROUNDS - 1 ))); do say "  round $r"; programs $OUT/round$r $r $(( r % 2 )) "E16_PROFILE=0" "" || bad=1; done; kill $SAMPLER; return $bad; }
do_nsys() { need $PY || return 1; programs $OUT 0 0 "E16_PROFILE=0" "" "$CUDA/bin/nsys profile --trace=cuda --sample=none --cpuctxsw=none -o %D"; }
do_ncu() {
  need $PY || return 1; local m="$CUDA/bin/ncu --section LaunchStats --section Occupancy --metrics sass__inst_executed_per_opcode_with_modifier_all,smsp__inst_executed.sum --target-processes all --export %D" n="--nvtx --nvtx-include regex:E16.*/" bad=0
  [ -x $BLDP/bin/e16_fp8_cudnn_cu ] && { go $OUT/cudnn 3600 env E16_PROFILE=1 ${m//%D/$OUT/cudnn/cudnn} $n $BLDP/bin/e16_fp8_cudnn_cu || bad=1; }
  [ -x $BLDP/bin/e16_fp8_cu ] && { go $OUT/fkl 3600 env E16_PROFILE=1 E16_VARIANTS=$ROWSFKL ${m//%D/$OUT/fkl/fkl} --kernel-name-base demangled --kernel-name "regex:launchDPP_Kernel" $BLDP/bin/e16_fp8_cu || bad=1; }
  [ -x $BLD/bin/e16_cutlass77_cu ] && { go $OUT/cutlass77 3600 env E16_PROFILE=1 E16_VARIANTS=$ROWS77 ${m//%D/$OUT/cutlass77/cutlass77} --kernel-name-base demangled --kernel-name "regex:cutlass::device_kernel" $BLD/bin/e16_cutlass77_cu || bad=1; }
  go $OUT/python 3600 ${m//%D/$OUT/python/python} $n $(native) $(chosen) --profile || bad=1; return $bad
}
B4_KERNELS=0b806ce9a80d04e1cb0bc9e1752624a804c7322948f6ffcdf1644f341107da25   # sha256 of kernels.tsv: the machine code that AMD examined
B4BIN=$SRC4/build/b300-tmem/bin/e16_tmem_cu; B4TESTS=$SRC4/build/fkl-tests-103a/bin/Release
b4_build() {   # b4_build <clone> <record folder>: as b4-day-tuning.md, section 0: the benchmark with its code record, then the two tests
  ( cd $1 && export FKLB_CUDA_HOME=$CUDA CUDA_VISIBLE_DEVICES=$GPU PATH=$CUDA/bin:$PATH && $CMAKE --fresh --preset b300-tmem && $CMAKE --build --preset b300-tmem -j $JOBS -- VERBOSE=1 ) > $2/build-tmem.log 2>&1 \
    && $PY -I -B $1/scripts/cuda_code_record.py record $1/build/b300-tmem/bin/e16_tmem_cu $2/code $2/build-tmem.log > $2/code-record.log 2>&1 \
    && ( cd $1 && $CMAKE --fresh -S external/fkl -B build/fkl-tests-103a -DCMAKE_BUILD_TYPE=Release -DCUDA_ARCH=103a -DCMAKE_CUDA_FLAGS=-DFKL_TEST_TCGEN05 -DCMAKE_CUDA_COMPILER=$CUDA/bin/nvcc -DENABLE_CPU=OFF -DENABLE_HIP=OFF \
      && $CMAKE --build build/fkl-tests-103a -j $JOBS --target utest_flash_attention_tmem_instructions_cu utest_flash_attention_tmem_gpu_cu ) > $2/build-tests.log 2>&1
}
do_b4test() {   # early in the day: AMD needs the output of the instruction test at once
  need $CMAKE $PY $SRC4 $SRC4-fallback || return 1; local want=$B4_KERNELS got bad=0 t; mkdir -p $OUT/final $OUT/fallback; cp $HERE/b4-day-tuning.md $OUT/
  b4_build $SRC4 $OUT/final || { say "  THE BUILD FAILED: see final/*.log"; return 1; }
  got=$(sha256sum < $OUT/final/code/kernels.tsv | cut -c1-64); [ "$got" = $want ] && say "  the 43 kernels have the machine code that AMD examined" || { say "  OTHER MACHINE CODE ($got): send final/code/kernels.tsv to AMD"; bad=1; }
  precision $B4BIN fp8=UTCQMMA bf16=UTCHMMA || return 1
  b4_build $SRC4-fallback $OUT/fallback && say "  the fallback is built" || { say "  the fallback did not build: see fallback/*.log"; bad=1; }
  local other measured=$GPU; other=${B4_GPU:-$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', *' -v g=$GPU '$1 != g && $2 < 1024 { print $1; exit }')}
  [ "$other" = "$measured" ] && other=""; local GPU=${other:-$measured}; local SMI="nvidia-smi -i $GPU"   # what go() and gpu_state() use while this step runs
  say "  B4's TESTS START on GPU $GPU$([ -n "$other" ] && echo ", not on the measured GPU $measured" || echo ', which is also the measured one: there is no other free GPU')"
  # timeout ends the whole process group: the instruction test runs its kernels in a child process
  for t in instructions gpu; do go $OUT/test-$t $([ $t = gpu ] && echo 300 || echo 900) $B4TESTS/utest_flash_attention_tmem_${t}_cu || bad=1; say "  $t: $(grep -c 'Success!!' $OUT/test-$t/stdout.txt) lines passed"; grep -nE 'Running test' $OUT/test-$t/stdout.txt | grep -v 'Success!!' | cut -c1-200; done
  say "  B4's TESTS END: $([ $bad = 0 ] && echo 'everything passed' || echo 'NOT everything passed')"
  say "  SEND BOTH OUTPUTS TO AMD NOW, whatever they say: $OUT/test-instructions/stdout.txt and $OUT/test-gpu/stdout.txt"; [ $bad = 0 ] && : > $OUT/passed || say "  a line failed: the table in b4-day-tuning.md, section 1, helps to tell the cases apart. The choice of the fallback is not made here. The step b4 waits for B4_GO=1"
  return $bad
}
after_b4test() {   # the measured GPU after the first tensor-memory kernels of FKL: the smoke programs again. Example 77 allocates tensor memory itself, so it notices what a stopped test left behind
  if smoke $OUT/smoke-again; then
    grep -qE 'cutlass77_fp8 .* ms, ' $OUT/smoke-again/summary.txt && say "  THE CHECK AFTER B4's TESTS: GPU $GPU still works, with a program that allocates tensor memory (example 77) and with programs that do not" \
      || say "  THE CHECK AFTER B4's TESTS: GPU $GPU still works, but NO program that allocates tensor memory was in the check (example 77 did not run)"
    return 0
  fi
  say "STOP: a smoke program fails on GPU $GPU after B4's tests (smoke-again/summary.txt). Nothing was timed. Ask before going on"; ABORT=1; return 1
}
do_b4() {   # b4-day-tuning.md, section 2: the first complete run
  need $B4BIN || return 1; ls $REC/b4test*/passed > /dev/null 2>&1 || [ "${B4_GO:-0}" = 1 ] || { say "  the tests of the step b4test have not passed: ask AMD, then B4_GO=1 bash run.sh $W b4"; return 1; }
  local r bad=0; cp $HERE/b4-day-tuning.md $OUT/; sampler
  for r in $(seq 0 $(( ROUNDS - 1 ))); do go $OUT/round$r 3600 env E16_ROTATE=$r E16_VARIANTS=${B4_ROWS:-fkl_tmem_fp8,fkl_tmem_bf16,fkl_tmem_fp8_scalar,fkl_tmem_bf16_scalar} $B4BIN || bad=1; done; kill $SAMPLER
  say "  the first complete run is there. How to go on: b4-day-tuning.md, from section 2 (B4_ROWS=... bash run.sh $W b4 runs other rows)"; return $bad
}
do_pack() {
  local f=$W/records-$(date +%Y%m%d-%H%M).tar.gz; tar -czf $f -C $W --exclude="records/$(basename $OUT)" records && sha256sum $f | sed "s#$W/##" | tee $f.sha256
  say "  $(du -m $f | cut -f1) MB: copy $f and its .sha256 home. Not for publishing as it is: profiler reports hold the machine's name"
}
log() { say "$@" | tee -a $REC/day.log; }
main() {
declare -A RESULT; trap 'kill ${CHILD:-} ${SAMPLER:-} 2> /dev/null; echo; log "stopped"; exit 1' INT TERM HUP
for s in $STEPS; do
  k=""; while [ -e $REC/$s$k ]; do k=-$(( ${k#-} + 1 )); done; OUT=$REC/$s$k; mkdir -p $OUT; t=$(date +%s); log "== $s (records/$s$k)"
  { gpu_state; echo "cores $CORES, tokens $TOKENS, arch $ARCH"; } > $OUT/start.txt 2>&1
  ABORT=0; do_$s > >(tee -a $OUT/console.txt $REC/day.log) 2>&1; rc=$?; sleep 0.2
  [ $s = b4test ] && [ $ABORT = 0 ] && { after_b4test > >(tee -a $OUT/console.txt $REC/day.log) 2>&1 || rc=1; sleep 0.2; }
  ( cd $OUT && find . -type f ! -name SHA256SUMS | sort | xargs -d '\n' sha256sum > SHA256SUMS ); RESULT[$s]="$([ $rc = 0 ] && echo ok || echo "NOT COMPLETE"), $(( ($(date +%s) - t + 30) / 60 )) min"; log "== $s: ${RESULT[$s]}"; [ $ABORT = 0 ] || exit 1
done
echo; for s in $STEPS; do printf '%-9s %s\n' $s "${RESULT[$s]}"; done
}
main; exit $?
