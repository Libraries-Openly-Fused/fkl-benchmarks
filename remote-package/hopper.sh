# The new rows of the attention for this GPU, and the step hopper, which tests them. run.sh reads this file.
# FKL's kernels with the tensor cores of Hopper (wgmma), CUTLASS's example 88, FlashAttention-3 and FlashInfer in FP8 ran on no GPU of compute capability 9.0 before the day. So a failed test is a case that the day plans for:
#   hopper      fetches the commit with the new programs, builds them, runs the tests of the library, and then one complete pass of every new row (all configurations, every output checked), without and with the GPU
#               time. No time of it is a result. Rows whose outputs are right are written into passed.txt in the build folder of this commit
#   attention   takes the new rows that passed, in turn with all others. A row that did not pass stays out, and the call is the same: nobody chooses
# The commit is HOPPER_COMMIT=<40 digits>, or without it the one of hopper.env. Every commit has a folder and a build folder of its own, so a repaired version is one more call, and nothing is edited on the machine.
# At the end hopper writes one small text file with everything that the authors of the programs need, <work folder>/hopper-<commit>-<time>.txt.
# The FP8 check input decides nothing here: a row that is right except for it is timed, and tables.py leaves it out until the coordinator has decided.
. $HERE/hopper.env; HOPPER_COMMIT=${HOPPER_COMMIT:-$HOPPER_DEFAULT}
[[ $HOPPER_COMMIT =~ ^([0-9a-f]{40})?$ ]] || { echo "HOPPER_COMMIT is a complete commit, 40 digits from 0 to f, not '$HOPPER_COMMIT'"; exit 1; }
HTAG=${HOPPER_COMMIT:0:12}; HSRC=$W/hopper-$HTAG; HBLD=$W/build-hopper-$HTAG-$ARCH-$CXXTAG; HOK=$HBLD/passed.txt; FA3LIB=$HBLD/flash-attention-3/lib
NEW="wgmma$([ $ARCH != 90a ] || echo " cutlass88") flashattn3$([ "${FLASHINFER:-1}" = 0 ] || echo " flashinfer8")"   # the new programs, and their rows of every case (CASES in run.sh). Example 88 does not exist for another GPU
FILE+=([wgmma]=$HBLD/bin/e16_wgmma_cu [cutlass88]=$HBLD/bin/e16_cutlass88_cu [flashattn3]=$HSRC/pytorch-attention/e16_flash_attn3.py [flashinfer8]=$HSRC/pytorch-attention/e16_flashinfer_b300.py)
LIMITS+=([wgmma]=900 [cutlass88]=600 [flashattn3]=600 [flashinfer8]=600)
ROWSAT+=([wgmma.plain]=fkl_wgmma_bf16,fkl_wgmma_cluster_bf16 [wgmma.epilogue]=fkl_wgmma_epilogue_fused,fkl_wgmma_epilogue_separate
  [wgmma.fp8kv]=fkl_wgmma_kv_fused_fp8kv,fkl_wgmma_kv_cluster_fp8kv,fkl_wgmma_kv_separate_fp8kv [wgmma.fp8]=fkl_wgmma_fp8,fkl_wgmma_cluster_fp8
  [cutlass88.plain]=cutlass88_tma_bf16,cutlass88_cooperative_bf16,cutlass88_pingpong_bf16 [flashattn3.plain]=flash_attn3 [flashattn3.fp8]=flash_attn3_fp8 [flashinfer8.fp8]=flashinfer_fp8)
# FlashInfer in FP8: the environment of its other rows, but a cache of its own for the kernels, so that those rows never depend on it. All commits share this cache: the library compiles again if something changed
FI8CMD="$W/venv-flashinfer/bin/python -W ignore -B ${FILE[flashinfer8]}"; FI8ENV="$FIENV FLASHINFER_WORKSPACE_BASE=$W/flashinfer-fp8"
# Without wgmma, on any other GPU, the program of these rows is built with a stand-in for the instruction. It tests the program and its times are no result. A load from another block of a cluster takes seconds there
declare -A SETS; [ $ARCH = 90a ] || { SETS[wgmma]=E16_WGMMA_STAND_IN=1; ROWSAT[wgmma.plain]=fkl_wgmma_bf16; ROWSAT[wgmma.fp8kv]=fkl_wgmma_kv_fused_fp8kv,fkl_wgmma_kv_separate_fp8kv; ROWSAT[wgmma.fp8]=fkl_wgmma_fp8; }
PASS="E16_ITERS=3 E16_BLOCK_MS=5 E16_WARMUP=3 E16_WARMUP_MS=20"; PPASS="--iters 3 --block-ms 5 --warmup 3 --warmup-ms 20"   # the complete pass: all configurations, few repetitions
PASSLIMIT=600; ALONELIMIT=200   # seconds, for a program with all its rows, and for one row alone
DUMPLIMIT=300; DUMPTIME=600     # seconds, for one run in dumps(), and after this time dumps() starts no further one
is_new() { [[ " $NEW " == *" $1 "* ]]; }
rows_of_cases() {   # rows_of_cases <program>: its rows in the cases of this call. Of a new program only those that passed hopper with this commit
  local c r out=""; for c in $CASES; do for r in $(tr ',' ' ' <<< "${ROWSAT[$1.$c]:-}"); do ! is_new $1 || grep -qsx "$r" $HOK || continue; out=$out,$r; done; done; echo ${out#,}
}
new_rows() {   # for the log of attention: which new rows it has, and which not
  local p r have="" out=""; for p in $NEW; do for r in $(for c in $CASES; do tr ',' ' ' <<< "${ROWSAT[$p.$c]:-}"; done); do if [[ ",${ROWSOF[$p]}," == *",$r,"* ]]; then have="$have $r"; else out="$out $r"; fi; done; done
  [ -z "$have" ] || say "  new rows, from the programs of $HOPPER_COMMIT:$have"
  [ -z "$out" ] || say "  WITHOUT these new rows: $([ -e $HOK ] && echo "they did not pass" || echo "no pass of") the step hopper${HOPPER_COMMIT:+ with $HOPPER_COMMIT}:$out"
}
fa3_build() {   # FlashAttention-3 with its own setup.py: only what the rows need. Its folder gets no change that git sees
  local x s=$(date +%s) F=$W/flash-attention-3 L=${FA3LIB%/lib} D=() so
  [ -e $W/state/fa3.ok ] || { say "  NOT BUILT: FlashAttention-3 is not there (fetch.sh, item fa3)"; return 1; }
  for x in BACKWARD SPLIT PAGEDKV APPENDKV LOCAL SOFTCAP PACKGQA FP16 VARLEN HDIM96 HDIM192 HDIM256 SM80 HDIMDIFF64 HDIMDIFF192; do D+=(FLASH_ATTENTION_DISABLE_$x=TRUE); done
  rm -rf $L && mkdir -p $L $OUT/flash-attention-3
  ( cd $F/hopper && exec env -i HOME=$HOME TMPDIR=$W/tmp LANG=C.UTF-8 PATH=$W/fa3-tools/bin:$CUDA/bin:$(dirname $CXXP):/usr/bin:/bin PYTHONPATH=$W/fa3-tools PYTHONDONTWRITEBYTECODE=1 CUDA_HOME=$CUDA CUDA_VISIBLE_DEVICES= \
    CC=$(dirname "$CXXP")/$(basename "$CXXP" | sed 's/g++/gcc/') CXX=$CXXP MAX_JOBS=$(( JOBS < 8 ? JOBS : 8 )) NVCC_THREADS=1 FLASH_ATTENTION_FORCE_BUILD=TRUE "${D[@]}" timeout -k 30 1200 $PY setup.py build --build-lib $L/lib --build-temp $L/obj ) \
    > $OUT/build-flash-attention-3.log 2>&1; so=$L/lib/flash_attn_3/_C.abi3.so
  [ -e $so ] || { say "  NOT BUILT: FlashAttention-3 (build-flash-attention-3.log)"; return 1; }
  { echo "commit $(git -C $F rev-parse HEAD), $(git -C $F status --porcelain | grep -c .) changed files; CUTLASS $(git -C $F/csrc/cutlass rev-parse HEAD)"; echo "switches: FLASH_ATTENTION_FORCE_BUILD=TRUE ${D[*]}"; echo "$CXXID"; $CUDA/bin/nvcc --version | tail -2
    $PY -c 'import torch; print("torch", torch.__version__, "cuda", torch.version.cuda)'; sha256sum < $so | sed 's/-$/_C.abi3.so/'; } > $OUT/flash-attention-3/build.txt; cp $so $OUT/flash-attention-3/
  say "  built FlashAttention-3 in $(( $(date +%s) - s )) s, sha256 $(sha256sum < $so | cut -c1-16)"; [ $ARCH != 90a ] || precision $so bf16=HGMMA.*.F32.BF16 fp8=QGMMA.*.F32.E4M3.E4M3
}
fi8_build() {   # FlashInfer's FP8 kernels, two modules: the library compiles them itself, for the measured GPU. A run that is timed never compiles
  local x d have; rm -f $HBLD/flashinfer-fp8.ok; is_new flashinfer8 || return 0
  [ -e $W/state/flashinfer.ok ] || { say "  NOT BUILT: FlashInfer's FP8 kernels: its environment is not there (fetch.sh, item flashinfer)"; return 1; }
  go $OUT/flashinfer-fp8 900 env $FI8ENV $FI8CMD --rows flashinfer_fp8 --compile-only || { say "  NOT BUILT: FlashInfer's FP8 kernels: $(tail -n 1 $OUT/flashinfer-fp8/stderr.txt | cut -c1-250)"; return 1; }
  : > $HBLD/flashinfer-fp8.ok
  for x in $FI8_CODE; do d=${x%:*}; have=$(sed -n "s/^flashinfer_fp8 D=$d:.* GPU functions, sha256 \([0-9a-f]*\);.*/\1/p" $OUT/flashinfer-fp8/stdout.txt)
    if [ "$have" = "${x#*:}" ]; then say "  flashinfer_fp8 D $d: the same instructions as before the day"; else say "  OTHER INSTRUCTIONS than before the day in flashinfer_fp8, D $d: ${have:-none printed}. No failure, but its author has to know it"; fi
  done
}
hopper_build() {
  local t bad=0; own $HBLD hopper || return 1; rm -f $HOK
  if configure $HSRC $HBLD $ARCH; then for t in e16_wgmma_cu $([ $ARCH != 90a ] || echo e16_cutlass88_cu); do   # each on its own
    if make -C $HBLD -j$JOBS $t VERBOSE=1 > $OUT/build-$t.log 2>&1; then say "  built $t, sha256 $(sha256sum < $HBLD/bin/$t | cut -c1-16)"
    else say "  NOT BUILT: $t (build-$t.log): $(grep -m1 -E 'error|Error' $OUT/build-$t.log | cut -c1-200)"; rm -f $HBLD/bin/$t; bad=1; fi
  done; else bad=1; fi
  # another GPU has no such instructions: there the program has a stand-in, whose times are no result
  [ ! -x ${FILE[wgmma]} ] || { [ $ARCH != 90a ] || precision ${FILE[wgmma]} bf16=HGMMA.*.F32.BF16 dequantised=HGMMA.*.F32.BF16 fp8=QGMMA.*.F32.E4M3.E4M3 && code_record ${FILE[wgmma]} $OUT/build-e16_wgmma_cu.log || bad=1; }
  if [ -x ${FILE[cutlass88]} ]; then precision ${FILE[cutlass88]} bf16=HGMMA.*.F32.BF16 && code_record ${FILE[cutlass88]} $OUT/build-e16_cutlass88_cu.log || bad=1
    t=$(sha256sum 2> /dev/null < $OUT/code-e16_cutlass88_cu/kernels.tsv | cut -c1-64); if [ "$t" = $CL88_CODE ]; then say "  e16_cutlass88_cu: the same instructions as before the day"; else say "  OTHER INSTRUCTIONS than before the day in e16_cutlass88_cu: ${t:-no list}. No failure, but its author has to know it"; fi; fi
  fa3_build || bad=1; fi8_build || bad=1; return $bad
}
hopper_tests() {   # the tests of the library, from its own CMake
  local t n s bad=0 B=$HBLD/fkl-tests; [ -n "$HOPPER_TESTS" ] || { say "  hopper.env names no test of the library"; return 0; }
  FKLB_CUDA_HOME=$CUDA $CMAKE -S $HSRC/external/fkl -B $B -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER=$CUDA/bin/nvcc -DCUDA_ARCH=$ARCH -DENABLE_HIP=OFF -DBUILD_TEST=OFF "${CXX_OPT[@]}" > $OUT/configure-tests.log 2>&1 \
    || { say "  NOT BUILT: the tests of the library (configure-tests.log)"; return 1; }
  for t in $HOPPER_TESTS; do
    n=${t%:*}; s=${t#*:}; make -C $B -j$JOBS $n > $OUT/build-$n.log 2>&1 || { say "  NOT BUILT: the test $n (build-$n.log): $(grep -m1 -E 'error|Error' $OUT/build-$n.log | cut -c1-200)"; bad=1; continue; }
    go $OUT/tests/$n $s $(find $B -type f -name $n -perm -u+x | head -1) || { bad=1; say "  THE TEST $n FAILED, $(grep -c '^FAIL' $OUT/tests/$n/stdout.txt) lines: $(grep -m1 -iE '^FAIL|error|wrong' $OUT/tests/$n/stdout.txt | cut -c1-300)"; }
    [ ! -e $OUT/tests/$n/stopped.txt ] || gpu_works || return 1
  done; return $bad
}
serialized() {   # the compiler can run wgmma products one after the other, with only an info line that has this word. No failure: the outputs are right, only the overlap is lost
  local f n; for f in $OUT/build-*.log; do [ -e $f ] || continue; n=$(grep -ciw serialized $f) || continue; f=${f##*/build-}
    say "  SERIALIZED: in ${f%.log} the compiler runs products one after the other ($n lines in build-$f). The outputs do not change, but its times can be longer: $(grep -m1 -iw serialized $OUT/build-$f | cut -c1-250)"; done; return 0
}
hopper_pass() {   # hopper_pass <folder>: one complete pass of all new programs. After one that did not end well each of its rows runs once alone, so that a bad row does not take the others out
  local p r all bad=0; GONE=""; for p in $NEW; do
    all=$(all_rows $p); ROWSOF[$p]=$all; LIMIT=$PASSLIMIT start $p $1/$p 0 "$PASS" "$PPASS" && continue; bad=1; [ $LOST = 0 ] || return 2
    [[ -e $1/$p && $all == *,* ]] && [ "$(cat $1/$p/exit_code.txt)" != 0 ] || continue; say "  each row of ${FILE[$p]##*/} alone:"
    for r in ${all//,/ }; do GONE=${GONE// $p/}; ROWSOF[$p]=$r; LIMIT=$ALONELIMIT start $p $1/$p-$r 0 "$PASS" "$PPASS"; [ $LOST = 0 ] || return 2; done
  done; start_right $1 || bad=1; return $bad
}
dumps() {   # a mistake inside a kernel often gives nothing but "unspecified launch failure". So what failed by itself, a test or a row alone, runs once more, and CUDA writes the failing instruction and the registers into a file (a GPU core dump).
  # These runs decide nothing: they come after the list of the rows that passed, and no table reads their folder. Never in the other runs, because the variables can cost speed, and never with CUPTI, which CUDA 13.4 does not support beside them
  local f n c t0=$(date +%s); for f in $OUT/tests/*/ $OUT/pass/*/; do f=${f%/}; n=$OUT/dump/${f##*/}; [ $LOST = 0 ] || break
    [ ! -e $f/stopped.txt ] && grep -qsvx 0 $f/exit_code.txt && ! grep -qsvx 0 $f-*/exit_code.txt || continue   # the last one: its rows ran alone, and one of them failed
    [ $(( $(date +%s) - t0 )) -lt $DUMPTIME ] || { say "  no run for a GPU core dump of ${f##*/} and what follows: $(( DUMPTIME / 60 )) minutes are over"; break; }
    read -ra c < $f/command.txt   # no word of it has a space: the path of the work folder must not have one
    GT="" go $n $DUMPLIMIT env CUDA_ENABLE_COREDUMP_ON_EXCEPTION=1 CUDA_COREDUMP_FILE=$n/gpu-core.%p \
      CUDA_COREDUMP_GENERATION_FLAGS=skip_nonrelocated_elf_images,skip_global_memory,skip_shared_memory,skip_local_memory,skip_constbank_memory,skip_abort "${c[@]}"   # none of our data in the file, and no abort(): the program goes on. It can even say that there was no error, and end with 0
    [ ! -e $n/stopped.txt ] || gpu_works || break
  done; return 0
}
hopper_report() {   # everything that the authors of the programs need, in one small text file
  local r=$W/hopper-${HTAG:-none}-$(date +%H%M%S).txt f x n=0
  { echo "hopper with ${HOPPER_COMMIT:-no commit}, external/fkl $(git -C $HSRC/external/fkl rev-parse HEAD 2> /dev/null)"; head -3 $OUT/start.txt; echo "arch $ARCH, $CXXID"
    echo; echo "== the log"; cat $OUT/console.txt; echo; echo "== rows that passed"; cat $HOK 2> /dev/null || echo none
    for f in $OUT/dump/*/gpu-core.*; do [ -e $f ] || continue; x=${f%/*}; x=${r%.txt}-${x##*/}-${f##*.}.gpucore; cp $f $x; n=$(( n + 1 ))
      echo; echo "== a GPU core dump, with the failing instruction: ${x##*/}, $(( ($(stat -c %s $f) + 1023) / 1024 )) KB. No GPU is needed: cuda-gdb, then: target cudacore ${x##*/}"; done
    x=$(dmesg 2> /dev/null | grep 'NVRM: Xid' | tail -n 5); [ -z "$x" ] || { echo; echo "== the last errors of the GPU in the log of the kernel (dmesg), perhaps of other programs"; echo "$x"; }
    for f in pass gputime; do [ ! -e $OUT/$f ] || { echo; echo "== $f: the errors of every row in every configuration, against the fp32 reference"; $PY -I -B $HERE/outputs.py --errors $OUT/$f; }; done
    for f in $(cd $OUT && ls -d build*.log configure*.log 2> /dev/null); do grep -qE 'error|Error' $OUT/$f && { echo; echo "== $f: errors"; grep -E -A3 'error|Error' $OUT/$f | cut -c1-400 | head -40; }; done
    for f in $OUT/tests/*/ $OUT/flashinfer-fp8/ $OUT/pass/*/ $OUT/gputime/*/ $OUT/gpu-works*/*/*/; do [ -e $f/exit_code.txt ] || continue
      echo; echo "== ${f#$OUT/}: exit code $(cat $f/exit_code.txt)$([ ! -e $f/stopped.txt ] || echo ", $(cat $f/stopped.txt)")"; cat $f/command.txt | cut -c1-600
      [[ $f != $OUT/tests/* ]] || { cut -c1-2000 $f/stdout.txt | head -5000; cut -c1-2000 $f/stderr.txt | head -1000; continue; }   # a test of the library: its complete output
      tail -n 40 $f/stdout.txt | cut -c1-1000; tail -n 40 $f/stderr.txt | cut -c1-1000; done
  } > $r 2>&1; cp $r $OUT/; say "  COPY THE TEXT FILE NOW, for the authors of the programs (README, 10a): ${r#$W/}, $(( ($(stat -c %s $r) + 1023) / 1024 )) KB$([ $n = 0 ] || echo ", and $n GPU core dumps with the same beginning of the name")"
}
do_hopper() {
  local bad=0 rc=0 GT="" ONCE=1 p r n=0 all="" passed=""   # ONCE: a stop here counts only for this step
  [ -n "$HOPPER_COMMIT" ] || { say "  no commit: hopper.env names none, and the call gives no HOPPER_COMMIT. The attention has no new rows"; return 1; }
  need $PY $I16/e16_input_d64_s512_bh$(( TOKENS / 512 )).bin && built_e16 && compiler_ok && gpu_works || return 1; say "  the new programs of $HOPPER_COMMIT"
  HOPPER_COMMIT=$HOPPER_COMMIT ONLY=hopper bash $HERE/fetch.sh $W > $OUT/fetch.log 2>&1 9>&- 7>&- & CHILD=$!; wait $CHILD; rc=$?; CHILD=""
  [ $rc = 0 ] || { say "  NOT FETCHED (fetch.log): $(grep -E 'FAILED|STOP|already runs' $OUT/fetch.log | head -1 | cut -c1-250)"; hopper_report; return 1; }
  say "  $(git -C $HSRC log -1 --format='%cd %s' --date=iso | cut -c1-160), external/fkl $(git -C $HSRC/external/fkl rev-parse HEAD)"
  hopper_build || bad=1; hopper_tests || bad=1; serialized
  if [ $LOST = 0 ]; then hopper_pass $OUT/pass || bad=1; passed=$OUT/pass; fi
  if [ $LOST = 0 ]; then if gpu_time; then hopper_pass $OUT/gputime || bad=1; passed="$passed $OUT/gputime"; GT=""; else bad=1; fi; fi
  if [ $LOST = 1 ]; then say "  no new row passes: the GPU was lost in this step"; else $PY -I -B $HERE/outputs.py --passed $passed > $HOK || rm -f $HOK; fi
  for p in $NEW; do for r in $(all_rows $p | tr ',' ' '); do all="$all $r"; if grep -qsx $r $HOK; then n=$(( n + 1 )); else say "  DID NOT PASS: $r"; bad=1; fi; done; done
  say "  $n of $(wc -w <<< "$all") new rows passed and go into the attention: $(paste -sd' ' $HOK 2> /dev/null)"; cp $HOK $OUT/ 2> /dev/null; dumps; sleep 0.2; hopper_report; return $bad
}
