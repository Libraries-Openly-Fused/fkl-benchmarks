# run.sh reads this file only with REHEARSAL=1: a practice day on a GPU without tensor memory (compute capability 8.9 or 12.x, for example an RTX 5050), to learn the steps and the waiting. No number of it is a result.
# FKL's kernels need tensor memory. In their place run the stand-ins of the same programs (E16_TMEM_STAND_IN): FKL's attention without tensor memory, with the rows fkl_tmem_fp8 and fkl_tmem_bf16 only
R=" REHEARSAL"; CARD=$(nvidia-smi -i $GPU --query-gpu=compute_cap --format=csv,noheader 2> /dev/null)
case $CARD in 8.9|12.*) ;; 10.*|11.*) echo "STOP: GPU $GPU has the compute capability $CARD and tensor memory. This is a real day: start again without REHEARSAL=1"; exit 1;; *) echo "STOP: REHEARSAL=1 needs a GPU of compute capability 8.9 or 12.x, and GPU $GPU has '$CARD'"; exit 1;; esac
[ "${ARCH:-${CARD/./}}" = ${CARD/./} ] || { echo "STOP: ARCH=$ARCH, but GPU $GPU needs ${CARD/./}. REHEARSAL=1 sets it by itself"; exit 1; }
ARCH=${CARD/./}; TOKENS=${TOKENS:-65536}
tee() { if [ "$1" = -a ]; then sed -u '/REHEARSAL/!s/^/REHEARSAL /' | command tee "$@"; else command tee "$@"; fi; }   # the lines of the Python scripts in the logs, too
rehearsal_paths() { T4=$SRC4/build/rehearsal-$ARCH; B4TESTS=$SRC4/build/rehearsal-tests-$ARCH/bin/Release; B4_FIRST=fkl_tmem_fp8,fkl_tmem_bf16; B4_LINES="only the lines that need no tensor memory"
  FIROWS=flashinfer_bf16,flashinfer_fp8; FIEPI=""; FICMD="$FICMD --own-choice-test"; }   # of FlashInfer only its own choice runs without tensor memory: its rows say TEST
rehearsal_build() {   # rehearsal_build <record folder>: after the builds of the real day, which run here too: the stand-ins and the two tests, for this GPU
  local also=""; [ $B4_VERSION = fallback ] || also=e16_tmem_affine_cu; rm -rf $T4 $SRC4/build/rehearsal-tests-$ARCH
  ( cd $SRC4 && export FKLB_CUDA_HOME=$CUDA PATH=$CUDA/bin:$PATH && $CMAKE --preset rtx5050 -B $T4 -DFKLB_CUDA_ARCH=$ARCH -DE16_TMEM_STAND_IN=ON "${CXX_OPT[@]}" && $CMAKE --build $T4 -j $JOBS --target e16_tmem_cu $also \
    && $CMAKE -S external/fkl -B build/rehearsal-tests-$ARCH -DCMAKE_BUILD_TYPE=Release -DCUDA_ARCH=$ARCH -DCMAKE_CUDA_COMPILER=$CUDA/bin/nvcc -DENABLE_CPU=OFF -DENABLE_HIP=OFF "${CXX_OPT[@]}" \
    && $CMAKE --build build/rehearsal-tests-$ARCH -j $JOBS --target utest_flash_attention_tmem_instructions_cu utest_flash_attention_tmem_gpu_cu ) > $1/build-rehearsal.log 2>&1 || { say "  THE BUILD OF THE STAND-INS FAILED: see build/build-rehearsal.log"; return 1; }
  echo "$CXXID" > $T4/made-by-b4test; [ -z "$also" ] || echo "$CXXID" > $T4/affine-right
  say "  the programs of the day are built and checked, but this GPU cannot run them. From here on their stand-ins run, and no number of them is a result"
}
rehearsal_tests() { say "  this GPU has no tensor memory, so the tests could not run completely, and that counts as a failed test. Do now what you would do on the day. The word that you would then get is: go on, with B4_GO=1 and without B4_ROWS"; }
rehearsal_mark() {   # rehearsal_mark <record folder of a step>: also a file that somebody finds alone says what it is
  local f; echo "REHEARSAL on $($SMI --query-gpu=name --format=csv,noheader), with $TOKENS tokens. No number in this folder is a result" > $1/REHEARSAL.txt
  for f in $1/tables/*.csv $1/gputime/tables/*.csv; do [ ! -e $f ] || sed -i '1i # REHEARSAL: no number of this table is a result' $f; done
}
