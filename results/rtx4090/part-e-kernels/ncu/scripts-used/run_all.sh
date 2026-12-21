#!/bin/bash
# Part E item 3, the ncu slot on the RTX 4090 (nvidia-smi index 1): the 13 profiles of ncu_one.sh (see there: the programs, variables,
# kernel selections, options and checks), in the order of LIST, each in profiles/<run>/; stops at the first failure. PROFILING ONLY: no
# time is taken, so no clock rule applies (ncu locks the clocks itself during its replay passes).
# Guards before anything starts (GUARD_ONLY=1: the guards only):
#   - the lock scratch/gpu-window.lock; this script is $S/run_all.sh at nice 0; no E16_, E19_, E20_ or CUDNN variable in this shell;
#   - the manifest window-files.sha256 is the prepared one (MANIFEST_SHA256) and names exactly the 6 files: the five binaries and ncu_one.sh;
#     every file matches it; no binary is a blocked program (scratch/blocked_programs.sh);
#   - the commits: e16_attention_cu, e19_crop_sweep_cu and e20_reductions_cu carry main 803d42cc and FKL ad1dbbb (scratch/part-e/compile/
#     progs-build, prepare.sh: SASS-identical to the gate build); e16_cudnn_cu and e16_cutlass_cu carry d4e5f624 (#121's official build);
#     none carries a -dirty or unknown commit;
#   - the libraries: under env -i, the three FKL programs with LD_LIBRARY_PATH=<cuda-13.4.3 lib64> resolve every library, cudart from it;
#     e16_cudnn_cu loads cuDNN and NVRTC of venv-xlib-jax with the static cudart, and those files match dev/cudnn929-libraries.sha256;
#     e16_cutlass_cu loads cudart of cuda-13.4.3;
#   - ncu is 2026.3.1 of cuda-13.4.3; the 10 E16 input files match window D's record and the folder holds nothing else;
#   - nothing else runs: no measurement, build or compile job (quiet_check.sh's busy_processes) and no other program on the RTX 4090;
#   - the output folder profiles/ is new.
# Before and after every run: the same "nothing else runs" check; if it fails, the slot stops there and says so (fkl-reduce has priority).
# After the last run: the inputs and the manifest are checked again. Console: run_all.console.txt (tee). Nothing is overwritten.
set -u
readonly T=/home/oscar/tfkl-bench
S=$T/scratch/part-e/ncu; O=$S/profiles; CONSOLE=$S/run_all.console.txt
PB=$T/scratch/part-e/compile/progs-build/bin; LB=$T/scratch/e16-compose/official/build/bin
B16=$PB/e16_attention_cu; B19=$PB/e19_crop_sweep_cu; B20=$PB/e20_reductions_cu; BCUDNN=$LB/e16_cudnn_cu; BCUTLASS=$LB/e16_cutlass_cu
MAIN=803d42ccef70d081dbe82ec5eec9cafc97ffc5f1; FKL=ad1dbbb481e5964d91ae60105d815eaeec0a3db3; LMAIN=d4e5f624edbf3a1caa9ffd3a59002dbe54d67e16
W=$T/scratch/part-e/compile/fkl-bench-803d42c; SCRIPTS=$W/scripts
INPUTS=$T/e16-work/inputs; INPUTS_SHA=$W/results/rtx4090/cleanup-window-d/inputs-sha256.txt
INPUTS_SHA_SHA256=5158c8f812d79eaeb2110832e0d3698a9181b2e1641cf55caee4fae0d012d8de
CUDNN_ROOT=$T/venv-xlib-jax/lib/python3.12/site-packages/nvidia/cudnn; NVRTC=$T/venv-xlib-jax/lib/python3.12/site-packages/nvidia/cu13/lib/libnvrtc.so.13
CUDNN_LIBS=$T/scratch/e16-compose/dev/cudnn929-libraries.sha256; CUDNN_LIBS_SHA256=e20a4e17532001d74d0b33384fa3c7c2f35c2cd71410ca19cd231180c89e7605
CUDALIB=$T/toolchains/cuda-13.4.3/lib64; NCU=$T/toolchains/cuda-13.4.3/bin/ncu; NCU_VERSION="Version 2026.3.1.0 (build 38829034) (public-release)"
NVSMI=/usr/bin/nvidia-smi
MANIFEST=$S/window-files.sha256; MANIFEST_SHA256=ddd166babb0e0bd14f56d00c9ad0f98e9af1fcbf17aaa1355f88b379321b505c
ONE=$S/ncu_one.sh
LIST="e16_mma_raw e16_mma_epilogue_fused e16_mma_fp8kv_fused e19_fkl_batch_10 e19_fkl_batch_150 e20_fkl_10 e20_fkl_150 cudnn_sdpa cudnn_fp8dequant cudnn_epilogue cutlass_fmha cutlass_epilogue cutlass_fp8dequant"
MOCK_MODE=""
if [ -n "${MOCK:-}" ]; then
  # a mock copy (mock/make_mock.sh writes it with its own paths and sets MOCK_COPY=1 in it); the real script never runs in mock mode
  [ "$(readlink -f "$0")" = "$T/scratch/part-e/ncu/run_all.sh" ] && { echo "MOCK is set, but this is the slot's own script: not starting"; exit 1; }
  [ "${MOCK_COPY:-}" = 1 ] || { echo "MOCK is set, but this is not a mock copy: not starting"; exit 1; }
  MOCK_MODE=1; echo "MOCK RUN: stubs only, no GPU"
else
  [ "$(readlink -f "$0")" = "$S/run_all.sh" ] || { echo "this script is not $S/run_all.sh: not starting"; exit 1; }
  [ "$(nice)" = 0 ] || { echo "this script runs at nice $(nice), not 0: not starting"; exit 1; }
  vars=$(compgen -e | grep -E '^(E16_|E19_|E20_|CUDNN)' | tr '\n' ' ')
  [ -z "$vars" ] || { echo "variables set in this shell: $vars: not starting"; exit 1; }
fi
exec 9> $T/scratch/gpu-window.lock
flock -n 9 || { echo "another GPU window or mock test holds $T/scratch/gpu-window.lock: not starting"; exit 1; }
source $T/scratch/blocked_programs.sh
refuse_blocked_binaries $B16 $B19 $B20 $BCUDNN $BCUTLASS || exit 1
[ -s $MANIFEST ] || { echo "no manifest $MANIFEST: not starting"; exit 1; }
echo "$MANIFEST_SHA256  $MANIFEST" | sha256sum -c --quiet > /dev/null 2>&1 || { echo "the manifest $MANIFEST is not the prepared one: not starting"; exit 1; }
[ "$(grep -c . $MANIFEST)" = 6 ] || { echo "the manifest does not name 6 files: not starting"; exit 1; }
for f in $B16 $B19 $B20 $BCUDNN $BCUTLASS $ONE; do grep -q -E "  $f\$" $MANIFEST || { echo "the manifest does not name $f: not starting"; exit 1; }; done
sha256sum -c --quiet $MANIFEST || { echo "a file differs from the manifest: not starting"; exit 1; }
for b in $B16 $B19 $B20; do
  { strings $b | grep -q -x $MAIN && strings $b | grep -q -x $FKL; } || { echo "$b does not carry $MAIN and FKL $FKL: not starting"; exit 1; }
done
for b in $BCUDNN $BCUTLASS; do strings $b | grep -q -x $LMAIN || { echo "$b does not carry $LMAIN: not starting"; exit 1; }; done
for b in $B16 $B19 $B20 $BCUDNN $BCUTLASS; do
  strings $b | grep -q -E '^[0-9a-f]{40}-dirty$|^unknown$' && { echo "$b carries a -dirty or unknown commit: not starting"; exit 1; }
done
if [ -z "$MOCK_MODE" ]; then
  for b in $B16 $B19 $B20; do
    L=$(env -i PATH=/usr/bin:/bin LD_LIBRARY_PATH=$CUDALIB ldd $b)
    ! echo "$L" | grep -q 'not found' && echo "$L" | grep -q "libcudart.so.13 => $CUDALIB/" || { echo "$b under env -i does not resolve its libraries, cudart from $CUDALIB: not starting"; exit 1; }
  done
  L=$(env -i PATH=/usr/bin:/bin ldd $BCUDNN)
  echo "$L" | grep -q "libcudnn.so.9 => $CUDNN_ROOT/lib/libcudnn.so.9" && echo "$L" | grep -q "libnvrtc.so.13 => $NVRTC" && ! echo "$L" | grep -q libcudart \
    || { echo "$BCUDNN under env -i does not load cuDNN and NVRTC of venv-xlib-jax with the static cudart: not starting"; exit 1; }
  env -i PATH=/usr/bin:/bin ldd $BCUTLASS | grep -q "libcudart.so.13 => $T/toolchains/cuda-13.4.3/" || { echo "$BCUTLASS under env -i does not load libcudart of cuda-13.4.3: not starting"; exit 1; }
  [ "$(sha256sum $CUDNN_LIBS | cut -d' ' -f1)" = "$CUDNN_LIBS_SHA256" ] && sha256sum -c --quiet $CUDNN_LIBS || { echo "the cuDNN or NVRTC files differ from $CUDNN_LIBS: not starting"; exit 1; }
  $NCU --version | grep -q -x -F "$NCU_VERSION" || { echo "$NCU is not '$NCU_VERSION': not starting"; exit 1; }
fi
inputs_ok() {
  [ "$(sha256sum $INPUTS_SHA | cut -d' ' -f1)" = "$INPUTS_SHA_SHA256" ] && ( cd $INPUTS && sha256sum -c --quiet $INPUTS_SHA ) && [ "$(ls $INPUTS | wc -l)" = "$(grep -c . $INPUTS_SHA)" ]
}
inputs_ok || { echo "the E16 inputs differ from window D's record, or the folder holds other files: not starting"; exit 1; }
source $SCRIPTS/quiet_check.sh || { echo "$SCRIPTS/quiet_check.sh does not load: not starting"; exit 1; }
foreign_gpu() { $NVSMI -i 1 --query-compute-apps=pid,process_name --format=csv,noheader | grep -v -E ', /usr/'; }
quiet() {   # quiet: prints what runs that should not (busy processes, programs on the RTX 4090); nothing if the machine is quiet
  local b g; b=$(busy_processes); g=$(foreign_gpu)
  [ -n "$b$g" ] && echo "busy: $(echo $b | cut -c1-200); GPU: $g"
}
q=$(quiet); [ -n "$q" ] && { echo "something else runs: $q: not starting"; exit 1; }
[ -e $O ] && { echo "$O exists: not starting (nothing is overwritten)"; exit 1; }
[ -e $CONSOLE ] && { echo "$CONSOLE exists: not starting (nothing is overwritten)"; exit 1; }
[ -n "${GUARD_ONLY:-}" ] && { echo "guard ok at $(date +%H:%M:%S): 6 files match the manifest $MANIFEST_SHA256; the FKL programs carry $MAIN and FKL $FKL, the library programs $LMAIN; libraries and inputs match; ncu ok; nothing else is running; the lock is free"; exit 0; }
mkdir -p $O
exec > >(tee -a $CONSOLE 9>&-) 2>&1
echo "# $(date -Iseconds) Part E ncu slot starts: 13 runs; run_all.sh sha256 $(sha256sum < "$0" | cut -c1-64); manifest $MANIFEST_SHA256; load $(cut -d' ' -f1-3 /proc/loadavg)"
$NVSMI -i 1 --query-gpu=name,pci.bus_id,driver_version,pstate,clocks.sm,clocks.max.sm,temperature.gpu --format=csv > $O/gpu-before.csv
n=0
for run in $LIST; do
  q=$(quiet); [ -n "$q" ] && { echo "# $(date -Iseconds) STOPPED before $run: something else runs: $q"; exit 1; }
  bash $ONE $run $O/$run 9>&- || { echo "# $(date -Iseconds) STOPPED at $run (see $O/$run)"; exit 1; }
  q=$(quiet); [ -n "$q" ] && { echo "# $(date -Iseconds) STOPPED after $run: something else runs: $q ($run may be affected)"; exit 1; }
  n=$(( n + 1 ))
done
$NVSMI -i 1 --query-gpu=name,pstate,clocks.sm,temperature.gpu --format=csv > $O/gpu-after.csv
inputs_ok || { echo "# $(date -Iseconds) the E16 inputs changed during the slot"; exit 1; }
sha256sum -c --quiet $MANIFEST || { echo "# $(date -Iseconds) a file of the manifest changed during the slot"; exit 1; }
echo "# $(date -Iseconds) Part E ncu slot ends: $n/13 runs ok"
