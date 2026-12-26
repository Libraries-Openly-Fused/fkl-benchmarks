#!/bin/bash
# GPU window "e16-attention-rtx5050" on the RTX 5050 (sm_120, nvidia-smi index 0): the attention section with bf16 and with FP8 inputs in one session, 20 configurations with 65536 tokens (Oscar, 2026-12-25:
# not comparable with the RTX 4090 records of 262144). Written by official-4090/make_window_5050.py from the accepted window of BW-1a: same guards, isolation, warm-up and stop rules.
# 0. CHECK, no result: cuDNN's Python engine and flash-attention 4 with every other plan (check, check8), three passes each; scripts/e16_plan_choices.py writes the fastest ones for the rows *_alt.
# 1. TIMED: three rounds of fkl cudnn cutlass fp8 fp8cutlass fp8py pyplain fi; round 1 in the reverse order.   2. NSYS: the same at rotate 0.   3. NCU: the same with D = 64, not causal, S = 512, one untimed call per row.
# Rows of e16_baselines.py: cudnn_python,flash_attn4.
readonly T=/home/oscar/tfkl-bench MROOT=/home/oscar/tfkl-bench/scratch/blackwell/official-4090/run5050-cd1780de/mock
NAME=e16-attention-rtx5050
GPU=0   # nvidia-smi index of the measured GPU
S=/home/oscar/tfkl-bench/scratch/blackwell/official-4090/run5050-cd1780de
W=$S/main
BFKL=$S/build/bin/e16_attention_cu; BCUDNN=$S/build/bin/e16_cudnn_cu; BCUTLASS=$S/build/bin/e16_cutlass_cu; BFP8=$S/build/bin/e16_fp8_cu; BFP8CUTLASS=$S/build/bin/e16_fp8_cutlass_cu
O=$T/scratch/blackwell/official-4090; PYFI=$O/venv-flashinfer/bin/python; FISCRIPT=/home/oscar/tfkl-bench/scratch/blackwell/official-4090/run5050-cd1780de/main/pytorch-attention/e16_flashinfer.py; FIWORK=$O/fi/workspace-5050; FITOOLS=$O/tools
FILIST=$O/fi/installed.txt; FIMODULES=$S/flashinfer-modules.sha256; FIMODULES_SHA256=23d90336cd94ce3a300bb93d22d2e54dea17ae3d15cabc5b3716f52a9b288581   # the six compiled modules, their sources and build files
FI_WANT="flashinfer-python 0.7.8 torch 2.14.1+cu130; 56 packages as pinned"
MAIN=cd1780de4360459acd0ded354509f8f0dfeb6feb; FKL=413df91ae3d67e7adf07848c7888f46b28bacb28
PYC=68991391af3a14204d89ac4d44b6c607b60d3565   # the reviewed head of #134
PY=$T/scratch/blackwell/venv-bw/bin/python; PY16=$W/pytorch-attention/e16_baselines.py; PY8=$W/pytorch-attention/e16_fp8_baselines.py; CHOOSER=$W/scripts/e16_plan_choices.py; TRITON_ENV=$W/scripts/triton_env.sh
PYENV_WANT="Python 3.12.13; torch 2.14.1+cu130 cuda 13.0 cudnn 92400 triton 3.8.0 flash-attn 2.8.3.post2 flash-attn-4 4.0.0b45 nvidia-cutlass-dsl 4.9.0 nvidia-cudnn-frontend 1.35.1 nvidia-cudnn-cu13 9.24.0.43"
NCUFI=(--section LaunchStats --section Occupancy --metrics sass__inst_executed_per_opcode_with_modifier_all,smsp__inst_executed.sum --cache-control all --clock-control base --target-processes application-only)   # FlashInfer: its program starts ninja and cuobjdump, and ncu hung in 5 of 14 calls that followed the child processes, in 0 of 22 without them (2026-12-26)
PYROWS=cudnn_python,flash_attn4; ITERS=   # ITERS: a rehearsal with that many short blocks per row; empty: the programs' own
TOKENS=65536   # BH x S of every configuration (Oscar, 2026-12-25: fewer tokens than the 262144 of the earlier records, so that it runs faster)
INPUTS=$T/e16-work/inputs-t$TOKENS; INPUTS_SHA=$S/inputs-sha256.txt
INPUTS_SHA_SHA256=656e1c9d7c25a9cd8d216382192e28c396200026df41b42ffdd00c9f54da1050
INPUTS8=$T/e16-work/inputs-fp8-t$TOKENS; INPUTS8_SHA=$S/inputs-fp8-sha256.txt; INPUTS8_SHA_SHA256=222679b5595f84e4d2b9b88ebe6a5c13ecf086ee6c039284c23ed412454e2510
CUDNN_ROOT=$T/venv-xlib-jax/lib/python3.12/site-packages/nvidia/cudnn; NVRTC=$T/venv-xlib-jax/lib/python3.12/site-packages/nvidia/cu13/lib/libnvrtc.so.13
CUDNN_LIBS=$T/scratch/e16-compose/dev/cudnn929-libraries.sha256; CUDNN_LIBS_SHA256=e20a4e17532001d74d0b33384fa3c7c2f35c2cd71410ca19cd231180c89e7605
CUDALIB=$T/toolchains/cuda-13.4.3/lib64
NSYS=$T/toolchains/cuda-13.4.3/bin/nsys; NCU=$T/toolchains/cuda-13.4.3/bin/ncu
NSYS_VERSION="NVIDIA Nsight Systems version 2026.3.2.476-263238834031v0"; NCU_VERSION="Version 2026.3.1.0 (build 38829034) (public-release)"
NSYSOPT=(profile --trace=cuda --sample=none --cpuctxsw=none --force-overwrite=false)
NCUOPT=(--section LaunchStats --section Occupancy --metrics sass__inst_executed_per_opcode_with_modifier_all,smsp__inst_executed.sum --cache-control all --clock-control base --target-processes all)
NCUCPP=(--kernel-name-base demangled --kernel-name "regex:launchDPP_Kernel|affineBf16|dequantKVe4m3x16|dequantQKVe4m3x16|attention_kernel_batched_impl")
NCUPY=(--nvtx --nvtx-include "regex:E16.*/")
# the folder of the agent that nsys starts outside the run's process tree (own_pids)
AGENT_DIR=$T/toolchains/cuda-13.4.3/nsight-systems-2026.3.2/target-linux-x64
OUT=$S/window; MANIFEST=$S/window-files.sha256; MANIFEST_SHA256=a7bb5175ccf9d7dc10de2b88d007fb400c9e86eb17adfb13aada90fc17eb773d
LOG=$T/fkl-benchmarks/results/rtx4090/e0-run.log
NVSMI=/usr/bin/nvidia-smi; SS=/usr/bin/ss; SCRIPTS=$W/scripts
CORES=0-3,16-19; SAMPLER_CORE=14; LOGGER_CORE=12
declare -A DIRN=([fkl]=e16-attention [cudnn]=e16-cudnn [cutlass]=e16-cutlass [fp8]=e16-fp8 [fp8cutlass]=e16-fp8-cutlass [fp8py]=e16-fp8-baselines [pyplain]=e16-baselines [fi]=e16-flashinfer [check]=e16-plan-check [check8]=e16-fp8-plan-check)
declare -A CSVN=([fkl]=e16_attention.csv [cudnn]=e16_cudnn.csv [cutlass]=e16_cutlass.csv [fp8]=e16_fp8.csv [fp8cutlass]=e16_fp8_cutlass.csv [fp8py]=e16_fp8_baselines.csv [pyplain]=e16_baselines.csv [fi]=e16_flashinfer.csv [check]=e16_baselines_check.csv [check8]=e16_fp8_check.csv)
declare -A ROWS=([fkl]="152 152" [cudnn]="120 120" [cutlass]="60 60" [fp8]="61 60" [fp8cutlass]="21 20" [fp8py]="after the check" [pyplain]="after the check" [fi]="60 60" [check]="880 270" [check8]="820 210") PROBES=([check]=1 [pyplain]=1)
declare -A NCUROWS=([fkl]="8 0" [cudnn]="6 0" [cutlass]="3 0" [fp8]="4 0" [fp8cutlass]="2 0" [fp8py]="after the check" [pyplain]="after the check" [fi]="3 0")   # D 64, not causal, S 512
declare -A KIND=([fkl]=shell [cudnn]=envi [cutlass]=envi [fp8]=shell [fp8cutlass]=envi [fp8py]=python [pyplain]=python [fi]=flashinfer [check]=python [check8]=python)
declare -A TIMEOUT=([fkl]=1800 [cudnn]=900 [cutlass]=900 [fp8]=1800 [fp8cutlass]=900 [fp8py]=3600 [pyplain]=3600 [fi]=1800 [check]=1800 [check8]=1800)
IDLE_CORES=${IDLE_CORES:-0.5}; IDLE_MAX=${IDLE_MAX:-300}; IDLE_SECONDS=3
GENV="CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU"
MOCK_MODE=""
if [ -n "${MOCK:-}" ]; then
  [ "$(readlink -f "$0")" = "$S/window.sh" ] && { echo "MOCK is set, but this is the window's own script $S/window.sh: not starting"; exit 1; }
  { [ "$(dirname "$(readlink -f "$MOCK")")" = $MROOT ] && [[ $MOCK == *.def ]] && [ -f "$MOCK" ]; } \
    || { echo "MOCK=$MOCK is not a definition file of $MROOT (mock/<name>.def): not starting"; exit 1; }
  # shellcheck disable=SC1090
  source "$MOCK" || { echo "the mock definition $MOCK does not load: not starting"; exit 1; }
  for p in "$BFKL" "$BCUDNN" "$BCUTLASS" "$BFP8" "$BFP8CUTLASS" "$PYFI" "$FISCRIPT" "$FIWORK" "$FITOOLS" "$FIMODULES" "$PY8" "$CHOOSER" "$INPUTS8" "$MANIFEST" "$OUT" "$NVSMI" "$LOG" "$S" "$SCRIPTS" "$PY" "$PY16" "$TRITON_ENV" "$INPUTS" "$NSYS" "$NCU" "$AGENT_DIR" "$SS"; do
    case $p in /*) ;; *) echo "MOCK: $p is not an absolute path: not starting"; exit 1;; esac
    case $(readlink -m "$p") in $MROOT/*) ;; *) echo "MOCK: $p is not under $MROOT: not starting"; exit 1;; esac
  done
  for p in "$NVSMI" "$SS" "$PY" "$BFKL" "$BCUDNN" "$BCUTLASS" "$BFP8" "$BFP8CUTLASS" "$PYFI" "$NSYS" "$NCU"; do
    case $(readlink -f "$p") in $MROOT/bin/*) [ -x "$p" ] || { echo "MOCK: $p is not executable: not starting"; exit 1; };;
      *) echo "MOCK: $p is not a tool of $MROOT/bin: not starting"; exit 1;; esac
  done
  GENV="CUDA_VISIBLE_DEVICES="; export CUDA_VISIBLE_DEVICES=
  MOCK_MODE=1
  echo "MOCK RUN ($MOCK): stubs only, no GPU; runs on cores $CORES"
else
  [ "$(readlink -f "$0")" = "$S/window.sh" ] || { echo "this script is not $S/window.sh: not starting"; exit 1; }
  [ "$(nice)" = 0 ] || { echo "this script runs at nice $(nice), not 0: not starting"; exit 1; }
  vars=$(compgen -e | grep -E '^(E16_|TORCH|PYTORCH|TRITON_|PYTHON|CUDNN|FLASH_ATT|FA_|CUTE_|FROST_|FLASHINFER)' | tr '\n' ' ')
  [ -z "$vars" ] || { echo "variables set in this shell: $vars: not starting"; exit 1; }
  source $T/toolchains/env-cuda13.4.sh > /dev/null || { echo "env-cuda13.4.sh does not load: not starting"; exit 1; }
fi
exec 9> $T/scratch/gpu-window.lock
flock -n 9 || { echo "another GPU window or mock test holds $T/scratch/gpu-window.lock: not starting"; exit 1; }
source $T/scratch/blocked_programs.sh   # no frozen or blocked program runs: refuses before anything starts
refuse_blocked_binaries $BFKL $BCUDNN $BCUTLASS $BFP8 $BFP8CUTLASS || exit 1
# the manifest is the prepared one, names exactly the ten files, and every file matches it
[ -s $MANIFEST ] || { echo "no manifest $MANIFEST: not starting"; exit 1; }
echo "$MANIFEST_SHA256  $MANIFEST" | sha256sum -c --quiet > /dev/null 2>&1 || { echo "the manifest $MANIFEST is not the prepared one: not starting"; exit 1; }
[ "$(grep -c . $MANIFEST)" = 10 ] || { echo "the manifest does not name 10 files: not starting"; exit 1; }
for f in $BFKL $BCUDNN $BCUTLASS $BFP8 $BFP8CUTLASS $PY16 $PY8 $CHOOSER $TRITON_ENV $FISCRIPT; do grep -q -E "  $f\$" $MANIFEST || { echo "the manifest does not name $f: not starting"; exit 1; }; done
sha256sum -c --quiet $MANIFEST || { echo "a file differs from the manifest: not starting"; exit 1; }
# the commits the binaries carry
for b in $BFKL $BCUDNN $BCUTLASS $BFP8 $BFP8CUTLASS; do
  strings $b | grep -q -x $MAIN || { echo "$b does not carry $MAIN: not starting"; exit 1; }
  strings $b | grep -q -E '^[0-9a-f]{40}-dirty$|^unknown$' && { echo "$b carries a -dirty or unknown commit: not starting"; exit 1; }
done
for b in $BFKL $BFP8; do strings $b | grep -q -x $FKL || { echo "$b does not carry FKL $FKL: not starting"; exit 1; }; done
fi_modules_ok() { echo "$FIMODULES_SHA256  $FIMODULES" | sha256sum -c --quiet > /dev/null 2>&1 && ( cd $FIWORK && sha256sum -c --quiet $FIMODULES ) > /dev/null 2>&1 \
  && [ "$(find $FIWORK -type f | grep -c -E '/build[.]ninja$|[.]so$|[.]o$')" = "$(grep -c -E '/build[.]ninja$|[.]so$|[.]o$' $FIMODULES)" ]; }   # new source files are allowed: the library writes those of a variant that it does not compile
fi_modules_ok || { echo "FlashInfer's modules in $FIWORK are not the prepared ones ($FIMODULES): not starting"; exit 1; }
[ "$(find $FIWORK -name build.ninja | wc -l)" = 6 ] && ! find $FIWORK -name build.ninja -exec grep -l -e '--device-debug' -e ' -O0' {} + | grep -q . || { echo "FlashInfer does not have six modules, or one is a debug build: not starting"; exit 1; }
export TMPDIR=$S/window-tmp; mkdir -p $TMPDIR
[ -z "$(ls -A $TMPDIR)" ] || { echo "TMPDIR $TMPDIR is not empty: not starting"; exit 1; }
pyenv() { CUDA_VISIBLE_DEVICES= $PY -c 'import platform, importlib.metadata as m, torch, triton
print("Python", platform.python_version() + "; torch", torch.__version__, "cuda", torch.version.cuda, "cudnn", torch.backends.cudnn.version(), "triton", triton.__version__, *[y for x in ("flash-attn", "flash-attn-4", "nvidia-cutlass-dsl", "nvidia-cudnn-frontend", "nvidia-cudnn-cu13") for y in (x, m.version(x))])' 2>&1; }
if [ -z "$MOCK_MODE" ]; then
  [ "$(git -C $W rev-parse HEAD)" = $MAIN ] && [ "$(git -C $W/external/fkl rev-parse HEAD)" = $FKL ] && [ "$(git -C $W ls-tree HEAD external/fkl | awk '{print $3}')" = $FKL ] \
    && [ -z "$(git -C $W status --porcelain --untracked-files=no)" ] || { echo "$W is not a clean $MAIN with FKL $FKL: not starting"; exit 1; }
  git -C $W diff --quiet $PYC HEAD -- scripts/triton_env.sh scripts/e16_join_clock.py scripts/e16_summary.py \
    || { echo "triton_env.sh or a summary script differs from that of 68991391: not starting"; exit 1; }
  [ -x $AGENT_DIR/nsys ] || { echo "no nsys in AGENT_DIR $AGENT_DIR: not starting"; exit 1; }
  ldd $BFKL | grep -q "libcudart.so.* => $CUDALIB/" || { echo "$BFKL does not load libcudart from $CUDALIB: not starting"; exit 1; }
  L=$(env -i PATH=/usr/bin:/bin ldd $BCUDNN)
  echo "$L" | grep -q "libcudnn.so.9 => $CUDNN_ROOT/lib/libcudnn.so.9" && echo "$L" | grep -q "libnvrtc.so.13 => $NVRTC" && ! echo "$L" | grep -q libcudart \
    || { echo "$BCUDNN under env -i does not load cuDNN and NVRTC of venv-xlib-jax with the static cudart: not starting"; exit 1; }
  env -i PATH=/usr/bin:/bin ldd $BCUTLASS | grep -q "libcudart.so.13 => $T/toolchains/cuda-13.4.3/" || { echo "$BCUTLASS under env -i does not load libcudart of cuda-13.4.3: not starting"; exit 1; }
  [ "$(sha256sum $CUDNN_LIBS | cut -d' ' -f1)" = "$CUDNN_LIBS_SHA256" ] && sha256sum -c --quiet $CUDNN_LIBS || { echo "the cuDNN or NVRTC files differ from $CUDNN_LIBS: not starting"; exit 1; }
  [ "$($NSYS --version)" = "$NSYS_VERSION" ] || { echo "$NSYS is not '$NSYS_VERSION': not starting"; exit 1; }
  $NCU --version | grep -q -x -F "$NCU_VERSION" || { echo "$NCU is not '$NCU_VERSION': not starting"; exit 1; }
  [ "$(sha256sum $INPUTS_SHA | cut -d' ' -f1)" = "$INPUTS_SHA_SHA256" ] || { echo "$INPUTS_SHA is not the prepared one: not starting"; exit 1; }
  ( cd $INPUTS && sha256sum -c --quiet $INPUTS_SHA ) || { echo "an input file differs from $INPUTS_SHA: not starting"; exit 1; }
  [ "$(ls $INPUTS | wc -l)" = "$(grep -c . $INPUTS_SHA)" ] || { echo "$INPUTS holds other files: not starting"; exit 1; }
  # the library that was compiled is the pinned one: every header of FKL in the compiler's dependency lists is in the worktree's external/fkl
  for d in fkl-self/CMakeFiles/e16_attention_cu.dir/attention/e16_attention.cu.o.d fkl-self/CMakeFiles/e16_fp8_cu.dir/attention/e16_fp8.cu.o.d; do
    h=$(tr ' ' '\n' < $S/build/$d | grep '/fused_kernel/'); [ -n "$h" ] && ! echo "$h" | grep -q -v "^$W/external/fkl/include/" || { echo "$S/build/$d: a header of FKL is not from $W/external/fkl: not starting"; exit 1; }
  done
  [ "$(sha256sum $INPUTS8_SHA | cut -d' ' -f1)" = "$INPUTS8_SHA_SHA256" ] && ( cd $INPUTS8 && sha256sum -c --quiet $INPUTS8_SHA ) && [ "$(ls $INPUTS8 | wc -l)" = "$(grep -c . $INPUTS8_SHA)" ] \
    || { echo "the FP8 inputs in $INPUTS8 are not the prepared ones: not starting"; exit 1; }
  gotfi=$(CUDA_VISIBLE_DEVICES= env -i PATH=/usr/bin:/bin HOME=$O/fi/home TMPDIR=$O/fi/tmp PYTHONNOUSERSITE=1 $PYFI -I -B - $FILIST 2>&1 <<'FIPY'
import importlib.metadata as m, re, sys
n = lambda x: re.sub(r"[-_.]+", "-", x.lower()); want = {n(l.split("==")[0]): l.strip().split("==")[1] for l in open(sys.argv[1]) if "==" in l}; got = {n(d.metadata["Name"]): d.version for d in m.distributions()}
print(f"flashinfer-python {got.get('flashinfer-python')} torch {got.get('torch')}; {len(got)} packages {'as pinned' if got == want else 'NOT AS PINNED'}")
FIPY
)
  [ "$gotfi" = "$FI_WANT" ] || { echo "FlashInfer's environment is '$gotfi', not '$FI_WANT': not starting"; exit 1; }
  got=$(pyenv); [ "$got" = "$PYENV_WANT" ] || { echo "the Python environment is '$got', not '$PYENV_WANT': not starting"; exit 1; }
  [ -z "$(ls -A $TMPDIR)" ] || { echo "the version check left files in $TMPDIR: not starting"; exit 1; }
fi
source $SCRIPTS/quiet_check.sh || { echo "$SCRIPTS/quiet_check.sh does not load: not starting"; exit 1; }
source $SCRIPTS/os_kernel_lines.sh || { echo "$SCRIPTS/os_kernel_lines.sh does not load: not starting"; exit 1; }
LOADLOGGER=$SCRIPTS/load_logger.py; [ -f $LOADLOGGER ] || { echo "no $LOADLOGGER: not starting"; exit 1; }
# foreign_gpu: a process outside /usr with a context on EITHER GPU (a program of this machine's work, not the desktop session): the GPUs share the host
foreign_gpu() { $NVSMI --query-compute-apps=pid,process_name --format=csv,noheader | grep -v -E ', /usr/'; }
# remote_desktop: the number of open connections to the remote desktop (port 3389), empty when there is none; it draws with the RTX 5050. Never an address
remote_desktop() { local n; n=$($SS -Htn state established '( sport = :3389 )' | grep -c .); [ "$n" -gt 0 ] && echo "$n open"; }
busy=$(busy_processes)
if [ -n "$busy" ]; then echo "a measurement, a build or a compile job is running: not starting"; echo "$busy" | cut -c1-200; exit 1; fi
gpuapps=$(foreign_gpu)
[ -n "$gpuapps" ] && { echo "a program uses a GPU: not starting"; echo "$gpuapps"; exit 1; }
[ -n "$(remote_desktop)" ] && { echo "a remote-desktop connection is open: not starting"; exit 1; }
[ -e $OUT ] && { echo "$OUT exists: not starting (nothing is overwritten)"; exit 1; }
[ -n "${GUARD_ONLY:-}" ] && { echo "guard ok at $(date +%H:%M:%S): 10 files match the manifest $MANIFEST_SHA256; the binaries carry $MAIN (e16_attention_cu FKL $FKL); cuDNN/NVRTC files match; ${got:-mock}; nothing else is running; load $(cut -d' ' -f1-3 /proc/loadavg)"; exit 0; }
mkdir -p $OUT
exec > >(tee -a $OUT/window-console.txt 9>&-) 2>&1
cp "$0" $OUT/window-script.sh
echo "# $(date -Iseconds) GPU window $NAME starts (IDLE_CORES=$IDLE_CORES IDLE_MAX=$IDLE_MAX); script sha256 $(sha256sum < "$0" | cut -c1-64); manifest $MANIFEST_SHA256; load before: $(cut -d' ' -f1-3 /proc/loadavg); no compile job, transfer or measurement running (checked); the desktop session runs" | tee -a $LOG
os_kernel_lines | tee -a $LOG
{ date -Iseconds; cat /proc/loadavg; ps -eo pid,pcpu,psr,comm,args --sort=-pcpu | head -16 | cut -c1-150
  echo "compute contexts on both GPUs: $($NVSMI --query-compute-apps=pid,process_name --format=csv,noheader | tr '\n' ';')"; echo "remote desktop: $(remote_desktop)."
  echo "manifest:"; sha256sum -c $MANIFEST
  if [ -z "$MOCK_MODE" ]; then
    for r in $W $W/external/fkl; do echo "$r $(git -C $r rev-parse HEAD)"; git -C $r status --porcelain --untracked-files=no; done
    echo "inputs ($INPUTS):"; ( cd $INPUTS && sha256sum -c $INPUTS_SHA )
    echo "cuDNN and NVRTC files:"; sha256sum -c $CUDNN_LIBS
    for b in $BFKL $BCUDNN $BCUTLASS; do echo "$b: commits $(strings $b | grep -E '^[0-9a-f]{40}(-dirty)?$|^unknown$' | sort -u | tr '\n' ' ')"; done
    echo "$BFKL (this shell):"; ldd $BFKL | grep -E 'cudart|cublas|cudnn|nvrtc'
    for b in $BCUDNN $BCUTLASS; do echo "$b (env -i):"; env -i PATH=/usr/bin:/bin ldd $b | grep -E 'cudart|cublas|cudnn|nvrtc'; done
    echo "nsys: $NSYS $($NSYS --version)"; echo "ncu: $NCU $($NCU --version | tail -1)"
    echo "python: $got"
  fi; } > $OUT/environment-before.txt 2>&1
$NVSMI -i $GPU --query-gpu=name,pci.bus_id,driver_version,pstate,clocks.sm,clocks.max.sm,power.limit,pcie.link.gen.current,pcie.link.width.current,utilization.gpu,temperature.gpu --format=csv > $OUT/gpu-info.csv
taskset -c $LOGGER_CORE nice -n 19 python3 $LOADLOGGER --log $OUT/load.log --interval 5 > /dev/null 2>&1 9>&- &
LOGGER_PID=$!
taskset -c $SAMPLER_CORE $NVSMI -i $GPU --query-gpu=timestamp,clocks.sm,clocks.mem,pstate,utilization.gpu,power.draw,temperature.gpu,pcie.link.gen.current,pcie.link.width.current --format=csv,noheader -lms 100 \
  > $OUT/gpu_clocks.csv 2> $OUT/gpu_clocks.err 9>&- &
SAMPLER_PID=$!
MONITOR_PID=""
stop_helpers() {
  [ -n "$MONITOR_PID" ] && { kill $MONITOR_PID 2> /dev/null; wait $MONITOR_PID 2> /dev/null; MONITOR_PID=""; }
  kill $SAMPLER_PID 2> /dev/null; wait $SAMPLER_PID 2> /dev/null
  kill $LOGGER_PID 2> /dev/null; wait $LOGGER_PID 2> /dev/null
}
finish() {   # finish <message>: stops the helpers, writes the environment after, logs the end
  trap - INT TERM HUP
  stop_helpers
  { date -Iseconds; cat /proc/loadavg; ps -eo pid,pcpu,psr,comm,args --sort=-pcpu | head -16 | cut -c1-150; } > $OUT/environment-after.txt 2>&1
  echo "# $(date -Iseconds) GPU window $NAME $1" | tee -a $LOG
  echo "$NAME window end $(date -Iseconds)"
}
trap 'finish "STOPPED (interrupted)"; exit 1' INT TERM HUP
helpers_alive() { kill -0 $SAMPLER_PID 2> /dev/null && kill -0 $LOGGER_PID 2> /dev/null; }
# busy_cores: the CPU cores busy in total over 3 s, from two readings of /proc/stat (user, nice, system, irq, softirq, steal), this script and the desktop included
busy_cores() { local a b; a=$(head -1 /proc/stat); sleep $IDLE_SECONDS; b=$(head -1 /proc/stat); awk -v a="$a" -v b="$b" -v n=$(nproc --all) 'BEGIN { split(a, x); split(b, y); for (i = 2; i <= 9; i++) { d = y[i] - x[i]; t += d; if (i != 5 && i != 6) s += d }; printf "%.2f", (t > 0 ? n * s / t : 99) }'; }
# wait_idle <name>: waits for no measurement, build or compile job, fewer than IDLE_CORES busy CPU cores, no other program on either GPU and
# no remote-desktop connection; returns 1 if that does not happen within IDLE_MAX seconds
IDLE_NOTE=""
wait_idle() {
  local name=$1 t0=$(date +%s) load busy gpu rdp cores
  while :; do
    cores=$(busy_cores); load=$(cut -d' ' -f1 /proc/loadavg); busy=$(busy_processes); gpu=$(foreign_gpu); rdp=$(remote_desktop)
    if [ -z "$busy" ] && [ -z "$gpu" ] && [ -z "$rdp" ] && [[ $cores =~ ^[0-9]+[.][0-9]+$ ]] && awk -v l=$cores -v m=$IDLE_CORES 'BEGIN { exit !(l < m) }'; then
      IDLE_NOTE="idle after $(( $(date +%s) - t0 )) s ($cores cores busy, 1-minute load $load)"; return 0
    fi
    if [ $(( $(date +%s) - t0 )) -ge $IDLE_MAX ]; then
      echo "# $(date -Iseconds) $name: the machine is not idle after $IDLE_MAX s ($cores cores busy, 1-minute load $load; busiest: $(ps -eo pcpu,comm --sort=-pcpu | sed -n 2,5p | tr -s ' ' | tr '\n' ','); busy: $(echo $busy | cut -c1-150); GPU: $gpu; remote desktop: $rdp)"
      return 1
    fi
  done
}
# own_pids <pid file>: the PIDs of this run, one per line (for others). They are: the first field of every line of <pid file> (the run's
# root, which writes its PID there before its exec, and the processes found before); every process now whose parent is one of them, down the
# tree; and the agent of this run's nsys, which nsys starts outside the run's tree (its parent is the user's systemd): comm nsys, its
# executable under $AGENT_DIR/, and the arguments --start-agent and --session-name profile-<P>, with P a PID of this run. Each process found
# is appended to <pid file> with its ps line, so the file is the record of the run's processes.
own_pids() {
  ps -eo pid=,ppid=,comm=,args= | awk -v f="$1" -v adir="$AGENT_DIR" '
    BEGIN { while ((getline l < f) > 0) { split(l, a, " "); if (a[1] ~ /^[0-9]+$/) own[a[1]] = 1 }; close(f) }
    { n++; pid[n] = $1; ppid[n] = $2; comm[n] = $3; exe[n] = $4; line[n] = $0 }
    END {
      do {
        c = 0
        for (i = 1; i <= n; i++) {
          if (pid[i] in own) continue
          how = ""
          if (ppid[i] in own) how = "descendant"
          else if (adir != "" && comm[i] == "nsys" && index(exe[i], adir "/") == 1 && line[i] ~ / --start-agent( |$)/ && match(line[i], / --session-name profile-[0-9]+( |$)/)) {
            s = substr(line[i], RSTART, RLENGTH); gsub(/[^0-9]/, "", s)
            if (s in own) how = "nsys agent of " s
          }
          if (how != "") { own[pid[i]] = 1; l = line[i]; sub(/^ +/, "", l); print pid[i], how ":", l >> f; c = 1 }
        }
      } while (c)
      for (p in own) print p
    }'
}
# others <pid file of the run>: what runs that is not this run's own, by PID only, whatever its name: busy processes (busy_processes: "pid ppid
# comm args"), programs on either GPU (foreign_gpu) and an open remote-desktop connection. A GPU entry without a name ("[No data]") is foreign unless its PID is the run's.
# The run's PIDs are looked up before AND after the readings (own_pids keeps what it finds in the pid file), and a busy process whose PARENT is
# the run's is the run's: a ptxas of the Python runs may end between the reading and the second look-up.
others() {
  local g b own d
  own_pids $1 > /dev/null
  g=$(foreign_gpu); b=$(busy_processes); d=$(remote_desktop)
  own=" $(own_pids $1 | tr '\n' ' ') "
  g=$(echo "$g" | awk -F', ' -v own="$own" 'NF && index(own, " " $1 " ") == 0')
  b=$(echo "$b" | awk -v own="$own" 'NF && index(own, " " $1 " ") == 0 && index(own, " " $2 " ") == 0')
  [ -n "$b$g$d" ] && echo "busy: $(echo $b | cut -c1-200); GPU: $g; remote desktop: $d"
}
# monitor <file> <pid file>: every 2 s during a run (core $LOGGER_CORE, nice 19), appends what others reports
monitor() { while :; do local o; o=$(others $2); [ -n "$o" ] && echo "$(date -Iseconds) $o" >> $1; sleep 2; done; }
# still_quiet <run folder>: after a run, the monitor saw nothing and nothing that is not the run's own runs now
still_quiet() {
  local name=$1 dir=$OUT/$1 o
  o=$(others $dir/run-pids.txt)
  [ -z "$o" ] && [ ! -s $dir/monitor.txt ] && return 0
  echo "# $(date -Iseconds) $name: another job ran during or after the run (now: ${o:-nothing}; during: $(head -3 $dir/monitor.txt 2> /dev/null | tr '\n' ';')): this run is affected"
  return 1
}
# rows_of <csv>: "<data rows> <rows with a finite, positive time_ms_median>"
rows_of() {
  python3 -I -B -c 'import csv, math, sys
try: r = list(csv.DictReader(l for l in open(sys.argv[1]) if not l.startswith("#")))
except OSError: print("no file"); sys.exit()
def ok(v):
    try: return math.isfinite(float(v)) and float(v) > 0
    except (TypeError, ValueError): return False
print(len(r), sum(ok(x.get("time_ms_median")) for x in r))' $1
}
# run <run folder> <program> <command...>: one pinned run in its own folder. FKL: this shell's environment (env-cuda13.4.sh) with the CUDA debugging
# variables unset; Python: the same with scripts/triton_env.sh; cuDNN and CUTLASS: env -i with HOME, PATH=/usr/bin:/bin, LANG, and TMPDIR,
# CUDA_CACHE_PATH and XDG_CACHE_HOME in new folders of window/caches/<run>
run() {
  local name=$1 prog=$2; shift 2
  local dir=$OUT/$name c=$OUT/caches/$name csvf=${CSVN[$prog]}; mkdir -p $dir; local start=$(date +%s)
  echo "load before: $(cut -d' ' -f1-3 /proc/loadavg); start $(date -Iseconds)${IDLE_NOTE:+; $IDLE_NOTE}; $*" > $dir/load.txt
  echo "# $(date -Iseconds) $name $*${IDLE_NOTE:+ ($IDLE_NOTE)}"
  IDLE_NOTE=""
  : > $dir/monitor.txt; : > $dir/run-pids.txt
  env NVSMI="$NVSMI" SS="$SS" AGENT_DIR="$AGENT_DIR" taskset -c $LOGGER_CORE nice -n 19 \
    bash -c "$(declare -f others own_pids busy_processes foreign_gpu remote_desktop monitor); monitor $dir/monitor.txt $dir/run-pids.txt" 9>&- &
  MONITOR_PID=$!
  # the run's root (this subshell, which becomes env, then timeout, by exec) writes its PID first: own_pids finds the run's processes from it
  ( cd $dir || exit 1
    if [ ${KIND[$prog]} = python ]; then source $TRITON_ENV > /dev/null 2>&1 || exit 1; fi
    if [ ${KIND[$prog]} = envi ]; then mkdir -p $c/tmp $c/cuda $c/xdg || exit 1; fi
    echo "$BASHPID root: timeout $LIMIT taskset -c $CORES $*" >> run-pids.txt || exit 1
    if [ ${KIND[$prog]} = envi ]; then
      exec env -i HOME=$HOME PATH=/usr/bin:/bin LANG=C.UTF-8 TMPDIR=$c/tmp CUDA_CACHE_PATH=$c/cuda XDG_CACHE_HOME=$c/xdg $GENV \
        timeout $LIMIT taskset -c $CORES "$@" > stdout.txt 2> stderr.txt 9>&-
    fi
    if [ ${KIND[$prog]} = flashinfer ]; then   # an environment of its own; CUDA_HOME, because the library asks for its nvcc; the ninja that refuses to build comes first
      mkdir -p $c/tmp $c/cuda $c/xdg $c/home || exit 1
      exec env -i HOME=$c/home PATH=$FITOOLS:$T/toolchains/cuda-13.4.3/bin:/usr/bin:/bin LANG=C.UTF-8 TMPDIR=$c/tmp CUDA_CACHE_PATH=$c/cuda XDG_CACHE_HOME=$c/xdg CUDA_HOME=$T/toolchains/cuda-13.4.3 \
        FLASHINFER_WORKSPACE_BASE=$FIWORK FLASHINFER_JIT_DEBUG=0 MAX_JOBS=4 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 $GENV timeout $LIMIT taskset -c $CORES "$@" > stdout.txt 2> stderr.txt 9>&-
    fi
    exec env -u CUDA_LAUNCH_BLOCKING -u LD_PRELOAD $GENV TMPDIR=$TMPDIR timeout $LIMIT taskset -c $CORES "$@" > stdout.txt 2> stderr.txt 9>&- ); echo $? > $dir/exit_code.txt
  kill $MONITOR_PID 2> /dev/null; wait $MONITOR_PID 2> /dev/null; MONITOR_PID=""
  echo "load after: $(cut -d' ' -f1-3 /proc/loadavg); end $(date -Iseconds)" >> $dir/load.txt
  $NVSMI -i $GPU --query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw,pcie.link.gen.current,pcie.link.width.current --format=csv > $dir/gpu-at-end.csv
  echo "# $(date -Iseconds) $name exit $(cat $dir/exit_code.txt) after $(( $(date +%s) - start )) s; $csvf rows, timed: $(rows_of $dir/$csvf); probes ok: $(grep -c -E '^# probe [a-z0-9_]+: ok$' $dir/$csvf 2>/dev/null); INCOMPLETE in: $(grep -l '^# INCOMPLETE' $dir/e16_*.csv 2>/dev/null | wc -l); nan in: $(grep -l -i -E '(^|,)[+-]?nan(,|$)' $dir/e16_*.csv 2>/dev/null | wc -l); stderr $(stat -c %s $dir/stderr.txt) B; monitor lines: $(grep -c . $dir/monitor.txt); run processes: $(grep -c . $dir/run-pids.txt)"
}
csv_ok() {   # csv_ok <file>: present, not empty, complete, no nan field
  [ -s $1 ] && ! grep -q '^# INCOMPLETE' $1 && ! grep -q -i -E '(^|,)[+-]?nan(,|$)' $1
}
ncu_report() {   # ncu_report <dir> <base>: the report that ncu names on its last "==PROF== Report: <path>" line, if it is <dir>/<base>.ncu-rep or
                 # .ncu-repz and a non-empty file; otherwise nothing
  local p; p=$(grep -E '^==PROF== Report: ' $1/stdout.txt 2> /dev/null | tail -1 | sed 's/^==PROF== Report: //')
  case $p in $1/$2.ncu-rep|$1/$2.ncu-repz) [ -s "$p" ] && echo "$p";; esac
}
# stop_at_failure <run folder> <program> <timed|nsys|ncu> <report base>: a failed run ends the window here
stop_at_failure() {
  local name=$1 prog=$2 mode=$3 base=$4 dir=$OUT/$1 rc ok=1 f want
  f=$dir/${CSVN[$prog]}; rc=$(cat $dir/exit_code.txt 2>/dev/null); want=${ROWS[$prog]}
  [ $mode = ncu ] && want=${NCUROWS[$prog]}   # the profile run: one configuration, none timed
  [ $prog = fi ] && { fi_modules_ok || { echo "FlashInfer's modules changed during $name"; ok=0; }; }
  case ${KIND[$prog]} in shell|envi) grep -q -x "# repo: fkl-benchmarks $MAIN" $f && grep -q -x "# fkl: $FKL" $f || { echo "$f does not name fkl-benchmarks $MAIN and FKL $FKL in its header"; ok=0; };; esac
  [ "$rc" = 0 ] && csv_ok $f && [ "$(rows_of $f)" = "$want" ] || ok=0
  if [ -n "${PROBES[$prog]:-}" ]; then
    [ "$(grep -c -E '^# probe [a-z0-9_]+: ok$' $f 2>/dev/null)" = "${PROBES[$prog]}" ] && ! grep -E '^# probe ' $f | grep -q -v ': ok$' || ok=0
  fi
  case $mode in
    nsys) [ -s $dir/$base.nsys-rep ] || ok=0;;
    ncu) [ -n "$(ncu_report $dir $base)" ] && ! grep -q -E '==ERROR==|No kernels were profiled' $dir/stdout.txt $dir/stderr.txt || ok=0;;
  esac
  [ $ok = 1 ] && return 0
  finish "STOPPED after $name (exit ${rc:-missing})"
  exit 1
}
# one_run <run folder> <program> <timed|nsys|ncu> <report base> <command...>: the helpers alive, wait_idle, the run, the failure check, still_quiet
one_run() {
  local name=$1 prog=$2 mode=$3 base=$4; shift 4
  helpers_alive || { finish "STOPPED before $name (the sampler or the logger died)"; exit 1; }
  wait_idle $name || { finish "STOPPED before $name (not idle)"; exit 1; }
  LIMIT=${TIMEOUT[$prog]}; [ $mode = ncu ] && LIMIT=3600
  run $name $prog "$@"
  stop_at_failure $name $prog $mode $base
  still_quiet $name || { finish "STOPPED after $name (another job appeared during it; $name is affected)"; exit 1; }
}
# cmd <program> <rotate> [one]: the program's command (printed one word per line; no word holds a space). one: with D 64, not causal, S 512 only (the profile runs)
cmd() {
  local b=() y=()
  [ "${3:-}" = one ] && { b=(E16_DIMS=64 E16_SEQS=512 E16_CAUSAL=0); y=(--dims 64 --seqs 512 --causal 0); }
  [ -n "$ITERS" ] && { b+=(E16_ITERS=$ITERS E16_WARMUP_MS=20 E16_BLOCK_MS=2); y+=(--iters $ITERS --warmup-ms 20 --block-ms 2); }
  case $1 in
    fkl) printf '%s\n' env E16_ROTATE=$2 E16_TOKENS=$TOKENS E16_INPUT_DIR=$INPUTS "${b[@]}" $BFKL;;
    cudnn) printf '%s\n' /usr/bin/env E16_ROTATE=$2 E16_TOKENS=$TOKENS E16_INPUT_DIR=$INPUTS "${b[@]}" $BCUDNN;;
    cutlass) printf '%s\n' /usr/bin/env E16_ROTATE=$2 E16_TOKENS=$TOKENS E16_INPUT_DIR=$INPUTS "${b[@]}" $BCUTLASS;;
    fp8) printf '%s\n' env E16_ROTATE=$2 E16_TOKENS=$TOKENS E16_INPUT_DIR=$INPUTS E16_FP8_INPUT_DIR=$INPUTS8 "${b[@]}" $BFP8;;
    fp8cutlass) printf '%s\n' /usr/bin/env E16_ROTATE=$2 E16_TOKENS=$TOKENS E16_INPUT_DIR=$INPUTS E16_FP8_INPUT_DIR=$INPUTS8 "${b[@]}" $BFP8CUTLASS;;
    fp8py) printf '%s\n' $PY $PY8 --out e16_fp8_baselines.csv --rows cudnn_fp8_python,flashattn4_fp8in,flashattn4_fp8in_compiled --rotate $2 --plan-choices $OUT/plan-choices-fp8.tsv --tokens $TOKENS --input-dir $INPUTS8 "${y[@]}";;
    pyplain) printf '%s\n' $PY $PY16 --out e16_baselines.csv --rotate $2 --backends $PYROWS --plan-choices $OUT/plan-choices.tsv --tokens $TOKENS --input-dir $INPUTS "${y[@]}";;
    fi) printf '%s\n' $PYFI -W ignore $FISCRIPT --out e16_flashinfer.csv --rotate $2 --tokens $TOKENS --input-dir $INPUTS "${y[@]}";;
    check) printf '%s\n' $PY $PY16 --out e16_baselines_check.csv --rotate $2 --backends flash_attn4,cudnn_python --plans all --iters 7 --warmup-ms 100 --tokens $TOKENS --input-dir $INPUTS;;
    check8) printf '%s\n' $PY $PY8 --out e16_fp8_check.csv --rows cudnn_fp8_python,flashattn4_fp8in --rotate $2 --plans all --iters 7 --warmup-ms 100 --tokens $TOKENS --input-dir $INPUTS8;;
  esac
}
timed() {   # timed <program> <round>
  local c; mapfile -t c < <(cmd $1 $2)
  one_run timed/${DIRN[$1]}/run$(( $2 + 1 )) $1 timed - "${c[@]}"
}
# the variables of the C++ programs stay before the tool: cpp_split sets V (the words before the binary) and X (the binary)
cpp_split() { V=("${@:1:$#-1}"); X="${@: -1}"; }
traced() {   # traced <program>: the program's command at rotate 0 under nsys
  local c V X d=nsys/${DIRN[$1]} b=${DIRN[$1]}; mapfile -t c < <(cmd $1 0)
  case ${KIND[$1]} in
    shell|envi) cpp_split "${c[@]}"; one_run $d $1 nsys $b "${V[@]}" $NSYS "${NSYSOPT[@]}" -o $OUT/$d/$b $X;;
    *) one_run $d $1 nsys $b $NSYS "${NSYSOPT[@]}" -o $OUT/$d/$b "${c[@]}";;
  esac
}
profiled() {   # profiled <program>: D 64, not causal, S 512 at rotate 0 with one untimed call per row, under ncu
  local c V X n=("${NCUCPP[@]}") d=ncu/${DIRN[$1]} b=${DIRN[$1]}; mapfile -t c < <(cmd $1 0 one); [ $1 = cudnn ] && n=("${NCUPY[@]}")
  case ${KIND[$1]} in
    shell|envi) cpp_split "${c[@]}"; one_run $d $1 ncu $b "${V[@]}" E16_PROFILE=1 $NCU "${NCUOPT[@]}" "${n[@]}" --export $OUT/$d/$b $X;;
    flashinfer) one_run $d $1 ncu $b $NCU "${NCUFI[@]}" "${NCUPY[@]}" --export $OUT/$d/$b "${c[@]}" --profile;;
    *) one_run $d $1 ncu $b $NCU "${NCUOPT[@]}" "${NCUPY[@]}" --export $OUT/$d/$b "${c[@]}" --profile;;
  esac
}
echo "# $(date -Iseconds) the check of the Python rows' plans, before the timed rounds: check, check8, 3 passes each (--plans all)"
for r in 0 1 2; do mapfile -t c < <(cmd check $r); one_run check/check-pass$(( r + 1 )) check timed - "${c[@]}"; done
python3 -I -B $CHOOSER -o $OUT/plan-choices.tsv $OUT/check/check-pass[123]/${CSVN[check]} > $OUT/plan-choices.txt 2>&1 && [ -s $OUT/plan-choices.tsv ] || { finish "STOPPED after check (e16_plan_choices.py failed)"; exit 1; }
N=$(( $(grep -c $'^cudnn_python\t' $OUT/plan-choices.tsv) * 1 + $(grep -c $'^flash_attn4\t' $OUT/plan-choices.tsv) * 1 )); ROWS[pyplain]="$(( 40 + 0 + N )) $(( 40 + N ))"; NCUROWS[pyplain]="$(( 2 + $(( $(awk -F'\t' '$1 == "cudnn_python" && $2 == 64 && $3 == 512 && $4 == 0' $OUT/plan-choices.tsv | wc -l) * 1 + $(awk -F'\t' '$1 == "flash_attn4" && $2 == 64 && $3 == 512 && $4 == 0' $OUT/plan-choices.tsv | wc -l) * 1 )) )) 0"
echo "# $(date -Iseconds) check: $N rows *_alt; pyplain has ${ROWS[pyplain]} rows (all, timed) and ${NCUROWS[pyplain]% *} in the ncu run; plan-choices.tsv sha256 $(sha256sum < $OUT/plan-choices.tsv | cut -c1-64)"
for r in 0 1 2; do mapfile -t c < <(cmd check8 $r); one_run check/check8-pass$(( r + 1 )) check8 timed - "${c[@]}"; done
python3 -I -B $CHOOSER -o $OUT/plan-choices-fp8.tsv $OUT/check/check8-pass[123]/${CSVN[check8]} > $OUT/plan-choices-fp8.txt 2>&1 && [ -s $OUT/plan-choices-fp8.tsv ] || { finish "STOPPED after check8 (e16_plan_choices.py failed)"; exit 1; }
N=$(( $(grep -c $'^cudnn_fp8_python\t' $OUT/plan-choices-fp8.tsv) * 1 + $(grep -c $'^flashattn4_fp8in\t' $OUT/plan-choices-fp8.tsv) * 2 )); ROWS[fp8py]="$(( 60 + 3 + N )) $(( 60 + N ))"; NCUROWS[fp8py]="$(( 6 + $(( $(awk -F'\t' '$1 == "cudnn_fp8_python" && $2 == 64 && $3 == 512 && $4 == 0' $OUT/plan-choices-fp8.tsv | wc -l) * 1 + $(awk -F'\t' '$1 == "flashattn4_fp8in" && $2 == 64 && $3 == 512 && $4 == 0' $OUT/plan-choices-fp8.tsv | wc -l) * 2 )) )) 0"
echo "# $(date -Iseconds) check8: $N rows *_alt; fp8py has ${ROWS[fp8py]} rows (all, timed) and ${NCUROWS[fp8py]% *} in the ncu run; plan-choices-fp8.tsv sha256 $(sha256sum < $OUT/plan-choices-fp8.tsv | cut -c1-64)"
PROGRAMS="fkl cudnn cutlass fp8 fp8cutlass fp8py pyplain fi"
for r in 0 1 2; do
  echo "# $(date -Iseconds) round $r (E16_ROTATE=$r, --rotate $r)"
  if [ $r = 1 ]; then order="fi pyplain fp8py fp8cutlass fp8 cutlass cudnn fkl"; else order=$PROGRAMS; fi
  for p in $order; do timed $p $r; done
done
echo "# $(date -Iseconds) the nsys runs (rotate 0)"
for p in $PROGRAMS; do traced $p; done
echo "# $(date -Iseconds) the ncu runs (D 64, not causal, S 512, one untimed call per row)"
for p in $PROGRAMS; do profiled $p; done
helpers_alive || { finish "STOPPED after the last run (the sampler or the logger died during the window)"; exit 1; }
finish "ended (GPU steps)"
