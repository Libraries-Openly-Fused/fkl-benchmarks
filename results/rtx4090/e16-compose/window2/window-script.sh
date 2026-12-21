#!/bin/bash
# GPU window "e16-compose-official-2" on the RTX 4090 (quiet; about 20-25 minutes with the idle waits; the desktop session keeps running): the nsys
# and ncu part of the official E16-COMPOSE window, again. Window 1 (window.sh, sha256 4e7b240d, 2026-12-21 17:50:31-18:32:59, output window/)
# completed its 15 timed runs and stopped after its first nsys run, nsys/e16-attention: its monitor saw the agent of that run's own nsys
# (nsys --start-agent --session-name profile-<the run's nsys PID>, whose parent is the user's systemd), which window.sh's own_pids did not count
# as the run's. The coordinator's decisions (2026-12-21): this window, from the same binaries and manifest, runs all 5 nsys runs (nsys/e16-attention
# redone) and then the ncu run, into window2/ with its own empty TMPDIR (window2-tmp); window/ stays untouched. The record takes the timed runs and
# their clock log from window/, and nsys and ncu from window2/.
# THIS script is window.sh with: own_pids replaced by the E19 re-time window's (scratch/retime-94fd215/pr90/window-script.sh, the same function as
# results/rtx4090/e20-reductions/window-script.sh), which also counts the agent of the run's nsys as the run's (comm nsys, its executable under
# AGENT_DIR = toolchains/cuda-13.4.3/nsight-systems-2026.3.2/target-linux-x64, the arguments --start-agent and --session-name profile-<P> with P a PID
# of the run), AGENT_DIR passed to the monitor; the timed rounds removed; the name, the output folder (window2/), TMPDIR (window2-tmp) and this
# script's own path changed. Everything else is window.sh unchanged; window.sh's description of the nsys and ncu steps, environments, checks and
# guards below applies.
# 2. NSYS (window.sh: after the timed rounds): the same five commands at rotate 0, each under
#      nsys profile --trace=cuda --sample=none --cpuctxsw=none --force-overwrite=false -o nsys/<program>/<program>
#    (the dev slot 2's options), the same checks as the timed runs plus the report file. The SQLite exports are made on the CPU after the window.
# 3. NCU, last: cuDNN's TensorIR pointwise kernel (the affine step of cudnn_epilogue, "graph_<random>"), e16_cudnn_cu with E16_PROFILE=1 (one call per
#    row, not timed) under env -i and
#      ncu --set full --kernel-name-base demangled --kernel-name regex:^graph_ --cache-control all --clock-control base --target-processes all
#          --export ncu/cudnn-tensorir/cudnn_tensorir
#    (E19-DIAG's ncu options with this kernel filter; ncu's default cache and clock control written out: caches flushed, clocks at base).
#    Checks: exit 0, the CSV complete with 60 rows and none timed, the report that ncu names on its last "==PROF== Report: <path>" line lies in the
#    folder (.ncu-rep or .ncu-repz) and is not empty, no "==ERROR==" and no "No kernels were profiled".
# ENVIRONMENTS: FKL and Python as in ATTN-OFFICIAL (this shell's env-cuda13.4.sh, CUDA_LAUNCH_BLOCKING and LD_PRELOAD unset, the Python runs with
# scripts/triton_env.sh, TMPDIR = scratch/e16-compose/official/window-tmp, on disk, empty at the start and shared, as RT-2's was); the cuDNN and
# CUTLASS programs as in the dev slots: env -i HOME PATH=/usr/bin:/bin LANG=C.UTF-8 TMPDIR CUDA_CACHE_PATH XDG_CACHE_HOME (new folders per run under
# window/caches/<run>) plus the GPU selection and the E16_* variables of the run. e16_cudnn_cu checks itself that the cuDNN and NVRTC it loads are
# the configured files and writes every mapped libcudnn*/libnvrtc* with its sha256 to e16_cudnn_libraries.txt.
# Every run reads the same input bytes, the 10 files of e16-work/inputs (E16_INPUT_DIR, --input-dir), checked against window D's record
# (results/rtx4090/cleanup-window-d/inputs-sha256.txt).
# Before EVERY run, wait_idle: no measurement, build or compile job, a 1-minute load below IDLE_LOAD and no other program on the RTX 4090, up
# to IDLE_MAX seconds; if the machine is not idle by then, the window stops there. DURING every run, a monitor (core 12, every 2 s) records any
# build, compile job, measurement or other program on the RTX 4090 that is not this run's own; AFTER every run, still_quiet: the monitor saw
# nothing and nothing such runs now. Otherwise the window stops there and says so, and that run is the affected one (fkl-reduce has priority on
# this machine). Own processes by PID: a run's root writes its PID before its exec, the monitor adds the processes below it (run-pids.txt of every
# run); a process whose parent is the run's is the run's too (the ptxas children of TorchInductor and Triton; nsys and ncu and the program below them).
# Every run is pinned to cores 0-3,16-19, with a timeout (FKL 1800 s, cuDNN and CUTLASS 900 s, Python 3600 s; the same under nsys and ncu).
# The window stops at the first failed run (exit code, a CSV that is INCOMPLETE, has a nan or other numbers of rows, timed rows or probe lines, a
# missing nsys or ncu report, an ncu error). SAMPLER (the clock log): nvidia-smi every 100 ms through the whole window (gpu_clocks.csv, RT-2's fields,
# for scripts/e16_join_clock.py), on core 14; gpu-at-end.csv after every run. RTX 4090 = nvidia-smi index 1. An interrupt (INT, TERM, HUP) or a
# helper that dies stops the window. Nothing is overwritten.
# Guards before anything starts:
#   - the lock scratch/gpu-window.lock; this script is $S/window.sh, at nice 0; no blocked program (scratch/blocked_programs.sh);
#   - no E16_*, TORCH*, PYTORCH*, TRITON_*, PYTHON* or CUDNN* variable set in the calling shell;
#   - the manifest is the prepared one (MANIFEST_SHA256), names exactly the five files, and every file matches it;
#   - the three binaries carry d4e5f624 (e16_attention_cu also FKL ad1dbbb) and no -dirty or unknown commit;
#   - the worktree is clean at d4e5f624 with FKL ad1dbbb; triton_env.sh and the two summary scripts are f27c605's (RT-2's);
#   - libraries: e16_attention_cu loads cudart of cuda-13.4.3; under env -i e16_cudnn_cu loads cuDNN and NVRTC of venv-xlib-jax (static cudart) and
#     e16_cutlass_cu cudart of cuda-13.4.3; the cuDNN and NVRTC files match dev/cudnn929-libraries.sha256 (CUDNN_LIBS_SHA256 below);
#   - nsys 2026.3.2 and ncu 2026.3.1 of toolchains/cuda-13.4.3;
#   - the Python environment is RT-2's: Python 3.12.13, torch 2.14.1+cu130 (CUDA 13.0, cuDNN 92400), triton 3.8.0, flash-attn 2.8.3.post2;
#   - the 10 input files match window D's record and the folder holds nothing else;
#   - the output folder is new and TMPDIR empty; no measurement, build or compile job runs and no other program uses the RTX 4090.
# GUARD_ONLY=1 runs the guards only. MOCK=<scratch/e16-compose/official/mock/*.def>: a test of this script without the GPU (a copy of it, never this
# file; stubs under scratch/e16-compose/official/mock/, build cores; the git, library, tool-version, environment and input guards are skipped;
# CUDA_VISIBLE_DEVICES is empty). Output: scratch/e16-compose/official/window/.
readonly T=/home/oscar/tfkl-bench MROOT=/home/oscar/tfkl-bench/scratch/e16-compose/official/mock
NAME=e16-compose-official-2
S=$T/scratch/e16-compose/official
W=$T/scratch/e16-compose/main-d4e5f62
BFKL=$S/build/bin/e16_attention_cu; BCUDNN=$S/build/bin/e16_cudnn_cu; BCUTLASS=$S/build/bin/e16_cutlass_cu
MAIN=d4e5f624edbf3a1caa9ffd3a59002dbe54d67e16; FKL=ad1dbbb481e5964d91ae60105d815eaeec0a3db3
PYC=f27c6051c6d2a94e9f7f6e32307abcc1b3c43ec1
PY=$T/venv-torch/bin/python; PY16=$W/pytorch-attention/e16_baselines.py; TRITON_ENV=$W/scripts/triton_env.sh
PYENV_WANT="Python 3.12.13; torch 2.14.1+cu130 cuda 13.0 cudnn 92400 triton 3.8.0 flash-attn 2.8.3.post2"
COMPOSE=epilogue_flashattn,fp8dequant_flash,fp8dequant_compiled_flash,fp8dequant_flashattn,fp8dequant_compiled_flashattn
INPUTS=$T/e16-work/inputs; INPUTS_SHA=$W/results/rtx4090/cleanup-window-d/inputs-sha256.txt
INPUTS_SHA_SHA256=5158c8f812d79eaeb2110832e0d3698a9181b2e1641cf55caee4fae0d012d8de
CUDNN_ROOT=$T/venv-xlib-jax/lib/python3.12/site-packages/nvidia/cudnn; NVRTC=$T/venv-xlib-jax/lib/python3.12/site-packages/nvidia/cu13/lib/libnvrtc.so.13
CUDNN_LIBS=$T/scratch/e16-compose/dev/cudnn929-libraries.sha256; CUDNN_LIBS_SHA256=e20a4e17532001d74d0b33384fa3c7c2f35c2cd71410ca19cd231180c89e7605
CUDALIB=$T/toolchains/cuda-13.4.3/lib64
NSYS=$T/toolchains/cuda-13.4.3/bin/nsys; NCU=$T/toolchains/cuda-13.4.3/bin/ncu
# the folder of the agent that nsys starts outside the run's process tree (own_pids)
AGENT_DIR=$T/toolchains/cuda-13.4.3/nsight-systems-2026.3.2/target-linux-x64
NSYS_VERSION="NVIDIA Nsight Systems version 2026.3.2.476-263238834031v0"; NCU_VERSION="Version 2026.3.1.0 (build 38829034) (public-release)"
NSYSOPT=(profile --trace=cuda --sample=none --cpuctxsw=none --force-overwrite=false)
NCUOPT=(--set full --kernel-name-base demangled --kernel-name regex:^graph_ --cache-control all --clock-control base --target-processes all)
OUT=$S/window2; MANIFEST=$S/window-files.sha256; MANIFEST_SHA256=0ef2ba01178c2927625403f566176f49b597a2e12a704626ffb700222947098d
LOG=$T/fkl-benchmarks/results/rtx4090/e0-run.log
NVSMI=/usr/bin/nvidia-smi; SCRIPTS=$W/scripts
CORES=0-3,16-19; SAMPLER_CORE=14; LOGGER_CORE=12
declare -A DIRN=([fkl]=e16-attention [cudnn]=e16-cudnn [cutlass]=e16-cutlass [py]=e16-baselines [compose]=e16-baselines-compose)
declare -A CSVN=([fkl]=e16_attention.csv [cudnn]=e16_cudnn.csv [cutlass]=e16_cutlass.csv [py]=e16_baselines.csv [compose]=e16_baselines_compose.csv)
declare -A ROWS=([fkl]="152 152" [cudnn]="60 60" [cutlass]="60 60" [py]="180 176" [compose]="100 100") PROBES=([py]=7 [compose]=1)
declare -A KIND=([fkl]=shell [cudnn]=envi [cutlass]=envi [py]=python [compose]=python)
declare -A TIMEOUT=([fkl]=1800 [cudnn]=900 [cutlass]=900 [py]=3600 [compose]=3600)
IDLE_LOAD=${IDLE_LOAD:-0.5}; IDLE_MAX=${IDLE_MAX:-300}
GENV="CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1"
MOCK_MODE=""
if [ -n "${MOCK:-}" ]; then
  [ "$(readlink -f "$0")" = "$S/window2.sh" ] && { echo "MOCK is set, but this is the window's own script $S/window2.sh: not starting"; exit 1; }
  { [ "$(dirname "$(readlink -f "$MOCK")")" = $MROOT ] && [[ $MOCK == *.def ]] && [ -f "$MOCK" ]; } \
    || { echo "MOCK=$MOCK is not a definition file of $MROOT (mock/<name>.def): not starting"; exit 1; }
  # shellcheck disable=SC1090
  source "$MOCK" || { echo "the mock definition $MOCK does not load: not starting"; exit 1; }
  for p in "$BFKL" "$BCUDNN" "$BCUTLASS" "$MANIFEST" "$OUT" "$NVSMI" "$LOG" "$S" "$SCRIPTS" "$PY" "$PY16" "$TRITON_ENV" "$INPUTS" "$NSYS" "$NCU" "$AGENT_DIR"; do
    case $p in /*) ;; *) echo "MOCK: $p is not an absolute path: not starting"; exit 1;; esac
    case $(readlink -m "$p") in $MROOT/*) ;; *) echo "MOCK: $p is not under $MROOT: not starting"; exit 1;; esac
  done
  for p in "$NVSMI" "$PY" "$BFKL" "$BCUDNN" "$BCUTLASS" "$NSYS" "$NCU"; do
    case $(readlink -f "$p") in $MROOT/bin/*) [ -x "$p" ] || { echo "MOCK: $p is not executable: not starting"; exit 1; };;
      *) echo "MOCK: $p is not a tool of $MROOT/bin: not starting"; exit 1;; esac
  done
  GENV="CUDA_VISIBLE_DEVICES="; export CUDA_VISIBLE_DEVICES=
  MOCK_MODE=1
  echo "MOCK RUN ($MOCK): stubs only, no GPU; runs on cores $CORES"
else
  [ "$(readlink -f "$0")" = "$S/window2.sh" ] || { echo "this script is not $S/window2.sh: not starting"; exit 1; }
  [ "$(nice)" = 0 ] || { echo "this script runs at nice $(nice), not 0: not starting"; exit 1; }
  vars=$(compgen -e | grep -E '^(E16_|TORCH|PYTORCH|TRITON_|PYTHON|CUDNN)' | tr '\n' ' ')
  [ -z "$vars" ] || { echo "variables set in this shell: $vars: not starting"; exit 1; }
  source $T/toolchains/env-cuda13.4.sh > /dev/null || { echo "env-cuda13.4.sh does not load: not starting"; exit 1; }
fi
exec 9> $T/scratch/gpu-window.lock
flock -n 9 || { echo "another GPU window or mock test holds $T/scratch/gpu-window.lock: not starting"; exit 1; }
source $T/scratch/blocked_programs.sh   # no frozen or blocked program runs: refuses before anything starts
refuse_blocked_binaries $BFKL $BCUDNN $BCUTLASS || exit 1
# the manifest is the prepared one, names exactly the five files, and every file matches it
[ -s $MANIFEST ] || { echo "no manifest $MANIFEST: not starting"; exit 1; }
echo "$MANIFEST_SHA256  $MANIFEST" | sha256sum -c --quiet > /dev/null 2>&1 || { echo "the manifest $MANIFEST is not the prepared one: not starting"; exit 1; }
[ "$(grep -c . $MANIFEST)" = 5 ] || { echo "the manifest does not name 5 files: not starting"; exit 1; }
for f in $BFKL $BCUDNN $BCUTLASS $PY16 $TRITON_ENV; do grep -q -E "  $f\$" $MANIFEST || { echo "the manifest does not name $f: not starting"; exit 1; }; done
sha256sum -c --quiet $MANIFEST || { echo "a file differs from the manifest: not starting"; exit 1; }
# the commits the binaries carry
for b in $BFKL $BCUDNN $BCUTLASS; do
  strings $b | grep -q -x $MAIN || { echo "$b does not carry $MAIN: not starting"; exit 1; }
  strings $b | grep -q -E '^[0-9a-f]{40}-dirty$|^unknown$' && { echo "$b carries a -dirty or unknown commit: not starting"; exit 1; }
done
strings $BFKL | grep -q -x $FKL || { echo "$BFKL does not carry FKL $FKL: not starting"; exit 1; }
export TMPDIR=$S/window2-tmp; mkdir -p $TMPDIR
[ -z "$(ls -A $TMPDIR)" ] || { echo "TMPDIR $TMPDIR is not empty: not starting"; exit 1; }
pyenv() { CUDA_VISIBLE_DEVICES= $PY -c 'import platform, importlib.metadata as m, torch, triton
print("Python", platform.python_version() + "; torch", torch.__version__, "cuda", torch.version.cuda, "cudnn", torch.backends.cudnn.version(), "triton", triton.__version__, "flash-attn", m.version("flash-attn"))' 2>&1; }
if [ -z "$MOCK_MODE" ]; then
  [ "$(git -C $W rev-parse HEAD)" = $MAIN ] && [ "$(git -C $W/external/fkl rev-parse HEAD)" = $FKL ] && [ "$(git -C $W ls-tree HEAD external/fkl | awk '{print $3}')" = $FKL ] \
    && [ -z "$(git -C $W status --porcelain --untracked-files=no)" ] || { echo "$W is not a clean $MAIN with FKL $FKL: not starting"; exit 1; }
  git -C $W diff --quiet $PYC HEAD -- scripts/triton_env.sh scripts/e16_join_clock.py scripts/e16_summary.py \
    || { echo "triton_env.sh or a summary script differs from f27c605's: not starting"; exit 1; }
  ldd $BFKL | grep -q "libcudart.so.* => $CUDALIB/" || { echo "$BFKL does not load libcudart from $CUDALIB: not starting"; exit 1; }
  L=$(env -i PATH=/usr/bin:/bin ldd $BCUDNN)
  echo "$L" | grep -q "libcudnn.so.9 => $CUDNN_ROOT/lib/libcudnn.so.9" && echo "$L" | grep -q "libnvrtc.so.13 => $NVRTC" && ! echo "$L" | grep -q libcudart \
    || { echo "$BCUDNN under env -i does not load cuDNN and NVRTC of venv-xlib-jax with the static cudart: not starting"; exit 1; }
  env -i PATH=/usr/bin:/bin ldd $BCUTLASS | grep -q "libcudart.so.13 => $T/toolchains/cuda-13.4.3/" || { echo "$BCUTLASS under env -i does not load libcudart of cuda-13.4.3: not starting"; exit 1; }
  [ "$(sha256sum $CUDNN_LIBS | cut -d' ' -f1)" = "$CUDNN_LIBS_SHA256" ] && sha256sum -c --quiet $CUDNN_LIBS || { echo "the cuDNN or NVRTC files differ from $CUDNN_LIBS: not starting"; exit 1; }
  [ "$($NSYS --version)" = "$NSYS_VERSION" ] || { echo "$NSYS is not '$NSYS_VERSION': not starting"; exit 1; }
  $NCU --version | grep -q -x -F "$NCU_VERSION" || { echo "$NCU is not '$NCU_VERSION': not starting"; exit 1; }
  [ -x $AGENT_DIR/nsys ] || { echo "no nsys in AGENT_DIR $AGENT_DIR: not starting"; exit 1; }
  [ "$(sha256sum $INPUTS_SHA | cut -d' ' -f1)" = "$INPUTS_SHA_SHA256" ] || { echo "window D's inputs-sha256.txt is not the committed one: not starting"; exit 1; }
  ( cd $INPUTS && sha256sum -c --quiet $INPUTS_SHA ) || { echo "an E16 input file differs from window D's record: not starting"; exit 1; }
  [ "$(ls $INPUTS | wc -l)" = "$(grep -c . $INPUTS_SHA)" ] || { echo "e16-work/inputs holds other files: not starting"; exit 1; }
  got=$(pyenv); [ "$got" = "$PYENV_WANT" ] || { echo "the Python environment is '$got', not '$PYENV_WANT': not starting"; exit 1; }
  [ -z "$(ls -A $TMPDIR)" ] || { echo "the version check left files in $TMPDIR: not starting"; exit 1; }
fi
source $SCRIPTS/quiet_check.sh || { echo "$SCRIPTS/quiet_check.sh does not load: not starting"; exit 1; }
source $SCRIPTS/os_kernel_lines.sh || { echo "$SCRIPTS/os_kernel_lines.sh does not load: not starting"; exit 1; }
LOADLOGGER=$SCRIPTS/load_logger.py; [ -f $LOADLOGGER ] || { echo "no $LOADLOGGER: not starting"; exit 1; }
# foreign_gpu: a process outside /usr with a context on the RTX 4090 (a program of this machine's work, not the desktop session)
foreign_gpu() { $NVSMI -i 1 --query-compute-apps=pid,process_name --format=csv,noheader | grep -v -E ', /usr/'; }
busy=$(busy_processes)
if [ -n "$busy" ]; then echo "a measurement, a build or a compile job is running: not starting"; echo "$busy" | cut -c1-200; exit 1; fi
gpuapps=$(foreign_gpu)
[ -n "$gpuapps" ] && { echo "a program uses the RTX 4090: not starting"; echo "$gpuapps"; exit 1; }
[ -e $OUT ] && { echo "$OUT exists: not starting (nothing is overwritten)"; exit 1; }
[ -n "${GUARD_ONLY:-}" ] && { echo "guard ok at $(date +%H:%M:%S): 5 files match the manifest $MANIFEST_SHA256; the binaries carry $MAIN (e16_attention_cu FKL $FKL); cuDNN/NVRTC files match; ${got:-mock}; nothing else is running; load $(cut -d' ' -f1-3 /proc/loadavg)"; exit 0; }
mkdir -p $OUT
exec > >(tee -a $OUT/window-console.txt 9>&-) 2>&1
cp "$0" $OUT/window-script.sh
echo "# $(date -Iseconds) GPU window $NAME starts (IDLE_LOAD=$IDLE_LOAD IDLE_MAX=$IDLE_MAX); script sha256 $(sha256sum < "$0" | cut -c1-64); manifest $MANIFEST_SHA256; load before: $(cut -d' ' -f1-3 /proc/loadavg); no compile job, transfer or measurement running (checked); the desktop session runs" | tee -a $LOG
os_kernel_lines | tee -a $LOG
{ date -Iseconds; cat /proc/loadavg; ps -eo pid,pcpu,psr,comm,args --sort=-pcpu | head -16 | cut -c1-150
  echo "compute contexts on the RTX 4090: $($NVSMI -i 1 --query-compute-apps=pid,process_name --format=csv,noheader | tr '\n' ';')"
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
$NVSMI -i 1 --query-gpu=name,pci.bus_id,driver_version,pstate,clocks.sm,clocks.max.sm,power.limit,pcie.link.gen.current,pcie.link.width.current,utilization.gpu,temperature.gpu --format=csv > $OUT/gpu-info.csv
taskset -c $LOGGER_CORE nice -n 19 python3 $LOADLOGGER --log $OUT/load.log --interval 5 > /dev/null 2>&1 9>&- &
LOGGER_PID=$!
taskset -c $SAMPLER_CORE $NVSMI -i 1 --query-gpu=timestamp,clocks.sm,clocks.mem,pstate,utilization.gpu,power.draw,temperature.gpu --format=csv,noheader -lms 100 \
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
# wait_idle <name>: waits (5 s steps) for no measurement, build or compile job, a 1-minute load below IDLE_LOAD and no other program on the RTX
# 4090; returns 1 if that does not happen within IDLE_MAX seconds
IDLE_NOTE=""
wait_idle() {
  local name=$1 t0=$(date +%s) load busy gpu
  while :; do
    load=$(cut -d' ' -f1 /proc/loadavg); busy=$(busy_processes); gpu=$(foreign_gpu)
    if [ -z "$busy" ] && [ -z "$gpu" ] && awk -v l=$load -v m=$IDLE_LOAD 'BEGIN { exit !(l < m) }'; then
      IDLE_NOTE="idle after $(( $(date +%s) - t0 )) s (1-minute load $load)"; return 0
    fi
    if [ $(( $(date +%s) - t0 )) -ge $IDLE_MAX ]; then
      echo "# $(date -Iseconds) $name: the machine is not idle after $IDLE_MAX s (1-minute load $load; busy: $(echo $busy | cut -c1-150); GPU: $gpu)"
      return 1
    fi
    sleep 5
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
# comm args") and programs on the RTX 4090 (foreign_gpu). A GPU entry without a name ("[No data]") is foreign unless its PID is the run's.
# The run's PIDs are looked up before AND after the readings (own_pids keeps what it finds in the pid file), and a busy process whose PARENT is
# the run's is the run's: a ptxas of the Python runs may end between the reading and the second look-up.
others() {
  local g b own
  own_pids $1 > /dev/null
  g=$(foreign_gpu); b=$(busy_processes)
  own=" $(own_pids $1 | tr '\n' ' ') "
  g=$(echo "$g" | awk -F', ' -v own="$own" 'NF && index(own, " " $1 " ") == 0')
  b=$(echo "$b" | awk -v own="$own" 'NF && index(own, " " $1 " ") == 0 && index(own, " " $2 " ") == 0')
  [ -n "$b$g" ] && echo "busy: $(echo $b | cut -c1-200); GPU: $g"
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
  env NVSMI="$NVSMI" AGENT_DIR="$AGENT_DIR" taskset -c $LOGGER_CORE nice -n 19 \
    bash -c "$(declare -f others own_pids busy_processes foreign_gpu monitor); monitor $dir/monitor.txt $dir/run-pids.txt" 9>&- &
  MONITOR_PID=$!
  # the run's root (this subshell, which becomes env, then timeout, by exec) writes its PID first: own_pids finds the run's processes from it
  ( cd $dir || exit 1
    if [ ${KIND[$prog]} = python ]; then source $TRITON_ENV > /dev/null 2>&1 || exit 1; fi
    if [ ${KIND[$prog]} = envi ]; then mkdir -p $c/tmp $c/cuda $c/xdg || exit 1; fi
    echo "$BASHPID root: timeout ${TIMEOUT[$prog]} taskset -c $CORES $*" >> run-pids.txt || exit 1
    if [ ${KIND[$prog]} = envi ]; then
      exec env -i HOME=$HOME PATH=/usr/bin:/bin LANG=C.UTF-8 TMPDIR=$c/tmp CUDA_CACHE_PATH=$c/cuda XDG_CACHE_HOME=$c/xdg $GENV \
        timeout ${TIMEOUT[$prog]} taskset -c $CORES "$@" > stdout.txt 2> stderr.txt 9>&-
    fi
    exec env -u CUDA_LAUNCH_BLOCKING -u LD_PRELOAD $GENV TMPDIR=$TMPDIR timeout ${TIMEOUT[$prog]} taskset -c $CORES "$@" > stdout.txt 2> stderr.txt 9>&- ); echo $? > $dir/exit_code.txt
  kill $MONITOR_PID 2> /dev/null; wait $MONITOR_PID 2> /dev/null; MONITOR_PID=""
  echo "load after: $(cut -d' ' -f1-3 /proc/loadavg); end $(date -Iseconds)" >> $dir/load.txt
  $NVSMI -i 1 --query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv > $dir/gpu-at-end.csv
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
  [ $mode = ncu ] && want="${want% *} 0"   # the profile run: every row, none timed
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
  run $name $prog "$@"
  stop_at_failure $name $prog $mode $base
  still_quiet $name || { finish "STOPPED after $name (another job appeared during it; $name is affected)"; exit 1; }
}
# cmd <program> <rotate>: the program's command (printed one word per line; no word holds a space)
cmd() {
  case $1 in
    fkl) printf '%s\n' env E16_ROTATE=$2 E16_INPUT_DIR=$INPUTS $BFKL;;
    cudnn) printf '%s\n' /usr/bin/env E16_ROTATE=$2 E16_INPUT_DIR=$INPUTS $BCUDNN;;
    cutlass) printf '%s\n' /usr/bin/env E16_ROTATE=$2 E16_INPUT_DIR=$INPUTS $BCUTLASS;;
    py) printf '%s\n' $PY $PY16 --out e16_baselines.csv --rotate $2 --input-dir $INPUTS;;
    compose) printf '%s\n' $PY $PY16 --out e16_baselines_compose.csv --rotate $2 --backends $COMPOSE --input-dir $INPUTS;;
  esac
}
timed() {   # timed <program> <round>
  local c; mapfile -t c < <(cmd $1 $2)
  one_run timed/${DIRN[$1]}/run$(( $2 + 1 )) $1 timed - "${c[@]}"
}
traced() {   # traced <program>: the program's command at rotate 0 under nsys; the variables of the C++ programs stay before nsys
  local c d=nsys/${DIRN[$1]} b=${DIRN[$1]}; mapfile -t c < <(cmd $1 0)
  case $1 in
    fkl|cudnn|cutlass) one_run $d $1 nsys $b "${c[@]:0:3}" $NSYS "${NSYSOPT[@]}" -o $OUT/$d/$b "${c[@]:3}";;
    *) one_run $d $1 nsys $b $NSYS "${NSYSOPT[@]}" -o $OUT/$d/$b "${c[@]}";;
  esac
}
# no timed rounds in this window (window.sh's window/ holds them)
echo "# $(date -Iseconds) the nsys runs (rotate 0)"
for p in fkl cudnn cutlass py compose; do traced $p; done
echo "# $(date -Iseconds) the ncu run: cuDNN's TensorIR kernel (graph_*), e16_cudnn_cu with E16_PROFILE=1"
one_run ncu/cudnn-tensorir cudnn ncu cudnn_tensorir /usr/bin/env E16_PROFILE=1 E16_ROTATE=0 E16_INPUT_DIR=$INPUTS $NCU "${NCUOPT[@]}" \
  --export $OUT/ncu/cudnn-tensorir/cudnn_tensorir $BCUDNN
helpers_alive || { finish "STOPPED after the last run (the sampler or the logger died during the window)"; exit 1; }
finish "ended (GPU steps)"
