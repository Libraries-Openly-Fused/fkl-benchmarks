#!/bin/bash
# GPU window "vf-max-official" on the RTX 4090 (quiet; about 16 minutes with the idle waits; the desktop session keeps running): the official
# VF-MAX measurement for the GPU-size figure (Section VI-H), from fkl-benchmarks main fac18b4 (the merge of #111; FKL ad1dbbb). Task
# VF-MAX-OFFICIAL (the coordinator, 2026-12-20). It starts only on Oscar's order, passed on by the coordinator.
#   BIN = scratch/vf-max-official/build/bin/vf_max_speedup_cu: a fresh build from the clean worktree scratch/vf-max-official/main-fac18b4
#   (build_check.sh: the official E16 build's options; FFMA = N/2 at the 11 points; SASS identical to the VF-MAX phase-2 build's).
# Two runs of the whole program, each in its own folder, VFMAX_TIME=1 (checks at every point, then every side timed: 1 warm-up and
# VFMAX_REPS=5 timed repetitions), all 11 points (VFMAX_ONLY_OPS=0), the 3 sides fused, unfused, opencv_unfused:
#   1. fused-first:    VFMAX_UNFUSED_FIRST=0 (per point: fused, unfused, opencv_unfused);
#   2. unfused-first:  VFMAX_UNFUSED_FIRST=1 (per point: unfused, opencv_unfused, fused).
# Expected: about 7.5 minutes per run (the checks 71 s; each unfused side 6 x 54,622 one-op kernels of about 0.58 ms).
# Before EVERY run, wait_idle: no measurement, build or compile job, a 1-minute load below IDLE_LOAD and no other program on the RTX 4090, up
# to IDLE_MAX seconds; if the machine is not idle by then, the window stops there. DURING every run, a monitor (core 12, every 2 s) records any
# build, compile job, measurement or other program on the RTX 4090 that is not this window's own; AFTER every run, still_quiet: the monitor saw
# nothing and nothing such runs now. Otherwise the window stops there and says so, and that run is the affected one (fkl-reduce has priority on
# this machine). Own processes by an environment TAG (the E3-NOLINEINFO window's method): this script exports VFMAX_WINDOW_TAG, every run
# inherits it, and a listed process whose environment is readable and lacks the tag is another job (a process that ended before its environment
# could be read is not counted). Every run is pinned to cores 0-3,16-19, with a timeout of 1800 s. TMPDIR is on disk (scratch/vf-max-official/
# tmp) and empty at the start (the RAM disk /tmp is not used).
# The window stops at the first failed run: exit code not 0, or run_check.py fails (the four CSVs complete with no nan and the repo commit;
# checks 33 pass + 22 data rows and no failure; timing 33 rows with the positions of the order; speedup 22 rows; reps 165 rows).
# SAMPLER (the clock log): nvidia-smi every 100 ms through the whole window (gpu_clocks.csv, the E16 window's fields), on core 14; gpu-at-end.csv
# after every run. RTX 4090 = nvidia-smi index 1. An interrupt (INT, TERM, HUP) or a helper that dies stops the window. Nothing is overwritten.
# Guards before anything starts:
#   - the lock scratch/gpu-window.lock; this script is $S/window.sh, at nice 0; no blocked program (scratch/blocked_programs.sh);
#   - no VFMAX_*, CUDA_LAUNCH_BLOCKING, LD_PRELOAD or OPENCV_* variable set in the calling shell;
#   - the manifest is the prepared one (MANIFEST_SHA256), names exactly the binary, run_check.py and the two OpenCV libraries it loads, and every
#     file matches it;
#   - the binary carries fac18b4 and FKL ad1dbbb and no -dirty or unknown commit; it loads libcudart and the NPP/cuBLAS/cuFFT libraries of
#     cuda-13.4.3, the OpenCV libraries of deps/opencv-4.14-cuda13.4 only (those of the manifest), nothing else outside /usr/lib, nothing missing;
#   - the worktree is clean at fac18b4 with FKL ad1dbbb, and its scripts/quiet_check.sh, os_kernel_lines.sh and load_logger.py are main's;
#   - the output folder is new and TMPDIR empty; no measurement, build or compile job runs and no other program uses the RTX 4090.
# GUARD_ONLY=1 runs the guards only. MOCK=<scratch/vf-max-official/mock/*.def>: a test of this script without the GPU (a copy of it, never this
# file; stubs under scratch/vf-max-official/mock/, build cores; the git and library guards are skipped; CUDA_VISIBLE_DEVICES is empty).
# Output: scratch/vf-max-official/window/.
readonly T=/home/oscar/tfkl-bench MROOT=/home/oscar/tfkl-bench/scratch/vf-max-official/mock
S=$T/scratch/vf-max-official
W=$S/main-fac18b4
BIN=$S/build/bin/vf_max_speedup_cu
MAIN=fac18b4a7932ad17dc713f4f6b3de1de3069a0de; FKL=ad1dbbb481e5964d91ae60105d815eaeec0a3db3
CUDALIB=$T/toolchains/cuda-13.4.3/lib64; OPENCV_LIB=$T/deps/opencv-4.14-cuda13.4/install/lib
CHECK=$S/run_check.py
OUT=$S/window; MANIFEST=$S/window-files.sha256; MANIFEST_SHA256=b5c62d831f17b6dd387843e7de064b4a22fe7398e8ff7bb4752c79f8b07ddec8
LOG=$T/fkl-benchmarks/results/rtx4090/e0-run.log
NVSMI=/usr/bin/nvidia-smi; SCRIPTS=$W/scripts
CORES=0-3,16-19; SAMPLER_CORE=14; LOGGER_CORE=12
TIMEOUT=1800
IDLE_LOAD=${IDLE_LOAD:-0.5}; IDLE_MAX=${IDLE_MAX:-300}
GENV="CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1"
MOCK_MODE=""
if [ -n "${MOCK:-}" ]; then
  [ "$(readlink -f "$0")" = "$S/window.sh" ] && { echo "MOCK is set, but this is the window's own script $S/window.sh: not starting"; exit 1; }
  { [ "$(dirname "$(readlink -f "$MOCK")")" = $MROOT ] && [[ $MOCK == *.def ]] && [ -f "$MOCK" ]; } \
    || { echo "MOCK=$MOCK is not a definition file of $MROOT (mock/<name>.def): not starting"; exit 1; }
  # shellcheck disable=SC1090
  source "$MOCK" || { echo "the mock definition $MOCK does not load: not starting"; exit 1; }
  for p in "$BIN" "$MANIFEST" "$OUT" "$NVSMI" "$LOG" "$S" "$SCRIPTS" "$CHECK"; do
    case $p in /*) ;; *) echo "MOCK: $p is not an absolute path: not starting"; exit 1;; esac
    case $(readlink -m "$p") in $MROOT/*) ;; *) echo "MOCK: $p is not under $MROOT: not starting"; exit 1;; esac
  done
  for p in "$NVSMI" "$BIN"; do
    case $(readlink -f "$p") in $MROOT/bin/*) [ -x "$p" ] || { echo "MOCK: $p is not executable: not starting"; exit 1; };;
      *) echo "MOCK: $p is not a tool of $MROOT/bin: not starting"; exit 1;; esac
  done
  GENV="CUDA_VISIBLE_DEVICES="; export CUDA_VISIBLE_DEVICES=
  MOCK_MODE=1
  echo "MOCK RUN ($MOCK): stubs only, no GPU; runs on cores $CORES"
else
  [ "$(readlink -f "$0")" = "$S/window.sh" ] || { echo "this script is not $S/window.sh: not starting"; exit 1; }
  [ "$(nice)" = 0 ] || { echo "this script runs at nice $(nice), not 0: not starting"; exit 1; }
  vars=$(compgen -e | grep -E '^(VFMAX_|CUDA_LAUNCH_BLOCKING$|LD_PRELOAD$|OPENCV_)' | tr '\n' ' ')
  [ -z "$vars" ] || { echo "variables set in this shell: $vars: not starting"; exit 1; }
  source $T/toolchains/env-cuda13.4.sh > /dev/null || { echo "env-cuda13.4.sh does not load: not starting"; exit 1; }
fi
exec 9> $T/scratch/gpu-window.lock
flock -n 9 || { echo "another GPU window or mock test holds $T/scratch/gpu-window.lock: not starting"; exit 1; }
source $T/scratch/blocked_programs.sh   # no frozen or blocked program runs: refuses before anything starts
refuse_blocked_binaries $BIN || exit 1
# the manifest is the prepared one, names exactly the four files, and every file matches it
[ -s $MANIFEST ] || { echo "no manifest $MANIFEST: not starting"; exit 1; }
echo "$MANIFEST_SHA256  $MANIFEST" | sha256sum -c --quiet > /dev/null 2>&1 || { echo "the manifest $MANIFEST is not the prepared one: not starting"; exit 1; }
[ "$(grep -c . $MANIFEST)" = 4 ] || { echo "the manifest does not name 4 files: not starting"; exit 1; }
for f in $BIN $CHECK; do grep -q -E "  $f\$" $MANIFEST || { echo "the manifest does not name $f: not starting"; exit 1; }; done
sha256sum -c --quiet $MANIFEST || { echo "a file differs from the manifest: not starting"; exit 1; }
# the commits the binary carries
strings $BIN | grep -q -x $MAIN && strings $BIN | grep -q -x $FKL || { echo "$BIN does not carry $MAIN and FKL $FKL: not starting"; exit 1; }
strings $BIN | grep -q -E '^[0-9a-f]{40}-dirty$|^unknown$' && { echo "$BIN carries a -dirty or unknown commit: not starting"; exit 1; }
export TMPDIR=$S/tmp; mkdir -p $TMPDIR
[ -z "$(ls -A $TMPDIR)" ] || { echo "TMPDIR $TMPDIR is not empty: not starting"; exit 1; }
if [ -z "$MOCK_MODE" ]; then
  [ "$(git -C $W rev-parse HEAD)" = $MAIN ] && [ "$(git -C $W/external/fkl rev-parse HEAD)" = $FKL ] && [ "$(git -C $W ls-tree HEAD external/fkl | awk '{print $3}')" = $FKL ] \
    && [ -z "$(git -C $W status --porcelain --untracked-files=no)" ] || { echo "$W is not a clean $MAIN with FKL $FKL: not starting"; exit 1; }
  # the libraries: cuda-13.4.3's, the manifest's OpenCV libraries, the system's; nothing missing
  libs=$(ldd $BIN)
  echo "$libs" | grep -q "not found" && { echo "ldd: a library of $BIN is not found: not starting"; exit 1; }
  echo "$libs" | grep -q "libcudart.so.* => $CUDALIB/" || { echo "$BIN does not load libcudart from $CUDALIB: not starting"; exit 1; }
  bad=$(echo "$libs" | awk '/=>/ { print $3 }' | grep -v -E "^($CUDALIB|$OPENCV_LIB|/usr/lib/x86_64-linux-gnu|/lib/x86_64-linux-gnu)/")
  [ -z "$bad" ] || { echo "$BIN loads a library from elsewhere: $bad: not starting"; exit 1; }
  for l in $(echo "$libs" | awk '/=> .*libopencv_/ { print $3 }'); do
    grep -q -E "  $(readlink -f $l)\$" $MANIFEST || { echo "the OpenCV library $l ($(readlink -f $l)) is not in the manifest: not starting"; exit 1; }
  done
fi
source $SCRIPTS/quiet_check.sh || { echo "$SCRIPTS/quiet_check.sh does not load: not starting"; exit 1; }
source $SCRIPTS/os_kernel_lines.sh || { echo "$SCRIPTS/os_kernel_lines.sh does not load: not starting"; exit 1; }
LOADLOGGER=$SCRIPTS/load_logger.py; [ -f $LOADLOGGER ] || { echo "no $LOADLOGGER: not starting"; exit 1; }
# the tag of this window's own processes
export VFMAX_WINDOW_TAG=vf-max-official-$$
# tagged <pid>: 0 if the process carries this window's tag; 1 if its environment is readable and lacks it; 2 if it cannot be read (ended)
tagged() { local e; e=$(tr '\0' '\n' < /proc/$1/environ 2> /dev/null) || return 2; [ -z "$e" ] && return 2; grep -q -x "VFMAX_WINDOW_TAG=$VFMAX_WINDOW_TAG" <<< "$e" && return 0; return 1; }
# foreign_gpu: a process outside /usr with a context on the RTX 4090 (a program of this machine's work, not the desktop session)
foreign_gpu() { $NVSMI -i 1 --query-compute-apps=pid,process_name --format=csv,noheader | grep -v -E ', /usr/'; }
# others: what runs that is not this window's own (by the tag): busy processes and programs on the RTX 4090
others() {
  local b g line pid out=""
  b=$(busy_processes); g=$(foreign_gpu)
  while read -r line; do [ -z "$line" ] && continue; pid=${line%% *}; tagged $pid; [ $? = 1 ] && out+="busy: $(echo $line | cut -c1-160); "; done <<< "$b"
  while read -r line; do [ -z "$line" ] && continue; pid=${line%%,*}
    case $pid in *[!0-9]*) out+="GPU: $line; "; continue;; esac
    tagged $pid; [ $? = 1 ] && out+="GPU: $line; "; done <<< "$g"
  [ -n "$out" ] && echo "$out"
}
busy=$(others)
if [ -n "$busy" ]; then echo "a measurement, a build or a compile job runs, or a program uses the RTX 4090: not starting"; echo "$busy" | cut -c1-300; exit 1; fi
[ -e $OUT ] && { echo "$OUT exists: not starting (nothing is overwritten)"; exit 1; }
[ -n "${GUARD_ONLY:-}" ] && { echo "guard ok at $(date +%H:%M:%S): 4 files match the manifest $MANIFEST_SHA256; $BIN carries $MAIN and FKL $FKL; nothing else is running; load $(cut -d' ' -f1-3 /proc/loadavg)"; exit 0; }
mkdir -p $OUT
exec > >(tee -a $OUT/window-console.txt 9>&-) 2>&1
cp "$0" $OUT/window-script.sh
echo "# $(date -Iseconds) GPU window vf-max-official starts (IDLE_LOAD=$IDLE_LOAD IDLE_MAX=$IDLE_MAX); script sha256 $(sha256sum < "$0" | cut -c1-64); manifest $MANIFEST_SHA256; load before: $(cut -d' ' -f1-3 /proc/loadavg); no compile job, transfer or measurement running (checked); the desktop session runs" | tee -a $LOG
os_kernel_lines | tee -a $LOG
{ date -Iseconds; cat /proc/loadavg; ps -eo pid,pcpu,psr,comm,args --sort=-pcpu | head -16 | cut -c1-150
  echo "compute contexts on the RTX 4090: $($NVSMI -i 1 --query-compute-apps=pid,process_name --format=csv,noheader | tr '\n' ';')"
  echo "manifest:"; sha256sum -c $MANIFEST
  if [ -z "$MOCK_MODE" ]; then
    for r in $W $W/external/fkl; do echo "$r $(git -C $r rev-parse HEAD)"; git -C $r status --porcelain --untracked-files=no; done
    echo "$BIN: commits $(strings $BIN | grep -E '^[0-9a-f]{40}(-dirty)?$|^unknown$' | sort -u | tr '\n' ' ')"; ldd $BIN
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
  { date -Iseconds; cat /proc/loadavg; ps -eo pid,pcpu,psr,comm,args --sort=-pcpu | head -16 | cut -c1-150; echo "TMPDIR after: $(ls -A $TMPDIR | wc -l) entries"; } > $OUT/environment-after.txt 2>&1
  echo "# $(date -Iseconds) GPU window vf-max-official $1" | tee -a $LOG
  echo "vf-max-official window end $(date -Iseconds)"
}
trap 'finish "STOPPED (interrupted)"; exit 1' INT TERM HUP
helpers_alive() { kill -0 $SAMPLER_PID 2> /dev/null && kill -0 $LOGGER_PID 2> /dev/null; }
# wait_idle <name>: waits (5 s steps) for no measurement, build or compile job, a 1-minute load below IDLE_LOAD and no other program on the RTX
# 4090; returns 1 if that does not happen within IDLE_MAX seconds
IDLE_NOTE=""
wait_idle() {
  local name=$1 t0=$(date +%s) load o
  while :; do
    load=$(cut -d' ' -f1 /proc/loadavg); o=$(others)
    if [ -z "$o" ] && awk -v l=$load -v m=$IDLE_LOAD 'BEGIN { exit !(l < m) }'; then
      IDLE_NOTE="idle after $(( $(date +%s) - t0 )) s (1-minute load $load)"; return 0
    fi
    if [ $(( $(date +%s) - t0 )) -ge $IDLE_MAX ]; then
      echo "# $(date -Iseconds) $name: the machine is not idle after $IDLE_MAX s (1-minute load $load; $(echo $o | cut -c1-200))"
      return 1
    fi
    sleep 5
  done
}
# monitor <file>: every 2 s during a run (core $LOGGER_CORE, nice 19), appends what others reports
monitor() { while :; do local o; o=$(others); [ -n "$o" ] && echo "$(date -Iseconds) $o" >> $1; sleep 2; done; }
# still_quiet <run folder>: after a run, the monitor saw nothing and nothing that is not this window's own runs now
still_quiet() {
  local name=$1 dir=$OUT/$1 o
  o=$(others)
  [ -z "$o" ] && [ ! -s $dir/monitor.txt ] && return 0
  echo "# $(date -Iseconds) $name: another job ran during or after the run (now: ${o:-nothing}; during: $(head -3 $dir/monitor.txt 2> /dev/null | tr '\n' ';')): this run is affected"
  return 1
}
# run <run folder> <VFMAX_UNFUSED_FIRST>: one pinned run of the whole program in its own folder, the CUDA debugging variables unset
run() {
  local name=$1 uf=$2
  local dir=$OUT/$name; mkdir -p $dir; local start=$(date +%s)
  local cmd="VFMAX_TIME=1 VFMAX_REPS=5 VFMAX_UNFUSED_FIRST=$uf VFMAX_ONLY_OPS=0 $BIN"
  echo "load before: $(cut -d' ' -f1-3 /proc/loadavg); start $(date -Iseconds)${IDLE_NOTE:+; $IDLE_NOTE}; $cmd" > $dir/load.txt
  echo "# $(date -Iseconds) $name $cmd${IDLE_NOTE:+ ($IDLE_NOTE)}"
  IDLE_NOTE=""
  : > $dir/monitor.txt
  env NVSMI="$NVSMI" taskset -c $LOGGER_CORE nice -n 19 \
    bash -c "$(declare -f others tagged busy_processes foreign_gpu monitor); monitor $dir/monitor.txt" 9>&- &
  MONITOR_PID=$!
  ( cd $dir || exit 1
    exec env -u CUDA_LAUNCH_BLOCKING -u LD_PRELOAD $GENV TMPDIR=$TMPDIR VFMAX_TIME=1 VFMAX_REPS=5 VFMAX_UNFUSED_FIRST=$uf VFMAX_ONLY_OPS=0 \
      timeout $TIMEOUT taskset -c $CORES $BIN > stdout.txt 2> stderr.txt 9>&- ); echo $? > $dir/exit_code.txt
  kill $MONITOR_PID 2> /dev/null; wait $MONITOR_PID 2> /dev/null; MONITOR_PID=""
  echo "load after: $(cut -d' ' -f1-3 /proc/loadavg); end $(date -Iseconds)" >> $dir/load.txt
  $NVSMI -i 1 --query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv > $dir/gpu-at-end.csv
  python3 -I -B $CHECK $dir $name $MAIN > $dir/run-check.txt 2>&1; echo $? > $dir/run-check-exit.txt
  echo "# $(date -Iseconds) $name exit $(cat $dir/exit_code.txt) after $(( $(date +%s) - start )) s; run check: $(cat $dir/run-check.txt | tr '\n' ' '); stderr $(stat -c %s $dir/stderr.txt) B; monitor lines: $(grep -c . $dir/monitor.txt)"
}
# stop_at_failure <run folder>: a failed run ends the window here
stop_at_failure() {
  local dir=$OUT/$1 rc
  rc=$(cat $dir/exit_code.txt 2>/dev/null)
  [ "$rc" = 0 ] && [ "$(cat $dir/run-check-exit.txt 2>/dev/null)" = 0 ] && return 0
  finish "STOPPED after $1 (exit ${rc:-missing}; run check: $(head -1 $dir/run-check.txt 2>/dev/null))"
  exit 1
}
# one_run <run folder> <VFMAX_UNFUSED_FIRST>: the helpers alive, wait_idle, the run, the failure check, still_quiet
one_run() {
  local name=$1
  helpers_alive || { finish "STOPPED before $name (the sampler or the logger died)"; exit 1; }
  wait_idle $name || { finish "STOPPED before $name (not idle)"; exit 1; }
  run "$@"
  stop_at_failure $name
  still_quiet $name || { finish "STOPPED after $name (another job appeared during it; $name is affected)"; exit 1; }
}
one_run fused-first 0
one_run unfused-first 1
helpers_alive || { finish "STOPPED after the last run (the sampler or the logger died during the window)"; exit 1; }
finish "ended (GPU steps)"
