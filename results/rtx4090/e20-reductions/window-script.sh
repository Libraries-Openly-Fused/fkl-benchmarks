#!/bin/bash
# GPU window "e20-reductions" on the RTX 4090 (quiet; about 11-17 minutes with the idle waits, then the SQLite export of the trace; the desktop
# session keeps running): E20 reductions, opencv-cuda/reductions/e20_reductions.cu (e20_reductions_cu), the official runs for the paper (Oscar
# 2026-11-28: E20 enters the paper beside E19; "those branches should be merged to fkl-benchmark before running the benchmarks"). Task WIN-4090.
# The binary is built from ONE clean checkout of fkl-benchmarks main after the E20 pull request merged (gitlink external/fkl = 9139ee0), by
# scripts-used/build.sh: it carries that main commit and FKL 9139ee0, and no -dirty commit. The record's provenance names that commit.
# A run is one complete process of the program, E20_* unset: for every N in ascending order (1, 10, 20, ..., 150), the checks on the probe and
# on the frame that is timed, then whole_call and kernel_only of every row in the program's order (fkl, fkl_half_pixel, opencv_cuda, npp,
# thrust). After each N's checks, right before its first timed interval, the program warms the GPU up: one untimed gpuSpin of 500 ms on its
# stream, outside every NVTX range (its header). The analysis marks the first interval of every run, fkl's whole_call at N = 1.
# The runs, in this order, each in its own folder:
#   1. unused: one complete run, not used (as the warm-up sweeps of the E19 windows and AMD's unused run);
#   2. quiet-run1, quiet-run2, quiet-run3: the three runs whose times are used;
#   3. nsys: one complete run under nsys (CUDA API and NVTX trace; the report is written outside the record, to ARCH): its times are not
#      used, only the GPU operations of every call and whether the spin covers the host's enqueue of every kernel_only call in the traced run.
# Before EVERY run, wait_idle: no measurement, build or compile job, a 1-minute load below IDLE_LOAD and no other program on the RTX 4090, up
# to IDLE_MAX seconds; if the machine is not idle by then, the window stops there. DURING every run, a monitor (core 12, every 2 s) records any
# build, compile job, measurement or other program on the RTX 4090 that is not this run's own; AFTER every run, still_quiet: the monitor saw
# nothing and nothing such runs now. Otherwise the window stops there and says so, and that run is the affected one (fkl-reduce has priority
# on this machine; Oscar 2026-11-26: the affected runs are redone). Every run is pinned to cores 0-3,16-19, with a 900 s timeout. Every run
# must exit 0, report "E20 reductions checks passed", and write complete checks and timing CSVs (no "# INCOMPLETE", no nan) whose every check
# line is ok = yes: the window stops at the first failed run. SAMPLER: nvidia-smi every 100 ms through the whole window (gpu_clocks.csv), on
# core 14; gpu-at-end.csv after every run. RTX 4090 = nvidia-smi index 1. Each folder is new; nothing is overwritten. An interrupt (INT, TERM,
# HUP) or a helper that dies stops the window with a line in the console and in e0-run.log.
# OWN PROCESSES, by PID (since the window of 2026-11-29 stopped on nsys's own agent): a run's root writes its PID before its exec, and the
# monitor adds the processes below it and the agent of its nsys (run-pids.txt of every run). Anything else is another job, whatever its name.
# Guards before anything starts:
#   - the lock scratch/gpu-window.lock (no other window of these scripts, and no mock test, runs at the same time);
#   - no blocked program (scratch/blocked_programs.sh);
#   - the manifest (binaries.sha256 next to this script) names exactly the binary, the binary matches it, and build.sh's record
#     (compile/binaries-sha256.txt, compile/console.txt ending with "build ended", no "STOP:") holds the same line;
#   - the binary carries the checkout's HEAD and FKL 9139ee0, no -dirty commit, and the row fkl_half_pixel; it loads cudart and NPP of
#     toolchains/cuda-13.4.3;
#   - HEAD is a commit of main's first-parent history (origin/main), with no local change outside results/; external/fkl is at 9139ee0, its
#     gitlink;
#   - this script is the one committed at HEAD and runs from there;
#   - the output folder is the requested one (results/rtx4090/e20-reductions/window) and new, and so are the trace's archive and export folders;
#   - no measurement, build or compile job runs and no other program uses the RTX 4090.
# GUARD_ONLY=1 runs the guards only.
# MOCK=<file>: a test of this script without the GPU. The file must be scratch/win4090/mock/*.def; it replaces the binary, the manifest, the
# output folders, nvidia-smi and nsys by stubs (absolute paths under scratch/win4090/mock/, the tools in its bin/), moves the runs to build
# cores, and skips the git and library guards (the script is not committed there); CUDA_VISIBLE_DEVICES is empty for every process. MOCK is
# refused when this script runs from the checkout. A real window has MOCK unset.
# After the GPU steps, CPU only (nice 19, build cores): the SQLite export of the trace, into the scratch folder (not committed).
# Output: results/rtx4090/e20-reductions/window/ of the checkout; the nsys report in archive/e20-reductions-window-nsys/ (over 1 MiB: kept
# on this machine, out of the record).
readonly T=/home/oscar/tfkl-bench MROOT=/home/oscar/tfkl-bench/scratch/win4090/mock
FB=$T/fkl-benchmarks; W=$T/worktrees/fkl-benchmarks-win4090
S=$T/scratch/win4090
PROG=e20_reductions_cu
BIN=$W/build/local-rtx4090/bin/$PROG
FKL=9139ee0cab55e67fd80c8eff8f50507f1fd5a0a3; CUDALIB=$T/toolchains/cuda-13.4.3/lib64
REC=results/rtx4090/e20-reductions
OUT=$W/$REC/window; MANIFEST=$W/$REC/binaries.sha256; COMPILE=$W/$REC/compile; LOG=$FB/results/rtx4090/e0-run.log
ARCH=$T/archive/e20-reductions-window-nsys; EXPORT=$S/nsys-export-e20
NSYS=$T/toolchains/cuda-13.4.3/bin/nsys; NVSMI=/usr/bin/nvidia-smi; SCRIPTS=$W/scripts
CORES=0-3,16-19; SAMPLER_CORE=14; LOGGER_CORE=12; AFTER_CORES=8-15,24-31
IDLE_LOAD=${IDLE_LOAD:-0.5}; IDLE_MAX=${IDLE_MAX:-300}
GENV="CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1"
SELF=$REC/window-script.sh
MOCK_MODE=""
if [ -n "${MOCK:-}" ]; then
  [ "$(readlink -f "$0")" = "$(readlink -f $W/$SELF)" ] && { echo "MOCK is set, but this is the checkout's script: not starting"; exit 1; }
  { [ "$(dirname "$(readlink -f "$MOCK")")" = $MROOT ] && [[ $MOCK == *.def ]] && [ -f "$MOCK" ]; } \
    || { echo "MOCK=$MOCK is not a definition file of $MROOT (mock/<name>.def): not starting"; exit 1; }
  # shellcheck disable=SC1090
  source "$MOCK" || { echo "the mock definition $MOCK does not load: not starting"; exit 1; }
  for p in "$BIN" "$MANIFEST" "$COMPILE" "$OUT" "$ARCH" "$EXPORT" "$NSYS" "$NVSMI" "$LOG" "$S" "$SCRIPTS"; do
    case $p in /*) ;; *) echo "MOCK: $p is not an absolute path: not starting"; exit 1;; esac
    case $(readlink -m "$p") in $MROOT/*) ;; *) echo "MOCK: $p is not under $MROOT: not starting"; exit 1;; esac
  done
  for p in "$BIN" "$NSYS" "$NVSMI"; do
    case $(readlink -f "$p") in $MROOT/bin/*) [ -x "$p" ] || { echo "MOCK: $p is not executable: not starting"; exit 1; };;
      *) echo "MOCK: $p is not a tool of $MROOT/bin: not starting"; exit 1;; esac
  done
  GENV="CUDA_VISIBLE_DEVICES="; export CUDA_VISIBLE_DEVICES=
  MOCK_MODE=1
  echo "MOCK RUN ($MOCK): stubs only, no GPU; runs on cores $CORES"
else
  source $T/toolchains/env-cuda13.4.sh || { echo "env-cuda13.4.sh does not load: not starting"; exit 1; }
fi
# the lock: one window of these scripts (or one mock test) at a time; the background helpers do not hold it (9>&-)
exec 9> $T/scratch/gpu-window.lock
flock -n 9 || { echo "another GPU window or mock test holds $T/scratch/gpu-window.lock: not starting"; exit 1; }
REQUESTED_OUT=$REC/window
[ -n "$MOCK_MODE" ] || [ "$OUT" = "$W/$REQUESTED_OUT" ] || { echo "the output folder $OUT is not the requested $W/$REQUESTED_OUT: not starting"; exit 1; }
source $T/scratch/blocked_programs.sh   # no frozen or blocked program runs: refuses before anything starts
refuse_blocked_binaries $BIN || exit 1
# the manifest names exactly the binary, the binary matches it, and build.sh's record holds the same line
[ -s $MANIFEST ] || { echo "no manifest $MANIFEST: not starting"; exit 1; }
[ "$(grep -c . $MANIFEST)" = 1 ] && grep -q -E "  $BIN\$" $MANIFEST || { echo "the manifest does not name exactly $BIN: not starting"; exit 1; }
sha256sum -c --quiet $MANIFEST || { echo "the binary differs from the manifest: not starting"; exit 1; }
grep -q -x -F "$(cat $MANIFEST)" $COMPILE/binaries-sha256.txt 2> /dev/null || { echo "build.sh's record $COMPILE/binaries-sha256.txt does not hold the manifest's line: not starting"; exit 1; }
grep -q "build ended" $COMPILE/console.txt 2> /dev/null && ! grep -q "STOP:" $COMPILE/console.txt || { echo "build.sh's console $COMPILE/console.txt does not end cleanly: not starting"; exit 1; }
# the commits and the rows the binary carries
strings $BIN | grep -q -E '^[0-9a-f]{40}-dirty$' && { echo "the binary carries a -dirty commit: not starting"; exit 1; }
strings $BIN | grep -q -x $FKL || { echo "the binary does not carry FKL $FKL: not starting"; exit 1; }
strings $BIN | grep -q -x fkl_half_pixel || { echo "the binary has no row fkl_half_pixel: not starting"; exit 1; }
if [ -z "$MOCK_MODE" ]; then
  HEAD=$(git -C $W rev-parse HEAD)
  strings $BIN | grep -q -x $HEAD || { echo "the binary does not carry the checkout's HEAD $HEAD: not starting"; exit 1; }
  git -C $W fetch -q origin main || { echo "git fetch origin main failed: not starting"; exit 1; }
  git -C $W rev-list --first-parent origin/main | grep -q -x $HEAD || { echo "HEAD $HEAD is not a commit of main's first-parent history: not starting"; exit 1; }
  [ -z "$(git -C $W status --porcelain --untracked-files=no -- . ':!results')" ] || { echo "the checkout has local changes outside results/: not starting"; exit 1; }
  [ "$(git -C $W ls-tree HEAD external/fkl | awk '{print $3}')" = $FKL ] && [ "$(git -C $W/external/fkl rev-parse HEAD)" = $FKL ] \
    || { echo "external/fkl is not at $FKL (gitlink and checkout): not starting"; exit 1; }
  [ "$(readlink -f "$0")" = "$(readlink -f $W/$SELF)" ] || { echo "this script is not $W/$SELF: not starting"; exit 1; }
  git -C $W ls-files --error-unmatch $SELF > /dev/null 2>&1 && git -C $W diff --quiet HEAD -- $SELF || { echo "$SELF is not the version committed at HEAD: not starting"; exit 1; }
  for l in libcudart libnpp; do
    ldd $BIN | grep -E "^\s*$l" | grep -v -q "=> $CUDALIB/" && { echo "the binary loads a $l* that is not in $CUDALIB: not starting"; exit 1; }
  done
  ldd $BIN | grep -q "libcudart.so.* => $CUDALIB/" || { echo "the binary does not load libcudart from $CUDALIB: not starting"; exit 1; }
else
  HEAD="(mock: $(strings $BIN | grep -m1 -E '^[0-9a-f]{40}$'))"
fi
export TMPDIR=$S/tmp; mkdir -p $TMPDIR
source $SCRIPTS/quiet_check.sh || { echo "$SCRIPTS/quiet_check.sh does not load: not starting"; exit 1; }
source $SCRIPTS/os_kernel_lines.sh || { echo "$SCRIPTS/os_kernel_lines.sh does not load: not starting"; exit 1; }
LOADLOGGER=$SCRIPTS/load_logger.py; [ -f $LOADLOGGER ] || { echo "no $LOADLOGGER: not starting"; exit 1; }
# foreign_gpu: a process outside /usr with a context on the RTX 4090 (a program of this machine's work, not the desktop session)
foreign_gpu() { $NVSMI -i 1 --query-compute-apps=pid,process_name --format=csv,noheader | grep -v -E ', /usr/'; }
busy=$(busy_processes)
if [ -n "$busy" ]; then echo "a measurement, a build or a compile job is running: not starting"; echo "$busy" | cut -c1-200; exit 1; fi
gpuapps=$(foreign_gpu)
[ -n "$gpuapps" ] && { echo "a program uses the RTX 4090: not starting"; echo "$gpuapps"; exit 1; }
for d in $OUT $ARCH $EXPORT; do [ -e $d ] && { echo "$d exists: not starting (nothing is overwritten)"; exit 1; }; done
[ -n "${GUARD_ONLY:-}" ] && { echo "guard ok at $(date +%H:%M:%S): $BIN $(sha256sum < $BIN | cut -c1-16)..., HEAD $HEAD, FKL $FKL; nothing else is running; load $(cut -d' ' -f1-3 /proc/loadavg)"; exit 0; }
mkdir -p $OUT $ARCH $EXPORT
exec > >(tee -a $OUT/window-console.txt 9>&-) 2>&1
cp "$0" $OUT/window-script.sh
echo "# $(date -Iseconds) GPU window e20-reductions starts (IDLE_LOAD=$IDLE_LOAD IDLE_MAX=$IDLE_MAX); $BIN sha256 $(sha256sum < $BIN | cut -c1-64); HEAD $HEAD; FKL $FKL; load before: $(cut -d' ' -f1-3 /proc/loadavg); no compile job, transfer or measurement running (checked); the desktop session runs"
os_kernel_lines | tee -a $LOG
{ date -Iseconds; cat /proc/loadavg; ps -eo pid,pcpu,psr,comm,args --sort=-pcpu | head -16 | cut -c1-150
  echo "compute contexts on the RTX 4090: $($NVSMI -i 1 --query-compute-apps=pid,process_name --format=csv,noheader | tr '\n' ';')"
  [ -z "$MOCK_MODE" ] && { echo "$W $(git -C $W rev-parse HEAD)"; git -C $W status --porcelain --untracked-files=no; }
  echo "$BIN: $(sha256sum < $BIN | cut -c1-64); commits $(strings $BIN | grep -E '^[0-9a-f]{40}(-dirty)?$|^unknown$' | sort -u | tr '\n' ' ')"
  echo "libraries:"; ldd $BIN | grep -E 'npp|cudart|opencv'; } > $OUT/environment-before.txt 2>&1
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
  echo "# $(date -Iseconds) GPU window e20-reductions $1" | tee -a $LOG
  echo "e20-reductions window end $(date -Iseconds)"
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
# the directory of this window's nsys (the toolchain's, or the mock's): its agent's executable is under it (own_pids)
AGENT_DIR=$(dirname $(dirname $NSYS))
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
# others <pid file of the run>: what runs that is not this run's own, by PID only (own_pids), whatever its name: busy processes
# (busy_processes) and programs on the RTX 4090 (foreign_gpu). A GPU entry without a name ("[No data]") is foreign unless its PID is the run's.
# The GPU and ps readings come before the run's PIDs are looked up, so that a process of the run that they show is found in the tree.
others() {
  local g b own
  g=$(foreign_gpu); b=$(busy_processes)
  own=" $(own_pids $1 | tr '\n' ' ') "
  g=$(echo "$g" | awk -F', ' -v own="$own" 'NF && index(own, " " $1 " ") == 0')
  b=$(echo "$b" | awk -v own="$own" 'NF && index(own, " " $1 " ") == 0')
  [ -n "$b$g" ] && echo "busy: $(echo $b | cut -c1-200); GPU: $g"
}
# monitor <file> <pid file>: every 2 s during a run (core $LOGGER_CORE, nice 19), appends what others reports
monitor() { while :; do local o; o=$(others $2); [ -n "$o" ] && echo "$(date -Iseconds) $o" >> $1; sleep 2; done; }
# still_quiet <name>: after a run, the monitor saw nothing and nothing other runs now (the load is not tested here: the run itself raises it);
# returns 1 and says what appeared otherwise. It first waits (up to 60 s) for this window's own nsys to exit.
still_quiet() {
  local name=$1 dir=$OUT/$1 k o
  for k in $(seq 12); do pgrep -f -- "$ARCH/" > /dev/null || break; sleep 5; done
  o=$(others $dir/run-pids.txt)
  [ -z "$o" ] && [ ! -s $dir/monitor.txt ] && return 0
  echo "# $(date -Iseconds) $name: another job ran during or after the run (now: ${o:-nothing}; during: $(head -3 $dir/monitor.txt 2> /dev/null | tr '\n' ';')): this run is affected"
  return 1
}
# run <run folder> <prefix command, or ->: one complete run of the binary, E20_* unset, pinned to $CORES
run() {
  local name=$1 prefix=$2
  [ "$prefix" = "-" ] && prefix=""
  local dir=$OUT/$name; mkdir -p $dir; local start=$(date +%s)
  echo "load before: $(cut -d' ' -f1-3 /proc/loadavg); start $(date -Iseconds)${IDLE_NOTE:+; $IDLE_NOTE}" > $dir/load.txt
  echo "# $(date -Iseconds) $name $prefix${IDLE_NOTE:+ ($IDLE_NOTE)}"
  IDLE_NOTE=""
  : > $dir/monitor.txt; : > $dir/run-pids.txt
  # the monitor's paths come through its environment, not its command line (still_quiet looks for this window's nsys by $ARCH in command lines)
  env BIN="$BIN" ARCH="$ARCH" NVSMI="$NVSMI" AGENT_DIR="$AGENT_DIR" taskset -c $LOGGER_CORE nice -n 19 \
    bash -c "$(declare -f others own_pids busy_processes foreign_gpu monitor); monitor $dir/monitor.txt $dir/run-pids.txt" 9>&- &
  MONITOR_PID=$!
  # the run's root (this subshell, which becomes env, then timeout, by exec) writes its PID first: own_pids finds the run's processes from it
  ( cd $dir && echo "$BASHPID root: timeout 900 taskset -c $CORES $prefix $BIN" >> $dir/run-pids.txt \
    && exec env -u E20_CROPS -u E20_ONLY -u E20_NO_TIMING -u E20_PROFILE -u E20_PROFILE_CALLS -u E20_SPIN_US -u CUDA_LAUNCH_BLOCKING -u LD_PRELOAD \
      $GENV timeout 900 taskset -c $CORES $prefix $BIN > stdout.txt 2> stderr.txt ); echo $? > $dir/exit_code.txt
  kill $MONITOR_PID 2> /dev/null; wait $MONITOR_PID 2> /dev/null; MONITOR_PID=""
  echo "load after: $(cut -d' ' -f1-3 /proc/loadavg); end $(date -Iseconds)" >> $dir/load.txt
  $NVSMI -i 1 --query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv > $dir/gpu-at-end.csv
  echo "# $(date -Iseconds) $name exit $(cat $dir/exit_code.txt) after $(( $(date +%s) - start )) s; csv $(ls $dir | grep -c '\.csv$'); INCOMPLETE in: $(grep -l '^# INCOMPLETE' $dir/*.csv 2>/dev/null | wc -l); nan in: $(grep -l -i -E '(^|,)[+-]?nan(,|$)' $dir/e20_reductions*.csv 2>/dev/null | wc -l); checks passed: $(grep -c -x 'E20 reductions checks passed' $dir/stdout.txt); monitor lines: $(grep -c . $dir/monitor.txt); run processes: $(grep -c . $dir/run-pids.txt)"
}
# checks_ok <checks CSV>: every check line (after the header lines and the column line) has ok = yes, found by the column's name
checks_ok() {
  python3 -I -B -c 'import csv, sys
r = list(csv.DictReader(l for l in open(sys.argv[1]) if not l.startswith("#")))
sys.exit(0 if r and "ok" in r[0] and all(x["ok"] == "yes" for x in r) else 1)' $1
}
# stop_at_failure <run folder>: a run that did not exit 0, did not pass its checks, or wrote no complete checks or timing CSV ends the window here
stop_at_failure() {
  local dir=$OUT/$1 rc=$(cat $OUT/$1/exit_code.txt 2>/dev/null)
  if [ "$rc" = 0 ] && grep -q -x 'E20 reductions checks passed' $dir/stdout.txt \
     && [ -s $dir/e20_reductions_checks.csv ] && ! grep -q '^# INCOMPLETE' $dir/e20_reductions_checks.csv && checks_ok $dir/e20_reductions_checks.csv \
     && [ -s $dir/e20_reductions.csv ] && ! grep -q '^# INCOMPLETE' $dir/e20_reductions.csv \
     && ! grep -q -i -E '(^|,)[+-]?nan(,|$)' $dir/e20_reductions.csv $dir/e20_reductions_checks.csv; then
    return 0
  fi
  finish "STOPPED after $1 (exit ${rc:-missing})"
  exit 1
}
# step <run folder> <prefix>: wait_idle, the run, stop_at_failure, still_quiet; the helpers must be alive
step() {
  helpers_alive || { finish "STOPPED before $1 (the sampler or the logger died)"; exit 1; }
  wait_idle $1 || { finish "STOPPED before $1 (not idle)"; exit 1; }
  run $1 "$2"
  stop_at_failure $1
  still_quiet $1 || { finish "STOPPED after $1 (another job appeared during it; $1 is affected)"; exit 1; }
}
# 1. the unused run
step unused -
# 2. the three quiet runs
for k in 1 2 3; do step quiet-run$k -; done
# 3. the nsys run, after the three timed runs (its times are not used); the report goes to the archive folder, outside the record
step nsys "$NSYS profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --force-overwrite=false -o $ARCH/e20-reductions"
helpers_alive || { finish "STOPPED after nsys (the sampler or the logger died during the window)"; exit 1; }
finish "ended (GPU steps)"
# CPU only, after the GPU steps (nice 19, build cores): the SQLite export of the trace, into the scratch folder (not committed)
echo "# $(date -Iseconds) nsys export starts (CPU only)"
taskset -c $AFTER_CORES nice -n 19 $NSYS export --type sqlite --output $EXPORT/e20-reductions.sqlite $ARCH/e20-reductions.nsys-rep > $EXPORT/export.log 2>&1
rc=$?
echo "# $(date -Iseconds) nsys export exit $rc" | tee -a $LOG
[ "$rc" = 0 ] || exit 1
ls -l $ARCH/e20-reductions.nsys-rep $EXPORT/e20-reductions.sqlite
echo "e20-reductions window and export end $(date -Iseconds)"
