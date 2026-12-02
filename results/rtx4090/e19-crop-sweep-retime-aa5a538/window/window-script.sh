#!/bin/bash
# GPU window "e19-crop-sweep-retime-aa5a538" on the RTX 4090 (quiet; about 11-15 minutes with the idle waits; the desktop session keeps
# running): the E19 crop sweep (results/rtx4090/e19-crop-sweep/) timed again at fkl-benchmarks main with FKL aa5a538 (the merge of FKL #445,
# fk::RoundCast; fkl-benchmarks #88: the fkl rows' grey is RGB2Gray, RoundCast<float, uchar> and Cast<uchar, float>, in place of
# SaturateCast<float, uchar>). Oscar: RoundCast replaces SaturateCast in E19; the windows build from main. Task E19-RETIME-AA5A538.
# The script is the 9139ee0 re-time's (results/rtx4090/e19-crop-sweep-retime-9139ee0/window-script.sh) with only the folder, the FKL commit and
# these lines changed: the protocol and the program are the same, so the four states (old, 304492a, 9139ee0, aa5a538) compare.
# ONE binary, e19_crop_sweep_cu of a clean checkout of main, built by scripts-used/build.sh <main commit> e19 of this folder (its record in
# compile/ next to this script): it carries that main commit and FKL aa5a538, and no -dirty commit. It is compared after the window with the
# 9139ee0 re-time (results/rtx4090/e19-crop-sweep-retime-9139ee0/), side B of results/rtx4090/e19-crop-sweep-retime-304492a/ (FKL 304492a)
# and the original record, results/rtx4090/e19-crop-sweep/ (scripts-used/after.sh).
# The protocol of those records as RT-1 ran it (results/rtx4090/e19-crop-sweep-retime-304492a/window-script.sh): a sweep is 16 processes, one
# per N (E19_CROPS = 1, 10, 20, ..., 150), in ascending order; every process is a complete run of the program (the checks, then whole_call and
# kernel_only of every row, in the order fkl_loop, fkl_batch, opencv_cuda, npp), in its own folder <sweep>/N<NNN>/. The sweeps, in this order
# (64 runs): warmup (not used), quiet-run1, quiet-run2, quiet-run3. No nsys sweep and no ncu (as RT-1; the original record had an nsys sweep).
# Before EVERY run, wait_idle: no measurement, build or compile job, a 1-minute load below IDLE_LOAD and no other program on the RTX 4090, up
# to IDLE_MAX seconds; if the machine is not idle by then, the window stops there. DURING every run, a monitor (core 12, every 2 s) records any
# build, compile job, measurement or other program on the RTX 4090 that is not this run's own; AFTER every run, still_quiet: the monitor saw
# nothing and nothing such runs now. Otherwise the window stops there and says so, and that run is the affected one (fkl-reduce has priority on
# this machine; Oscar 2026-11-26: the affected runs are redone). Every run is pinned to cores 0-3,16-19, with a 300 s timeout. Every run must
# exit 0, report "E19 batched box checks passed" and write complete checks and timing CSVs (no "# INCOMPLETE", no nan) whose every check line
# is ok = yes: the window stops at the first failed run. No clock warm-up inside the program. E19_* unset (no dump, no profile, the default 5 ms
# spin). SAMPLER: nvidia-smi every 100 ms through the whole window (gpu_clocks.csv), on core 14; gpu-at-end.csv after every run. RTX 4090 =
# nvidia-smi index 1. Each folder is new; nothing is overwritten. An interrupt (INT, TERM, HUP) or a helper that dies stops the window.
# OWN PROCESSES, by PID (since the window of 2026-11-29 stopped on a GPU entry without a name): a run's root writes its PID before its
# exec, and the monitor adds the processes below it (run-pids.txt of every run). Anything else is another job, whatever its name; a GPU
# entry without a name is the run's only if its PID is.
# Guards before anything starts:
#   - the lock scratch/gpu-window.lock (no other window of these scripts, and no mock test, runs at the same time);
#   - no blocked program (scratch/blocked_programs.sh);
#   - the manifest (binaries.sha256 next to this script) names exactly the binary, the binary matches it, and build.sh's record
#     (compile/binaries-sha256.txt next to this script, its console ending with "build ended", no "STOP:") holds the same line;
#   - the binary carries the checkout's HEAD and FKL aa5a538, and no -dirty commit; it loads cudart and NPP of toolchains/cuda-13.4.3;
#   - HEAD is a commit of main's first-parent history (origin/main), with no local change outside results/; external/fkl is at aa5a538;
#   - this script is the one committed at HEAD and runs from there;
#   - the output folder is the requested one (results/rtx4090/e19-crop-sweep-retime-aa5a538/window) and new;
#   - no measurement, build or compile job runs and no other program uses the RTX 4090.
# GUARD_ONLY=1 runs the guards only. MOCK=<scratch/win4090/mock/*.def>: a test of this script without the GPU (stubs under
# scratch/win4090/mock/, build cores; the git and library guards are skipped; CUDA_VISIBLE_DEVICES is empty; refused in the checkout).
# Output: results/rtx4090/e19-crop-sweep-retime-aa5a538/window/ of the checkout.
readonly T=/home/oscar/tfkl-bench MROOT=/home/oscar/tfkl-bench/scratch/win4090/mock
FB=$T/fkl-benchmarks; W=$T/worktrees/fkl-benchmarks-win4090
S=$T/scratch/win4090
PROG=e19_crop_sweep_cu
BIN=$W/build/local-rtx4090/bin/$PROG
FKL=aa5a5384d86e78512ebfedec9a2e02ed0517cc68; CUDALIB=$T/toolchains/cuda-13.4.3/lib64
REC=results/rtx4090/e19-crop-sweep-retime-aa5a538
OUT=$W/$REC/window; MANIFEST=$W/$REC/binaries.sha256; COMPILE=$W/$REC/compile; LOG=$FB/results/rtx4090/e0-run.log
NVSMI=/usr/bin/nvidia-smi; SCRIPTS=$W/scripts
CORES=0-3,16-19; SAMPLER_CORE=14; LOGGER_CORE=12
CROPS_LIST="1 10 20 30 40 50 60 70 80 90 100 110 120 130 140 150"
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
  for p in "$BIN" "$MANIFEST" "$COMPILE" "$OUT" "$NVSMI" "$LOG" "$S" "$SCRIPTS"; do
    case $p in /*) ;; *) echo "MOCK: $p is not an absolute path: not starting"; exit 1;; esac
    case $(readlink -m "$p") in $MROOT/*) ;; *) echo "MOCK: $p is not under $MROOT: not starting"; exit 1;; esac
  done
  for p in "$BIN" "$NVSMI"; do
    case $(readlink -f "$p") in $MROOT/bin/*) [ -x "$p" ] || { echo "MOCK: $p is not executable: not starting"; exit 1; };;
      *) echo "MOCK: $p is not a tool of $MROOT/bin: not starting"; exit 1;; esac
  done
  GENV="CUDA_VISIBLE_DEVICES="; export CUDA_VISIBLE_DEVICES=
  MOCK_MODE=1
  echo "MOCK RUN ($MOCK): stubs only, no GPU; runs on cores $CORES"
else
  source $T/toolchains/env-cuda13.4.sh || { echo "env-cuda13.4.sh does not load: not starting"; exit 1; }
fi
exec 9> $T/scratch/gpu-window.lock
flock -n 9 || { echo "another GPU window or mock test holds $T/scratch/gpu-window.lock: not starting"; exit 1; }
REQUESTED_OUT=$REC/window
[ -n "$MOCK_MODE" ] || [ "$OUT" = "$W/$REQUESTED_OUT" ] || { echo "the output folder $OUT is not the requested $W/$REQUESTED_OUT: not starting"; exit 1; }
source $T/scratch/blocked_programs.sh   # no frozen or blocked program runs: refuses before anything starts
refuse_blocked_binaries $BIN || exit 1
[ -s $MANIFEST ] || { echo "no manifest $MANIFEST: not starting"; exit 1; }
[ "$(grep -c . $MANIFEST)" = 1 ] && grep -q -E "  $BIN\$" $MANIFEST || { echo "the manifest does not name exactly $BIN: not starting"; exit 1; }
sha256sum -c --quiet $MANIFEST || { echo "the binary differs from the manifest: not starting"; exit 1; }
grep -q -x -F "$(cat $MANIFEST)" $COMPILE/binaries-sha256.txt 2> /dev/null || { echo "build.sh's record $COMPILE/binaries-sha256.txt does not hold the manifest's line: not starting"; exit 1; }
grep -q "build ended" $COMPILE/console.txt 2> /dev/null && ! grep -q "STOP:" $COMPILE/console.txt || { echo "build.sh's console $COMPILE/console.txt does not end cleanly: not starting"; exit 1; }
strings $BIN | grep -q -E '^[0-9a-f]{40}-dirty$' && { echo "the binary carries a -dirty commit: not starting"; exit 1; }
strings $BIN | grep -q -x $FKL || { echo "the binary does not carry FKL $FKL: not starting"; exit 1; }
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
foreign_gpu() { $NVSMI -i 1 --query-compute-apps=pid,process_name --format=csv,noheader | grep -v -E ', /usr/'; }
busy=$(busy_processes)
if [ -n "$busy" ]; then echo "a measurement, a build or a compile job is running: not starting"; echo "$busy" | cut -c1-200; exit 1; fi
gpuapps=$(foreign_gpu)
[ -n "$gpuapps" ] && { echo "a program uses the RTX 4090: not starting"; echo "$gpuapps"; exit 1; }
[ -e $OUT ] && { echo "$OUT exists: not starting (nothing is overwritten)"; exit 1; }
[ -n "${GUARD_ONLY:-}" ] && { echo "guard ok at $(date +%H:%M:%S): $BIN $(sha256sum < $BIN | cut -c1-16)..., HEAD $HEAD, FKL $FKL; nothing else is running; load $(cut -d' ' -f1-3 /proc/loadavg)"; exit 0; }
mkdir -p $OUT
exec > >(tee -a $OUT/window-console.txt 9>&-) 2>&1
cp "$0" $OUT/window-script.sh
echo "# $(date -Iseconds) GPU window e19-crop-sweep-retime-aa5a538 starts (IDLE_LOAD=$IDLE_LOAD IDLE_MAX=$IDLE_MAX); $BIN sha256 $(sha256sum < $BIN | cut -c1-64); HEAD $HEAD; FKL $FKL; load before: $(cut -d' ' -f1-3 /proc/loadavg); no compile job, transfer or measurement running (checked); the desktop session runs"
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
  echo "# $(date -Iseconds) GPU window e19-crop-sweep-retime-aa5a538 $1" | tee -a $LOG
  echo "e19-crop-sweep-retime-aa5a538 window end $(date -Iseconds)"
}
trap 'finish "STOPPED (interrupted)"; exit 1' INT TERM HUP
helpers_alive() { kill -0 $SAMPLER_PID 2> /dev/null && kill -0 $LOGGER_PID 2> /dev/null; }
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
# no nsys in this window: no agent is the run's (own_pids)
AGENT_DIR=""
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
still_quiet() {
  local name=$1 dir=$OUT/$1 o
  o=$(others $dir/run-pids.txt)
  [ -z "$o" ] && [ ! -s $dir/monitor.txt ] && return 0
  echo "# $(date -Iseconds) $name: another job ran during or after the run (now: ${o:-nothing}; during: $(head -3 $dir/monitor.txt 2> /dev/null | tr '\n' ';')): this run is affected"
  return 1
}
# run <run folder> [VAR=value ...]: pinned to $CORES, E19_* and the CUDA debugging variables unset
run() {
  local name=$1; shift
  local dir=$OUT/$name; mkdir -p $dir; local start=$(date +%s)
  echo "load before: $(cut -d' ' -f1-3 /proc/loadavg); start $(date -Iseconds)${IDLE_NOTE:+; $IDLE_NOTE}" > $dir/load.txt
  echo "# $(date -Iseconds) $name $BIN $*${IDLE_NOTE:+ ($IDLE_NOTE)}"
  IDLE_NOTE=""
  : > $dir/monitor.txt; : > $dir/run-pids.txt
  env BIN="$BIN" NVSMI="$NVSMI" AGENT_DIR="$AGENT_DIR" taskset -c $LOGGER_CORE nice -n 19 \
    bash -c "$(declare -f others own_pids busy_processes foreign_gpu monitor); monitor $dir/monitor.txt $dir/run-pids.txt" 9>&- &
  MONITOR_PID=$!
  # the run's root (this subshell, which becomes env, then timeout, by exec) writes its PID first: own_pids finds the run's processes from it
  ( cd $dir && echo "$BASHPID root: timeout 300 taskset -c $CORES $BIN $*" >> $dir/run-pids.txt \
    && exec env -u E19_CROPS -u E19_DUMP -u E19_ONLY -u E19_NO_TIMING -u E19_PROFILE -u E19_PROFILE_CALLS -u E19_SPIN_US -u CUDA_LAUNCH_BLOCKING -u LD_PRELOAD \
      $GENV "$@" timeout 300 taskset -c $CORES $BIN > stdout.txt 2> stderr.txt ); echo $? > $dir/exit_code.txt
  kill $MONITOR_PID 2> /dev/null; wait $MONITOR_PID 2> /dev/null; MONITOR_PID=""
  echo "load after: $(cut -d' ' -f1-3 /proc/loadavg); end $(date -Iseconds)" >> $dir/load.txt
  $NVSMI -i 1 --query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv > $dir/gpu-at-end.csv
  echo "# $(date -Iseconds) $name exit $(cat $dir/exit_code.txt) after $(( $(date +%s) - start )) s; csv $(ls $dir | grep -c '\.csv$'); INCOMPLETE in: $(grep -l '^# INCOMPLETE' $dir/*.csv 2>/dev/null | wc -l); nan in: $(grep -l -i -E '(^|,)[+-]?nan(,|$)' $dir/e19_batched_box*.csv 2>/dev/null | wc -l); checks passed: $(grep -c 'E19 batched box checks passed' $dir/stdout.txt); monitor lines: $(grep -c . $dir/monitor.txt); run processes: $(grep -c . $dir/run-pids.txt)"
}
checks_ok() {
  python3 -I -B -c 'import csv, sys
r = list(csv.DictReader(l for l in open(sys.argv[1]) if not l.startswith("#")))
sys.exit(0 if r and "ok" in r[0] and all(x["ok"] == "yes" for x in r) else 1)' $1
}
stop_at_failure() {
  local dir=$OUT/$1 rc=$(cat $OUT/$1/exit_code.txt 2>/dev/null)
  if [ "$rc" = 0 ] && grep -q 'E19 batched box checks passed' $dir/stdout.txt \
     && [ -s $dir/e19_batched_box_checks.csv ] && ! grep -q '^# INCOMPLETE' $dir/e19_batched_box_checks.csv && checks_ok $dir/e19_batched_box_checks.csv \
     && [ -s $dir/e19_batched_box.csv ] && ! grep -q '^# INCOMPLETE' $dir/e19_batched_box.csv \
     && ! grep -q -i -E '(^|,)[+-]?nan(,|$)' $dir/e19_batched_box.csv; then
    return 0
  fi
  finish "STOPPED after $1 (exit ${rc:-missing})"
  exit 1
}
# sweep <sweep folder>: the 16 processes in ascending N, each after wait_idle and followed by still_quiet; the helpers must be alive
sweep() {
  local name=$1 n d
  for n in $CROPS_LIST; do
    d=$name/N$(printf %03d $n)
    helpers_alive || { finish "STOPPED before $d (the sampler or the logger died)"; exit 1; }
    wait_idle $d || { finish "STOPPED before $d (not idle)"; exit 1; }
    run $d E19_CROPS=$n
    stop_at_failure $d
    still_quiet $d || { finish "STOPPED after $d (another job appeared during it; $d is affected)"; exit 1; }
  done
  echo "# $(date -Iseconds) sweep $name done"
}
sweep warmup
for k in 1 2 3; do sweep quiet-run$k; done
helpers_alive || { finish "STOPPED after quiet-run3 (the sampler or the logger died during the window)"; exit 1; }
finish "ended (GPU steps)"
