#!/bin/bash
# GPU window "e21-host-split" on the RTX 4090 (quiet; the desktop session keeps running): E21-DIAG, a diagnostic of E21's fkl and hand_cuda
# rows (Oscar's "yes", 2026-12-04, through the coordinator). E21's record does not change. One process makes one run: e21_host_split_cu
# (cross-library/e21_host_split.cu), which does N = 10 then N = 150; at each N the P2 first calls, the checks (P0, P1), then, each with E21's
# warm-up (at least 500 ms) and 100 timed calls alternating P0 and P1: A, the host split (fkl_split, hand_split, the empty pair of stamps);
# B, the launch control (launch_fkl_size, launch_hand_size); C, E21's whole-call forms (fkl, hand_cuda, hand_padded) with NVTX outside the
# clock (the program's header).
# The runs, in this order, each in its own folder: unused (not used); quiet-run1, quiet-run2, quiet-run3 (A, B and C's whole_call);
# nsys-run1, nsys-run2, nsys-run3 (the process under nsys, CUDA API and NVTX trace: C's kernel_only; their A and B times are not used). The
# reports go to the archive folder, outside the record; their SQLite exports to the scratch folder, after the GPU steps.
# The frame: the binary writes it at the start (E21_WRITE_FRAME, CPU only) to the scratch folder; its sha256 must be FRAME_SHA (E4's seeded
# noise, the frame of E19, E20 and E21); every run reads that file and checks it byte for byte and by its sha256.
# FRESH CACHES: every run gets new empty folders under the scratch folder (never /tmp, a RAM disk) for TMPDIR, CUDA_CACHE_PATH and
# XDG_CACHE_HOME. Every process runs with a clean environment (env -i): HOME, PATH=/usr/bin:/bin, the cache variables, E21_FRAME,
# E21_FRAME_SHA256, LD_LIBRARY_PATH = the toolkit's lib64, and CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 (the RTX 4090). Pinned to
# cores 0-3,16-19, with a timeout of 2,700 s.
# The guards, the monitor and the stops are E21's window script's (results/rtx4090/e21-cross-library/window-script.sh): wait_idle before every
# run; during it a monitor by PID and by session (every process starts in a new session, setsid; one ps snapshot per reading); still_quiet
# after it; the window stops at a process that does not exit 0, print its final line, leave complete CSV files (no "# INCOMPLETE", no nan)
# and pass its checks. SAMPLER: nvidia-smi every 100 ms (gpu_clocks.csv). An interrupt or a helper that dies stops the window.
# Guards before anything starts: the lock; no blocked program; the manifest (binaries.sha256 next to this script) and build.sh's record; the
# binary carries the checkout's HEAD and FKL aa5a538, no -dirty, and loads cudart from toolchains/cuda-13.4.3; HEAD in main's first-parent
# history, no local change outside results/, external/fkl at aa5a538; this script and cross-library/ committed at HEAD; new folders; nothing
# else running, nothing on the RTX 4090.
# The checkout of the window is worktrees/fkl-benchmarks-e21diag-main, detached at the main commit (a worktree of its own: the E19 and E21
# worktrees stay as they are until the tpds-r2 tag), built by scripts-used/build.sh into its build/local-rtx4090.
# GUARD_ONLY=1 runs the guards only. DEV=<name>: a development run (the coordinator's GO): the development build of the branch's worktree
# (worktrees/fkl-benchmarks-e21diag, build/dev-diag), the runs quiet-run1 and nsys-run1 only, everything in scratch/e21diag/dev-<name>/; the
# git, manifest and build guards are skipped. MOCK=<name>: like DEV, without the GPU (scratch/e21diag/mock/: stub nvidia-smi and binary).
# After the GPU steps, CPU only (nice 19, build cores): the SQLite export of every nsys report, into the scratch folder (not committed).
set -u
readonly T=/home/oscar/tfkl-bench
REC=results/rtx4090/e21-host-split
FRAME_SHA=ccfcf63168c0ed8df0776f9004d7851e315dc7bcf70422cd0c948f8318a6ad82
FKL=aa5a5384d86e78512ebfedec9a2e02ed0517cc68
TK=$T/toolchains/cuda-13.4.3; CUDALIB=$TK/lib64; NSYS=$TK/bin/nsys; NVSMI=/usr/bin/nvidia-smi
FB=$T/fkl-benchmarks; LOG=$FB/results/rtx4090/e0-run.log
CORES=0-3,16-19; SAMPLER_CORE=14; LOGGER_CORE=12; AFTER_CORES=8-15,24-31
IDLE_LOAD=${IDLE_LOAD:-0.5}; IDLE_MAX=${IDLE_MAX:-300}
GENV="CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1"
TIMEOUT=2700
SELF=$REC/window-script.sh
MOCKMODE=""
if [ -n "${MOCK:-}" ]; then
  [ -n "${DEV:-}" ] && { echo "DEV and MOCK are both set: not starting"; exit 1; }
  DEV=mock-$MOCK; MOCKMODE=1
  NVSMI=$T/scratch/e21diag/mock/nvidia-smi; GENV="CUDA_VISIBLE_DEVICES="
fi
if [ -n "${DEV:-}" ]; then
  [[ $DEV =~ ^[a-z0-9-]+$ ]] || { echo "DEV=$DEV: letters, digits and - only: not starting"; exit 1; }
  W=$T/worktrees/fkl-benchmarks-e21diag
  [ "$(readlink -f "$0")" = "$(readlink -f $T/worktrees/fkl-benchmarks-e21diag-main/$SELF)" ] && { echo "DEV is set, but this is the main checkout's script: not starting"; exit 1; }
  BIN=$W/build/dev-diag/bin/e21_host_split_cu
  [ -n "$MOCKMODE" ] && BIN=$T/scratch/e21diag/mock/e21_host_split_cu
  S=$T/scratch/e21diag/dev-$DEV; [ -n "$MOCKMODE" ] && S=$T/scratch/e21diag/$DEV; OUT=$S/window; ARCH=$S/nsys; RUNS="quiet-run1 nsys-run1"; NAME="e21-host-split DEV $DEV"
else
  W=$T/worktrees/fkl-benchmarks-e21diag-main
  BIN=$W/build/local-rtx4090/bin/e21_host_split_cu
  S=$T/scratch/e21diag/window; OUT=$W/$REC/window; ARCH=$T/archive/e21-host-split-window-nsys
  RUNS="unused quiet-run1 quiet-run2 quiet-run3 nsys-run1 nsys-run2 nsys-run3"; NAME="e21-host-split"
fi
X=$W/cross-library; SCRIPTS=$W/scripts; MANIFEST=$W/$REC/binaries.sha256; COMPILE=$W/$REC/compile
FRAME=$S/frame/e21_frame_3840x2160_u8c3.bin; CACHES=$S/caches; EXPORT=$S/nsys-export
source $TK/../env-cuda13.4.sh || { echo "env-cuda13.4.sh does not load: not starting"; exit 1; }
# the lock: one window of these scripts (or one mock test) at a time; the background helpers do not hold it (9>&-)
exec 9> $T/scratch/gpu-window.lock
flock -n 9 || { echo "another GPU window or mock test holds $T/scratch/gpu-window.lock: not starting"; exit 1; }
source $T/scratch/blocked_programs.sh   # no frozen or blocked program runs: refuses before anything starts
refuse_blocked_binaries $BIN || exit 1
[ -x $BIN ] || { echo "no binary $BIN: not starting"; exit 1; }
if [ -z "$MOCKMODE" ]; then
  strings $BIN | grep -q -E '^[0-9a-f]{40}-dirty$' && [ -z "${DEV:-}" ] && { echo "the binary carries a -dirty commit: not starting"; exit 1; }
  strings $BIN | grep -q -x $FKL || { echo "the binary does not carry FKL $FKL: not starting"; exit 1; }
  ldd $BIN | grep -q "libcudart.so.* => $CUDALIB/" || { echo "the binary does not load libcudart from $CUDALIB: not starting"; exit 1; }
fi
if [ -z "${DEV:-}" ]; then
  [ -s $MANIFEST ] || { echo "no manifest $MANIFEST: not starting"; exit 1; }
  [ "$(grep -c . $MANIFEST)" = 1 ] && grep -q -E "  $BIN\$" $MANIFEST || { echo "the manifest does not name exactly $BIN: not starting"; exit 1; }
  sha256sum -c --quiet $MANIFEST || { echo "the binary differs from the manifest: not starting"; exit 1; }
  grep -q -x -F "$(cat $MANIFEST)" $COMPILE/binaries-sha256.txt 2> /dev/null || { echo "build.sh's record $COMPILE/binaries-sha256.txt does not hold the manifest's line: not starting"; exit 1; }
  grep -q "build ended" $COMPILE/console.txt 2> /dev/null && ! grep -q "STOP:" $COMPILE/console.txt || { echo "build.sh's console $COMPILE/console.txt does not end cleanly: not starting"; exit 1; }
  HEAD=$(git -C $W rev-parse HEAD)
  strings $BIN | grep -q -x $HEAD || { echo "the binary does not carry the checkout's HEAD $HEAD: not starting"; exit 1; }
  git -C $W fetch -q origin main || { echo "git fetch origin main failed: not starting"; exit 1; }
  git -C $W rev-list --first-parent origin/main | grep -q -x $HEAD || { echo "HEAD $HEAD is not a commit of main's first-parent history: not starting"; exit 1; }
  [ -z "$(git -C $W status --porcelain --untracked-files=no -- . ':!results')" ] || { echo "the checkout has local changes outside results/: not starting"; exit 1; }
  [ "$(git -C $W ls-tree HEAD external/fkl | awk '{print $3}')" = $FKL ] && [ "$(git -C $W/external/fkl rev-parse HEAD)" = $FKL ] \
    || { echo "external/fkl is not at $FKL (gitlink and checkout): not starting"; exit 1; }
  [ "$(readlink -f "$0")" = "$(readlink -f $W/$SELF)" ] || { echo "this script is not $W/$SELF: not starting"; exit 1; }
  git -C $W diff --quiet HEAD -- $SELF cross-library && [ -z "$(git -C $W status --porcelain -- cross-library $SELF)" ] \
    || { echo "$SELF or cross-library/ is not the version committed at HEAD: not starting"; exit 1; }
else
  HEAD="$(git -C $W rev-parse HEAD) (DEV: the branch's worktree, its local changes: $(git -C $W status --porcelain -- cross-library $SELF | wc -l) files)"
fi
[ -f $W/cross-library/e21_host_split.cu ] || { echo "no cross-library/e21_host_split.cu: not starting"; exit 1; }
source $SCRIPTS/quiet_check.sh || { echo "$SCRIPTS/quiet_check.sh does not load: not starting"; exit 1; }
source $SCRIPTS/os_kernel_lines.sh || { echo "$SCRIPTS/os_kernel_lines.sh does not load: not starting"; exit 1; }
LOADLOGGER=$SCRIPTS/load_logger.py; [ -f $LOADLOGGER ] || { echo "no $LOADLOGGER: not starting"; exit 1; }
# foreign_gpu: a process outside /usr with a context on the RTX 4090 (a program of this machine's work, not the desktop session)
foreign_gpu() { $NVSMI -i 1 --query-compute-apps=pid,process_name --format=csv,noheader | grep -v -E ', /usr/'; }
busy=$(busy_processes)
if [ -n "$busy" ]; then echo "a measurement, a build or a compile job is running: not starting"; echo "$busy" | cut -c1-200; exit 1; fi
gpuapps=$(foreign_gpu)
[ -n "$gpuapps" ] && { echo "a program uses the RTX 4090: not starting"; echo "$gpuapps"; exit 1; }
for d in $OUT $ARCH $S; do [ -e $d ] && { echo "$d exists: not starting (nothing is overwritten)"; exit 1; }; done
[ -n "${GUARD_ONLY:-}" ] && { echo "guard ok at $(date +%H:%M:%S): $BIN $(sha256sum < $BIN | cut -c1-16)..., HEAD $HEAD; nothing else is running; load $(cut -d' ' -f1-3 /proc/loadavg)"; exit 0; }
mkdir -p $OUT $ARCH $S/frame $CACHES $EXPORT
export TMPDIR=$S/tmp; mkdir -p $TMPDIR
exec > >(tee -a $OUT/window-console.txt 9>&-) 2>&1
cp "$0" $OUT/window-script.sh
echo "# $(date -Iseconds) GPU window $NAME starts (IDLE_LOAD=$IDLE_LOAD IDLE_MAX=$IDLE_MAX); $BIN sha256 $(sha256sum < $BIN | cut -c1-64); HEAD $HEAD; FKL $FKL; runs: $RUNS; load before: $(cut -d' ' -f1-3 /proc/loadavg); no compile job, transfer or measurement running (checked); the desktop session runs"
# the frame (CPU only: the binary's write mode makes no CUDA call)
env -i HOME=$HOME PATH=/usr/bin:/bin LD_LIBRARY_PATH=$CUDALIB CUDA_VISIBLE_DEVICES= E21_WRITE_FRAME=$FRAME $BIN > $S/frame/write.txt 2>&1 \
  && [ "$(sha256sum < $FRAME | cut -c1-64)" = $FRAME_SHA ] || { echo "# $(date -Iseconds) the frame was not written, or its sha256 is not $FRAME_SHA: STOPPED"; exit 1; }
echo "# frame $FRAME: $(stat -c %s $FRAME) bytes, sha256 $FRAME_SHA (checked)"
[ -z "${DEV:-}" ] && os_kernel_lines | tee -a $LOG
{ date -Iseconds; cat /proc/loadavg; ps -eo pid,pcpu,psr,comm,args --sort=-pcpu | head -16 | cut -c1-150
  echo "compute contexts on the RTX 4090: $($NVSMI -i 1 --query-compute-apps=pid,process_name --format=csv,noheader | tr '\n' ';')"
  echo "$W $(git -C $W rev-parse HEAD)"; git -C $W status --porcelain --untracked-files=no
  echo "$BIN: $(sha256sum < $BIN | cut -c1-64); commits $(strings $BIN | grep -E '^[0-9a-f]{40}(-dirty)?$|^unknown$' | sort -u | tr '\n' ' ')"
  echo "libraries:"; ldd $BIN | grep -E 'cudart'
  for f in $X/e21_host_split.cu $0; do echo "$(sha256sum < $f | cut -c1-64)  $f"; done; } > $OUT/environment-before.txt 2>&1
$NVSMI -i 1 > $OUT/nvidia-smi-before.txt 2>&1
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
  echo "# $(date -Iseconds) GPU window $NAME $1"
  [ -z "${DEV:-}" ] && echo "# $(date -Iseconds) GPU window $NAME $1" >> $LOG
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
# the directory of this window's nsys: its agent's executable is under it (own_pids)
AGENT_DIR=$(dirname $(dirname $NSYS))
# own_pids <pid file>: the PIDs of this process, one per line (for others): the first field of every line of <pid file> (the process's root,
# which writes its PID there before its exec, and the processes found before); every process now whose parent is one of them, down the tree;
# and the agent of this process's nsys, which nsys starts outside the tree (comm nsys, its executable under $AGENT_DIR/, the arguments
# --start-agent and --session-name profile-<P>, with P a PID of this process). Each process found is appended to <pid file> with its ps line.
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
# others <pid file>: what runs that is not this process's own, whatever its name: busy processes (busy_processes) and programs on the RTX 4090
# (foreign_gpu). Own = a PID of the process's tree (own_pids), or, for a busy process, a parent PID of it, or the session of a process of
# the tree: every process starts in a new session (setsid, below), and its descendants stay in it (Inductor's compile workers, Triton's and
# XLA's ptxas, g++). The busy processes and their sessions come from ONE ps snapshot, taken before the tree is looked up, so a compiler that
# starts and exits between two readings cannot be counted as foreign (the development run d1 of 2026-12-04 stopped on such a cc1plus whose g++
# parent had exited too). A GPU entry without a name ("[No data]") is foreign unless its PID is the process's.
others() {
  local g b own snap sids pid ppid rest s
  g=$(foreign_gpu)
  snap=$(command ps -eo pid=,ppid=,sid=,comm=,args=)
  b=$(ps() { echo "$snap" | awk '{ $3 = ""; print }'; }; busy_processes)
  own=" $(own_pids $1 | tr '\n' ' ') "
  sids=" $(echo "$snap" | awk -v f="$1" 'BEGIN { while ((getline l < f) > 0) { split(l, a, " "); if (a[2] == "root:" || a[2] == "descendant:") t[a[1]] = 1 }; close(f) }
                                           ($1 in t) { print $3 }' | sort -u | tr '\n' ' ') "
  g=$(echo "$g" | awk -F', ' -v own="$own" 'NF && index(own, " " $1 " ") == 0')
  b=$(echo "$b" | while read -r pid ppid rest; do
        [ -n "$pid" ] || continue
        case "$own" in *" $pid "*|*" $ppid "*) continue;; esac
        s=$(echo "$snap" | awk -v p=$pid '$1 == p { print $3; exit }')
        case "$sids" in *" $s "*) continue;; esac
        echo "$pid $ppid $rest"
      done)
  [ -n "$b$g" ] && echo "busy: $(echo $b | cut -c1-200); GPU: $g"
}
# monitor <file> <pid file>: every 2 s during a process (core $LOGGER_CORE, nice 19), appends what others reports; its first readings also write
# session.txt: the root's PID, process group and session (the session must be the root's PID: setsid did not fork)
monitor() {
  local o r d=$(dirname $2)
  while :; do
    o=$(others $2); [ -n "$o" ] && echo "$(date -Iseconds) $o" >> $1
    if [ ! -s $d/session.txt ]; then r=$(awk 'NR == 1 { print $1 }' $2); [ -n "$r" ] && ps -o pid=,pgid=,sid=,comm= -p $r > $d/session.txt 2> /dev/null; fi
    sleep 2
  done
}
# still_quiet <dir>: after a process, the monitor saw nothing and nothing other runs now; it first waits (up to 60 s) for its nsys to exit
still_quiet() {
  local dir=$1 k o
  for k in $(seq 12); do pgrep -f -- "$ARCH/" > /dev/null || break; sleep 5; done
  o=$(others $dir/run-pids.txt)
  [ -z "$o" ] && [ ! -s $dir/monitor.txt ] && return 0
  echo "# $(date -Iseconds) $dir: another job ran during or after the process (now: ${o:-nothing}; during: $(head -3 $dir/monitor.txt 2> /dev/null | tr '\n' ';')): this run is affected"
  return 1
}
# proc <run> <program>: one process of a run, with fresh caches, its monitor and its checks of completion
proc() {
  local run=$1 prog=$2 dir=$OUT/$1/$2 c=$CACHES/$1/$2 start=$(date +%s) prefix="" cmd done
  mkdir -p $dir $c/tmp $c/cuda $c/xdg
  local envs=(HOME=$HOME PATH=/usr/bin:/bin LANG=C.UTF-8 TMPDIR=$c/tmp CUDA_CACHE_PATH=$c/cuda XDG_CACHE_HOME=$c/xdg E21_FRAME=$FRAME E21_FRAME_SHA256=$FRAME_SHA $GENV)
  case $prog in
    split) envs+=(LD_LIBRARY_PATH=$CUDALIB); cmd="$BIN"; done="E21-DIAG host split: checks passed, timing done";;
  esac
  case $run in nsys-*) mkdir -p $ARCH/$run; prefix="$NSYS profile --trace=cuda,nvtx --cuda-graph-trace=node --sample=none --cpuctxsw=none --force-overwrite=false -o $ARCH/$run/$prog";; esac
  echo "load before: $(cut -d' ' -f1-3 /proc/loadavg); start $(date -Iseconds)" > $dir/load.txt
  : > $dir/monitor.txt; : > $dir/run-pids.txt
  env ARCH="$ARCH" NVSMI="$NVSMI" AGENT_DIR="$AGENT_DIR" taskset -c $LOGGER_CORE nice -n 19 \
    bash -c "$(declare -f others own_pids busy_processes foreign_gpu monitor); monitor $dir/monitor.txt $dir/run-pids.txt" 9>&- &
  MONITOR_PID=$!
  # the process's root (this subshell, which becomes setsid, env, then timeout, by exec: a new session whose id is the root's PID; the subshell
  # is no process-group leader, so setsid does not fork) writes its PID first
  ( cd $dir && echo "$BASHPID root: timeout $TIMEOUT taskset -c $CORES $prefix $cmd" >> $dir/run-pids.txt \
    && exec setsid env -i "${envs[@]}" timeout $TIMEOUT taskset -c $CORES $prefix $cmd > stdout.txt 2> stderr.txt 9>&- ); echo $? > $dir/exit_code.txt
  kill $MONITOR_PID 2> /dev/null; wait $MONITOR_PID 2> /dev/null; MONITOR_PID=""
  echo "load after: $(cut -d' ' -f1-3 /proc/loadavg); end $(date -Iseconds)" >> $dir/load.txt
  $NVSMI -i 1 --query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv > $dir/gpu-at-end.csv
  local rc=$(cat $dir/exit_code.txt) csvs incomplete nan checksbad
  csvs=$(ls $dir/*.csv 2> /dev/null | grep -v gpu-at-end | wc -l)
  incomplete=$(grep -l '^# INCOMPLETE' $dir/e21_*.csv 2> /dev/null | wc -l)
  nan=$(grep -l -i -E '(^|,)[+-]?nan(,|$)' $dir/e21_split_*.csv 2> /dev/null | wc -l)
  checksbad=$(python3 -I -B -c 'import csv, sys
r = list(csv.DictReader(l for l in open(sys.argv[1]) if not l.startswith("#")))
sys.exit(0 if r and ("ok" not in r[0] or all(x["ok"] == "yes" for x in r)) else 1)' $dir/e21_${prog}_checks.csv 2> /dev/null; echo $?)
  echo "# $(date -Iseconds) $run/$prog exit $rc after $(( $(date +%s) - start )) s; csv $csvs; INCOMPLETE in: $incomplete; nan in: $nan; checks: $([ $checksbad = 0 ] && echo ok || echo FAILED); final line: $(grep -c -x -F "$done" $dir/stdout.txt); monitor lines: $(grep -c . $dir/monitor.txt); processes: $(grep -c . $dir/run-pids.txt)"
  if [ "$rc" != 0 ] || [ "$incomplete" != 0 ] || [ "$nan" != 0 ] || [ "$checksbad" != 0 ] || ! grep -q -x -F "$done" $dir/stdout.txt; then
    tail -5 $dir/stderr.txt | cut -c1-300
    finish "STOPPED after $run/$prog (exit $rc)"; exit 1
  fi
  still_quiet $dir || { finish "STOPPED after $run/$prog (another job appeared during it; $run is affected)"; exit 1; }
}
# step <run>: wait_idle, then the four processes in their order; the helpers must be alive
step() {
  helpers_alive || { finish "STOPPED before $1 (the sampler or the logger died)"; exit 1; }
  wait_idle $1 || { finish "STOPPED before $1 (not idle)"; exit 1; }
  echo "# $(date -Iseconds) $1 starts${IDLE_NOTE:+ ($IDLE_NOTE)}"; IDLE_NOTE=""
  proc $1 split
}
for r in $RUNS; do step $r; done
helpers_alive || { finish "STOPPED after the last run (the sampler or the logger died during the window)"; exit 1; }
finish "ended (GPU steps)"
# CPU only, after the GPU steps (nice 19, build cores): the SQLite export of every nsys report, into the scratch folder (not committed)
echo "# $(date -Iseconds) nsys exports start (CPU only)"
for f in $ARCH/*/*.nsys-rep; do
  r=$(basename $(dirname $f)); p=$(basename $f .nsys-rep); mkdir -p $EXPORT/$r
  taskset -c $AFTER_CORES nice -n 19 $NSYS export --type sqlite --output $EXPORT/$r/$p.sqlite $f > $EXPORT/$r/$p-export.log 2>&1 \
    || { echo "# $(date -Iseconds) nsys export of $f FAILED"; exit 1; }
  echo "# $(date -Iseconds) exported $r/$p ($(du -m $f | cut -f1) MiB report, $(du -m $EXPORT/$r/$p.sqlite | cut -f1) MiB SQLite)"
done
echo "$NAME window and exports end $(date -Iseconds)"
