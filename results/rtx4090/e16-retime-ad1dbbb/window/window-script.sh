#!/bin/bash
# GPU window "attn-official" on the RTX 4090 (quiet; about 40-45 minutes with the idle waits; the desktop session keeps running): the official
# E16 re-time after FKL #448 (merged as ad1dbbb) and the pin move fkl-benchmarks #107 (merged as c2554338), A against B alternating in one
# window, both from main. Task ATTN-OFFICIAL (the coordinator, 2026-12-14). The record goes to results/rtx4090/e16-retime-ad1dbbb/.
#   A = scratch/attn-official/build-A/bin/e16_attention_cu: fkl-benchmarks main 1eba1bd, FKL 94fd215 (the pin before the move);
#   B = scratch/attn-official/build-B/bin/e16_attention_cu: fkl-benchmarks main c2554338, FKL ad1dbbb (the merge of #448).
# Fresh builds from clean worktrees of the two main commits (scratch/attn-official/build_check.sh). The Python baselines:
# pytorch-attention/e16_baselines.py and scripts/triton_env.sh of the 1eba1bd worktree (equal to RT-2's and to f27c605's), with venv-torch.
# The sha256 of the four files are in window-files.sha256 next to this script, whose own sha256 is MANIFEST_SHA256 below.
# This script is ATTN-PRETIME's (scratch/attn-pretime/window.sh, 5d159a77) with only the sides, the folder and the window's name changed.
# The protocol is RT-2's (results/rtx4090/e16-retime-304492a/window-script.sh): three rounds r = 0, 1, 2 (E16_ROTATE = r for the FKL program,
# --rotate r for the Python baselines), each run in its own folder, 12 runs:
#   round 0: FKL A, FKL B, Python A, Python B; round 1: the reverse order (Python B, Python A, FKL B, FKL A); round 2: as round 0.
#   Folders: {A,B}/e16-attention/run<r+1> (e16_attention.csv) and {A,B}/e16-baselines/run<r+1> (e16_baselines.csv). The Python baselines run
#   once per side and round; both sides run the same script.
# Every run reads the same input bytes, the 10 files of e16-work/inputs (E16_INPUT_DIR, --input-dir), checked against window D's record
# (results/rtx4090/cleanup-window-d/inputs-sha256.txt). e16_query_tile_cu is not run. No nsys, no ncu, no dump.
# Before EVERY run, wait_idle: no measurement, build or compile job, a 1-minute load below IDLE_LOAD and no other program on the RTX 4090, up
# to IDLE_MAX seconds; if the machine is not idle by then, the window stops there. DURING every run, a monitor (core 12, every 2 s) records any
# build, compile job, measurement or other program on the RTX 4090 that is not this run's own; AFTER every run, still_quiet: the monitor saw
# nothing and nothing such runs now. Otherwise the window stops there and says so, and that run is the affected one (fkl-reduce has priority on
# this machine). Own processes by PID (the STENCIL-PRETIME window's method): a run's root writes its PID before its exec, the monitor adds the
# processes below it (run-pids.txt of every run). The Python runs start short-lived children (ptxas of TorchInductor and Triton), so the run's
# PIDs are looked up before and after the reading, and a process whose parent is the run's is the run's too (see others).
# Every run is pinned to cores 0-3,16-19, with RT-2's timeouts (1800 s for the FKL program, 3600 s for Python). TMPDIR is on disk
# (scratch/attn-official/tmp) and empty at the start, as RT-2's was (TorchInductor's cache; the RAM disk /tmp is not used).
# The window stops at the first failed run: exit 0, a complete CSV (no "# INCOMPLETE", no nan) with RT-2's rows: FKL 152 data rows, all timed;
# Python 180 data rows, 176 timed (the 4 others are `math` at S = 8192, which the script skips) and the 7 "# probe ...: ok" lines. SAMPLER (the
# clock log): nvidia-smi every 100 ms through the whole window (gpu_clocks.csv, RT-2's fields, for scripts/e16_join_clock.py), on core 14;
# gpu-at-end.csv after every run. RTX 4090 = nvidia-smi index 1. An interrupt (INT, TERM, HUP) or a helper that dies stops the window.
# Nothing is overwritten.
# Guards before anything starts:
#   - the lock scratch/gpu-window.lock; this script is $S/window.sh, at nice 0; no blocked program (scratch/blocked_programs.sh);
#   - no E16_*, TORCH*, PYTORCH*, TRITON_* or PYTHON* variable set in the calling shell;
#   - the manifest is the prepared one (MANIFEST_SHA256), names exactly the four files, and every file matches it;
#   - A carries 1eba1bd and FKL 94fd215, B c2554338 and FKL ad1dbbb, and neither a -dirty or unknown commit; both load cudart of cuda-13.4.3;
#   - the two worktrees are clean at those commits with those FKLs, and the Python script, triton_env.sh and the two summary scripts are f27c605's;
#   - the Python environment is RT-2's: Python 3.12.13, torch 2.14.1+cu130 (CUDA 13.0, cuDNN 92400), triton 3.8.0, flash-attn 2.8.3.post2;
#   - the 10 input files match window D's record and the folder holds nothing else;
#   - the output folder is new and TMPDIR empty; no measurement, build or compile job runs and no other program uses the RTX 4090.
# GUARD_ONLY=1 runs the guards only. MOCK=<scratch/attn-official/mock/*.def>: a test of this script without the GPU (a copy of it, never this
# file; stubs under scratch/attn-official/mock/, build cores; the git, library, environment and input guards are skipped; CUDA_VISIBLE_DEVICES
# is empty). Output: scratch/attn-official/window/.
readonly T=/home/oscar/tfkl-bench MROOT=/home/oscar/tfkl-bench/scratch/attn-official/mock
S=$T/scratch/attn-official
WA=$S/main-1eba1bd; WB=$S/main-c255433
BINA=$S/build-A/bin/e16_attention_cu; BINB=$S/build-B/bin/e16_attention_cu
CA=1eba1bde82bd09669b758a7c6105b98951231c79; FA=94fd215ea83d1c598b0b0a05d1c68db3f27aa55a
CB=c2554338d52d702ac9f3dbf63e377d0d024e8cfd; FB=ad1dbbb481e5964d91ae60105d815eaeec0a3db3
PYC=f27c6051c6d2a94e9f7f6e32307abcc1b3c43ec1
PY=$T/venv-torch/bin/python; PY16=$WA/pytorch-attention/e16_baselines.py; TRITON_ENV=$WA/scripts/triton_env.sh
PYENV_WANT="Python 3.12.13; torch 2.14.1+cu130 cuda 13.0 cudnn 92400 triton 3.8.0 flash-attn 2.8.3.post2"
INPUTS=$T/e16-work/inputs; INPUTS_SHA=$WA/results/rtx4090/cleanup-window-d/inputs-sha256.txt
INPUTS_SHA_SHA256=5158c8f812d79eaeb2110832e0d3698a9181b2e1641cf55caee4fae0d012d8de
CUDALIB=$T/toolchains/cuda-13.4.3/lib64
OUT=$S/window; MANIFEST=$S/window-files.sha256; MANIFEST_SHA256=89c70273130d0c27384f3c713d3dc070a1abc15b829ea4680d1129edeb18579f
LOG=$T/fkl-benchmarks/results/rtx4090/e0-run.log
NVSMI=/usr/bin/nvidia-smi; SCRIPTS=$WA/scripts
CORES=0-3,16-19; SAMPLER_CORE=14; LOGGER_CORE=12
declare -A TIMEOUT=([attention]=1800 [baselines]=3600) ROWS=([attention]="152 152" [baselines]="180 176")
IDLE_LOAD=${IDLE_LOAD:-0.5}; IDLE_MAX=${IDLE_MAX:-300}
GENV="CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1"
MOCK_MODE=""
if [ -n "${MOCK:-}" ]; then
  [ "$(readlink -f "$0")" = "$S/window.sh" ] && { echo "MOCK is set, but this is the window's own script $S/window.sh: not starting"; exit 1; }
  { [ "$(dirname "$(readlink -f "$MOCK")")" = $MROOT ] && [[ $MOCK == *.def ]] && [ -f "$MOCK" ]; } \
    || { echo "MOCK=$MOCK is not a definition file of $MROOT (mock/<name>.def): not starting"; exit 1; }
  # shellcheck disable=SC1090
  source "$MOCK" || { echo "the mock definition $MOCK does not load: not starting"; exit 1; }
  for p in "$BINA" "$BINB" "$MANIFEST" "$OUT" "$NVSMI" "$LOG" "$S" "$SCRIPTS" "$PY" "$PY16" "$TRITON_ENV" "$INPUTS"; do
    case $p in /*) ;; *) echo "MOCK: $p is not an absolute path: not starting"; exit 1;; esac
    case $(readlink -m "$p") in $MROOT/*) ;; *) echo "MOCK: $p is not under $MROOT: not starting"; exit 1;; esac
  done
  for p in "$NVSMI" "$PY" "$BINA" "$BINB"; do
    case $(readlink -f "$p") in $MROOT/bin/*) [ -x "$p" ] || { echo "MOCK: $p is not executable: not starting"; exit 1; };;
      *) echo "MOCK: $p is not a tool of $MROOT/bin: not starting"; exit 1;; esac
  done
  GENV="CUDA_VISIBLE_DEVICES="; export CUDA_VISIBLE_DEVICES=
  MOCK_MODE=1
  echo "MOCK RUN ($MOCK): stubs only, no GPU; runs on cores $CORES"
else
  [ "$(readlink -f "$0")" = "$S/window.sh" ] || { echo "this script is not $S/window.sh: not starting"; exit 1; }
  [ "$(nice)" = 0 ] || { echo "this script runs at nice $(nice), not 0: not starting"; exit 1; }
  vars=$(compgen -e | grep -E '^(E16_|TORCH|PYTORCH|TRITON_|PYTHON)' | tr '\n' ' ')
  [ -z "$vars" ] || { echo "variables set in this shell: $vars: not starting"; exit 1; }
  source $T/toolchains/env-cuda13.4.sh || { echo "env-cuda13.4.sh does not load: not starting"; exit 1; }
fi
exec 9> $T/scratch/gpu-window.lock
flock -n 9 || { echo "another GPU window or mock test holds $T/scratch/gpu-window.lock: not starting"; exit 1; }
source $T/scratch/blocked_programs.sh   # no frozen or blocked program runs: refuses before anything starts
refuse_blocked_binaries $BINA $BINB || exit 1
# the manifest is the prepared one, names exactly the four files, and every file matches it
[ -s $MANIFEST ] || { echo "no manifest $MANIFEST: not starting"; exit 1; }
echo "$MANIFEST_SHA256  $MANIFEST" | sha256sum -c --quiet > /dev/null 2>&1 || { echo "the manifest $MANIFEST is not the prepared one: not starting"; exit 1; }
[ "$(grep -c . $MANIFEST)" = 4 ] || { echo "the manifest does not name 4 files: not starting"; exit 1; }
for f in $BINA $BINB $PY16 $TRITON_ENV; do grep -q -E "  $f\$" $MANIFEST || { echo "the manifest does not name $f: not starting"; exit 1; }; done
sha256sum -c --quiet $MANIFEST || { echo "a file differs from the manifest: not starting"; exit 1; }
# the commits the binaries carry
for x in "$BINA $CA $FA" "$BINB $CB $FB"; do
  set -- $x
  strings $1 | grep -q -x $2 && strings $1 | grep -q -x $3 || { echo "$1 does not carry $2 and FKL $3: not starting"; exit 1; }
  strings $1 | grep -q -E '^[0-9a-f]{40}-dirty$|^unknown$' && { echo "$1 carries a -dirty or unknown commit: not starting"; exit 1; }
done
export TMPDIR=$S/tmp; mkdir -p $TMPDIR
[ -z "$(ls -A $TMPDIR)" ] || { echo "TMPDIR $TMPDIR is not empty: not starting"; exit 1; }
pyenv() { CUDA_VISIBLE_DEVICES= $PY -c 'import platform, importlib.metadata as m, torch, triton
print("Python", platform.python_version() + "; torch", torch.__version__, "cuda", torch.version.cuda, "cudnn", torch.backends.cudnn.version(), "triton", triton.__version__, "flash-attn", m.version("flash-attn"))' 2>&1; }
if [ -z "$MOCK_MODE" ]; then
  for x in "$WA $CA $FA" "$WB $CB $FB"; do
    set -- $x
    [ "$(git -C $1 rev-parse HEAD)" = $2 ] && [ "$(git -C $1/external/fkl rev-parse HEAD)" = $3 ] && [ "$(git -C $1 ls-tree HEAD external/fkl | awk '{print $3}')" = $3 ] \
      && [ -z "$(git -C $1 status --porcelain --untracked-files=no)" ] || { echo "$1 is not a clean $2 with FKL $3: not starting"; exit 1; }
  done
  git -C $WA diff --quiet $PYC HEAD -- pytorch-attention/e16_baselines.py scripts/triton_env.sh scripts/e16_join_clock.py scripts/e16_summary.py \
    || { echo "the Python script, triton_env.sh or a summary script differs from f27c605's: not starting"; exit 1; }
  for b in $BINA $BINB; do
    ldd $b | grep -q "libcudart.so.* => $CUDALIB/" || { echo "$b does not load libcudart from $CUDALIB: not starting"; exit 1; }
  done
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
[ -n "${GUARD_ONLY:-}" ] && { echo "guard ok at $(date +%H:%M:%S): 4 files match the manifest $MANIFEST_SHA256; A $CA FKL $FA, B $CB FKL $FB; ${got:-mock}; nothing else is running; load $(cut -d' ' -f1-3 /proc/loadavg)"; exit 0; }
mkdir -p $OUT
exec > >(tee -a $OUT/window-console.txt 9>&-) 2>&1
cp "$0" $OUT/window-script.sh
echo "# $(date -Iseconds) GPU window attn-official starts (IDLE_LOAD=$IDLE_LOAD IDLE_MAX=$IDLE_MAX); script sha256 $(sha256sum < "$0" | cut -c1-64); manifest $MANIFEST_SHA256; load before: $(cut -d' ' -f1-3 /proc/loadavg); no compile job, transfer or measurement running (checked); the desktop session runs" | tee -a $LOG
os_kernel_lines | tee -a $LOG
{ date -Iseconds; cat /proc/loadavg; ps -eo pid,pcpu,psr,comm,args --sort=-pcpu | head -16 | cut -c1-150
  echo "compute contexts on the RTX 4090: $($NVSMI -i 1 --query-compute-apps=pid,process_name --format=csv,noheader | tr '\n' ';')"
  echo "manifest:"; sha256sum -c $MANIFEST
  if [ -z "$MOCK_MODE" ]; then
    for r in $WA $WA/external/fkl $WB $WB/external/fkl; do echo "$r $(git -C $r rev-parse HEAD)"; git -C $r status --porcelain --untracked-files=no; done
    echo "inputs ($INPUTS):"; ( cd $INPUTS && sha256sum -c $INPUTS_SHA )
    for b in $BINA $BINB; do echo "$b: commits $(strings $b | grep -E '^[0-9a-f]{40}(-dirty)?$|^unknown$' | sort -u | tr '\n' ' ')"; ldd $b | grep -E 'cudart|cublas|cudnn'; done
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
  echo "# $(date -Iseconds) GPU window attn-official $1" | tee -a $LOG
  echo "attn-official window end $(date -Iseconds)"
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
# own_pids <pid file>: the PIDs of this run, one per line: the first field of every line of <pid file> (the run's root, which writes its PID
# there before its exec, and the processes found before) and every process now whose parent is one of them, down the tree. Each process found
# is appended to <pid file> with its ps line, so the file is the record of the run's processes (those that a reading saw).
own_pids() {
  ps -eo pid=,ppid=,comm=,args= | awk -v f="$1" '
    BEGIN { while ((getline l < f) > 0) { split(l, a, " "); if (a[1] ~ /^[0-9]+$/) own[a[1]] = 1 }; close(f) }
    { n++; pid[n] = $1; ppid[n] = $2; line[n] = $0 }
    END {
      do {
        c = 0
        for (i = 1; i <= n; i++) {
          if (pid[i] in own) continue
          if (ppid[i] in own) { own[pid[i]] = 1; l = line[i]; sub(/^ +/, "", l); print pid[i], "descendant:", substr(l, 1, 300) >> f; c = 1 }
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
# run <run folder> <attention|baselines> <command...>: one pinned run in its own folder, with RT-2's environment (the Python runs with
# scripts/triton_env.sh, the FKL runs without it) and the CUDA debugging variables unset
run() {
  local name=$1 prog=$2; shift 2
  local dir=$OUT/$name csvf=e16_$prog.csv; mkdir -p $dir; local start=$(date +%s)
  echo "load before: $(cut -d' ' -f1-3 /proc/loadavg); start $(date -Iseconds)${IDLE_NOTE:+; $IDLE_NOTE}; $*" > $dir/load.txt
  echo "# $(date -Iseconds) $name $*${IDLE_NOTE:+ ($IDLE_NOTE)}"
  IDLE_NOTE=""
  : > $dir/monitor.txt; : > $dir/run-pids.txt
  env NVSMI="$NVSMI" taskset -c $LOGGER_CORE nice -n 19 \
    bash -c "$(declare -f others own_pids busy_processes foreign_gpu monitor); monitor $dir/monitor.txt $dir/run-pids.txt" 9>&- &
  MONITOR_PID=$!
  # the run's root (this subshell, which becomes env, then timeout, by exec) writes its PID first: own_pids finds the run's processes from it
  ( cd $dir || exit 1
    if [ $prog = baselines ]; then source $TRITON_ENV > /dev/null 2>&1 || exit 1; fi
    echo "$BASHPID root: timeout ${TIMEOUT[$prog]} taskset -c $CORES $*" >> run-pids.txt \
    && exec env -u CUDA_LAUNCH_BLOCKING -u LD_PRELOAD $GENV TMPDIR=$TMPDIR timeout ${TIMEOUT[$prog]} taskset -c $CORES "$@" > stdout.txt 2> stderr.txt 9>&- ); echo $? > $dir/exit_code.txt
  kill $MONITOR_PID 2> /dev/null; wait $MONITOR_PID 2> /dev/null; MONITOR_PID=""
  echo "load after: $(cut -d' ' -f1-3 /proc/loadavg); end $(date -Iseconds)" >> $dir/load.txt
  $NVSMI -i 1 --query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv > $dir/gpu-at-end.csv
  echo "# $(date -Iseconds) $name exit $(cat $dir/exit_code.txt) after $(( $(date +%s) - start )) s; $csvf rows, timed: $(rows_of $dir/$csvf); INCOMPLETE in: $(grep -l '^# INCOMPLETE' $dir/e16_*.csv 2>/dev/null | wc -l); nan in: $(grep -l -i -E '(^|,)[+-]?nan(,|$)' $dir/e16_*.csv 2>/dev/null | wc -l); stderr $(stat -c %s $dir/stderr.txt) B; monitor lines: $(grep -c . $dir/monitor.txt); run processes: $(grep -c . $dir/run-pids.txt)"
}
csv_ok() {   # csv_ok <file>: present, not empty, complete, no nan field
  [ -s $1 ] && ! grep -q '^# INCOMPLETE' $1 && ! grep -q -i -E '(^|,)[+-]?nan(,|$)' $1
}
# stop_at_failure <run folder> <attention|baselines>: a failed run ends the window here
stop_at_failure() {
  local dir=$OUT/$1 prog=$2 rc ok=1 f=$OUT/$1/e16_$2.csv
  rc=$(cat $dir/exit_code.txt 2>/dev/null)
  [ "$rc" = 0 ] && csv_ok $f && [ "$(rows_of $f)" = "${ROWS[$prog]}" ] || ok=0
  if [ $prog = baselines ]; then [ "$(grep -c -E '^# probe [a-z_]+: ok$' $f 2>/dev/null)" = 7 ] && ! grep -E '^# probe ' $f | grep -q -v ': ok$' || ok=0; fi
  [ $ok = 1 ] && return 0
  finish "STOPPED after $1 (exit ${rc:-missing})"
  exit 1
}
# one_run <run folder> <attention|baselines> <command...>: the helpers alive, wait_idle, the run, the failure check, still_quiet
one_run() {
  local name=$1 prog=$2
  helpers_alive || { finish "STOPPED before $name (the sampler or the logger died)"; exit 1; }
  wait_idle $name || { finish "STOPPED before $name (not idle)"; exit 1; }
  run "$@"
  stop_at_failure $name $prog
  still_quiet $name || { finish "STOPPED after $name (another job appeared during it; $name is affected)"; exit 1; }
}
e16_fkl() {   # e16_fkl <side> <round>
  local bin=$BINA; [ $1 = B ] && bin=$BINB
  one_run $1/e16-attention/run$(( $2 + 1 )) attention env E16_ROTATE=$2 E16_INPUT_DIR=$INPUTS $bin
}
e16_py() {    # e16_py <side> <round>
  one_run $1/e16-baselines/run$(( $2 + 1 )) baselines $PY $PY16 --out e16_baselines.csv --rotate $2 --input-dir $INPUTS
}
for r in 0 1 2; do
  echo "# $(date -Iseconds) E16 round $r (E16_ROTATE=$r, --rotate $r)"
  if [ $r = 1 ]; then e16_py B $r; e16_py A $r; e16_fkl B $r; e16_fkl A $r
  else e16_fkl A $r; e16_fkl B $r; e16_py A $r; e16_py B $r; fi
done
helpers_alive || { finish "STOPPED after the last run (the sampler or the logger died during the window)"; exit 1; }
finish "ended (GPU steps)"
