#!/bin/bash
# Window "e3-repeat-nolineinfo-ad1dbbb" (quiet, compile only, no GPU work, about 52 minutes): the E3 controlled compile repeat WITHOUT -lineinfo, at
# fkl-benchmarks main f737e52 (FKL ad1dbbb, the pin). Task E3-NOLINEINFO (the coordinator, 2026-12-20, after Oscar's question whether -lineinfo affects compile
# time and binary size). The protocol of results/rtx4090/e3-compile/repeat-pr423-9e20bd4e/window-script.sh (the source of the paper's compile-time table):
# the distinct-operations chain (variant A) at N = 1, 100, 500, 1,000, 1,500, 2,000, 3,000 and 4,000, three compiles each in a row, ascending, one warm-up
# compile at N = 1 first (own CSV). One compile at a time, pinned to core 8 (second CCD, cores 8-15 and 24-31), nvcc --threads 1, the flags of the E3 sweeps
# without -lineinfo; GNU time for the peak memory, nvcc --time for the phases, the size of the cubin. Everything else of mine (the python parent of the
# sweep, cuobjdump, the watcher) runs on cores 4-7,20-23 (first CCD), the load logger on core 5. START_DELAY seconds are waited first.
# What differs from that window script:
#   - the sweep is scripts/e3_sweep_nolineinfo.py, scripts/e3_sweep.py with two changes (diff-e3_sweep-nolineinfo.txt): the token -lineinfo removed from
#     the nvcc command and from the notes text of the CSV header; and the cubin it measures is the extracted cubin that has a .text section (without
#     -lineinfo cuobjdump -xelf extracts two sm_89 cubins, one of 1,504 B without the kernel, and os.listdir decides which comes first: on this disk the
#     one without the kernel at N = 500 and 2,000), with a stop (exit 1, which stops the window) unless exactly one has a .text section (the coordinator's
#     option 2, 2026-12-20). An untracked file in the worktree's scripts/, so that its imports resolve as the original's;
#   - the library is the pin, external/fkl at ad1dbbb, of a clean worktree of main f737e52 (scratch/e3-nolineinfo/fkl-bench-f737e52; main aa78865 plus the
#     E3-LINEINFO record folder, PR #110); FKLB_FKL_TREE is not set (the CSV header names the worktree's external/fkl);
#   - TMPDIR is on disk, scratch/e3-nolineinfo/tmp, for nvcc and the sweep (the record set none: /tmp, the RAM disk);
#   - new output and work folders: scratch/e3-nolineinfo/window and scratch/e3-nolineinfo/work (copied into the record folder afterwards);
#   - more guards before anything starts (the record's: no measurement, build or compile job; the output folder is new): the worktree is at main f737e52
#     with no change in tracked files and no untracked file but the sweep copy; the scripts the window runs equal their manifest (window-files.sha256,
#     sha256 MANIFEST_SHA256); external/fkl is at ad1dbbb, clean; nvcc is 13.4.92 and cuobjdump the 13.4.3 one; CUDA_VISIBLE_DEVICES is 1; no other program
#     uses the RTX 4090; the work folder is new and TMPDIR an empty folder; free and available memory are both at least 16,384 MiB (free -m);
#   - a WATCHER during the warm-up and the sweep, every 5 s (as in ../repeat-304492a/window-script.sh, but it tells its own processes by an environment
#     tag, E3_WINDOW_TAG, instead of the process tree): a build or compile job that is not one of the window's own processes, or a program on the
#     RTX 4090, stops the sweep at once; the window ends there and says what appeared and which compile was running (that compile and the ones after it
#     are to be redone; fkl-reduce has priority on this machine);
#   - machine-state.log: load and free -m before and after the warm-up and the sweep;
#   - after the sweep (not timed): sections/ (nolineinfo_sections.py) with the sections of the last cubin of every N: the cuobjdump listing of the fat
#     binary entries, every cubin section (own ELF parse and readelf -S -W), the embedded PTX and the .nv_fatbin size; the program files are not run.
#   - scratch/e3-nolineinfo holds a .trackerignore file, so that the desktop indexer (localsearch, which indexes $HOME recursively) skips TMPDIR and the
#     work folder, as it skipped the record's (/tmp, and build/ inside the git checkout); in E3-LINEINFO it indexed scratch/ (../lineinfo-ad1dbbb);
#   - NICE (default 0, as the record: the sweep and nvcc at the default priority).
# GUARD_ONLY=1 runs the guards only. No GPU program runs in this window, and no program is executed: the sweep only compiles.
# E3_* variables: only for testing the script on tiny inputs (E3_NS, E3_REPS, E3_OUT, E3_WORK, E3_LOG, E3_TMP, E3_XDIR); the window uses the defaults.
source /home/oscar/tfkl-bench/toolchains/env-cuda13.4.sh
T=/home/oscar/tfkl-bench; FB=$T/fkl-benchmarks; S2=$T/scratch/e3-nolineinfo; W=$S2/fkl-bench-f737e52
source $W/scripts/os_kernel_lines.sh
OUT=${E3_OUT:-$S2/window}; WORK=${E3_WORK:-$S2/work}; XDIR=${E3_XDIR:-$S2/sections-work}; LOG=${E3_LOG:-$FB/results/rtx4090/e0-run.log}; PY=$T/venv-torch/bin/python
NS=${E3_NS:-1,100,500,1000,1500,2000,3000,4000}; REPS=${E3_REPS:-3}; FKLTREE=$W/external/fkl
CORE=8; AUX=4-7,20-23; NICE=${NICE:-0}; MINMEM=16384
MAIN=f737e522d7a3fa77b316d89723995eb04c2406b9; FKLC=ad1dbbb481e5964d91ae60105d815eaeec0a3db3
MANIFEST=$S2/window-files.sha256; MANIFEST_SHA256=ebc4b9c3b1e86dd78c15ffc1cb177b9899fb21635f9f7c772338954842690292
export TMPDIR=${E3_TMP:-$S2/tmp}
fail() { echo "$*: not starting"; exit 1; }
sleep ${START_DELAY:-0}
# guards
[ "$(sha256sum $MANIFEST 2>/dev/null | cut -d' ' -f1)" = "$MANIFEST_SHA256" ] || fail "the manifest $MANIFEST is not the expected one"
sha256sum -c --quiet $MANIFEST || fail "a file differs from the manifest"
[ "$(git -C $W rev-parse HEAD)" = $MAIN ] || fail "the worktree is not at main $MAIN"
[ -z "$(git -C $W status --porcelain --untracked-files=no)" ] || fail "the worktree has changes in tracked files"
[ "$(git -C $W status --porcelain --untracked-files=all)" = "?? scripts/e3_sweep_nolineinfo.py" ] || fail "the worktree has untracked files other than scripts/e3_sweep_nolineinfo.py"
[ "$(git -C $FKLTREE rev-parse HEAD)" = $FKLC ] && [ "$(git -C $W ls-tree HEAD external/fkl | awk '{print $3}')" = $FKLC ] || fail "external/fkl is not at $FKLC"
[ -z "$(git -C $FKLTREE status --porcelain --untracked-files=all)" ] || fail "external/fkl has local changes"
nvcc --version | grep -q 'V13.4.92' || fail "nvcc is not 13.4.92"
[ "$(command -v cuobjdump)" = $T/toolchains/cuda-13.4.3/bin/cuobjdump ] || fail "cuobjdump is not the CUDA 13.4.3 one"
[ "$CUDA_VISIBLE_DEVICES" = 1 ] || fail "CUDA_VISIBLE_DEVICES is not 1"
source $W/scripts/quiet_check.sh; busy=$(busy_processes)
if [ -n "$busy" ]; then echo "a measurement, a build or a compile job is running: not starting"; echo "$busy" | cut -c1-200; exit 1; fi
# foreign_gpu: a process outside /usr with a context on the RTX 4090 (a program of this machine's work, not the desktop session)
foreign_gpu() { nvidia-smi -i 1 --query-compute-apps=pid,process_name --format=csv,noheader | grep -v -E ', /usr/'; }
gpuapps=$(foreign_gpu); [ -z "$gpuapps" ] || { echo "$gpuapps"; fail "a program uses the RTX 4090"; }
read -r mfree mavail < <(free -m | awk '/^Mem:/ {print $4, $7}')
[ $mfree -ge $MINMEM ] && [ $mavail -ge $MINMEM ] || fail "memory: free $mfree MiB, available $mavail MiB (each must be >= $MINMEM)"
if [ -n "$(ls -A $OUT 2>/dev/null)" ] || [ -e $OUT ]; then echo "$OUT exists: not starting (nothing is overwritten)"; exit 1; fi
[ -e $WORK ] && fail "$WORK exists"
[ -e $XDIR ] && fail "$XDIR exists"
[ -d $TMPDIR ] && [ -z "$(ls -A $TMPDIR)" ] || fail "TMPDIR $TMPDIR is not an empty directory"
[ -f $S2/.trackerignore ] || fail "$S2/.trackerignore is missing (the desktop indexer would index TMPDIR and the work folder)"
[ -n "${GUARD_ONLY:-}" ] && { echo "guard ok at $(date +%H:%M:%S): nothing else is running; load $(cut -d' ' -f1-3 /proc/loadavg); free $mfree MiB, available $mavail MiB"; exit 0; }
mkdir -p $OUT
exec > >(tee -a $OUT/window-console.txt) 2>&1
cp "$0" $OUT/window-script.sh
echo "# $(date -Iseconds) window e3-repeat-nolineinfo-ad1dbbb starts; load before: $(cut -d' ' -f1-3 /proc/loadavg); no compile job, transfer or measurement running (checked)" | tee -a $LOG
os_kernel_lines | tee -a $LOG
{ echo "# $(date -Iseconds) before the window"; os_kernel_lines; uptime; cat /proc/loadavg; free -m | head -2
  echo "scaling governor, core $CORE: $(cat /sys/devices/system/cpu/cpu$CORE/cpufreq/scaling_governor 2>/dev/null || echo unavailable); current frequency: $(cat /sys/devices/system/cpu/cpu$CORE/cpufreq/scaling_cur_freq 2>/dev/null || echo unavailable) kHz; boost: $(cat /sys/devices/system/cpu/cpufreq/boost 2>/dev/null || echo unavailable)"
  echo "TMPDIR: $TMPDIR ($(df -h --output=fstype,avail,target $TMPDIR | tail -1)); nice level of the sweep and nvcc: $NICE"
  ps -eo pid,pcpu,psr,ni,comm,args --sort=-pcpu | head -16 | cut -c1-150
  echo "fkl-benchmarks: $W $(git -C $W rev-parse HEAD); tracked files that differ from it:"; git -C $W status --porcelain --untracked-files=no; echo "untracked: $(git -C $W status --porcelain --untracked-files=all | grep '^??' | tr '\n' ' ')"
  echo "FKL tree compiled against (the pin, external/fkl): $FKLTREE $(git -C $FKLTREE rev-parse HEAD); files that differ: $(git -C $FKLTREE status --porcelain --untracked-files=all | wc -l)"
  for d in cvGPUSpeedup FastNPP; do echo "external/$d (named in the CSV header only): $(git -C $W/external/$d rev-parse HEAD)"; done
  echo "scripts (manifest $MANIFEST):"; sha256sum -c $MANIFEST
  echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES CUDA_DEVICE_ORDER=$CUDA_DEVICE_ORDER FKLB_CUDA_HOME=$FKLB_CUDA_HOME"
  echo "nvcc: $(command -v nvcc); cuobjdump: $(command -v cuobjdump)"; nvcc --version | tail -2; g++ --version | head -1; echo "python: $($PY --version)"; } > $OUT/environment-before.txt 2>&1
taskset -c 5 nice -n 19 python3 $W/scripts/load_logger.py --log $OUT/load.log --interval 20 --bench-cores $CORE,$((CORE + 16)) --ccd0 8-15,24-31 > /dev/null 2>&1 &
LOGGER_PID=$!
# descendants <pid>: the pid and every process below it (to stop the sweep)
descendants() { ps -eo pid=,ppid= | awk -v root=$1 '{ p[$1] = $2 } END { s[root] = 1; do { c = 0; for (x in p) if (!(x in s) && (p[x] in s)) { s[x] = 1; c = 1 } } while (c); for (x in s) print x }'; }
# foreign_busy: busy_processes that are not this window's. Every process of this window carries E3_WINDOW_TAG in its environment (exported here, inherited by
# the sweep, nvcc and its phases); a listed process whose environment is readable and lacks the tag is another job; a process that ended before its
# environment could be read is not counted. (The E3-LINEINFO watcher compared two ps snapshots, the sweep's descendants and the busy list: a phase that
# starts between the two looks foreign; this test has no such gap.)
export E3_WINDOW_TAG=e3-repeat-nolineinfo-$$
foreign_busy() { busy_processes | while read -r line; do local pid=${line%% *} env; env=$(tr '\0' '\n' < /proc/$pid/environ 2> /dev/null) || continue; [ -z "$env" ] && continue; grep -qx "E3_WINDOW_TAG=$E3_WINDOW_TAG" <<< "$env" || echo "$line"; done; }
# watch_sweep <pid> <name>: every 5 s, a build or compile job that is not the sweep's, or a program on the RTX 4090: kills the sweep and says so
watch_sweep() {
  local pid=$1 name=$2 b g c
  while kill -0 $pid 2> /dev/null; do
    b=$(foreign_busy); g=$(foreign_gpu)
    if [ -n "$b$g" ]; then
      { echo "# $(date -Iseconds) WATCHER: during $name another job is running (busy: $(echo $b | cut -c1-200); GPU: $g)"
        c=$(ps -o args= -p $(descendants $pid | tr '\n' ',' | sed 's/,$//') 2>/dev/null | awk '$1 ~ /(^|\/)nvcc$/ { for (i = 2; i <= NF; i++) if ($i ~ /\.cu$/) { print "nvcc " $i; exit } }')
        echo "# the sweep's compile then: ${c:-no nvcc running (between two compiles)}"; } | tee -a $OUT/watcher.log
      touch $OUT/DISTURBED
      kill -- $(descendants $pid) 2> /dev/null
      return
    fi
    sleep 5
  done
}
state() { echo "# $(date -Iseconds) $1: load $(cut -d' ' -f1-3 /proc/loadavg); $(free -m | awk '/^Mem:/ {print "free " $4 " MiB, available " $7 " MiB, used " $3 " MiB, shared " $5 " MiB"}'); TMPDIR holds $(du -sb $TMPDIR | awk '{printf "%.1f", $1 / 1048576}') MiB" | tee -a $OUT/machine-state.log; }
finish() {
  kill $LOGGER_PID 2> /dev/null; wait $LOGGER_PID 2> /dev/null
  { echo "# $(date -Iseconds) after the window"; uptime; cat /proc/loadavg; free -m | head -2; ps -eo pid,pcpu,psr,ni,comm,args --sort=-pcpu | head -16 | cut -c1-150; echo "TMPDIR after: $(ls -A $TMPDIR | wc -l) entries"; } > $OUT/environment-after.txt 2>&1
  { echo "# sha256 of the translation units that were compiled"; sha256sum $WORK/*.cu; } > $OUT/tu-sha256.txt 2>&1
  echo "# $(date -Iseconds) window e3-repeat-nolineinfo-ad1dbbb $1" | tee -a $LOG
}
cd $W
SWEEP="$PY scripts/e3_sweep_nolineinfo.py --variants A --core $CORE --tree ad1dbbb --include $FKLTREE/include --out $OUT --work $WORK --keep-time-files"
# step <name> <sweep arguments...>: the sweep in the background with the watcher; stops the window on a failure
step() {
  local name=$1; shift
  state "before $name"
  echo "# $(date -Iseconds) start $name: taskset -c $AUX nice -n $NICE $SWEEP $*" | cut -c1-300
  taskset -c $AUX nice -n $NICE $SWEEP "$@" &
  local pid=$!
  watch_sweep $pid $name &
  local wpid=$!
  taskset -cp $AUX $wpid > /dev/null 2>&1   # the watcher on the first CCD, with the sweep's parent
  wait $pid; local rc=$?
  kill $wpid 2> /dev/null; wait $wpid 2> /dev/null
  echo "# $(date -Iseconds) end $name (exit $rc)"
  state "after $name"
  [ -e $OUT/DISTURBED ] && { finish "STOPPED during $name (another job appeared; see watcher.log)"; echo "e3-repeat-nolineinfo-ad1dbbb window end $(date -Iseconds) (STOPPED)"; exit 1; }
  [ $rc = 0 ] || { finish "STOPPED after $name (exit $rc)"; echo "e3-repeat-nolineinfo-ad1dbbb window end $(date -Iseconds) (STOPPED)"; exit 1; }
  local bad=$(grep -v '^#' $OUT/$CSVNAME | awk -F, 'NR > 1 && $5 != "ok"' | wc -l)
  [ $bad = 0 ] || { finish "STOPPED after $name ($bad rows whose status is not ok)"; echo "e3-repeat-nolineinfo-ad1dbbb window end $(date -Iseconds) (STOPPED)"; exit 1; }
}
echo "# warm-up: one compile of N = 1 (fills the file cache; recorded in its own CSV)"
CSVNAME=e3_repeat_warmup_A.csv; step warm-up --ns 1 --reps 1 --csv $CSVNAME
echo "# distinct operations (variant A) at N = $NS, $REPS compiles each, without -lineinfo"
CSVNAME=e3_repeat_A.csv; step sweep --ns $NS --reps $REPS --rep-threshold 1e9 --csv $CSVNAME
echo "# $(date -Iseconds) the set is done"
finish "ended (the sweep)"
echo "# $(date -Iseconds) sections of the last cubin of every N (not timed; files only)"
taskset -c $AUX $PY -I $S2/nolineinfo_sections.py $W $WORK $NS $OUT/e3_repeat_A.csv $OUT/sections $XDIR
rc=$?
echo "# $(date -Iseconds) sections end (exit $rc)"
echo "e3-repeat-nolineinfo-ad1dbbb window end $(date -Iseconds)"
