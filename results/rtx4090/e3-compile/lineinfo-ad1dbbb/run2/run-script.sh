#!/bin/bash
# E3-LINEINFO, the extra pairs (coordinator, 2026-12-20, Oscar's question relayed: does -lineinfo affect the compile time?): after run.sh (1000-L, 1000-N,
# 4000-L, 4000-N), three more pairs in reversed order: N = 1,000 (N, L) then (L, N); N = 4,000 (N, L). Everything else as in run.sh, whose header follows.
# Each compile has its own output folder (out2/<n>-p<pair>-<flag>) and its own work folder wrk<pair>-<flag> (as long as run.sh's work-<flag>, so that the
# paths that -lineinfo writes into the cubin have the same length).
# E3-LINEINFO (coordinator brief 2026-12-20): the E3 distinct-operations chain (variant A) at N = 1,000 and 4,000, each translation unit compiled twice:
#   L = scripts/e3_sweep.py unchanged (its nvcc command includes -lineinfo), N = scripts/e3_sweep_nolineinfo.py (a copy of it with only the token
#   -lineinfo removed from the nvcc command and from the notes text of the CSV header; diff-e3_sweep-nolineinfo.txt).
# Order 1000-L, 1000-N, 4000-L, 4000-N; one sweep call each (--ns X --reps 1); one compile at a time; nvcc pinned to core 8 by the sweep; the sweep's python,
# its cuobjdump and this script's watcher on cores 4-7,20-23; the load logger on core 5; everything at nice 19 (fkl-reduce has priority on this machine).
# CUDA_VISIBLE_DEVICES=1 as in every E3 record (toolchains/env-cuda13.4.sh): the CSV header of the sweep (common/fklb_csv.py) reads the device properties
# through torch and nvidia-smi values; no kernel and no program runs (the coordinator's option A). TMPDIR is on disk (scratch/e3-lineinfo/tmp); the record
# (results/rtx4090/e3-compile/repeat-pr423-9e20bd4e) had none set: /tmp, the RAM disk.
# Before each N = 4,000 compile: free -m "free" and "available" must both be >= 16,384 MiB, else the script stops.
# The script stops at the first failure (a guard, a sweep exit code other than 0, a CSV row whose status is not ok). Another build or compile job, or a
# program on the RTX 4090, appearing during a compile is written to watcher.log (the compile is not stopped: no timing is claimed from these compiles).
# GUARD_ONLY=1 runs the guards only.
source /home/oscar/tfkl-bench/toolchains/env-cuda13.4.sh
T=/home/oscar/tfkl-bench; S=$T/scratch/e3-lineinfo; W=$S/fkl-bench-aa78865; FB=$T/fkl-benchmarks
OUT=$S/out2; LOG=$FB/results/rtx4090/e0-run.log; PY=$T/venv-torch/bin/python
MAIN=aa788652fe43bd5b8ce6649707b99ce59a035506; FKLC=ad1dbbb481e5964d91ae60105d815eaeec0a3db3
SWEEP_SHA=ef1c15a8040be5cd064bc4fa6aad3c58e5d879294f480cffd97a5b1f5f89b04a; NOLI_SHA=c1b6da0fc4e27688c74ac4a500c4b388885dfa679d8cc6c6157368ba4be1a1a9
CORE=8; AUX=4-7,20-23; MINMEM=16384
export TMPDIR=$S/tmp
source $W/scripts/os_kernel_lines.sh
source $W/scripts/quiet_check.sh
fail() { echo "$*: not starting"; exit 1; }
# guards
[ "$(git -C $W rev-parse HEAD)" = $MAIN ] || fail "the worktree is not at main $MAIN"
[ -z "$(git -C $W status --porcelain --untracked-files=no)" ] || fail "the worktree has changes in tracked files"
[ "$(git -C $W status --porcelain --untracked-files=all)" = "?? scripts/e3_sweep_nolineinfo.py" ] || fail "the worktree has untracked files other than scripts/e3_sweep_nolineinfo.py"
[ "$(sha256sum $W/scripts/e3_sweep.py | cut -d' ' -f1)" = $SWEEP_SHA ] || fail "scripts/e3_sweep.py is not the expected file"
[ "$(sha256sum $W/scripts/e3_sweep_nolineinfo.py | cut -d' ' -f1)" = $NOLI_SHA ] || fail "scripts/e3_sweep_nolineinfo.py is not the expected file"
[ "$(git -C $W/external/fkl rev-parse HEAD)" = $FKLC ] && [ "$(git -C $W ls-tree HEAD external/fkl | awk '{print $3}')" = $FKLC ] || fail "external/fkl is not at $FKLC"
[ -z "$(git -C $W/external/fkl status --porcelain --untracked-files=all)" ] || fail "external/fkl has local changes"
nvcc --version | grep -q 'V13.4.92' || fail "nvcc is not 13.4.92"
[ "$(command -v cuobjdump)" = $T/toolchains/cuda-13.4.3/bin/cuobjdump ] || fail "cuobjdump is not the CUDA 13.4.3 one"
[ "$CUDA_VISIBLE_DEVICES" = 1 ] || fail "CUDA_VISIBLE_DEVICES is not 1"
foreign_gpu() { nvidia-smi -i 1 --query-compute-apps=pid,process_name --format=csv,noheader | grep -v -E ', /usr/'; }
busy=$(busy_processes); [ -z "$busy" ] || { echo "$busy" | cut -c1-200; fail "a measurement, a build or a compile job is running"; }
gpuapps=$(foreign_gpu); [ -z "$gpuapps" ] || { echo "$gpuapps"; fail "a program uses the RTX 4090"; }
for d in $OUT $S/wrk2-L $S/wrk2-N $S/wrk3-L $S/wrk3-N; do [ -e $d ] && fail "$d exists (nothing is overwritten)"; done
[ -d $TMPDIR ] && [ -z "$(ls -A $TMPDIR)" ] || fail "TMPDIR $TMPDIR is not an empty directory"
[ -n "${GUARD_ONLY:-}" ] && { echo "guard ok at $(date +%H:%M:%S): nothing else is running; load $(cut -d' ' -f1-3 /proc/loadavg)"; exit 0; }
mkdir -p $OUT
exec > >(tee -a $OUT/console.txt) 2>&1
cp "$0" $OUT/run-script.sh
echo "# $(date -Iseconds) e3-lineinfo pairs start (compile only, no program runs); load before: $(cut -d' ' -f1-3 /proc/loadavg)" | tee -a $LOG
os_kernel_lines | tee -a $LOG
{ echo "# $(date -Iseconds) before the compiles"; os_kernel_lines; uptime; cat /proc/loadavg; free -m
  echo "scaling governor, core $CORE: $(cat /sys/devices/system/cpu/cpu$CORE/cpufreq/scaling_governor 2>/dev/null || echo unavailable); current frequency: $(cat /sys/devices/system/cpu/cpu$CORE/cpufreq/scaling_cur_freq 2>/dev/null || echo unavailable) kHz; boost: $(cat /sys/devices/system/cpu/cpufreq/boost 2>/dev/null || echo unavailable)"
  echo "TMPDIR: $TMPDIR ($(df -h --output=fstype,avail,target $TMPDIR | tail -1))"
  ps -eo pid,pcpu,psr,ni,comm,args --sort=-pcpu | head -16 | cut -c1-150
  echo "fkl-benchmarks worktree: $W $(git -C $W rev-parse HEAD); tracked files that differ: $(git -C $W status --porcelain --untracked-files=no | wc -l); untracked: $(git -C $W status --porcelain --untracked-files=all | grep '^??' | tr '\n' ' ')"
  for d in fkl cvGPUSpeedup FastNPP; do echo "external/$d: $(git -C $W/external/$d rev-parse HEAD); files that differ: $(git -C $W/external/$d status --porcelain --untracked-files=all | wc -l)"; done
  echo "scripts:"; sha256sum $W/scripts/e3_sweep.py $W/scripts/e3_sweep_nolineinfo.py $W/scripts/e1_table.py $W/scripts/sass_tools.py $W/fkl-self/compiletime/gen_chain.py $W/common/fklb_csv.py $0
  echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES CUDA_DEVICE_ORDER=$CUDA_DEVICE_ORDER FKLB_CUDA_HOME=$FKLB_CUDA_HOME"
  echo "nvcc: $(command -v nvcc); cuobjdump: $(command -v cuobjdump)"; nvcc --version | tail -2; g++ --version | head -1; echo "python: $($PY --version)"; } > $OUT/environment-before.txt 2>&1
taskset -c 5 nice -n 19 python3 $W/scripts/load_logger.py --log $OUT/load.log --interval 20 --bench-cores $CORE,$((CORE + 16)) --ccd0 8-15,24-31 > /dev/null 2>&1 &
LOGGER_PID=$!
# descendants <pid>: the pid and every process below it; foreign_busy <pid>: busy_processes without the sweep's processes
descendants() { ps -eo pid=,ppid= | awk -v root=$1 '{ p[$1] = $2 } END { n = 0; s[root] = 1; do { c = 0; for (x in p) if (!(x in s) && (p[x] in s)) { s[x] = 1; c = 1 } } while (c); for (x in s) print x }'; }
foreign_busy() { local own=" $(descendants $1 | tr '\n' ' ') "; busy_processes | while read -r line; do case "$own" in *" ${line%% *} "*) ;; *) echo "$line";; esac; done; }
# watch_sweep <pid> <name>: every 5 s; writes a line to watcher.log when the set of other jobs changes (never stops the compile)
watch_sweep() {
  local pid=$1 name=$2 b g last=""
  while kill -0 $pid 2> /dev/null; do
    b=$(foreign_busy $pid | awk '{print $1, $3}' | tr '\n' ' '); g=$(foreign_gpu | tr '\n' ' ')
    if [ "$b$g" != "$last" ]; then
      [ -n "$b$g" ] && echo "# $(date -Iseconds) WATCHER: during $name another job is running (busy: $(echo $b | cut -c1-200); GPU: $g)" >> $OUT/watcher.log
      [ -z "$b$g" ] && [ -n "$last" ] && echo "# $(date -Iseconds) WATCHER: during $name the other jobs are gone" >> $OUT/watcher.log
      last="$b$g"
    fi
    sleep 5
  done
}
state() { echo "# $(date -Iseconds) $1: load $(cut -d' ' -f1-3 /proc/loadavg); $(free -m | awk '/^Mem:/ {print "free " $4 " MiB, available " $7 " MiB, used " $3 " MiB, shared " $5 " MiB"}'); TMPDIR holds $(du -sb $TMPDIR | awk '{printf "%.1f", $1 / 1048576}') MiB" | tee -a $OUT/machine-state.log; }
finish() {
  kill $LOGGER_PID 2> /dev/null; wait $LOGGER_PID 2> /dev/null
  { echo "# $(date -Iseconds) after the compiles"; uptime; cat /proc/loadavg; free -m; ps -eo pid,pcpu,psr,ni,comm,args --sort=-pcpu | head -16 | cut -c1-150; echo "TMPDIR after: $(ls -A $TMPDIR | wc -l) entries"; } > $OUT/environment-after.txt 2>&1
  { echo "# sha256 of the translation units that were compiled"; sha256sum $S/wrk2-L/*.cu $S/wrk2-N/*.cu $S/wrk3-L/*.cu $S/wrk3-N/*.cu; } > $OUT/tu-sha256.txt 2>&1
  echo "# $(date -Iseconds) e3-lineinfo pairs $1" | tee -a $LOG
  echo "e3-lineinfo pairs end $(date -Iseconds) ($1)"
}
cd $W
# step <n> <L|N> <pair>: one compile of variant A at N = n, with (L) or without (N) -lineinfo
step() {
  local n=$1 k=$2 p=$3 script rc
  [ $k = L ] && script=scripts/e3_sweep.py || script=scripts/e3_sweep_nolineinfo.py
  state "before $n-p$p-$k"
  if [ $n = 4000 ]; then
    read -r mfree mavail < <(free -m | awk '/^Mem:/ {print $4, $7}')
    if [ $mfree -lt $MINMEM ] || [ $mavail -lt $MINMEM ]; then echo "# $(date -Iseconds) memory check before $n-p$p-$k FAILED: free $mfree MiB, available $mavail MiB (each must be >= $MINMEM)"; finish "STOPPED before $n-p$p-$k (memory)"; exit 1; fi
    echo "# $(date -Iseconds) memory check before $n-p$p-$k passed: free $mfree MiB, available $mavail MiB (each >= $MINMEM)"
  fi
  local busy=$(busy_processes); [ -z "$busy" ] || echo "# $(date -Iseconds) note: before $n-p$p-$k another job is running: $(echo $busy | cut -c1-200)" | tee -a $OUT/watcher.log
  local cmd="$PY $script --variants A --core $CORE --tree ad1dbbb --include $W/external/fkl/include --out $OUT/$n-p$p-$k --work $S/wrk$p-$k --keep-time-files --ns $n --reps 1 --csv e3_lineinfo_${n}_${k}_p$p.csv"
  echo "# $(date -Iseconds) start $n-p$p-$k: taskset -c $AUX nice -n 19 $cmd"
  taskset -c $AUX nice -n 19 $cmd &
  local pid=$!
  watch_sweep $pid $n-p$p-$k &
  local wpid=$!
  taskset -cp $AUX $wpid > /dev/null 2>&1
  wait $pid; rc=$?
  kill $wpid 2> /dev/null; wait $wpid 2> /dev/null
  echo "# $(date -Iseconds) end $n-p$p-$k (exit $rc)"
  state "after $n-p$p-$k"
  [ $rc = 0 ] || { finish "STOPPED after $n-p$p-$k (exit $rc)"; exit 1; }
  local st=$(grep -v '^#' $OUT/$n-p$p-$k/e3_lineinfo_${n}_${k}_p$p.csv | awk -F, 'NR == 2 {print $5}')
  [ "$st" = ok ] || { echo "# $n-p$p-$k: CSV status '$st'"; finish "STOPPED after $n-p$p-$k (status $st)"; exit 1; }
}
step 1000 N 2
step 1000 L 2
step 1000 L 3
step 1000 N 3
step 4000 N 2
step 4000 L 2
echo "# $(date -Iseconds) the six compiles are done"
finish "ended"
