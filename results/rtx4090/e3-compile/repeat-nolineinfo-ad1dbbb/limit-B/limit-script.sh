#!/bin/bash
# E3-NOLINEINFO, the variant-B pair at the kernel-parameter limit (the coordinator, 2026-12-20, added by Oscar's yes; after the window, not inside it):
# variant B at N = 3,847 and N = 3,848, one compile each, without -lineinfo. Made as results/rtx4090/e3-compile/e3_limit_B_384[78].csv and
# limit_B_384[78].log were (scripts/e3_sweep.py --variants B --ns <N> --reps 1, timeout 5400 s; with -lineinfo, FKL 38c4f32, cores 9 and 10), with:
#   - the window's copy scripts/e3_sweep_nolineinfo.py (window manifest window-files.sha256, checked here), FKL ad1dbbb (the pin of main f737e52);
#   - core 8 for nvcc, one compile at a time (3,847 first), nice 0 (as the window); the python parent and the watcher on 4-7,20-23, the load logger on 5;
#   - TMPDIR on disk (limit/tmp); free and available memory both >= 16,384 MiB before each compile (else stop);
#   - limit_driver.py runs the copy's main() unchanged and also writes the complete nvcc stderr (nvcc-stderr-B_<N>.txt; the sweep keeps 300 characters).
# A failing compile is a result, not a stop: the sweep records it (status, why) and ends with exit 0. This script stops only when the sweep exits
# non-zero (for example the copy's cubin check, which runs only for an ok compile) or its CSV does not have exactly one row.
# A watcher logs (does not stop) a build or compile job that is not this script's (environment tag) or a program on the RTX 4090. The times are data only.
# E3L_* variables: only for the mock (E3L_NS, E3L_OUT, E3L_TMP, E3L_WORK, E3L_TIMEOUT).
source /home/oscar/tfkl-bench/toolchains/env-cuda13.4.sh
T=/home/oscar/tfkl-bench; S2=$T/scratch/e3-nolineinfo; L=$S2/limit; W=$S2/fkl-bench-f737e52; PY=$T/venv-torch/bin/python
OUT=${E3L_OUT:-$L/out}; WORKBASE=${E3L_WORK:-$L/work}; NS=${E3L_NS:-3847 3848}; TIMEOUT=${E3L_TIMEOUT:-5400}
CORE=8; AUX=4-7,20-23; MINMEM=16384; MAIN=f737e522d7a3fa77b316d89723995eb04c2406b9; FKLC=ad1dbbb481e5964d91ae60105d815eaeec0a3db3
export TMPDIR=${E3L_TMP:-$L/tmp}
fail() { echo "$*: not starting"; exit 1; }
# guards
sha256sum -c --quiet $S2/window-files.sha256 || fail "a file differs from the window manifest"
[ "$(git -C $W rev-parse HEAD)" = $MAIN ] || fail "the worktree is not at main $MAIN"
[ -z "$(git -C $W status --porcelain --untracked-files=no)" ] || fail "the worktree has changes in tracked files"
[ "$(git -C $W status --porcelain --untracked-files=all)" = "?? scripts/e3_sweep_nolineinfo.py" ] || fail "the worktree has untracked files other than scripts/e3_sweep_nolineinfo.py"
[ "$(git -C $W/external/fkl rev-parse HEAD)" = $FKLC ] && [ -z "$(git -C $W/external/fkl status --porcelain --untracked-files=all)" ] || fail "external/fkl is not a clean $FKLC"
nvcc --version | grep -q 'V13.4.92' || fail "nvcc is not 13.4.92"
[ "$(command -v cuobjdump)" = $T/toolchains/cuda-13.4.3/bin/cuobjdump ] || fail "cuobjdump is not the CUDA 13.4.3 one"
[ "$CUDA_VISIBLE_DEVICES" = 1 ] || fail "CUDA_VISIBLE_DEVICES is not 1"
source $W/scripts/quiet_check.sh; busy=$(busy_processes)
if [ -n "$busy" ]; then echo "a measurement, a build or a compile job is running: not starting"; echo "$busy" | cut -c1-200; exit 1; fi
foreign_gpu() { nvidia-smi -i 1 --query-compute-apps=pid,process_name --format=csv,noheader | grep -v -E ', /usr/'; }
gpuapps=$(foreign_gpu); [ -z "$gpuapps" ] || { echo "$gpuapps"; fail "a program uses the RTX 4090"; }
[ -e $OUT ] && fail "$OUT exists"
for n in $NS; do [ -e $WORKBASE-$n ] && fail "$WORKBASE-$n exists"; done
[ -d $TMPDIR ] && [ -z "$(ls -A $TMPDIR)" ] || fail "TMPDIR $TMPDIR is not an empty directory"
[ -f $S2/.trackerignore ] || fail "$S2/.trackerignore is missing"
[ -n "${GUARD_ONLY:-}" ] && { echo "guard ok at $(date +%H:%M:%S): nothing else is running; load $(cut -d' ' -f1-3 /proc/loadavg); $(free -m | awk '/^Mem:/ {print "free " $4 " MiB, available " $7 " MiB"}')"; exit 0; }
mkdir -p $OUT
exec > >(tee -a $OUT/console.txt) 2>&1
cp "$0" $OUT/limit-script.sh; cp $L/limit_driver.py $OUT/limit_driver.py
echo "# $(date -Iseconds) E3-NOLINEINFO limit pair starts (variant B, N = $NS); load $(cut -d' ' -f1-3 /proc/loadavg)"
source $W/scripts/os_kernel_lines.sh
{ echo "# $(date -Iseconds) before the compiles"; os_kernel_lines; uptime; cat /proc/loadavg; free -m | head -2
  echo "scaling governor, core $CORE: $(cat /sys/devices/system/cpu/cpu$CORE/cpufreq/scaling_governor 2>/dev/null); boost: $(cat /sys/devices/system/cpu/cpufreq/boost 2>/dev/null)"
  echo "TMPDIR: $TMPDIR ($(df -h --output=fstype,avail,target $TMPDIR | tail -1)); nice of the sweep and nvcc: 0; timeout per compile: $TIMEOUT s"
  ps -eo pid,pcpu,psr,ni,comm,args --sort=-pcpu | head -16 | cut -c1-150
  echo "fkl-benchmarks: $W $(git -C $W rev-parse HEAD); untracked: $(git -C $W status --porcelain --untracked-files=all | tr '\n' ' ')"
  echo "external/fkl: $(git -C $W/external/fkl rev-parse HEAD)"
  echo "scripts (window manifest):"; sha256sum -c $S2/window-files.sha256; sha256sum $L/limit_driver.py "$0"
  echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES; nvcc: $(command -v nvcc)"; nvcc --version | tail -2; g++ --version | head -1; } > $OUT/environment-before.txt 2>&1
taskset -c 5 nice -n 19 python3 $W/scripts/load_logger.py --log $OUT/load.log --interval 20 --bench-cores $CORE,$((CORE + 16)) --ccd0 8-15,24-31 > /dev/null 2>&1 &
LOGGER_PID=$!
export E3_WINDOW_TAG=e3-limit-nolineinfo-$$
foreign_busy() { busy_processes | while read -r line; do local pid=${line%% *} env; env=$(tr '\0' '\n' < /proc/$pid/environ 2> /dev/null) || continue; [ -z "$env" ] && continue; grep -qx "E3_WINDOW_TAG=$E3_WINDOW_TAG" <<< "$env" || echo "$line"; done; }
watch_log() {   # logs only
  local pid=$1 name=$2 b g
  while kill -0 $pid 2> /dev/null; do
    b=$(foreign_busy); g=$(foreign_gpu)
    [ -n "$b$g" ] && echo "# $(date -Iseconds) WATCHER: during $name another job is running (busy: $(echo $b | cut -c1-200); GPU: $g)" >> $OUT/watcher.log
    sleep 5
  done
}
state() { echo "# $(date -Iseconds) $1: load $(cut -d' ' -f1-3 /proc/loadavg); $(free -m | awk '/^Mem:/ {print "free " $4 " MiB, available " $7 " MiB, used " $3 " MiB"}'); TMPDIR holds $(du -sb $TMPDIR | awk '{printf "%.1f", $1 / 1048576}') MiB" | tee -a $OUT/machine-state.log; }
finish() {
  kill $LOGGER_PID 2> /dev/null; wait $LOGGER_PID 2> /dev/null
  { echo "# $(date -Iseconds) after the compiles"; uptime; cat /proc/loadavg; free -m | head -2; ps -eo pid,pcpu,psr,ni,comm,args --sort=-pcpu | head -16 | cut -c1-150; echo "TMPDIR after: $(ls -A $TMPDIR | wc -l) entries"; } > $OUT/environment-after.txt 2>&1
  { echo "# sha256 of the translation units that were compiled"; for n in $NS; do sha256sum $WORKBASE-$n/*.cu 2> /dev/null; done; } > $OUT/tu-sha256.txt
  echo "# $(date -Iseconds) E3-NOLINEINFO limit pair $1"
}
cd $W
for n in $NS; do
  state "before B $n"
  read -r mfree mavail < <(free -m | awk '/^Mem:/ {print $4, $7}')
  if [ $mfree -lt $MINMEM ] || [ $mavail -lt $MINMEM ]; then echo "# memory before B $n: free $mfree MiB, available $mavail MiB (each must be >= $MINMEM)"; finish "STOPPED before B $n (memory)"; exit 1; fi
  echo "# $(date -Iseconds) memory check before B $n passed: free $mfree MiB, available $mavail MiB (each >= $MINMEM)"
  echo "# $(date -Iseconds) start B $n"
  taskset -c $AUX nice -n 0 $PY $L/limit_driver.py $OUT/nvcc-stderr-B_$n.txt --variants B --core $CORE --tree ad1dbbb --include $W/external/fkl/include \
      --out $OUT --work $WORKBASE-$n --keep-time-files --ns $n --reps 1 --timeout $TIMEOUT --csv e3_limit_B_$n.csv > >(tee $OUT/limit_B_$n.log) 2>&1 &
  pid=$!
  watch_log $pid "B $n" &
  wpid=$!; taskset -cp $AUX $wpid > /dev/null 2>&1
  wait $pid; rc=$?
  kill $wpid 2> /dev/null; wait $wpid 2> /dev/null
  echo "# $(date -Iseconds) end B $n (exit $rc)"
  state "after B $n"
  [ $rc = 0 ] || { finish "STOPPED after B $n (exit $rc)"; exit 1; }
  rows=$(grep -v '^#' $OUT/e3_limit_B_$n.csv | tail -n +2 | wc -l)
  [ $rows = 1 ] || { finish "STOPPED after B $n ($rows CSV rows, expected 1)"; exit 1; }
  echo "# B $n status: $(grep -v '^#' $OUT/e3_limit_B_$n.csv | tail -n +2 | cut -d, -f5)"
done
finish "ended"
