#!/bin/bash
# Window "part-e-compile-ac2849d9" (quiet, compile only, no GPU work): PART E item 1, the compile time and peak memory of the 10 units of
# fkl-self/kernel-tus/ at fkl-benchmarks main ac2849d9 (FKL 37a47fd4, #449). It replaces the window of 2026-12-21 20:01 (12 units at 803d42cc), with the same
# command and rules: E3's nvcc command without -lineinfo, --threads 1, plus -c, one compile at a time pinned to core 8 (second CCD), GNU time -v, nvcc
# --time; the python parent on 4-7,20-23, the load logger on core 5 at nice 19 every 20 s; nvcc at nice 0 (NICE). Rounds: 3 compiles per unit, every unit
# once per round in the CMakeLists order, round 2 reversed. First a warm-up compile of one unit per program (e19_fkl_batch_n10, e20_fkl_n10,
# e16_mma_raw_d64; own CSV, not used). The worktree: scratch/part-e/compile2/fkl-bench-ac2849d9, fresh and clean (prepare.sh). TMPDIR on disk, empty.
# From scratch/part-e/compile/window.sh; what differs: the commits, the 10 units, the paths, and the driver's two more columns (kernels, registers_all).
# Guards before anything starts: the GPU-window lock (scratch/gpu-window.lock); the scripts against the manifest (window-files.sha256); the worktree at the
# main commit with no change and no untracked file; external/fkl at its commit, clean; the unit list = fkl-self/kernel-tus/CMakeLists.txt's; nvcc 13.4.92 and
# the 13.4.3 cuobjdump; CUDA_VISIBLE_DEVICES=1; no build, compile, profile or benchmark job (scripts/quiet_check.sh), no TeX program and no program on the RTX 4090; free and
# available memory >= 16,384 MiB; new output and work folders; an empty TMPDIR; .trackerignore. A WATCHER every 5 s: another build, compile or TeX job, or a
# program on the RTX 4090, stops the window at once (DISTURBED; nothing is redone without the coordinator). A compile that is not ok stops the window.
# The SASS check of the timed objects runs AFTER the window (check_timed.sh). GUARD_ONLY=1 runs the guards only. PE_* variables are for the mock only.
source /home/oscar/tfkl-bench/toolchains/env-cuda13.4.sh > /dev/null
T=/home/oscar/tfkl-bench; FB=$T/fkl-benchmarks; C=$T/scratch/part-e/compile2; W=$C/fkl-bench-ac2849d9
source $W/scripts/os_kernel_lines.sh
OUT=${PE_OUT:-$C/window}; WORK=${PE_WORK:-$C/work}; LOG=${PE_LOG:-$FB/results/rtx4090/e0-run.log}; ROUNDS=${PE_ROUNDS:-3}; TIMEOUT=${PE_TIMEOUT:-3600}
CORE=8; AUX=4-7,20-23; NICE=${NICE:-0}; MINMEM=16384; NAME=part-e-compile-ac2849d9
MAIN=ac2849d943e5b8011fac3aa1de3e715a2d642bab; FKLC=37a47fd4a22beef3ef4fff6b51a71ede05655c0e
MANIFEST=$C/window-files.sha256; MANIFEST_SHA256=c0f472143b18fe7a77865c92b6ae1e56f8bf9f7369638d3cbb8bc250f55f38db
WARM=e19_fkl_batch_n10,e20_fkl_n10,e16_mma_raw_d64
export TMPDIR=${PE_TMP:-$C/tmp}
fail() { echo "$*: not starting"; exit 1; }
MOCK=$(env | grep -c '^PE_[A-Z]*=' | grep -v '^0$')
exec 9> $T/scratch/gpu-window.lock
flock -n 9 || fail "another GPU window or mock test holds $T/scratch/gpu-window.lock"
# guards
[ "$(sha256sum $MANIFEST 2>/dev/null | cut -d' ' -f1)" = "$MANIFEST_SHA256" ] || fail "the manifest $MANIFEST is not the expected one"
sha256sum -c --quiet $MANIFEST || fail "a file differs from the manifest"
[ "$(git -C $W rev-parse HEAD)" = $MAIN ] || fail "the worktree is not at main $MAIN"
[ -z "$(git -C $W status --porcelain --untracked-files=all)" ] || fail "the worktree has changes or untracked files"
[ "$(git -C $W/external/fkl rev-parse HEAD)" = $FKLC ] && [ "$(git -C $W ls-tree HEAD external/fkl | awk '{print $3}')" = $FKLC ] || fail "external/fkl is not at $FKLC"
[ -z "$(git -C $W/external/fkl status --porcelain --untracked-files=all)" ] || fail "external/fkl has local changes"
TUS=$(sed -n '/^set(FKLB_KERNEL_TUS/,/)/p' $W/fkl-self/kernel-tus/CMakeLists.txt | tr -d '()' | sed 's/setFKLB_KERNEL_TUS//' | tr -s ' \n' ' ' | sed 's/^ //; s/ $//' | tr ' ' ',')
[ "$(echo $TUS | tr ',' '\n' | wc -l)" = 10 ] || fail "the unit list of fkl-self/kernel-tus/CMakeLists.txt does not have 10 names ($TUS)"
for t in ${WARM//,/ }; do echo ",$TUS," | grep -q ",$t," || fail "warm-up TU $t is not in the list"; done
nvcc --version | grep -q 'V13.4.92' || fail "nvcc is not 13.4.92"
[ "$(command -v cuobjdump)" = $T/toolchains/cuda-13.4.3/bin/cuobjdump ] || fail "cuobjdump is not the CUDA 13.4.3 one"
[ "$CUDA_VISIBLE_DEVICES" = 1 ] || fail "CUDA_VISIBLE_DEVICES is not 1"
source $W/scripts/quiet_check.sh
# quiet_check.sh has no TeX program: they are refused here too (this window only; the 20:01 window did not refuse them)
tex_processes() { ps -eo pid=,ppid=,comm=,args= | awk '$3 ~ /^(tex|latex|pdftex|pdflatex|xetex|xelatex|xdvipdfmx|luatex|lualatex|luahbtex|lualatex-dev|latexmk|bibtex|bibtex8|biber|makeindex|dvips|tectonic)$/ { print; next } $3 ~ /^perl/ && $5 ~ /(^|\/)latexmk(\.pl)?$/ { print }'; }
other_jobs() { busy_processes; tex_processes; }
busy=$(other_jobs)
if [ -n "$busy" ]; then echo "a measurement, a build or a compile job is running: not starting"; echo "$busy" | cut -c1-200; exit 1; fi
foreign_gpu() { nvidia-smi -i 1 --query-compute-apps=pid,process_name --format=csv,noheader | grep -v -E ', /usr/'; }
gpuapps=$(foreign_gpu); [ -z "$gpuapps" ] || { echo "$gpuapps"; fail "a program uses the RTX 4090"; }
read -r mfree mavail < <(free -m | awk '/^Mem:/ {print $4, $7}')
[ $mfree -ge $MINMEM ] && [ $mavail -ge $MINMEM ] || fail "memory: free $mfree MiB, available $mavail MiB (each must be >= $MINMEM)"
[ -e $OUT ] && fail "$OUT exists (nothing is overwritten)"
[ -e $WORK ] && fail "$WORK exists"
[ -d $TMPDIR ] && [ -z "$(ls -A $TMPDIR)" ] || fail "TMPDIR $TMPDIR is not an empty directory"
[ -f $C/.trackerignore ] || fail "$C/.trackerignore is missing"
[ -n "${GUARD_ONLY:-}" ] && { echo "guard ok at $(date +%H:%M:%S)${MOCK:+ (MOCK: PE_* set)}: nothing else is running; load $(cut -d' ' -f1-3 /proc/loadavg); free $mfree MiB, available $mavail MiB; OUT $OUT; WORK $WORK; TMPDIR $TMPDIR; rounds $ROUNDS; TUs $TUS"; exit 0; }
mkdir -p $OUT
exec > >(tee -a $OUT/window-console.txt) 2>&1
cp "$0" $OUT/window-script.sh
echo "# $(date -Iseconds) window $NAME starts${MOCK:+ (MOCK: PE_* set)}; script sha256 $(sha256sum < "$0" | cut -c1-64); load before: $(cut -d' ' -f1-3 /proc/loadavg); no compile job, transfer or measurement running (checked)" | tee -a $LOG
os_kernel_lines | tee -a $LOG
{ echo "# $(date -Iseconds) before the window"; os_kernel_lines; uptime; cat /proc/loadavg; free -m | head -2
  echo "scaling governor, core $CORE: $(cat /sys/devices/system/cpu/cpu$CORE/cpufreq/scaling_governor 2>/dev/null || echo unavailable); current frequency: $(cat /sys/devices/system/cpu/cpu$CORE/cpufreq/scaling_cur_freq 2>/dev/null || echo unavailable) kHz; boost: $(cat /sys/devices/system/cpu/cpufreq/boost 2>/dev/null || echo unavailable)"
  echo "TMPDIR: $TMPDIR ($(df -h --output=fstype,avail,target $TMPDIR | tail -1)); nice level of nvcc: $NICE"
  ps -eo pid,pcpu,psr,ni,comm,args --sort=-pcpu | head -16 | cut -c1-150
  echo "fkl-benchmarks: $W $(git -C $W rev-parse HEAD); changed or untracked: $(git -C $W status --porcelain --untracked-files=all | wc -l)"
  echo "FKL: $W/external/fkl $(git -C $W/external/fkl rev-parse HEAD); files that differ: $(git -C $W/external/fkl status --porcelain --untracked-files=all | wc -l)"
  echo "TUs (fkl-self/kernel-tus/CMakeLists.txt order): $TUS"; echo "TU sha256:"; ( cd $W/fkl-self/kernel-tus && sha256sum *.cu )
  echo "scripts (manifest $MANIFEST):"; sha256sum -c $MANIFEST
  echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES CUDA_DEVICE_ORDER=$CUDA_DEVICE_ORDER FKLB_CUDA_HOME=$FKLB_CUDA_HOME"
  echo "nvcc: $(command -v nvcc); cuobjdump: $(command -v cuobjdump)"; nvcc --version | tail -2; g++ --version | head -1; echo "python: $(python3 --version)"; } > $OUT/environment-before.txt 2>&1
taskset -c 5 nice -n 19 python3 $W/scripts/load_logger.py --log $OUT/load.log --interval 20 --bench-cores $CORE,$((CORE + 16)) --ccd0 8-15,24-31 > /dev/null 2>&1 9>&- &
LOGGER_PID=$!
descendants() { ps -eo pid=,ppid= | awk -v root=$1 '{ p[$1] = $2 } END { s[root] = 1; do { c = 0; for (x in p) if (!(x in s) && (p[x] in s)) { s[x] = 1; c = 1 } } while (c); for (x in s) print x }'; }
export PE_WINDOW_TAG=$NAME-$$
foreign_busy() { other_jobs | while read -r line; do local pid=${line%% *} env; env=$(tr '\0' '\n' < /proc/$pid/environ 2> /dev/null) || continue; [ -z "$env" ] && continue; grep -qx "PE_WINDOW_TAG=$PE_WINDOW_TAG" <<< "$env" || echo "$line"; done; }
watch_step() {
  local pid=$1 name=$2 b g c
  while kill -0 $pid 2> /dev/null; do
    b=$(foreign_busy); g=$(foreign_gpu)
    if [ -n "$b$g" ]; then
      { echo "# $(date -Iseconds) WATCHER: during $name another job is running (busy: $(echo $b | cut -c1-200); GPU: $g)"
        c=$(ps -o args= -p $(descendants $pid | tr '\n' ',' | sed 's/,$//') 2>/dev/null | awk '$1 ~ /(^|\/)nvcc$/ { for (i = 2; i <= NF; i++) if ($i ~ /\.cu$/) { print "nvcc " $i; exit } }')
        echo "# the window's compile then: ${c:-no nvcc running (between two compiles)}"; } | tee -a $OUT/watcher.log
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
  { echo "# sha256 of the objects compiled (work folder)"; ( cd $WORK && find . -name '*.o' | LC_ALL=C sort | xargs -r sha256sum ); } > $OUT/objects-sha256.txt 2>&1
  echo "# $(date -Iseconds) window $NAME $1" | tee -a $LOG
}
cd $W
DRIVER="python3 -I -B $C/tu_compile.py --worktree $W --core $CORE --timeout $TIMEOUT"
step() {
  local name=$1; shift
  state "before $name"
  echo "# $(date -Iseconds) start $name: taskset -c $AUX nice -n $NICE $DRIVER $*" | cut -c1-400
  taskset -c $AUX nice -n $NICE $DRIVER "$@" 9>&- &
  local pid=$!
  watch_step $pid $name 9>&- &
  local wpid=$!
  taskset -cp $AUX $wpid > /dev/null 2>&1
  wait $pid; local rc=$?
  kill $wpid 2> /dev/null; wait $wpid 2> /dev/null
  echo "# $(date -Iseconds) end $name (exit $rc)"
  state "after $name"
  [ -e $OUT/DISTURBED ] && { finish "STOPPED during $name (another job appeared; see watcher.log)"; echo "$NAME window end $(date -Iseconds) (STOPPED)"; exit 1; }
  [ $rc = 0 ] || { finish "STOPPED after $name (exit $rc)"; echo "$NAME window end $(date -Iseconds) (STOPPED)"; exit 1; }
  local bad=$(grep -v '^#' $OUT/$CSVNAME | awk -F, 'NR > 1 && $5 != "ok"' | wc -l)
  [ $bad = 0 ] || { finish "STOPPED after $name ($bad rows whose status is not ok)"; echo "$NAME window end $(date -Iseconds) (STOPPED)"; exit 1; }
}
echo "# warm-up: one compile of $WARM (fills the file cache; own CSV, not used)"
CSVNAME=part_e_compile_warmup.csv; step warm-up --tus $WARM --rounds 1 --reverse-rounds "" --out $OUT --work $WORK/warm-up --csv $CSVNAME --label warm-up
echo "# the 10 units, $ROUNDS rounds, round 2 reversed, without -lineinfo"
CSVNAME=part_e_compile.csv; step rounds --tus $TUS --rounds $ROUNDS --reverse-rounds 2 --out $OUT --work $WORK/rounds --csv $CSVNAME --label rounds
echo "# $(date -Iseconds) the set is done"
finish "ended (the rounds)"
echo "$NAME window end $(date -Iseconds)"
