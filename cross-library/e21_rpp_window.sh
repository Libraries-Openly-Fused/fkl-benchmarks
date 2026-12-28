#!/usr/bin/env bash
# Copyright 2026 Oscar Amoros Huguet
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# This is the script of the record results/rx9060/e21-cross-library-rpp (100 timed calls in every process). The program now makes 20 repetitions in a
# start and does not read the clock at the timed start; its runs: results/rx9060/repetitions-100/window.sh.
#
# e21_rpp_window.sh <out dir> <checkout> <build dir>: the window of E21 on the AMD GPU (rpp/e21_rpp.h: fkl, fkl_half_pixel, rpp), E21's
# protocol (results/rtx4090/e21-cross-library/README.md) with rocprofv3 in place of nsys.
#   <checkout>   the detached worktree of the build (cross-library/e21_rpp_build.sh), at a commit of main's first-parent history
#   <build dir>  its build: bin/e21_rpp_hip and record/binaries.sha256
#   <out dir>    new; gets everything below
# The runs, each one process of e21_rpp_hip in its own folder (runs/<run>), in this order:
#   check-pass   E21_DUMP_DIR: the checks and the pairs at N = 10 and 150, P0 and P1, every row's output written to runs/check-pass/dump (float32,
#                with its sha256 in e21_rpp_dump.csv); nothing timed
#   unused       a complete timed run whose numbers are not used (as E21's)
#   quiet-run1..3   whole_call
#   rocprof-run1..3 the same program under rocprofv3 (--kernel-trace --memory-copy-trace --memory-allocation-trace --hip-runtime-trace
#                --marker-trace, CSV, in runs/<run>/trace): kernel_only, the span and the counts per call (cross-library/e21_rocprof_calls.py,
#                run after the process, on the CPU)
# Every process runs with a clean environment (env -i): HOME, PATH=/usr/bin:/bin, TMPDIR (a new empty folder of the run), E21_FRAME and
# E21_FRAME_SHA256. The frame is written once (E21_WRITE_FRAME) to <out dir>/frame.bin and must have E21's sha256.
# Before every run, idle: no Runner.Worker, no GPU process (amdkfd), a 1-minute load below LOAD_MAX (0.5); at most IDLE_MAX (900) s.
# A sampler reads the RX 9060's hwmon every 100 ms (gpu_clocks.csv: sclk, mclk, power, temperatures, Runner.Worker, the number of GPU
# processes). The window stops at the first process that does not exit 0, print its final line ("E21 AMD rows: checks passed"), leave
# complete CSV files (no "# INCOMPLETE", no nan in the timing), or during which the sampler saw a Runner.Worker or another GPU process; and
# when the check pass's CSVs do not name the checkout's commit (without -dirty) and FKL ad1dbbb.
# Guards before the first run: the lock (flock), the out dir is new, the build's manifest, the checkout is clean, at a commit of main's
# first-parent history (DEV=1: any commit, for a development run), with external/fkl at the commit the checkout pins, and the binary's
# sha256 in the manifest. GUARD_ONLY=1: the guards only.
# At the end, cross-library/e21_rpp_summary.py <out dir> writes analysis/ (the summary CSV and text).
set -u
OUT=${1:?usage: e21_rpp_window.sh <out dir> <checkout> <build dir>}
CHECKOUT=${2:?}; BUILD=${3:?}
FRAME_SHA=ccfcf63168c0ed8df0776f9004d7851e315dc7bcf70422cd0c948f8318a6ad82
ROCM=/opt/rocm/core-10.1
IDLE_MAX=${IDLE_MAX:-900}; LOAD_MAX=${LOAD_MAX:-0.5}
KFD=/sys/class/kfd/kfd/proc
BIN="$BUILD/bin/e21_rpp_hip"
LOCK=/home/cudeiro/rocm-fkl-benchmarks/tmp/.gpu-window.lock
SCRIPTS="$CHECKOUT/cross-library"

exec 9> "$LOCK"
flock -n 9 || { echo "another window holds $LOCK: not starting"; exit 1; }
[ -e "$OUT" ] && { echo "$OUT exists: not starting"; exit 1; }
[ -d "$KFD" ] || { echo "$KFD missing: not starting"; exit 1; }
( cd "$BUILD/bin" && sha256sum -c --quiet ../record/binaries.sha256 ) || { echo "the binary is not the build's: not starting"; exit 1; }
HEAD=$(cd "$CHECKOUT" && git rev-parse HEAD)
[ -z "$(cd "$CHECKOUT" && git status --porcelain)" ] || { echo "the checkout is not clean: not starting"; exit 1; }
PIN=$(cd "$CHECKOUT" && git ls-tree HEAD external/fkl | awk '{print $3}')
[ "$(cd "$CHECKOUT/external/fkl" && git rev-parse HEAD)" = "$PIN" ] || { echo "external/fkl is not at the pinned $PIN: not starting"; exit 1; }
grep -q "^fkl-benchmarks $HEAD, external/fkl $PIN" "$BUILD/record/source-state.txt" || { echo "the build is not of $HEAD: not starting"; exit 1; }
if [ -z "${DEV:-}" ]; then
  ( cd "$CHECKOUT" && git fetch -q origin main && git rev-list --first-parent origin/main | grep -qx "$HEAD" ) ||
    { echo "$HEAD is not in main's first-parent history: not starting"; exit 1; }
fi
for f in e21_rpp_window.sh e21_rocprof_calls.py e21_rpp_summary.py e21_rpp_build.sh; do
  [ -f "$SCRIPTS/$f" ] || { echo "$SCRIPTS/$f missing: not starting"; exit 1; }
done
if [ -n "${GUARD_ONLY:-}" ]; then
  echo "guards ok at $(date -Iseconds): $HEAD (FKL $PIN)${DEV:+ (DEV)}, $OUT is new, manifest ok; Runner.Worker: $(pgrep -x Runner.Worker > /dev/null && echo running || echo none);" \
       "load $(cut -d' ' -f1-3 /proc/loadavg); GPU processes: $(ls "$KFD" | wc -l)"
  exit 0
fi
mkdir -p "$OUT/runs" "$OUT/window" "$OUT/analysis"
exec > >(tee -a "$OUT/window/window-console.txt") 2>&1
echo "# $(date -Iseconds) E21 AMD window starts: fkl-benchmarks $HEAD, FKL $PIN${DEV:+, DEV run}"
cp "$BUILD/record/binaries.sha256" "$OUT/window/"
SAMPLER_PID=""
trap '[ -n "$SAMPLER_PID" ] && kill $SAMPLER_PID 2> /dev/null' EXIT
busy() {
  pgrep -x Runner.Worker > /dev/null && { echo "Runner.Worker"; return; }
  awk -v m=$LOAD_MAX '{exit !($1 >= m)}' /proc/loadavg && { echo "load $(cut -d' ' -f1 /proc/loadavg)"; return; }
  [ -n "$(ls "$KFD")" ] && { echo "GPU processes $(ls "$KFD" | tr '\n' ' ')"; return; }
  return 0
}
idle() {
  local waited=0 why
  while why=$(busy); [ -n "$why" ]; do
    [ $waited -ge $IDLE_MAX ] && { echo "# $(date -Iseconds) not idle after ${waited} s ($why): the window stops here"; exit 1; }
    sleep 5; waited=$((waited + 5))
  done
  echo "# $(date -Iseconds) idle after ${waited} s"
}
hwmon=""
for card in /sys/class/drm/card*/device; do
  [ "$(cat $card/vendor 2> /dev/null)" = 0x1002 ] || continue
  for h in $card/hwmon/hwmon*; do [ -e $h/freq1_input ] && { hwmon=$h; break 2; }; done
done
[ -n "$hwmon" ] || { echo "no hwmon of an AMD GPU: the window stops here"; exit 1; }
env_state() {
  date -Iseconds; cat /proc/loadavg; uname -r
  echo "sclk $(cat $hwmon/freq1_input 2> /dev/null) Hz, mclk $(cat $hwmon/freq2_input 2> /dev/null) Hz, power $(cat $hwmon/power1_average 2> /dev/null) uW, edge $(cat $hwmon/temp1_input 2> /dev/null) mC"
  cat $hwmon/../pp_dpm_sclk $hwmon/../pp_dpm_mclk $hwmon/../power_dpm_force_performance_level 2> /dev/null
  echo "GPU processes (amdkfd): $(ls "$KFD" | wc -l); Runner.Worker: $(pgrep -x Runner.Worker > /dev/null && echo running || echo none)"
  $ROCM/bin/amdclang++ --version | head -1
  cat $ROCM/.info/version 2> /dev/null
  $ROCM/bin/rocprofv3 --version 2>&1 | head -3
  ls -l $ROCM/lib/librpp.so* 2> /dev/null; sha256sum $(readlink -f $ROCM/lib/librpp.so) 2> /dev/null
  $ROCM/bin/rocminfo 2> /dev/null | grep -E 'Marketing Name|Name: +gfx' | head -4
  cat /sys/module/amdgpu/version 2> /dev/null; cat $hwmon/../vbios_version 2> /dev/null
}
env_state > "$OUT/window/environment-before.txt" 2>&1
( echo "time_ns,sclk_hz,mclk_hz,power_uw,temp_edge_mc,temp_junction_mc,temp_mem_mc,runner_worker,gpu_processes"
  while true; do
    r=0; pgrep -x Runner.Worker > /dev/null && r=1
    echo "$(date +%s%N),$(cat $hwmon/freq1_input),$(cat $hwmon/freq2_input 2> /dev/null),$(cat $hwmon/power1_average 2> /dev/null),$(cat $hwmon/temp1_input 2> /dev/null),$(cat $hwmon/temp2_input 2> /dev/null),$(cat $hwmon/temp3_input 2> /dev/null),$r,$(ls "$KFD" | wc -l)"
    sleep 0.1
  done ) > "$OUT/window/gpu_clocks.csv" 2> /dev/null &
SAMPLER_PID=$!
check_samples() {   # <start ns> <end ns>: the samples that saw a Runner.Worker or more than one GPU process
  awk -F, -v a=$1 -v b=$2 'NR > 1 && $1 >= a && $1 <= b && ($8 == 1 || $9 > 1)' "$OUT/window/gpu_clocks.csv" | wc -l
}
# the frame, once
( cd "$OUT" && env -i HOME="$HOME" PATH=/usr/bin:/bin E21_WRITE_FRAME="$OUT/frame.bin" "$BIN" ) > "$OUT/window/frame.txt" 2>&1
[ "$(sha256sum "$OUT/frame.bin" | cut -d' ' -f1)" = $FRAME_SHA ] || { echo "the frame's sha256 is not E21's: the window stops here"; exit 1; }
echo "# frame $OUT/frame.bin, sha256 $FRAME_SHA"

run() {   # <run name> [rocprof]
  local name=$1 mode=${2:-} dir="$OUT/runs/$1"
  mkdir -p "$dir/tmp"
  idle
  local t0=$(date +%s%N)
  local extra=()
  [ "$name" = check-pass ] && { mkdir -p "$dir/dump"; extra=(E21_DUMP_DIR="$dir/dump"); }
  local cmd=("$BIN")
  [ "$mode" = rocprof ] && cmd=($ROCM/bin/rocprofv3 --kernel-trace --memory-copy-trace --memory-allocation-trace --hip-runtime-trace --marker-trace
                                --output-format csv -d "$dir/trace" -o e21rpp -- "$BIN")
  ( cd "$dir" && env -i HOME="$HOME" PATH=/usr/bin:/bin TMPDIR="$dir/tmp" E21_FRAME="$OUT/frame.bin" E21_FRAME_SHA256=$FRAME_SHA "${extra[@]}" \
      timeout 1800 "${cmd[@]}" > stdout.txt 2> stderr.txt; echo $? > exit.txt )
  local t1=$(date +%s%N)
  echo "$t0,$t1" > "$dir/interval_ns.txt"
  local bad=$(check_samples $t0 $t1) ok=1 why=""
  [ "$(cat $dir/exit.txt)" = 0 ] || { ok=0; why="exit $(cat $dir/exit.txt)"; }
  grep -q "E21 AMD rows: checks passed" "$dir/stdout.txt" || { ok=0; why="$why; no final line"; }
  grep -l "INCOMPLETE" "$dir"/*.csv > /dev/null 2>&1 && { ok=0; why="$why; an INCOMPLETE CSV"; }
  [ "$name" != check-pass ] && grep -v '^#' "$dir/e21_rpp_timing.csv" | grep -qi nan && { ok=0; why="$why; nan in the timing"; }
  [ "$bad" = 0 ] || { ok=0; why="$why; $bad samples saw another job"; }
  if [ "$mode" = rocprof ] && [ $ok = 1 ]; then
    python3 -I "$SCRIPTS/e21_rocprof_calls.py" "$dir/trace" e21rpp --calls-csv "$dir/e21_rpp_rocprof_calls.csv" --rows-csv "$dir/e21_rpp_rocprof_rows.csv" \
        --expect "$dir/e21_rpp_timing.csv" > "$dir/rocprof-calls-console.txt" 2>&1 || { ok=0; why="$why; e21_rocprof_calls.py failed"; }
  fi
  echo "# $(date -Iseconds) $name: $(( (t1 - t0) / 1000000 )) ms, exit $(cat $dir/exit.txt), foreign samples $bad, ok $ok"
  [ $ok = 1 ] || { echo "# $(date -Iseconds) $name FAILED ($why): the window stops here"; exit 1; }
}

run check-pass
# provenance: the check pass's CSVs name the checkout's commit without -dirty, and FKL at the pin
for f in "$OUT"/runs/check-pass/e21_rpp_*.csv; do
  grep -qx "# repo: fkl-benchmarks $HEAD" "$f" && grep -qx "# fkl: $PIN" "$f" ||
    { echo "# $f does not name fkl-benchmarks $HEAD and FKL $PIN: the window stops here"; exit 1; }
done
run unused
run quiet-run1; run quiet-run2; run quiet-run3
run rocprof-run1 rocprof; run rocprof-run2 rocprof; run rocprof-run3 rocprof
kill $SAMPLER_PID 2> /dev/null; wait $SAMPLER_PID 2> /dev/null; SAMPLER_PID=""
env_state > "$OUT/window/environment-after.txt" 2>&1
echo "# $(date -Iseconds) GPU steps ended"
python3 -I "$SCRIPTS/e21_rpp_summary.py" "$OUT" || { echo "# the summary failed"; exit 1; }
echo "# $(date -Iseconds) E21 AMD window ended"
