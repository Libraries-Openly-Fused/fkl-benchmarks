#!/usr/bin/env bash
# window.sh <out dir>: the RX 9060 times of the paper as the mean of 100 repetitions (Oscar's decision of 2026-12-27, relayed by the coordinator
# session): FIVE STARTS of every program, 20 repetitions each, every value kept in <program>_repetitions.csv (common/repetitions_csv.h).
#   MODE=rehearsal  one start in rehearsal/pairs, then every printed row alone, with the timing of the earlier records, in rehearsal/alone
#   MODE=official   run1 to run5, one start each, and nothing else that is timed
# A start is, in this order (the switches are written out even where they are the default):
#   pipeline   E5_ALONE=0 E5_MAX_CROPS=150     N = 10, 20, ..., 150: rpp_crop_batch_unsplit|fastrpp_shared_once, hand_roi_halfpixel_once|fkl_fused_halfpixel_once
#   n001-n150  E19_ALONE=0 E19_CROPS=N         one process for every N = 1, 10, 20, ..., 150: rpp|fkl_batch, whole_call
#   reduction  E20_ALONE=0                     N = 1, 10, 20, ..., 150: rpp|fkl, whole_call
#   table3     E21_CROPS=150                   fkl, fkl_half_pixel, rpp, every row its own series
# Every start of a program runs its checks of the outputs first. No profiler runs.
# Guards, before anything is created: every file of MANIFEST has its sha256; the four binaries in BINS carry the fkl-benchmarks commit REPO and the
# FKL commit FKL and no -dirty commit; the output folder is new.
# Before every process the machine is idle: no Runner.Worker, a load average below 0.8 (1 minute), no process on the GPU (/sys/class/kfd/kfd/proc);
# if it is not idle within IDLE_MAX seconds (default 600), the window stops. Every process has a clean environment (env -i).
# A process that does not exit 0 with its final line, whose CSVs hold "# INCOMPLETE" or "-nan", that writes another number of repetitions than
# expected, or during which the sampler saw a Runner.Worker or a second GPU process, stops the window. The sampler reads the clocks, the power and
# the temperatures of the GPU every 100 ms into window/gpu_clocks.csv.
# GUARD_ONLY=1: the guards only; nothing is created and nothing runs.
#   MODE=rehearsal|official MANIFEST=<file> BINS=<folder> FKL=<40 hex> REPO=<40 hex> [IDLE_MAX=600] [GUARD_ONLY=1] window.sh <out dir>
set -u
OUT=${1:?usage: window.sh <out dir>}
MODE=${MODE:?}; MANIFEST=${MANIFEST:?}; BINS=$(realpath "${BINS:?}"); FKL=${FKL:?}; REPO=${REPO:?}; IDLE_MAX=${IDLE_MAX:-600}
ROCM=/opt/rocm/core-10.1
KFD=/sys/class/kfd/kfd/proc
FRAME_SHA=ccfcf63168c0ed8df0776f9004d7851e315dc7bcf70422cd0c948f8318a6ad82   # E21's frame (cross-library/e21_rpp_window.sh)
CROPS="1 10 20 30 40 50 60 70 80 90 100 110 120 130 140 150"
case $MODE in rehearsal | official) ;; *) echo "MODE is rehearsal or official: not starting"; exit 1 ;; esac
( cd "$(dirname "$MANIFEST")" && sha256sum -c --quiet "$(basename "$MANIFEST")" ) || { echo "the manifest does not match: not starting"; exit 1; }
for b in benchmark_rpp_preprocessing_hip e19_crop_sweep_hip e20_reductions_hip e21_rpp_hip; do
  [ -x "$BINS/$b" ] || { echo "$BINS/$b is missing: not starting"; exit 1; }
  for c in "$FKL" "$REPO"; do strings "$BINS/$b" | grep -q -x "$c" || { echo "$b does not carry $c: not starting"; exit 1; }; done
  strings "$BINS/$b" | grep -q -E '^[0-9a-f]{40}-dirty$' && { echo "$b carries a -dirty commit: not starting"; exit 1; }
done
[ -e "$OUT" ] && { echo "$OUT exists: not starting (nothing is overwritten)"; exit 1; }
[ -d "$KFD" ] || { echo "$KFD is missing: the GPU-process guard cannot run: not starting"; exit 1; }
hwmon=""
for card in /sys/class/drm/card*/device; do
  [ "$(cat $card/vendor 2> /dev/null)" = 0x1002 ] || continue
  for h in $card/hwmon/hwmon*; do [ -e $h/freq1_input ] && { hwmon=$h; break 2; }; done
done
[ -n "$hwmon" ] || { echo "no hwmon of an AMD GPU: not starting"; exit 1; }
if [ -n "${GUARD_ONLY:-}" ]; then
  echo "guards ok at $(date -Iseconds): MODE $MODE, manifest, FKL $FKL, fkl-benchmarks $REPO, $OUT is new; Runner.Worker:" \
       "$(pgrep -x Runner.Worker > /dev/null && echo running || echo none); load $(cut -d' ' -f1-3 /proc/loadavg); GPU processes: $(ls "$KFD" | wc -l)"
  exit 0
fi
mkdir -p "$OUT/window/tmp"
OUT=$(realpath "$OUT")
cp "$0" "$OUT/window/window.sh"
cp "$MANIFEST" "$OUT/window/manifest.sha256"
exec > >(tee -a "$OUT/window/console.txt") 2>&1
SAMPLER_PID=""
trap '[ -n "$SAMPLER_PID" ] && kill $SAMPLER_PID 2> /dev/null' EXIT
busy() {   # a reason the machine is not idle, or nothing
  pgrep -x Runner.Worker > /dev/null && { echo "Runner.Worker"; return; }
  awk '{exit !($1 >= 0.8)}' /proc/loadavg && { echo "load $(cut -d' ' -f1 /proc/loadavg)"; return; }
  [ -n "$(ls "$KFD")" ] && { echo "GPU processes $(ls "$KFD" | tr '\n' ' ')"; return; }
  return 0
}
idle() {
  local waited=0 why
  while why=$(busy); [ -n "$why" ]; do
    [ $waited -ge $IDLE_MAX ] && { echo "# $(date -Iseconds) not idle after ${waited} s ($why): the window stops here"; exit 1; }
    sleep 5; waited=$((waited + 5))
  done
  WAITED=$waited
}
environment() {
  date -Iseconds; cat /proc/loadavg; uname -r
  cat $hwmon/../pp_dpm_sclk $hwmon/../pp_dpm_mclk $hwmon/../power_dpm_force_performance_level 2> /dev/null
  echo "GPU processes (amdkfd): $(ls "$KFD" | wc -l); Runner.Worker: $(pgrep -x Runner.Worker > /dev/null && echo running || echo none)"
  cat $ROCM/.info/version 2> /dev/null; sha256sum $(readlink -f $ROCM/lib/librpp.so) 2> /dev/null
  $ROCM/bin/rocminfo 2> /dev/null | grep -E 'Marketing Name|Name: +gfx' | head -n 4
  ps -eo pid,pcpu,psr,comm --sort=-pcpu | head -n 12
}
run() {   # <folder> <binary> <final line> <repetitions expected, or -> VAR=value ...
  local name=$1 bin=$2 final=$3 expected=$4; shift 4
  local dir="$OUT/$name"
  idle
  mkdir -p "$dir"
  echo "$* $bin" > "$dir/command.txt"
  local t0=$(date +%s%N)
  ( cd "$dir" && env -i HOME="$HOME" PATH=/usr/bin:/bin TMPDIR="$OUT/window/tmp" "$@" timeout -k 30 1800 "$BINS/$bin" > stdout.txt 2> stderr.txt; echo $? > exit.txt )
  local t1=$(date +%s%N) why="" n=0
  [ "$(cat "$dir/exit.txt")" = 0 ] || why="exit $(cat "$dir/exit.txt")"
  grep -q "$final" "$dir/stdout.txt" || why="$why; no line '$final'"
  grep -q '^# INCOMPLETE' "$dir"/*.csv && why="$why; an INCOMPLETE CSV"
  grep -q -- '-nan' "$dir"/*.csv && why="$why; -nan in a CSV"
  [ "$expected" != - ] && n=$(grep -c -E '^(pipeline|stencil|reduction|table3),' "$dir"/*_repetitions.csv)
  [ "$expected" = - ] && ls "$dir" | grep -q _repetitions.csv && [ "$bin" != e21_rpp_hip ] && why="$why; a file of repetitions"
  [ "$expected" != - ] && [ "$n" != "$expected" ] && why="$why; $n repetitions, not $expected"
  local bad=$(awk -F, -v a=$t0 -v b=$t1 'NR > 1 && $1 >= a && $1 <= b && ($8 == 1 || $9 > 1)' "$OUT/window/gpu_clocks.csv" | wc -l)
  [ "$bad" = 0 ] || why="$why; $bad samples saw another job"
  echo "# $(date -Iseconds) $name: $* : $(( (t1 - t0) / 1000000 )) ms after ${WAITED} s of waiting, repetitions $n, NOT STEADY $(grep -c 'NOT STEADY' "$dir/stdout.txt"), ${why:-ok}"
  [ -z "$why" ] || { echo "# $name FAILED: the window stops here"; exit 1; }
}
start() {   # <folder>: one start of every program, the printed pairs only
  run $1/pipeline benchmark_rpp_preprocessing_hip "all required numerical checks passed" 1200 E5_ALONE=0 E5_MAX_CROPS=150
  for n in $CROPS; do run $1/$(printf 'n%03d' $n) e19_crop_sweep_hip "E19 checks passed" 40 E19_ALONE=0 E19_CROPS=$n; done
  run $1/reduction e20_reductions_hip "checks passed" 640 E20_ALONE=0
  run $1/table3 e21_rpp_hip "E21 AMD rows: checks passed, timing done" 60 E21_CROPS=150 E21_FRAME="$OUT/window/frame.bin" E21_FRAME_SHA256=$FRAME_SHA
}
echo "# $(date -Iseconds) window repetitions-100 starts: MODE $MODE; FKL $FKL; fkl-benchmarks $REPO; hwmon $hwmon; load $(cut -d' ' -f1-3 /proc/loadavg)"
environment > "$OUT/window/environment-before.txt" 2>&1
( echo "time_ns,sclk_hz,mclk_hz,power_uw,temp_edge_mc,temp_junction_mc,temp_mem_mc,runner_worker,gpu_processes"
  while true; do
    r=0; pgrep -x Runner.Worker > /dev/null && r=1
    echo "$(date +%s%N),$(cat $hwmon/freq1_input),$(cat $hwmon/freq2_input),$(cat $hwmon/power1_average),$(cat $hwmon/temp1_input),$(cat $hwmon/temp2_input),$(cat $hwmon/temp3_input),$r,$(ls "$KFD" | wc -l)"
    sleep 0.1
  done ) > "$OUT/window/gpu_clocks.csv" 2> /dev/null &
SAMPLER_PID=$!
( cd "$OUT/window" && env -i HOME="$HOME" PATH=/usr/bin:/bin E21_WRITE_FRAME="$OUT/window/frame.bin" "$BINS/e21_rpp_hip" ) > "$OUT/window/frame.txt" 2>&1
[ "$(sha256sum "$OUT/window/frame.bin" | cut -d' ' -f1)" = $FRAME_SHA ] || { echo "the frame's sha256 is not E21's: the window stops here"; exit 1; }
if [ $MODE = official ]; then
  for k in 1 2 3 4 5; do start run$k; done
else
  start rehearsal/pairs
  run rehearsal/alone/pipeline benchmark_rpp_preprocessing_hip "all required numerical checks passed" - E5_ALONE=1 E5_MAX_CROPS=150 \
      E5_ONLY=rpp_crop_batch_unsplit,fastrpp_shared_once,hand_roi_halfpixel_once,fkl_fused_halfpixel_once
  for n in $CROPS; do run rehearsal/alone/$(printf 'n%03d' $n) e19_crop_sweep_hip "E19 checks passed" - E19_ALONE=1 E19_CROPS=$n; done
  run rehearsal/alone/reduction e20_reductions_hip "checks passed" - E20_ALONE=1
fi
kill $SAMPLER_PID 2> /dev/null; wait $SAMPLER_PID 2> /dev/null; SAMPLER_PID=""
environment > "$OUT/window/environment-after.txt" 2>&1
echo "# $(date -Iseconds) window repetitions-100 ended: MODE $MODE"
