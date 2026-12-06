#!/usr/bin/env bash
# window-dumps.sh <out dir> <dump dir>: the dump check of the E19 crop sweep re-time after the pin move to FKL 94fd215 (the merge of
# FKL #446, StencilDPP; fkl-benchmarks #97). It is ../e19-crop-sweep-retime-aa5a538/window-dumps.sh with only comments changed: the checks
# step of results/rx9060/e19-crop-sweep-phase1/window-checks.sh and of ../e19-crop-sweep-retime-304492a/dump-check/window-dumps.sh, for one
# binary: at each of the 16 N, in ascending order, one run with the checks only (E19_NO_TIMING=1: nothing is timed) and
# E19_DUMP=<dump dir>/nNNN, which writes the run's five tensors (rpp_grey.u8, rpp_box.u8, rpp_tensor.f32, fkl_loop_tensor.f32,
# fkl_batch_tensor.f32). After the window, analysis/post_window.sh (its step 4) compares them with the record's dumps (tmp/e19sweep/dumps, whose sha256 are
# results/rx9060/e19-crop-sweep-phase1/analysis/dump-sha256.txt) and writes the differences CSV.
# Guards, before anything is created: those of window.sh (the manifest; BIN e19_crop_sweep_hip with the sha256 SHA, carrying FKL and REPO, no
# -dirty commit), and the output folder and the dump folder are new. Before every run (all 16) the machine is idle (no Runner.Worker, a load
# average below 0.8, an empty amdkfd process list); if it is not idle within IDLE_MAX seconds (default 600) the window stops there. A failed
# step ends the window: a run that does not exit 0 with "E19 checks passed", whose CSVs hold "# INCOMPLETE" or "-nan", that wrote fewer than
# the five tensors, or during which the sampler saw a Runner.Worker or another GPU process, stops it.
# GUARD_ONLY=1: the guards only; nothing is created and nothing runs. ROCMINFO names rocminfo (default: ROCm 10.1's); only a mock, which must
# not open the GPU, sets it to a stub. The launch script unsets it.
#   MANIFEST=<file> BIN=<e19_crop_sweep_hip> SHA=<sha256> FKL=<40 hex> REPO=<40 hex> [IDLE_MAX=600] [GUARD_ONLY=1] window-dumps.sh <out> <dumps>
set -u
OUT=${1:?usage: window-dumps.sh <out dir> <dump dir>}; DUMPS=${2:?usage: window-dumps.sh <out dir> <dump dir>}
MANIFEST=${MANIFEST:?}; BIN=${BIN:?}; SHA=${SHA:?}; FKL=${FKL:?}; REPO=${REPO:?}; IDLE_MAX=${IDLE_MAX:-600}
ROCMINFO=${ROCMINFO:-/opt/rocm/core-10.1/bin/rocminfo}
NS=/home/cudeiro/rocm-fkl-benchmarks/tmp
SWEEP="1 10 20 30 40 50 60 70 80 90 100 110 120 130 140 150"
KFD=/sys/class/kfd/kfd/proc
NAME="e19-crop-sweep-retime-${FKL:0:7} dump check"
export TMPDIR=$NS/sys LD_LIBRARY_PATH=/opt/rocm/core-10.1/lib:${LD_LIBRARY_PATH:-}
unset E19_CROPS E19_ONLY E19_NO_TIMING E19_PROFILE E19_SPIN_US E19_CLOCK_WARMUP_MS E19_DUMP
( cd "$(dirname "$MANIFEST")" && sha256sum -c --quiet "$(basename "$MANIFEST")" ) || { echo "the manifest does not match: not starting"; exit 1; }
[ "$(basename "$BIN")" = e19_crop_sweep_hip ] || { echo "$BIN is not e19_crop_sweep_hip: not starting"; exit 1; }
echo "$SHA  $BIN" | sha256sum -c --quiet || { echo "$BIN does not have the sha256 $SHA: not starting"; exit 1; }
strings "$BIN" | grep -q -x "$FKL" || { echo "$BIN does not carry FKL $FKL: not starting"; exit 1; }
strings "$BIN" | grep -q -x "$REPO" || { echo "$BIN does not carry fkl-benchmarks $REPO: not starting"; exit 1; }
strings "$BIN" | grep -q -E '^[0-9a-f]{40}-dirty$' && { echo "$BIN carries a -dirty commit: not starting"; exit 1; }
[ -e "$OUT" ] && { echo "$OUT exists: not starting (nothing is overwritten)"; exit 1; }
[ -e "$DUMPS" ] && { echo "$DUMPS exists: not starting (nothing is overwritten)"; exit 1; }
[ -d "$KFD" ] || { echo "$KFD is missing: the GPU-process guard cannot run: not starting"; exit 1; }
if [ -n "${GUARD_ONLY:-}" ]; then
  echo "guards ok at $(date -Iseconds): manifest, $BIN $SHA, FKL $FKL, fkl-benchmarks $REPO, $OUT and $DUMPS are new; Runner.Worker:" \
       "$(pgrep -x Runner.Worker > /dev/null && echo running || echo none); load $(cut -d' ' -f1-3 /proc/loadavg);" \
       "GPU processes: $(ls "$KFD" | wc -l)"
  exit 0
fi
mkdir -p "$OUT" "$DUMPS"
exec > >(tee -a "$OUT/window-console.txt") 2>&1
cp "$0" "$OUT/window-dumps.sh"
cp "$MANIFEST" "$OUT/manifest.sha256"
SAMPLER_PID=""
trap '[ -n "$SAMPLER_PID" ] && kill $SAMPLER_PID 2> /dev/null' EXIT
busy() {
  pgrep -x Runner.Worker > /dev/null && { echo "Runner.Worker"; return; }
  awk '{exit !($1 >= 0.8)}' /proc/loadavg && { echo "load $(cut -d' ' -f1 /proc/loadavg)"; return; }
  [ -n "$(ls "$KFD")" ] && { echo "GPU processes $(ls "$KFD" | tr '\n' ' ')"; return; }
  return 0
}
idle() {
  local waited=0 why
  while why=$(busy); [ -n "$why" ]; do
    [ $waited -ge $IDLE_MAX ] && { echo "# $(date -Iseconds) not idle after ${waited} s ($why; loadavg $(cut -d' ' -f1-3 /proc/loadavg)): the window stops here"; exit 1; }
    sleep 15; waited=$((waited + 15))
  done
  echo "  idle after ${waited} s wait; loadavg $(cut -d' ' -f1-3 /proc/loadavg)"
}
hwmon=""
for card in /sys/class/drm/card*/device; do
  [ "$(cat $card/vendor 2> /dev/null)" = 0x1002 ] || continue
  for h in $card/hwmon/hwmon*; do [ -e $h/freq1_input ] && { hwmon=$h; break 2; }; done
done
echo "# $(date -Iseconds) GPU window $NAME starts; $BIN $SHA; FKL $FKL; fkl-benchmarks $REPO; dumps $DUMPS; hwmon ${hwmon:-none}; rocminfo $ROCMINFO; load $(cut -d' ' -f1-3 /proc/loadavg)"
{ date -Iseconds; cat /proc/loadavg; ps -eo pid,pcpu,psr,comm,args --sort=-pcpu | head -16 | cut -c1-150
  echo "environment variables naming HIP/HSA/ROC/AMD/kernarg: $(env | grep -c -i -E '^(HIP|HSA|ROC|AMD)_|kernarg')"
  echo "GPU processes (amdkfd): $(ls "$KFD" | wc -l)"
  $ROCMINFO 2> /dev/null | grep -E 'Marketing Name|Name: +gfx' | head -4; } > "$OUT/environment-before.txt" 2>&1
( echo "time_ns,sclk_hz,mclk_hz,power_uw,temp_edge_mc,temp_junction_mc,temp_mem_mc,runner_worker,gpu_processes"
  while true; do
    r=0; pgrep -x Runner.Worker > /dev/null && r=1
    if [ -n "$hwmon" ]; then
      echo "$(date +%s%N),$(cat $hwmon/freq1_input),$(cat $hwmon/freq2_input 2> /dev/null),$(cat $hwmon/power1_average 2> /dev/null),$(cat $hwmon/temp1_input 2> /dev/null),$(cat $hwmon/temp2_input 2> /dev/null),$(cat $hwmon/temp3_input 2> /dev/null),$r,$(ls "$KFD" | wc -l)"
    else
      echo "$(date +%s%N),,,,,,,$r,$(ls "$KFD" | wc -l)"
    fi
    sleep 0.1
  done ) > "$OUT/gpu_clocks.csv" 2> /dev/null &
SAMPLER_PID=$!
run() {   # <run folder> <N>: one check run of BIN at N crops, dumping its tensors into $DUMPS/nNNN
  local name=$1 n=$2
  local dir="$OUT/$name"; mkdir -p "$dir"
  local dumpdir="$DUMPS/$(printf 'n%03d' $n)"; mkdir -p "$dumpdir"
  idle
  local start=$(date +%s%N)
  echo "# $(date -Iseconds) $name E19_CROPS=$n E19_NO_TIMING=1 E19_DUMP=$dumpdir"
  ( cd "$dir" && env E19_CROPS=$n E19_NO_TIMING=1 E19_DUMP="$dumpdir" timeout 300 "$BIN" > stdout.txt 2> stderr.txt; echo $? > exit_code.txt )
  local end=$(date +%s%N)
  local incomplete=$(grep -l '^# INCOMPLETE' "$dir"/*.csv 2> /dev/null | wc -l) nan=$(grep -l -- '-nan' "$dir"/*.csv 2> /dev/null | wc -l)
  local dumped=$(ls "$dumpdir" 2> /dev/null | grep -c -E '^(rpp_grey\.u8|rpp_box\.u8|rpp_tensor\.f32|fkl_loop_tensor\.f32|fkl_batch_tensor\.f32)$')
  local runners=$(awk -F, -v a=$start -v b=$end 'NR > 1 && $1 >= a && $1 <= b && $8 == 1' "$OUT/gpu_clocks.csv" | wc -l)
  local others=$(awk -F, -v a=$start -v b=$end 'NR > 1 && $1 >= a && $1 <= b && $9 > 1' "$OUT/gpu_clocks.csv" | wc -l)
  local after=$(busy)
  echo "# $(date -Iseconds) $name exit $(cat "$dir/exit_code.txt") after $(( (end - start) / 1000000000 )) s; csv $(ls "$dir" | grep -c '\.csv$');" \
       "INCOMPLETE in: $incomplete; -nan in: $nan; checks: $(grep -c 'E19 checks passed' "$dir/stdout.txt"); tensors dumped: $dumped;" \
       "samples with a Runner.Worker: $runners, with another GPU process: $others; after the run: ${after:-idle}"
  if [ "$(cat "$dir/exit_code.txt")" != 0 ] || ! grep -q 'E19 checks passed' "$dir/stdout.txt" || [ "$incomplete" != 0 ] || [ "$nan" != 0 ] ||
     [ "$dumped" != 5 ] || [ "$runners" != 0 ] || [ "$others" != 0 ] || [ -n "$(echo "$after" | grep -v '^load')" ]; then
    echo "# $(date -Iseconds) $name FAILED: the window stops here"
    exit 1
  fi
}
echo "# $(date -Iseconds) checks start"
for n in $SWEEP; do run "check/$(printf 'n%03d' $n)" $n; done
echo "# $(date -Iseconds) checks ended"
kill $SAMPLER_PID 2> /dev/null; wait $SAMPLER_PID 2> /dev/null
{ date -Iseconds; cat /proc/loadavg; ps -eo pid,pcpu,psr,comm,args --sort=-pcpu | head -16 | cut -c1-150; } > "$OUT/environment-after.txt" 2>&1
echo "# $(date -Iseconds) GPU window $NAME ended"
