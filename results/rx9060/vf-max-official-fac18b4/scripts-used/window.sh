#!/usr/bin/env bash
# window.sh <out dir>: the official VF-MAX run on the RX 9060 (System 5): vf_max_speedup_hip (fkl-self/vfmax/vf_max_speedup.h), built from
# fkl-benchmarks MAIN from a clean checkout, all 11 points (2 ... 15002), every side timed (VFMAX_TIME=1), twice:
#   run1: the sides of each point in the order fused, unfused (the default);
#   run2: VFMAX_UNFUSED_FIRST=1, the unfused side first.
# Each run does the bitwise checks of every point before its timing (the program's own). It runs only on Oscar's order, through the
# coordinator session. The guards and the clock logging are those of the E19 windows (results/rx9060/e19-crop-sweep-retime-94fd215/window.sh):
# Guards, before anything is created:
#   - every file of MANIFEST (sha256sum format) has its sha256;
#   - BIN is vf_max_speedup_hip with the sha256 SHA, carries the FKL commit FKL and the fkl-benchmarks commit REPO, and no -dirty commit;
#   - the output folder is new.
# Before each run the machine is idle: no Runner.Worker, a load average below 0.8 (1 minute), and no process holding the GPU (the amdkfd
# process list, /sys/class/kfd/kfd/proc, is empty); if it is not idle within IDLE_MAX seconds (default 600) the window stops there.
# A failed step ends the window: a run that does not exit 0 with "all checks passed", that writes fewer than the 4 CSVs, whose CSVs hold
# "# INCOMPLETE" or "-nan", or during which the sampler saw a Runner.Worker or another GPU process, stops it, and nothing after it runs.
# Throughout the window the GPU's graphics and memory clocks (hwmon freq1_input, freq2_input), its average power, its edge, junction and memory
# temperatures, whether a Runner.Worker runs and the number of GPU processes are read every 100 ms into gpu_clocks.csv.
# GUARD_ONLY=1: the guards only (and the machine's state now); nothing is created and nothing runs.
# ROCMINFO names rocminfo (default: ROCm 10.1's); only a mock of this script, which must not open the GPU, sets it to a stub. The launch
# script unsets it.
#   MANIFEST=<file> BIN=<vf_max_speedup_hip> SHA=<sha256> FKL=<40 hex> REPO=<40 hex> [IDLE_MAX=600] [GUARD_ONLY=1] window.sh <out dir>
set -u
OUT=${1:?usage: window.sh <out dir>}
MANIFEST=${MANIFEST:?}; BIN=${BIN:?}; SHA=${SHA:?}; FKL=${FKL:?}; REPO=${REPO:?}; IDLE_MAX=${IDLE_MAX:-600}
ROCMINFO=${ROCMINFO:-/opt/rocm/core-10.1/bin/rocminfo}
NS=/home/cudeiro/rocm-fkl-benchmarks/tmp
KFD=/sys/class/kfd/kfd/proc
NAME="vf-max-speedup-${REPO:0:7}"
export TMPDIR=$NS/sys LD_LIBRARY_PATH=/opt/rocm/core-10.1/lib:${LD_LIBRARY_PATH:-}
unset VFMAX_TIME VFMAX_REPS VFMAX_UNFUSED_FIRST VFMAX_ONLY_OPS
( cd "$(dirname "$MANIFEST")" && sha256sum -c --quiet "$(basename "$MANIFEST")" ) || { echo "the manifest does not match: not starting"; exit 1; }
[ "$(basename "$BIN")" = vf_max_speedup_hip ] || { echo "$BIN is not vf_max_speedup_hip: not starting"; exit 1; }
echo "$SHA  $BIN" | sha256sum -c --quiet || { echo "$BIN does not have the sha256 $SHA: not starting"; exit 1; }
strings "$BIN" | grep -q -x "$FKL" || { echo "$BIN does not carry FKL $FKL: not starting"; exit 1; }
strings "$BIN" | grep -q -x "$REPO" || { echo "$BIN does not carry fkl-benchmarks $REPO: not starting"; exit 1; }
strings "$BIN" | grep -q -E '^[0-9a-f]{40}-dirty$' && { echo "$BIN carries a -dirty commit: not starting"; exit 1; }
[ -e "$OUT" ] && { echo "$OUT exists: not starting (nothing is overwritten)"; exit 1; }
[ -d "$KFD" ] || { echo "$KFD is missing: the GPU-process guard cannot run: not starting"; exit 1; }
if [ -n "${GUARD_ONLY:-}" ]; then
  echo "guards ok at $(date -Iseconds): manifest, $BIN $SHA, FKL $FKL, fkl-benchmarks $REPO, $OUT is new; Runner.Worker:" \
       "$(pgrep -x Runner.Worker > /dev/null && echo running || echo none); load $(cut -d' ' -f1-3 /proc/loadavg);" \
       "GPU processes: $(ls "$KFD" | wc -l)"
  exit 0
fi
mkdir -p "$OUT"
exec > >(tee -a "$OUT/window-console.txt") 2>&1
cp "$0" "$OUT/window.sh"
cp "$MANIFEST" "$OUT/manifest.sha256"
SAMPLER_PID=""
trap '[ -n "$SAMPLER_PID" ] && kill $SAMPLER_PID 2> /dev/null' EXIT
busy() {   # a reason the machine is not idle, or nothing
  pgrep -x Runner.Worker > /dev/null && { echo "Runner.Worker"; return; }
  awk '{exit !($1 >= 0.8)}' /proc/loadavg && { echo "load $(cut -d' ' -f1 /proc/loadavg)"; return; }
  [ -n "$(ls "$KFD")" ] && { echo "GPU processes $(ls "$KFD" | tr '\n' ' ')"; return; }
  return 0
}
idle() {   # no Runner.Worker, a load average below 0.8 (1 minute), no process holding the GPU; the window stops after IDLE_MAX s of waiting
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
echo "# $(date -Iseconds) GPU window $NAME starts; $BIN $SHA; FKL $FKL; fkl-benchmarks $REPO; hwmon ${hwmon:-none}; rocminfo $ROCMINFO; load $(cut -d' ' -f1-3 /proc/loadavg)"
{ date -Iseconds; cat /proc/loadavg; ps -eo pid,pcpu,psr,comm,args --sort=-pcpu | head -16 | cut -c1-150
  echo "environment variables naming HIP/HSA/ROC/AMD/kernarg/VFMAX: $(env | grep -c -i -E '^(HIP|HSA|ROC|AMD|VFMAX)_|kernarg')"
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
run() {   # <run folder> [VAR=value ...]: one complete run of BIN (the checks of every point, then its timing)
  local name=$1; shift
  local dir="$OUT/$name"; mkdir -p "$dir"
  idle
  local start=$(date +%s%N)
  echo "# $(date -Iseconds) $name VFMAX_TIME=1 $*"
  ( cd "$dir" && env VFMAX_TIME=1 "$@" timeout 2400 "$BIN" > stdout.txt 2> stderr.txt; echo $? > exit_code.txt )
  local end=$(date +%s%N)
  local csvs=$(ls "$dir" | grep -c '\.csv$')
  local incomplete=$(grep -l '^# INCOMPLETE' "$dir"/*.csv 2> /dev/null | wc -l) nan=$(grep -l -- '-nan' "$dir"/*.csv 2> /dev/null | wc -l)
  # what the sampler saw during the run: a CI job, or a GPU process other than the run's own
  local runners=$(awk -F, -v a=$start -v b=$end 'NR > 1 && $1 >= a && $1 <= b && $8 == 1' "$OUT/gpu_clocks.csv" | wc -l)
  local others=$(awk -F, -v a=$start -v b=$end 'NR > 1 && $1 >= a && $1 <= b && $9 > 1' "$OUT/gpu_clocks.csv" | wc -l)
  local after=$(busy)
  echo "# $(date -Iseconds) $name exit $(cat "$dir/exit_code.txt") after $(( (end - start) / 1000000000 )) s; csv $csvs;" \
       "INCOMPLETE in: $incomplete; -nan in: $nan; checks: $(grep -c 'all checks passed' "$dir/stdout.txt");" \
       "samples with a Runner.Worker: $runners, with another GPU process: $others; after the run: ${after:-idle}"
  # a failed step ends the window
  if [ "$(cat "$dir/exit_code.txt")" != 0 ] || ! grep -q 'all checks passed' "$dir/stdout.txt" || [ "$csvs" != 4 ] || [ "$incomplete" != 0 ] ||
     [ "$nan" != 0 ] || [ "$runners" != 0 ] || [ "$others" != 0 ] || [ -n "$(echo "$after" | grep -v '^load')" ]; then
    echo "# $(date -Iseconds) $name FAILED: the window stops here"
    exit 1
  fi
}
run run1
run run2 VFMAX_UNFUSED_FIRST=1
kill $SAMPLER_PID 2> /dev/null; wait $SAMPLER_PID 2> /dev/null
{ date -Iseconds; cat /proc/loadavg; ps -eo pid,pcpu,psr,comm,args --sort=-pcpu | head -16 | cut -c1-150; } > "$OUT/environment-after.txt" 2>&1
echo "# $(date -Iseconds) GPU window $NAME ended"
