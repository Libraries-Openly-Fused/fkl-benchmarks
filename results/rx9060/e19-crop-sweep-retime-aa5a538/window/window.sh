#!/usr/bin/env bash
# window.sh <out dir>: the E19 crop sweep re-time on the RX 9060 after the pin move to FKL aa5a538 (FKL #445, fk::RoundCast; fkl-benchmarks
# #88: E19's 8-bit grey with RoundCast<float, uchar> instead of SaturateCast<float, uchar>), with Oscar's rule of 2026-11-28 (relayed by the
# coordinator session): the binary is built from fkl-benchmarks MAIN, from a clean checkout, after the merges. One binary, compared after the
# window with the 9139ee0 re-time (results/rx9060/e19-crop-sweep-retime-9139ee0/), the 304492a re-time
# (results/rx9060/e19-crop-sweep-retime-304492a/, its B) and the record (results/rx9060/e19-crop-sweep/).
# This script is ../e19-crop-sweep-retime-9139ee0/window.sh with only comments changed. The protocol and the guards are the same, and so is
# the program (e19_crop_sweep_hip) apart from #88's grey, so the four states compare.
# The protocol is the record's own (results/rx9060/e19-crop-sweep/window.sh): a sweep is 16 processes, one per N, in ascending order
# (E19_CROPS = 1, 10, 20, ..., 150), each a complete run: the checks, then the 2 s clock warm-up spin (E19_CLOCK_WARMUP_MS at its default),
# then the timing of every row in E19's order (fkl_loop, fkl_batch, rpp; whole_call, then kernel_only), with sclk before and after every
# interval. fkl_loop is timed for the order only. The sweeps, with the record's folder names, in this order:
#   1. warmup: not used;
#   2. quiet-run1, quiet-run2, quiet-run3: the three sweeps whose times are used;
#   3. rocprofv3: one sweep under the record's rocprofv3 command (kernel, HIP runtime, ROCTx, memory copy and allocation traces); its times
#      are not used, only the kernels of every call and the spin coverage of the kernel_only interval.
# The summary is made after the window, without the GPU, with the record's scripts (analysis/post_window.sh of this folder).
# Guards (those of ../e19-crop-sweep-retime-9139ee0/window.sh, which are ../e19-crop-sweep-retime-304492a/window.sh's for one binary), before
# anything is created:
#   - every file of MANIFEST (sha256sum format) has its sha256;
#   - BIN is e19_crop_sweep_hip with the sha256 SHA, carries the FKL commit FKL and the fkl-benchmarks commit REPO, and no -dirty commit;
#   - the output folder is new.
# Before every run (all 80) the machine is idle: no Runner.Worker, a load average below 0.8 (1 minute), and no process holding the GPU (the
# amdkfd process list, /sys/class/kfd/kfd/proc, is empty). If it is not idle within IDLE_MAX seconds (default 600) the window stops there.
# A failed step ends the window: a run that does not exit 0 with "E19 checks passed", whose CSVs hold "# INCOMPLETE" or "-nan", or during
# which the sampler saw a Runner.Worker or another GPU process (as in the E20 window), stops it, and nothing after it runs.
# Throughout the window the GPU's graphics and memory clocks (hwmon freq1_input, freq2_input), its average power (power1_average,
# microwatts), its edge, junction and memory temperatures (temp1-3_input, millidegrees), whether a Runner.Worker runs and the number of GPU
# processes are read every 100 ms into gpu_clocks.csv.
# GUARD_ONLY=1: the guards only (and the machine's state now); nothing is created and nothing runs.
# ROCMINFO and ROCPROF name rocminfo and rocprofv3 (default: ROCm 10.1's); only a mock of this script, which must not open the GPU, sets
# them to stubs. The launch script unsets both.
#   MANIFEST=<file> BIN=<e19_crop_sweep_hip> SHA=<sha256> FKL=<40 hex> REPO=<40 hex> [IDLE_MAX=600] [GUARD_ONLY=1] window.sh <out dir>
set -u
OUT=${1:?usage: window.sh <out dir>}
MANIFEST=${MANIFEST:?}; BIN=${BIN:?}; SHA=${SHA:?}; FKL=${FKL:?}; REPO=${REPO:?}; IDLE_MAX=${IDLE_MAX:-600}
ROCMINFO=${ROCMINFO:-/opt/rocm/core-10.1/bin/rocminfo}; ROCPROF=${ROCPROF:-/opt/rocm/core-10.1/bin/rocprofv3}
NS=/home/cudeiro/rocm-fkl-benchmarks/tmp
SWEEP="1 10 20 30 40 50 60 70 80 90 100 110 120 130 140 150"
KFD=/sys/class/kfd/kfd/proc
NAME="e19-crop-sweep-retime-${FKL:0:7}"
export TMPDIR=$NS/sys LD_LIBRARY_PATH=/opt/rocm/core-10.1/lib:${LD_LIBRARY_PATH:-}
unset E19_CROPS E19_ONLY E19_NO_TIMING E19_PROFILE E19_SPIN_US E19_CLOCK_WARMUP_MS E19_DUMP
( cd "$(dirname "$MANIFEST")" && sha256sum -c --quiet "$(basename "$MANIFEST")" ) || { echo "the manifest does not match: not starting"; exit 1; }
[ "$(basename "$BIN")" = e19_crop_sweep_hip ] || { echo "$BIN is not e19_crop_sweep_hip: not starting"; exit 1; }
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
echo "# $(date -Iseconds) GPU window $NAME starts; $BIN $SHA; FKL $FKL; fkl-benchmarks $REPO; hwmon ${hwmon:-none}; rocminfo $ROCMINFO; rocprofv3 $ROCPROF; load $(cut -d' ' -f1-3 /proc/loadavg)"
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
run() {   # <run folder> <prefix command, or -> [VAR=value ...]: one complete run of BIN
  local name=$1 prefix=$2; shift 2
  [ "$prefix" = "-" ] && prefix=""
  local dir="$OUT/$name"; mkdir -p "$dir"
  idle
  local start=$(date +%s%N)
  echo "# $(date -Iseconds) $name $prefix $*"
  ( cd "$dir" && env "$@" timeout 300 $prefix "$BIN" > stdout.txt 2> stderr.txt; echo $? > exit_code.txt )
  local end=$(date +%s%N)
  local incomplete=$(grep -l '^# INCOMPLETE' "$dir"/*.csv 2> /dev/null | wc -l) nan=$(grep -l -- '-nan' "$dir"/*.csv 2> /dev/null | wc -l)
  # what the sampler saw during the run: a CI job, or a GPU process other than the run's own (the run holds one; rocprofv3's run as well)
  local runners=$(awk -F, -v a=$start -v b=$end 'NR > 1 && $1 >= a && $1 <= b && $8 == 1' "$OUT/gpu_clocks.csv" | wc -l)
  local others=$(awk -F, -v a=$start -v b=$end 'NR > 1 && $1 >= a && $1 <= b && $9 > 1' "$OUT/gpu_clocks.csv" | wc -l)
  local after=$(busy)
  echo "# $(date -Iseconds) $name exit $(cat "$dir/exit_code.txt") after $(( (end - start) / 1000000000 )) s; csv $(ls "$dir" | grep -c '\.csv$');" \
       "INCOMPLETE in: $incomplete; -nan in: $nan; checks: $(grep -c 'E19 checks passed' "$dir/stdout.txt");" \
       "samples with a Runner.Worker: $runners, with another GPU process: $others; after the run: ${after:-idle}"
  # a failed step ends the window
  if [ "$(cat "$dir/exit_code.txt")" != 0 ] || ! grep -q 'E19 checks passed' "$dir/stdout.txt" || [ "$incomplete" != 0 ] || [ "$nan" != 0 ] ||
     [ "$runners" != 0 ] || [ "$others" != 0 ] || [ -n "$(echo "$after" | grep -v '^load')" ]; then
    echo "# $(date -Iseconds) $name FAILED: the window stops here"
    exit 1
  fi
}
sweep() {   # <sweep folder> <prefix command, or ->: the 16 N in ascending order
  local name=$1 prefix=$2
  echo "# $(date -Iseconds) sweep $name starts"
  for n in $SWEEP; do run "$name/$(printf 'n%03d' $n)" "$prefix" E19_CROPS=$n; done
  echo "# $(date -Iseconds) sweep $name ended"
}
TRACE="$ROCPROF --kernel-trace --memory-copy-trace --memory-allocation-trace --hip-runtime-trace --marker-trace --output-format csv -d trace -o e19 --"
sweep warmup -
for k in 1 2 3; do sweep quiet-run$k -; done
sweep rocprofv3 "$TRACE"
kill $SAMPLER_PID 2> /dev/null; wait $SAMPLER_PID 2> /dev/null
{ date -Iseconds; cat /proc/loadavg; ps -eo pid,pcpu,psr,comm,args --sort=-pcpu | head -16 | cut -c1-150; } > "$OUT/environment-after.txt" 2>&1
echo "# $(date -Iseconds) GPU window $NAME ended"
