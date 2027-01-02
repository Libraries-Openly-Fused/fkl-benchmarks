#!/bin/bash
# Copyright 2026 Oscar Amoros Huguet
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# The ten timed starts of e16_attention_rocm_hip: call/run1 to call/run5 for the whole call and gpu/run1 to gpu/run5 for the GPU time, in the order call/run1, gpu/run1, call/run2, ... 5 starts x 20 blocks = the
# 100 repetitions of a result. E16_ROTATE is the number of the run - 1.
#   E16_INPUT_DIR=... E16_FP8_INPUT_DIR=... E16_KERNEL_DIR=... E16_PLAN_CHOICES=... LD_LIBRARY_PATH=... [RUNS="1 2 3 4 5"] [IDLE_MAX=600] [REHEARSAL=1] run_starts.sh <build folder> <output folder, new>
# The guards are those of results/rx9060/repetitions-100/window.sh. Before every start the machine is idle: no Runner.Worker, a load average below 0.8 (1 minute), no process on the GPU (/sys/class/kfd/kfd/proc); if
# it is not idle within IDLE_MAX seconds, the script stops. Every start has a clean environment (env -i): only the variables above and E16_DIMS, E16_SEQS, E16_CAUSAL, E16_VARIANTS, E16_ITERS and E16_WARMUP_MS,
# which are for a window with a part of the rows or for a rehearsal; without REHEARSAL=1 the program must come from a clean commit. A start that does not exit 0, whose CSV holds "# INCOMPLETE", or during which the sampler saw a Runner.Worker or a second GPU process, stops the script. The sampler reads the
# clocks, the power and the temperatures of the GPU about every 145 ms into window/gpu_clocks.csv. window/files.sha256 has every file that the program loads and that is not in this repository; it is checked at the end.
set -u
: "${E16_INPUT_DIR:?}" "${E16_FP8_INPUT_DIR:?}" "${E16_KERNEL_DIR:?}" "${E16_PLAN_CHOICES:?}" "${LD_LIBRARY_PATH:?}"
BIN=$(realpath "$1")/bin; OUT=${2:?}; IDLE_MAX=${IDLE_MAX:-600}; KFD=/sys/class/kfd/kfd/proc
[ -e "$OUT" ] && { echo "$OUT exists: not starting (nothing is overwritten)"; exit 1; }
[ -d "$KFD" ] || { echo "$KFD is missing: not starting"; exit 1; }
if [ -z "${REHEARSAL:-}" ] && strings "$BIN/e16_attention_rocm_hip" | grep -q -E '^[0-9a-f]{40}-dirty$'; then echo "the program carries a -dirty commit: not starting"; exit 1; fi
hwmon=""
for card in /sys/class/drm/card*/device; do
    [ "$(cat "$card/vendor" 2> /dev/null)" = 0x1002 ] || continue
    for h in "$card"/hwmon/hwmon*; do [ -e "$h/freq1_input" ] && { hwmon=$h; break 2; }; done
done
[ -n "$hwmon" ] || { echo "no hwmon of an AMD GPU: not starting"; exit 1; }
VARIABLES=()
for name in E16_INPUT_DIR E16_FP8_INPUT_DIR E16_KERNEL_DIR E16_PLAN_CHOICES; do VARIABLES+=("$name=$(realpath "${!name}")") || exit 1; done
for name in LD_LIBRARY_PATH E16_DIMS E16_SEQS E16_CAUSAL E16_VARIANTS E16_ITERS E16_WARMUP_MS; do [ -n "${!name:-}" ] && VARIABLES+=("$name=${!name}"); done
mkdir -p "$OUT/window/tmp" "$OUT/call" "$OUT/gpu"; OUT=$(realpath "$OUT"); cp "$0" "$OUT/window/"; cp "$E16_PLAN_CHOICES" "$OUT/window/plans.tsv"
exec > >(tee -a "$OUT/window/console.txt") 2>&1
SAMPLER=""
trap '[ -n "$SAMPLER" ] && kill $SAMPLER 2> /dev/null' EXIT
busy() {   # a reason why the machine is not idle, or nothing
    pgrep -x Runner.Worker > /dev/null && { echo "Runner.Worker"; return; }
    awk '{exit !($1 >= 0.8)}' /proc/loadavg && { echo "load $(cut -d' ' -f1 /proc/loadavg)"; return; }
    [ -n "$(ls "$KFD")" ] && echo "GPU processes $(ls "$KFD" | tr '\n' ' ')"
    return 0
}
environment() {
    date -Iseconds; cat /proc/loadavg; uname -r
    cat "$hwmon"/../../pp_dpm_sclk "$hwmon"/../../pp_dpm_mclk "$hwmon"/../../power_dpm_force_performance_level "$hwmon"/power1_cap 2> /dev/null
    cat /opt/rocm/core-10.1/.info/version 2> /dev/null
    ps -eo pid,pcpu,psr,comm --sort=-pcpu | head -n 12
}
loaded() {   # the files that the program loads: its own, the libraries outside the system, the kernels
    ls "$BIN/e16_attention_rocm_hip" "$BIN/libe16_gpu_time_rocm.so"
    for file in e16_attention_rocm_hip libe16_gpu_time_rocm.so; do env -i "${VARIABLES[@]}" ldd "$BIN/$file"; done | awk '$2 == "=>" {print $3}' | grep -v '^/usr/lib\|^/lib' | sort -u
    ls "$(dirname "$(env -i "${VARIABLES[@]}" ldd "$BIN/e16_attention_rocm_hip" | awk '/libaotriton/ {print $3}')")"/aotriton.images/amd-gfx120x/flash/attn_fwd.zip
    find "$(dirname "$(env -i "${VARIABLES[@]}" ldd "$BIN/e16_attention_rocm_hip" | awk '/libmigraphx.so/ {print $3}')")" -maxdepth 1 -type f -name '*.so*' | sort   # MIGraphX opens some of them by their names
    find "$(realpath "$E16_KERNEL_DIR")"/{triton,aiter,migraphx} -type f | sort
}
start() {   # <call|gpu> <run>
    local dir="$OUT/$1/run$2" waited=0 why library=""
    while why=$(busy); [ -n "$why" ]; do
        [ $waited -ge "$IDLE_MAX" ] && { echo "# $(date -Iseconds) not idle after $waited s ($why): stopped"; exit 1; }
        sleep 5; waited=$((waited + 5))
    done
    [ "$1" = gpu ] && library=$BIN/libe16_gpu_time_rocm.so
    mkdir "$dir"
    local t0; t0=$(date +%s%N)
    ( cd "$dir" && env -i HOME="$HOME" PATH=/usr/bin:/bin TMPDIR="$OUT/window/tmp" "${VARIABLES[@]}" E16_ROTATE=$(($2 - 1)) E16_GPU_TIME="$library" "$BIN/e16_attention_rocm_hip" > stdout.txt 2> stderr.txt; echo $? > exit.txt )
    local t1; t1=$(date +%s%N); why=""
    [ "$(cat "$dir/exit.txt")" = 0 ] || why="exit $(cat "$dir/exit.txt")"
    grep -q '^# INCOMPLETE' "$dir"/*.csv && why="$why; an INCOMPLETE CSV"
    local bad; bad=$(awk -F, -v a="$t0" -v b="$t1" 'NR > 1 && $1 >= a && $1 <= b && ($8 == 1 || $9 > 1)' "$OUT/window/gpu_clocks.csv" | wc -l)
    [ "$bad" = 0 ] || why="$why; $bad samples saw another job"
    echo "# $(date -Iseconds) $1/run$2: $(((t1 - t0) / 1000000000)) s after $waited s of waiting, $(grep -h -c '^attention' "$dir"/e16_attention_rocm*_repetitions.csv | tr '\n' ' ')repetitions, ${why:-ok}"
    [ -z "$why" ] || { tail -n 5 "$dir/stderr.txt"; echo "# stopped"; exit 1; }
}
loaded | tr '\n' '\0' | xargs -0 sha256sum > "$OUT/window/files.sha256"
echo "# $(date -Iseconds) $(wc -l < "$OUT/window/files.sha256") files that the program loads are in window/files.sha256"
environment > "$OUT/window/environment-before.txt" 2>&1
( echo "time_ns,sclk_hz,mclk_hz,power_uw,temp_edge_mc,temp_junction_mc,temp_mem_mc,runner_worker,gpu_processes"
  while true; do
      r=0; pgrep -x Runner.Worker > /dev/null && r=1
      echo "$(date +%s%N),$(cat "$hwmon/freq1_input"),$(cat "$hwmon/freq2_input"),$(cat "$hwmon/power1_average"),$(cat "$hwmon/temp1_input"),$(cat "$hwmon/temp2_input"),$(cat "$hwmon/temp3_input"),$r,$(ls "$KFD" | wc -l)"
      sleep 0.1
  done ) > "$OUT/window/gpu_clocks.csv" 2> /dev/null &
SAMPLER=$!
for run in ${RUNS:-1 2 3 4 5}; do start call "$run"; start gpu "$run"; done
kill $SAMPLER; wait $SAMPLER 2> /dev/null; SAMPLER=""
environment > "$OUT/window/environment-after.txt" 2>&1
sha256sum -c --quiet "$OUT/window/files.sha256" && echo "# $(date -Iseconds) finished, the loaded files are the same as at the start"
