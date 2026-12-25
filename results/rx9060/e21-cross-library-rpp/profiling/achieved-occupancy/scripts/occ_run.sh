#!/usr/bin/env bash
# occ_run.sh <new out dir> <expected level: profile_standard|auto> <calib|program>: one rocprofv3 counter process on the RX 9060, nothing timed.
# Never changes the performance level: it only reads it before, during (the 100 ms sampler) and after, and refuses to run at another level.
set -u
OUT=$1; WANT=$2; WHAT=$3; O=/home/cudeiro/rocm-fkl-benchmarks/tmp/e21occ; W=/home/cudeiro/rocm-fkl-benchmarks/tmp/windows/e21rpp-a1a8174
D=/sys/class/drm/card1/device; LV=$D/power_dpm_force_performance_level
[ -e "$OUT" ] && { echo "$OUT exists"; exit 2; }
[ "$(cat $D/vendor) $(cat $D/device) $(basename $(readlink -f $D))" = "0x1002 0x7590 0000:0d:00.0" ] || { echo "card1 is not the RX 9060"; exit 2; }
[ "$(cat $LV)" = "$WANT" ] || { echo "level is $(cat $LV), not $WANT: not running"; exit 2; }
exec 9> /home/cudeiro/rocm-fkl-benchmarks/tmp/.gpu-window.lock; flock -n 9 || { echo "another window holds the lock"; exit 2; }
idle() { ! pgrep -x Runner.Worker > /dev/null && [ "$(ls /sys/class/kfd/kfd/proc | wc -l)" = 0 ] && awk '{exit !($1 < 0.5)}' /proc/loadavg; }
for i in $(seq 1 90); do idle && break; [ $i = 90 ] && { echo "not idle for 900 s: not running"; exit 2; }; sleep 10; done
mkdir -p "$OUT/tmp"; H=$(ls -d $D/hwmon/hwmon* | head -1); { date +%FT%T%:z; echo "level before: $(cat $LV)"; } > "$OUT/state.txt"
if [ "$WHAT" = calib ]; then BIN=$O/occ_calib; ARGS="5000 ${CALIB_ITER:-1000000}"; EXTRA=(); PMC2=()
else BIN=$W/build/bin/e21_rpp_hip; ARGS=""; EXTRA=(E21_FRAME=$W/window-out/frame.bin E21_FRAME_SHA256=ccfcf63168c0ed8df0776f9004d7851e315dc7bcf70422cd0c948f8318a6ad82); PMC2=(--hip-runtime-trace --marker-trace); fi
sha256sum $BIN >> "$OUT/state.txt"
( echo time_ns,level,sclk_hz,mclk_hz,runner,gpu_processes; while :; do echo "$(date +%s%N),$(cat $LV),$(cat $H/freq1_input),$(cat $H/freq2_input),$(pgrep -cx Runner.Worker),$(ls /sys/class/kfd/kfd/proc | wc -l)"; sleep 0.1; done ) > "$OUT/sampler.csv" 2> /dev/null & S=$!
trap 'kill $S 2>/dev/null' EXIT
(cd "$OUT" && env -i HOME=$HOME PATH=/usr/bin:/bin TMPDIR="$OUT/tmp" "${EXTRA[@]}" timeout 900 /opt/rocm/core-10.1/bin/rocprofv3 --pmc SQ_WAVE_CYCLES SQ_BUSY_CYCLES GRBM_GUI_ACTIVE \
  GRBM_COUNT SQ_WAVES --kernel-trace "${PMC2[@]}" --output-format csv -d "$OUT/trace" -o e21rpp -- $BIN $ARGS > stdout.txt 2> stderr.txt); rc=$?
kill $S 2>/dev/null; { echo "exit $rc"; echo "level after: $(cat $LV)"; date +%FT%T%:z; } >> "$OUT/state.txt"; cat "$OUT/state.txt"
python3 -I - "$OUT/sampler.csv" <<'PY'
import csv,statistics,sys
r=list(csv.DictReader(open(sys.argv[1]))); s=[int(x['sclk_hz'])/1e6 for x in r]; m=[int(x['mclk_hz'])/1e6 for x in r]
print(len(r),'samples; levels',{x['level'] for x in r},'runner max',max(int(x['runner']) for x in r),'gpu processes max',max(int(x['gpu_processes']) for x in r),
      '; sclk MHz min/median/max',min(s),statistics.median(s),max(s),'; mclk',min(m),statistics.median(m),max(m))
PY
exit $rc
