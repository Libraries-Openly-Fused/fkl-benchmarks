#!/bin/bash
# The mock tests of the VF-MAX-OFFICIAL window script (no GPU): mock/window-mock.sh (a byte-identical copy of ../window.sh) with
# MOCK=mock/vfmax.def, one test after the other, each with its own folder mock/out/<round>-<test>/. Usage: run_mock_tests.sh <round>
# Every test states the outcome it expects (exit code and a line of the call's output); the summary is mock/<round>-summary.txt.
# Processes this script starts (fake nvcc, a fake GPU program) are its own, stopped by their PID.
set -u
M=/home/oscar/tfkl-bench/scratch/vf-max-official/mock; S=/home/oscar/tfkl-bench/scratch/vf-max-official
R=${1:?round}
[ -e $M/$R-summary.txt ] && { echo "$M/$R-summary.txt exists"; exit 1; }
cmp -s $M/window-mock.sh $S/window.sh || { echo "window-mock.sh is not a copy of window.sh"; exit 1; }
cmp -s $M/run_check.py $S/run_check.py || { echo "mock/run_check.py is not a copy of run_check.py"; exit 1; }
PASS=0; FAILN=0
note() { echo "$*" | tee -a $M/$R-summary.txt; }
# setup <test> [binset] [tamper]: flags folder, the test's manifest of the 4 mock files and its sha256
setup() {
  local name=$R-$1 bs=${2:-ok} tamper=${3:-}
  [ -e $M/out/$name ] && { echo "$M/out/$name exists"; exit 1; }
  mkdir -p $M/out/$name/flags $M/rec/$name
  [ $bs != ok ] && echo $bs > $M/out/$name/flags/binset
  sha256sum $M/bin/$bs/build/bin/vf_max_speedup_cu $M/run_check.py $M/lib/libopencv_core.so.4.14.0 $M/lib/libopencv_cudaarithm.so.4.14.0 > $M/rec/$name/window-files.sha256
  if [ -n "$tamper" ]; then sed -i "s#^[0-9a-f]\{64\}  $M/run_check.py#$(printf '0%.0s' $(seq 64))  $M/run_check.py#" $M/rec/$name/window-files.sha256; fi
  sha256sum < $M/rec/$name/window-files.sha256 | cut -c1-64 > $M/rec/$name/manifest-sha256.txt
}
# start_window <test> [env...]: the mock window in the background; WPID
start_window() {
  local name=$R-$1; shift
  env TEST=$name MOCK=$M/vfmax.def "$@" bash $M/window-mock.sh > $M/out/$name/call.txt 2>&1 &
  WPID=$!
}
# wait_for <file> <seconds>
wait_for() { local i=0; while [ ! -e $1 ] && [ $i -lt $(( $2 * 10 )) ]; do sleep 0.1; i=$((i + 1)); done; [ -e $1 ]; }
# expect <test> <exit code> <regex of a line of call.txt>
expect() {
  local name=$R-$1 want=$2 re=$3 rc
  wait $WPID; rc=$?
  if [ "$rc" = "$want" ] && grep -q -E "$re" $M/out/$name/call.txt; then PASS=$((PASS + 1)); note "PASS $1: exit $rc, '$(grep -m1 -E "$re" $M/out/$name/call.txt | cut -c1-200)'"
  else FAILN=$((FAILN + 1)); note "FAIL $1: exit $rc (want $want); no line /$re/ in $M/out/$name/call.txt"; fi
}
note "# $(date -Iseconds) mock round $R; window.sh sha256 $(sha256sum < $S/window.sh | cut -c1-64)"

# 1. ok: both runs, ended; the stub's tagged child under /build/bin/ and its tagged GPU entry are seen by busy_processes / the nvidia-smi stub
#    but not flagged
setup ok
start_window ok
( n=$R-ok; source $M/scripts/quiet_check.sh; for i in $(seq 1 300); do
    busy_processes | grep -E '/build/bin/vfmax_child' | sed "s/^/$(date +%T) busy: /" >> $M/out/$n/evidence.txt
    TEST=$n $M/bin/nvidia-smi -i 1 --query-compute-apps=pid,process_name --format=csv,noheader | sed "s/^/$(date +%T) gpu: /" >> $M/out/$n/evidence.txt
    kill -0 $WPID 2> /dev/null || break; sleep 0.5; done ) &
EPID=$!
expect ok 0 'GPU window vf-max-official ended \(GPU steps\)'
wait $EPID
n=$R-ok; d=$M/out/$n/window
ev_busy=$(grep -c ' busy: ' $M/out/$n/evidence.txt); ev_gpu=$(grep -c ' gpu: ' $M/out/$n/evidence.txt)
mon=$(cat $d/fused-first/monitor.txt $d/unfused-first/monitor.txt 2> /dev/null | grep -c .)
chk="$(cat $d/fused-first/run-check.txt) | $(cat $d/unfused-first/run-check.txt)"
if [ $ev_busy -gt 0 ] && [ $ev_gpu -gt 0 ] && [ $mon = 0 ] && [ -s $d/gpu_clocks.csv ] && [ -s $d/load.log ] && grep -q '^ok: fused-first' $d/fused-first/run-check.txt \
   && grep -q '^ok: unfused-first' $d/unfused-first/run-check.txt && [ -s $d/environment-after.txt ] && cmp -s $d/window-script.sh $S/window.sh; then
  PASS=$((PASS + 1)); note "PASS ok-details: tagged child seen by busy_processes $ev_busy x and tagged GPU entry $ev_gpu x, monitor lines 0; run checks: $chk; gpu_clocks.csv $(grep -c . $d/gpu_clocks.csv) lines"
else FAILN=$((FAILN + 1)); note "FAIL ok-details: busy evidence $ev_busy, gpu evidence $ev_gpu, monitor lines $mon, checks: $chk"; fi

# 2. foreign-busy: a fake nvcc (no tag) starts during the first run -> stop after it, affected
setup foreign-busy
start_window foreign-busy
wait_for $M/out/$R-foreign-busy/window/fused-first/load.txt 60 && { $M/bin/fake/nvcc 6 & FP=$!; }
expect foreign-busy 1 'STOPPED after fused-first \(another job appeared during it; fused-first is affected\)'
kill ${FP:-} 2> /dev/null; wait ${FP:-} 2> /dev/null; FP=""

# 3. foreign-gpu: a foreign program (no tag) appears on the RTX 4090 during the first run -> stop after it
setup foreign-gpu
start_window foreign-gpu
wait_for $M/out/$R-foreign-gpu/window/fused-first/load.txt 60 && { $M/bin/fake/foreign_gpu_prog 8 & GP=$!; echo "$GP, /home/oscar/elsewhere/foreign_gpu_prog" > $M/out/$R-foreign-gpu/flags/gpu-app; }
expect foreign-gpu 1 'STOPPED after fused-first \(another job appeared during it; fused-first is affected\)'
kill ${GP:-} 2> /dev/null; wait ${GP:-} 2> /dev/null; GP=""

# 4. not-idle: the load never falls below IDLE_LOAD (0) -> stop before the first run after IDLE_MAX (10 s)
setup not-idle
start_window not-idle IDLE_LOAD_MOCK=0 IDLE_MAX_MOCK=10
expect not-idle 1 'STOPPED before fused-first \(not idle\)'

# 5. exit1: the program fails in the first run -> stop after it
setup exit1; touch $M/out/$R-exit1/flags/exit1
start_window exit1
expect exit1 1 'STOPPED after fused-first \(exit 1; run check: ok: fused-first'

# 6. badpos: the second run has the positions of fused first -> its run check fails, stop after it
setup badpos; touch $M/out/$R-badpos/flags/badpos
start_window badpos
expect badpos 1 'STOPPED after unfused-first \(exit 0; run check: FAIL: timing: N 2 fused at position 1, expected 3'

# 7. nan: a nan median -> the run check fails in the first run
setup nan; touch $M/out/$R-nan/flags/nan
start_window nan
expect nan 1 'STOPPED after fused-first \(exit 0; run check: FAIL: vf_max_speedup_GPU_NVIDIA.csv: nan in median_ms'

# 8. dirty: the binary carries a -dirty commit -> the guard refuses
setup dirty dirty
start_window dirty
expect dirty 1 'carries a -dirty or unknown commit: not starting'

# 9. tamper: run_check.py differs from the manifest -> the guard refuses
setup tamper ok tamper
start_window tamper
expect tamper 1 'a file differs from the manifest: not starting'

# 10. busy-at-start: a fake nvcc runs before the window -> the guard refuses
setup busy-at-start
$M/bin/fake/nvcc 30 & BP=$!
sleep 0.5
start_window busy-at-start
expect busy-at-start 1 'a measurement, a build or a compile job runs, or a program uses the RTX 4090: not starting'
kill $BP 2> /dev/null; wait $BP 2> /dev/null

# 11. guard-only: GUARD_ONLY=1 -> the guards pass, nothing starts (no window folder)
setup guard-only
start_window guard-only GUARD_ONLY=1
expect guard-only 0 '^guard ok at '
[ -e $M/out/$R-guard-only/window ] && { FAILN=$((FAILN + 1)); note "FAIL guard-only: a window folder was made"; }

# 12. real-script: MOCK with the real window.sh -> refused before anything
mkdir -p $M/out/$R-real-script
env TEST=$R-real-script MOCK=$M/vfmax.def bash $S/window.sh > $M/out/$R-real-script/call.txt 2>&1 & WPID=$!
expect real-script 1 "MOCK is set, but this is the window's own script"

note "# $(date -Iseconds) mock round $R: $PASS pass, $FAILN fail"
[ $FAILN = 0 ]
