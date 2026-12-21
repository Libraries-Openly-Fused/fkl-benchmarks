#!/bin/bash
# E16-COMPOSE official window 2: the mock tests of scratch/e16-compose/official/window2.sh. NO GPU: the binaries, the Python interpreter, nsys, ncu and
# nvidia-smi are the stubs of scratch/e16-compose/official/mock/bin, CUDA_VISIBLE_DEVICES is empty, the runs are on build cores, and the window
# script runs as a copy (out/<round>-window2-under-test.sh, the same bytes as window2.sh; the window's own file refuses MOCK). Run at nice 19.
# The mock nsys starts a detached agent (setsid -f, --session-name profile-<its PID>), as the real nsys 2026.3.2 does. One control test runs a
# copy of window 1's window.sh (unchanged), whose own_pids does not count the agent: it must stop after nsys/e16-attention, as the real window did.
#   run_mock_tests2.sh <round label>
# Each test has its own folders mock/out/<round>-<test>/ and mock/rec/<round>-<test>/ (nothing is deleted or overwritten). Each test's expected
# exit status and console line are checked, and some files of the complete windows. Summary: mock/out/<round>-summary.txt.
# (run_mock_tests.sh with window2.sh's runs and flags.)
set -u
[ "$(nice)" -ge 19 ] || exec nice -n 19 "$0" "$@"
R=${1:?usage: run_mock_tests.sh <round label>}
S=/home/oscar/tfkl-bench/scratch/e16-compose/official; M=$S/mock; LOCK=/home/oscar/tfkl-bench/scratch/gpu-window.lock
UT=$M/out/$R-window2-under-test.sh; UT1=$M/out/$R-window1-under-test.sh; SUM=$M/out/$R-summary.txt
[ -e $UT ] && { echo "$UT exists: choose another round label"; exit 1; }
cp $S/window2.sh $UT; cp $S/window.sh $UT1
export CUDA_VISIBLE_DEVICES=
ok=0; bad=0
res() { if [ "$1" = 1 ]; then ok=$((ok + 1)); echo "PASS $2" | tee -a $SUM; else bad=$((bad + 1)); echo "FAIL $2" | tee -a $SUM; fi; }
# t <test> <expected exit> <expected console line (grep -E)> [flag | flag:value | ENV=value ...]: one test
t() {
  local name=$R-$1 want=$2 line=$3; shift 3
  [ -e $M/out/$name ] && { res 0 "$name: its folder exists, not run"; return; }
  mkdir -p $M/out/$name/flags $M/rec/$name
  local envs=() f
  for f in "$@"; do case $f in *=*) envs+=("$f");; *:*) echo "${f#*:}" > $M/out/$name/flags/${f%%:*};; *) : > $M/out/$name/flags/$f;; esac; done
  cmp -s $S/window2.sh $UT || { res 0 "$name: window2.sh changed since the copy, not run"; return; }
  local ut=$UT; [ -e $M/out/$name/flags/window1 ] && ut=$UT1
  local fl=$M/out/$name/flags set man=$M/rec/$name/window-files.sha256
  set=$(cat $fl/binset 2> /dev/null || echo ok)
  sha256sum $M/bin/$set/e16_attention_cu $M/bin/$set/e16_cudnn_cu $M/bin/$set/e16_cutlass_cu $M/pytorch-attention/e16_baselines.py $M/triton_env.sh > $man
  if [ -e $fl/manifest-line-wrong ]; then awk 'NR == 3 { c = substr($0, 1, 1); $0 = (c == "0" ? "1" : "0") substr($0, 2) } 1' $man > $man.new && mv $man.new $man; fi
  [ -e $fl/manifest-4 ] && sed -i '$d' $man
  sha256sum < $man | cut -c1-64 > $M/rec/$name/manifest-sha256.txt
  [ -e $fl/manifest-sha-wrong ] && sha256sum < /dev/null | cut -c1-64 > $M/rec/$name/manifest-sha256.txt
  [ -e $fl/out-exists ] && mkdir -p $M/out/$name/window
  [ -e $fl/tmp-not-empty ] && mkdir -p $M/out/$name/scratch/window-tmp/torchinductor_oscar
  [ -e $fl/tmp-not-empty2 ] && mkdir -p $M/out/$name/scratch/window2-tmp/torchinductor_oscar
  flock -w 60 $LOCK true || { res 0 "$name: the lock stays held for 60 s, not run"; return; }
  # ptxas-other: a ptxas that is not the run's (started by this script, 5 s) while the slow run goes on; term: SIGTERM to the window script then
  local helper=""
  if [ -e $fl/ptxas-other ]; then ( for i in $(seq 3000); do [ -e $fl/running ] && exec $M/bin/ptxas 5; sleep 0.1; done ) & helper=$!; fi
  local t0=$(date +%s) rc wpid
  env TEST=$name MOCK=$M/official.def "${envs[@]}" bash $ut > $M/out/$name/console.txt 2>&1 &
  wpid=$!
  if [ -e $fl/term ]; then for i in $(seq 3000); do [ -e $fl/running ] && break; sleep 0.1; done; kill -TERM $wpid; fi
  wait $wpid; rc=$?
  [ -n "$helper" ] && { kill $helper 2> /dev/null; wait $helper 2> /dev/null; }
  local got=0; [ "$rc" = "$want" ] && grep -q -E "$line" $M/out/$name/console.txt && got=1
  res $got "$name: exit $rc (expected $want), console line '$line'; $(( $(date +%s) - t0 )) s"
}
# k <label> <file> <expected line (grep -E)>: a line that a test's file must hold
k() { local got=0; grep -q -E -e "$3" $2 2> /dev/null && got=1; res $got "$1: holds '$3'"; }
# n <label> <file> <pattern (grep -E)> <count>: the number of lines of a test's file that match
n() { local c; c=$(grep -c -E -e "$3" $2 2> /dev/null); [ "$c" = "$4" ] && res 1 "$1: $c lines match" || res 0 "$1: $c lines match, not $4"; }
echo "# $(date -Iseconds) mock tests $R start (nice $(nice)); window2.sh sha256 $(sha256sum < $S/window2.sh | cut -c1-64)" | tee -a $SUM
END="GPU window e16-compose-official-2 ended \(GPU steps\)"
t guard 0 "^guard ok at " GUARD_ONLY=1
t ok 0 "$END"
# the control: window 1's script with the agent-starting nsys stops after its first nsys run, as the real window did
t control-window1 1 "GPU window e16-compose-official STOPPED after nsys/e16-attention \(another job appeared during it" window1
# the agent of the run's nsys is the run's; an agent whose session is not the run's stops the window
t agent-other-fkl 1 "STOPPED after nsys/e16-attention \(another job appeared during it" foreign-agent-nsys-e16-attention
t agent-other-cudnn 1 "STOPPED after nsys/e16-cudnn \(another job appeared during it" foreign-agent-nsys-e16-cudnn
t agent-other-py 1 "STOPPED after nsys/e16-baselines \(another job appeared during it" foreign-agent-nsys-e16-baselines
# a failed run of each kind stops the window there
t nsys-fail-fkl 1 "STOPPED after nsys/e16-attention \(exit 1\)" fail-run-nsys-e16-attention
t nsys-fail-cutlass 1 "STOPPED after nsys/e16-cutlass \(exit 1\)" fail-run-nsys-e16-cutlass
t nsys-incomplete 1 "STOPPED after nsys/e16-cudnn \(exit 0\)" incomplete-nsys-e16-cudnn
t nsys-nan 1 "STOPPED after nsys/e16-baselines \(exit 0\)" nan-nsys-e16-baselines
t nsys-untimed 1 "STOPPED after nsys/e16-attention \(exit 0\)" untimed-nsys-e16-attention
t nsys-probe 1 "STOPPED after nsys/e16-baselines \(exit 0\)" probe-nsys-e16-baselines
t nsys-noreport 1 "STOPPED after nsys/e16-baselines \(exit 0\)" nsys-noreport-nsys-e16-baselines
t nsys-short 1 "STOPPED after nsys/e16-baselines-compose \(exit 0\)" short-nsys-e16-baselines-compose
t ncu-fail 1 "STOPPED after ncu/cudnn-tensorir \(exit 1\)" fail-run-ncu-cudnn-tensorir
t ncu-error 1 "STOPPED after ncu/cudnn-tensorir \(exit 0\)" ncu-error-ncu-cudnn-tensorir
t ncu-nokernels 1 "STOPPED after ncu/cudnn-tensorir \(exit 0\)" ncu-nokernels-ncu-cudnn-tensorir
t ncu-noreport 1 "STOPPED after ncu/cudnn-tensorir \(exit 0\)" ncu-noreport-ncu-cudnn-tensorir
t ncu-timed 1 "STOPPED after ncu/cudnn-tensorir \(exit 0\)" timedprofile-ncu-cudnn-tensorir
# the guards
t dirty 1 "dirty/e16_cudnn_cu carries a -dirty or unknown commit: not starting" binset:dirty
t wrongmain 1 "wrongmain/e16_cutlass_cu does not carry d4e5f624edbf3a1caa9ffd3a59002dbe54d67e16: not starting" binset:wrongmain
t nofkl 1 "nofkl/e16_attention_cu does not carry FKL ad1dbbb481e5964d91ae60105d815eaeec0a3db3: not starting" binset:nofkl
t manifest 1 "is not the prepared one: not starting" manifest-sha-wrong
t filechanged 1 "a file differs from the manifest: not starting" manifest-line-wrong
t manifest4 1 "the manifest does not name 5 files: not starting" manifest-4
t tmpfull 1 "window2-tmp is not empty: not starting" tmp-not-empty2
t foreign 1 "a program uses the RTX 4090: not starting" foreign-gpu
t exists 1 "window exists: not starting" out-exists
# own and foreign processes, the helpers, an interrupt
t nameless-own 0 "$END" nameless-own-nsys-e16-baselines
t nameless-other 1 "STOPPED after nsys/e16-attention \(another job appeared during it" nameless-other-nsys-e16-attention
t nameless-other-envi 1 "STOPPED after nsys/e16-cutlass \(another job appeared during it" nameless-other-nsys-e16-cutlass
t ptxas-own 0 "$END" ptxas-own-nsys-e16-baselines ptxas-own-nsys-e16-baselines-compose
t ptxas-other 1 "STOPPED after nsys/e16-baselines \(another job appeared during it" ptxas-other slow-nsys-e16-baselines
t ptxas-other-ncu 1 "STOPPED after ncu/cudnn-tensorir \(another job appeared during it" ptxas-other slow-ncu-cudnn-tensorir
t sampler 1 "STOPPED before nsys/e16-cudnn \(the sampler or the logger died\)" sampler-dies slow-nsys-e16-attention
t term 1 "STOPPED \(interrupted\)" term slow-nsys-e16-cutlass
# the window's own file refuses MOCK
mkdir -p $M/out/$R-realscript/flags
env TEST=$R-realscript MOCK=$M/official.def bash $S/window2.sh > $M/out/$R-realscript/console.txt 2>&1; rc=$?
got=0; [ $rc = 1 ] && grep -q "MOCK is set, but this is the window's own script" $M/out/$R-realscript/console.txt && got=1
res $got "$R-realscript: exit $rc (expected 1), refuses MOCK"
# the complete window
O=$M/out/$R-ok/window; C=$O/window-console.txt
python3 -I $M/verify_order.py $C $M/bin/ok $M/bin/venv/python $M/pytorch-attention/e16_baselines.py $M/inputs $M/bin/nsys $M/bin/ncu $O profiles-only > $M/out/$R-ok/order.txt 2>&1
k "ok: the 6 runs in order" $M/out/$R-ok/order.txt "^order ok: 6 runs \(5 nsys, 1 ncu\)"
n "ok: no timed run" $C " timed/" 0
CLEAN="INCOMPLETE in: 0; nan in: 0; stderr [0-9]+ B; monitor lines: 0; run processes: [1-9]"
n "ok: 5 clean nsys runs" $C "nsys/e16-[a-z-]+ exit 0 after [0-9]+ s; .*$CLEAN" 5
n "ok: nsys FKL rows" $C "nsys/e16-attention exit 0 after [0-9]+ s; e16_attention.csv rows, timed: 152 152; probes ok: 0; " 1
n "ok: nsys Python rows" $C "nsys/e16-baselines exit 0 after [0-9]+ s; e16_baselines.csv rows, timed: 180 176; probes ok: 7; " 1
n "ok: nsys COMPOSE rows" $C "nsys/e16-baselines-compose exit 0 after [0-9]+ s; e16_baselines_compose.csv rows, timed: 100 100; probes ok: 1; " 1
n "ok: 1 clean ncu run" $C "ncu/cudnn-tensorir exit 0 after [0-9]+ s; e16_cudnn.csv rows, timed: 60 0; probes ok: 0; $CLEAN" 1
for d in e16-attention e16-cudnn e16-cutlass e16-baselines e16-baselines-compose; do
  k "ok: nsys report $d" $O/nsys/$d/$d.nsys-rep "MOCK nsys report"
  k "ok: the agent of nsys/$d is recorded as the run's" $O/nsys/$d/run-pids.txt "^[0-9]+ nsys agent of [0-9]+: .* --start-agent --session-name profile-[0-9]+ "
done
k "ok: the ncu report" $O/ncu/cudnn-tensorir/cudnn_tensorir.ncu-rep "MOCK ncu report"
k "ok: env -i of nsys CUTLASS" $O/nsys/e16-cutlass/env-keys.txt "^CUDA_CACHE_PATH CUDA_VISIBLE_DEVICES E16_INPUT_DIR E16_ROTATE HOME LANG MOCK_UNDER PATH TMPDIR XDG_CACHE_HOME$"
k "ok: env -i of ncu cuDNN" $O/ncu/cudnn-tensorir/env-keys.txt "^CUDA_CACHE_PATH CUDA_VISIBLE_DEVICES E16_INPUT_DIR E16_PROFILE E16_ROTATE HOME LANG MOCK_UNDER PATH TMPDIR XDG_CACHE_HOME$"
k "ok: FKL in the window's environment" $O/nsys/e16-attention/env-keys.txt " MOCK .* TEST "
k "ok: Python with triton_env.sh" $O/nsys/e16-baselines-compose/env-keys.txt " MOCK_TRITON_ENV "
k "ok: the clock log" $O/gpu_clocks.csv "MHz"
k "ok: e0-run.log start" $M/out/$R-ok/e0-run.log "GPU window e16-compose-official-2 starts"
k "ok: e0-run.log end" $M/out/$R-ok/e0-run.log "$END"
k "control-window1: its monitor saw the run's own agent" $M/out/$R-control-window1/window/nsys/e16-attention/monitor.txt "busy: [0-9]+ [0-9]+ nsys .*/bin/agent/target-linux-x64/nsys .*--start-agent --session-name profile-"
k "agent-other-cudnn: the monitor saw the other agent" $M/out/$R-agent-other-cudnn/window/nsys/e16-cudnn/monitor.txt "--session-name profile-1 "
k "nameless-own: the nameless PID is the run's" $M/out/$R-nameless-own/window/nsys/e16-baselines/run-pids.txt "^$(cat $M/out/$R-nameless-own/flags/nameless-pid 2> /dev/null || echo none) (root|descendant): "
k "nameless-other: the monitor saw PID 1" $M/out/$R-nameless-other/window/nsys/e16-attention/monitor.txt "GPU: 1, \[No data\]"
k "ptxas-own: ptxas children were started" $M/out/$R-ptxas-own/flags/ptxas-count "^[1-9][0-9]+$"
k "ptxas-own: a reading saw one" $M/out/$R-ptxas-own/window/nsys/e16-baselines/run-pids.txt "descendant: .* ptxas "
k "ptxas-other: the monitor saw it" $M/out/$R-ptxas-other/window/nsys/e16-baselines/monitor.txt "busy: .* ptxas "
k "ptxas-other-ncu: the monitor saw it" $M/out/$R-ptxas-other-ncu/window/ncu/cudnn-tensorir/monitor.txt "busy: .* ptxas "
n "no agent left from any test" <(pgrep -a -f -- "--start-agent --session-name profile-" | grep "/official/mock/bin/agent/") "." 0
echo "# $(date -Iseconds) mock tests $R end: $ok passed, $bad failed" | tee -a $SUM
[ $bad = 0 ]
