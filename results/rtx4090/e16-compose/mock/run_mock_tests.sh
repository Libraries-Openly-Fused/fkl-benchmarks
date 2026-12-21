#!/bin/bash
# E16-COMPOSE official: the mock tests of scratch/e16-compose/official/window.sh. NO GPU: the binaries, the Python interpreter, nsys, ncu and
# nvidia-smi are the stubs of scratch/e16-compose/official/mock/bin, CUDA_VISIBLE_DEVICES is empty, the runs are on build cores, and the window
# script runs as a copy (out/<round>-window-under-test.sh, the same bytes as window.sh; the window's own file refuses MOCK). Run at nice 19.
#   run_mock_tests.sh <round label>
# Each test has its own folders mock/out/<round>-<test>/ and mock/rec/<round>-<test>/ (nothing is deleted or overwritten). Each test's expected
# exit status and console line are checked, and some files of the complete windows. Summary: mock/out/<round>-summary.txt.
# (attn-official/mock/run_mock_tests.sh with this window's programs, runs and flags.)
set -u
[ "$(nice)" -ge 19 ] || exec nice -n 19 "$0" "$@"
R=${1:?usage: run_mock_tests.sh <round label>}
S=/home/oscar/tfkl-bench/scratch/e16-compose/official; M=$S/mock; LOCK=/home/oscar/tfkl-bench/scratch/gpu-window.lock
UT=$M/out/$R-window-under-test.sh; SUM=$M/out/$R-summary.txt
[ -e $UT ] && { echo "$UT exists: choose another round label"; exit 1; }
cp $S/window.sh $UT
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
  cmp -s $S/window.sh $UT || { res 0 "$name: window.sh changed since the copy, not run"; return; }
  local fl=$M/out/$name/flags set man=$M/rec/$name/window-files.sha256
  set=$(cat $fl/binset 2> /dev/null || echo ok)
  sha256sum $M/bin/$set/e16_attention_cu $M/bin/$set/e16_cudnn_cu $M/bin/$set/e16_cutlass_cu $M/pytorch-attention/e16_baselines.py $M/triton_env.sh > $man
  if [ -e $fl/manifest-line-wrong ]; then awk 'NR == 3 { c = substr($0, 1, 1); $0 = (c == "0" ? "1" : "0") substr($0, 2) } 1' $man > $man.new && mv $man.new $man; fi
  [ -e $fl/manifest-4 ] && sed -i '$d' $man
  sha256sum < $man | cut -c1-64 > $M/rec/$name/manifest-sha256.txt
  [ -e $fl/manifest-sha-wrong ] && sha256sum < /dev/null | cut -c1-64 > $M/rec/$name/manifest-sha256.txt
  [ -e $fl/out-exists ] && mkdir -p $M/out/$name/window
  [ -e $fl/tmp-not-empty ] && mkdir -p $M/out/$name/scratch/window-tmp/torchinductor_oscar
  flock -w 60 $LOCK true || { res 0 "$name: the lock stays held for 60 s, not run"; return; }
  # ptxas-other: a ptxas that is not the run's (started by this script, 5 s) while the slow run goes on; term: SIGTERM to the window script then
  local helper=""
  if [ -e $fl/ptxas-other ]; then ( for i in $(seq 3000); do [ -e $fl/running ] && exec $M/bin/ptxas 5; sleep 0.1; done ) & helper=$!; fi
  local t0=$(date +%s) rc wpid
  env TEST=$name MOCK=$M/official.def "${envs[@]}" bash $UT > $M/out/$name/console.txt 2>&1 &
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
echo "# $(date -Iseconds) mock tests $R start (nice $(nice)); window.sh sha256 $(sha256sum < $S/window.sh | cut -c1-64)" | tee -a $SUM
END="GPU window e16-compose-official ended \(GPU steps\)"
t guard 0 "^guard ok at " GUARD_ONLY=1
t ok 0 "$END"
# a failed run of each kind stops the window there
t fail-fkl 1 "STOPPED after timed/e16-attention/run2 \(exit 1\)" fail-run-timed-e16-attention-run2
t fail-cudnn 1 "STOPPED after timed/e16-cudnn/run1 \(exit 1\)" fail-run-timed-e16-cudnn-run1
t fail-compose 1 "STOPPED after timed/e16-baselines-compose/run2 \(exit 1\)" fail-run-timed-e16-baselines-compose-run2
t incomplete 1 "STOPPED after timed/e16-cutlass/run3 \(exit 0\)" incomplete-timed-e16-cutlass-run3
t nan 1 "STOPPED after timed/e16-baselines/run1 \(exit 0\)" nan-timed-e16-baselines-run1
t short 1 "STOPPED after timed/e16-baselines-compose/run1 \(exit 0\)" short-timed-e16-baselines-compose-run1
t untimed 1 "STOPPED after timed/e16-cudnn/run2 \(exit 0\)" untimed-timed-e16-cudnn-run2
t probe-py 1 "STOPPED after timed/e16-baselines/run3 \(exit 0\)" probe-timed-e16-baselines-run3
t probe-compose 1 "STOPPED after timed/e16-baselines-compose/run1 \(exit 0\)" probe-timed-e16-baselines-compose-run1
t nsys-fail 1 "STOPPED after nsys/e16-cutlass \(exit 1\)" fail-run-nsys-e16-cutlass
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
t tmpfull 1 "is not empty: not starting" tmp-not-empty
t foreign 1 "a program uses the RTX 4090: not starting" foreign-gpu
t exists 1 "window exists: not starting" out-exists
# own and foreign processes, the helpers, an interrupt
t nameless-own 0 "$END" nameless-own-timed-e16-baselines-run2
t nameless-other 1 "STOPPED after timed/e16-attention/run1 \(another job appeared during it" nameless-other-timed-e16-attention-run1
t nameless-other-envi 1 "STOPPED after timed/e16-cutlass/run1 \(another job appeared during it" nameless-other-timed-e16-cutlass-run1
t ptxas-own 0 "$END" ptxas-own-timed-e16-baselines-run1 ptxas-own-timed-e16-baselines-compose-run1
t ptxas-other 1 "STOPPED after timed/e16-baselines/run1 \(another job appeared during it" ptxas-other slow-timed-e16-baselines-run1
t ptxas-other-nsys 1 "STOPPED after nsys/e16-cudnn \(another job appeared during it" ptxas-other slow-nsys-e16-cudnn
t sampler 1 "STOPPED before timed/e16-cudnn/run1 \(the sampler or the logger died\)" sampler-dies slow-timed-e16-attention-run1
t term 1 "STOPPED \(interrupted\)" term slow-timed-e16-cutlass-run1
# the window's own file refuses MOCK
mkdir -p $M/out/$R-realscript/flags
env TEST=$R-realscript MOCK=$M/official.def bash $S/window.sh > $M/out/$R-realscript/console.txt 2>&1; rc=$?
got=0; [ $rc = 1 ] && grep -q "MOCK is set, but this is the window's own script" $M/out/$R-realscript/console.txt && got=1
res $got "$R-realscript: exit $rc (expected 1), refuses MOCK"
# the complete window
O=$M/out/$R-ok/window; C=$O/window-console.txt
python3 -I $M/verify_order.py $C $M/bin/ok $M/bin/venv/python $M/pytorch-attention/e16_baselines.py $M/inputs $M/bin/nsys $M/bin/ncu $O > $M/out/$R-ok/order.txt 2>&1
k "ok: the 21 runs in order" $M/out/$R-ok/order.txt "^order ok: 21 runs"
CLEAN="INCOMPLETE in: 0; nan in: 0; stderr [0-9]+ B; monitor lines: 0; run processes: [1-9]"
n "ok: 3 clean FKL runs" $C "timed/e16-attention/run[123] exit 0 after [0-9]+ s; e16_attention.csv rows, timed: 152 152; probes ok: 0; $CLEAN" 3
n "ok: 3 clean cuDNN runs" $C "timed/e16-cudnn/run[123] exit 0 after [0-9]+ s; e16_cudnn.csv rows, timed: 60 60; probes ok: 0; $CLEAN" 3
n "ok: 3 clean CUTLASS runs" $C "timed/e16-cutlass/run[123] exit 0 after [0-9]+ s; e16_cutlass.csv rows, timed: 60 60; probes ok: 0; $CLEAN" 3
n "ok: 3 clean Python runs" $C "timed/e16-baselines/run[123] exit 0 after [0-9]+ s; e16_baselines.csv rows, timed: 180 176; probes ok: 7; $CLEAN" 3
n "ok: 3 clean COMPOSE runs" $C "timed/e16-baselines-compose/run[123] exit 0 after [0-9]+ s; e16_baselines_compose.csv rows, timed: 100 100; probes ok: 1; $CLEAN" 3
n "ok: 5 clean nsys runs" $C "nsys/e16-[a-z-]+ exit 0 after [0-9]+ s; .*$CLEAN" 5
n "ok: 1 clean ncu run" $C "ncu/cudnn-tensorir exit 0 after [0-9]+ s; e16_cudnn.csv rows, timed: 60 0; probes ok: 0; $CLEAN" 1
for d in e16-attention e16-cudnn e16-cutlass e16-baselines e16-baselines-compose; do k "ok: nsys report $d" $O/nsys/$d/$d.nsys-rep "MOCK nsys report"; done
k "ok: the ncu report" $O/ncu/cudnn-tensorir/cudnn_tensorir.ncu-rep "MOCK ncu report"
k "ok: env -i of timed cuDNN" $O/timed/e16-cudnn/run1/env-keys.txt "^CUDA_CACHE_PATH CUDA_VISIBLE_DEVICES E16_INPUT_DIR E16_ROTATE HOME LANG PATH TMPDIR XDG_CACHE_HOME$"
k "ok: env -i of nsys CUTLASS" $O/nsys/e16-cutlass/env-keys.txt "^CUDA_CACHE_PATH CUDA_VISIBLE_DEVICES E16_INPUT_DIR E16_ROTATE HOME LANG MOCK_UNDER PATH TMPDIR XDG_CACHE_HOME$"
k "ok: env -i of ncu cuDNN" $O/ncu/cudnn-tensorir/env-keys.txt "^CUDA_CACHE_PATH CUDA_VISIBLE_DEVICES E16_INPUT_DIR E16_PROFILE E16_ROTATE HOME LANG MOCK_UNDER PATH TMPDIR XDG_CACHE_HOME$"
k "ok: FKL in the window's environment" $O/timed/e16-attention/run2/env-keys.txt " MOCK .* TEST "
k "ok: Python with triton_env.sh" $O/timed/e16-baselines-compose/run3/env-keys.txt " MOCK_TRITON_ENV "
k "ok: the clock log" $O/gpu_clocks.csv "MHz"
k "ok: e0-run.log start" $M/out/$R-ok/e0-run.log "GPU window e16-compose-official starts"
k "ok: e0-run.log end" $M/out/$R-ok/e0-run.log "$END"
k "nameless-own: the nameless PID is the run's" $M/out/$R-nameless-own/window/timed/e16-baselines/run2/run-pids.txt "^$(cat $M/out/$R-nameless-own/flags/nameless-pid 2> /dev/null || echo none) (root|descendant): "
k "nameless-other: the monitor saw PID 1" $M/out/$R-nameless-other/window/timed/e16-attention/run1/monitor.txt "GPU: 1, \[No data\]"
k "ptxas-own: ptxas children were started" $M/out/$R-ptxas-own/flags/ptxas-count "^[1-9][0-9]+$"
k "ptxas-own: a reading saw one" $M/out/$R-ptxas-own/window/timed/e16-baselines/run1/run-pids.txt "descendant: .* ptxas "
k "ptxas-other: the monitor saw it" $M/out/$R-ptxas-other/window/timed/e16-baselines/run1/monitor.txt "busy: .* ptxas "
k "ptxas-other-nsys: the monitor saw it" $M/out/$R-ptxas-other-nsys/window/nsys/e16-cudnn/monitor.txt "busy: .* ptxas "
echo "# $(date -Iseconds) mock tests $R end: $ok passed, $bad failed" | tee -a $SUM
[ $bad = 0 ]
