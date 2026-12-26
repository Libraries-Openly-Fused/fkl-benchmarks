#!/bin/bash
# BW-1a: the mock tests of window.sh. NO GPU: the binaries, the Python interpreter, nsys, ncu, nvidia-smi and ss are stubs, CUDA_VISIBLE_DEVICES is empty, the runs are on build
# cores, and the window script runs as a copy (the window's own file refuses MOCK). Runs at nice 19. run_mock_tests.sh <round label>; nothing is overwritten.
set -u
[ "$(nice)" -ge 19 ] || exec nice -n 19 "$0" "$@"
R=${1:?usage: run_mock_tests.sh <round label>}
S=/home/oscar/tfkl-bench/scratch/blackwell/official-4090/run5050-cd1780de; M=$S/mock; LOCK=/home/oscar/tfkl-bench/scratch/gpu-window.lock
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
  local ut=$UT
  local fl=$M/out/$name/flags set man=$M/rec/$name/window-files.sha256
  set=$(cat $fl/binset 2> /dev/null || echo ok)
  sha256sum $M/bin/$set/e16_attention_cu $M/bin/$set/e16_cudnn_cu $M/bin/$set/e16_cutlass_cu $M/bin/$set/e16_fp8_cu $M/bin/$set/e16_fp8_cutlass_cu $M/pytorch-attention/e16_baselines.py $M/pytorch-attention/e16_fp8_baselines.py $M/scripts/e16_plan_choices.py $M/triton_env.sh $M/fi-src/e16_flashinfer.py > $man
  cp -r $M/fi-workspace $M/rec/$name/; ( cd $M/rec/$name/fi-workspace && find . -type f | sort | xargs sha256sum ) > $M/rec/$name/flashinfer-modules.sha256
  [ -e $fl/module-changed ] && echo x >> $M/rec/$name/fi-workspace/m3/m3.so; [ -e $fl/module-extra ] && echo x > $M/rec/$name/fi-workspace/m3/new.o
  if [ -e $fl/module-debug ]; then echo 'nvcc --device-debug' >> $M/rec/$name/fi-workspace/m2/build.ninja; ( cd $M/rec/$name/fi-workspace && find . -type f | sort | xargs sha256sum ) > $M/rec/$name/flashinfer-modules.sha256; fi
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
echo "# $(date -Iseconds) mock tests $R start (nice $(nice)); window.sh sha256 $(sha256sum < $S/window.sh | cut -c1-64)" | tee -a $SUM
END="GPU window [a-z0-9-]+ ended \(GPU steps\)"; AFF="another job appeared during it"
t guard 0 "^guard ok at " GUARD_ONLY=1
t ok 0 "$END"
t fail-fkl 1 "STOPPED after timed/e16-attention/run1 \(exit 1\)" fail-run-timed-e16-attention-run1
t fail-fi 1 "STOPPED after timed/e16-flashinfer/run1 \(exit 1\)" fail-run-timed-e16-flashinfer-run1
t compiled 1 "FlashInfer's modules changed during timed/e16-flashinfer/run2" compiled-timed-e16-flashinfer-run2
t compiled-stops 1 "STOPPED after nsys/e16-flashinfer \(exit 0\)" compiled-nsys-e16-flashinfer
t untimed-fi 1 "STOPPED after timed/e16-flashinfer/run3 \(exit 0\)" untimed-timed-e16-flashinfer-run3
t short 1 "STOPPED after timed/e16-fp8/run2 \(exit 0\)" short-timed-e16-fp8-run2
t untimed 1 "STOPPED after timed/e16-cudnn/run3 \(exit 0\)" untimed-timed-e16-cudnn-run3
t nan 1 "STOPPED after timed/e16-fp8/run1 \(exit 0\)" nan-timed-e16-fp8-run1
t wrongfkl 1 "e16_fp8.csv does not name fkl-benchmarks [0-9a-f]{40} and FKL [0-9a-f]{40} in its header" wrongfkl-timed-e16-fp8-run1
t incomplete 1 "STOPPED after timed/e16-cutlass/run3 \(exit 0\)" incomplete-timed-e16-cutlass-run3
t check-fail 1 "STOPPED after check/check-pass2 \(exit 1\)" fail-run-check-check-pass2
t check8-short 1 "STOPPED after check/check8-pass1 \(exit 0\)" short-check-check8-pass1
t choices-fail 1 "STOPPED after check \(e16_plan_choices.py failed\)" uneven-check-check-pass3
t choices8-fail 1 "STOPPED after check8 \(e16_plan_choices.py failed\)" uneven-check-check8-pass3
t short-py8 1 "STOPPED after timed/e16-fp8-baselines/run2 \(exit 0\)" short-timed-e16-fp8-baselines-run2
t wrongfkl-cutlass 1 "e16_fp8_cutlass.csv does not name" wrongfkl-timed-e16-fp8-cutlass-run1
t probe-py 1 "STOPPED after timed/e16-baselines/run2 \(exit 0\)" probe-timed-e16-baselines-run2
t nsys-noreport 1 "STOPPED after nsys/e16-fp8 \(exit 0\)" nsys-noreport-nsys-e16-fp8
t ncu-noreport 1 "STOPPED after ncu/e16-flashinfer \(exit 0\)" ncu-noreport-ncu-e16-flashinfer
t ncu-nokernels 1 "STOPPED after ncu/e16-fp8 \(exit 0\)" ncu-nokernels-ncu-e16-fp8
t ncu-timed 1 "STOPPED after ncu/e16-attention \(exit 0\)" timedprofile-ncu-e16-attention
t agent-other 1 "STOPPED after nsys/e16-flashinfer \($AFF" foreign-agent-nsys-e16-flashinfer
t module-changed 1 "are not the prepared ones .*: not starting" module-changed
t module-extra 1 "are not the prepared ones .*: not starting" module-extra
t module-debug 1 "or one is a debug build: not starting" module-debug
t dirty 1 "dirty/e16_cudnn_cu carries a -dirty or unknown commit: not starting" binset:dirty
t nofkl 1 "nofkl/e16_attention_cu does not carry FKL [0-9a-f]{40}: not starting" binset:nofkl
t manifest 1 "is not the prepared one: not starting" manifest-sha-wrong
t manifest6 1 "the manifest does not name 10 files: not starting" manifest-4
t filechanged 1 "a file differs from the manifest: not starting" manifest-line-wrong
t tmpfull 1 "is not empty: not starting" tmp-not-empty
t foreign 1 "a program uses a GPU: not starting" foreign-gpu
t rdp-start 1 "a remote-desktop connection is open: not starting" rdp
t exists 1 "window exists: not starting" out-exists
t nameless-own 0 "$END" nameless-own-timed-e16-flashinfer-run2
t nameless-other 1 "STOPPED after timed/e16-flashinfer/run1 \($AFF" nameless-other-timed-e16-flashinfer-run1
t ptxas-own 0 "$END" ptxas-own-timed-e16-baselines-run1
t ptxas-other 1 "STOPPED after timed/e16-fp8/run1 \($AFF" ptxas-other slow-timed-e16-fp8-run1
t rdp-during 1 "STOPPED after timed/e16-cudnn/run1 \($AFF" rdp-during slow-timed-e16-cudnn-run1
t sampler 1 "STOPPED before timed/e16-cudnn/run1 \(the sampler or the logger died\)" sampler-dies slow-timed-e16-attention-run1
t term 1 "STOPPED \(interrupted\)" term slow-timed-e16-flashinfer-run1
mkdir -p $M/out/$R-realscript/flags
env TEST=$R-realscript MOCK=$M/official.def bash $S/window.sh > $M/out/$R-realscript/console.txt 2>&1; rc=$?
got=0; [ $rc = 1 ] && grep -q "MOCK is set, but this is the window's own script" $M/out/$R-realscript/console.txt && got=1
res $got "$R-realscript: exit $rc (expected 1), refuses MOCK"
O=$M/out/$R-ok/window; C=$O/window-console.txt
python3 -I $M/verify_order.py $C $O $R-ok > $M/out/$R-ok/order.txt 2>&1
k "ok: the 46 runs in order" $M/out/$R-ok/order.txt "^order ok: 46 runs"
CLEAN="INCOMPLETE in: 0; nan in: 0; stderr [0-9]+ B; monitor lines: 0; run processes: [1-9]"
x() { n "ok: 3 clean timed runs of $1" $C "timed/$1/run[123] exit 0 after [0-9]+ s; $2 rows, timed: $3; probes ok: $5; $CLEAN" 3; n "ok: clean nsys run of $1" $C "nsys/$1 exit 0 after [0-9]+ s; $2 rows, timed: $3; probes ok: $5; $CLEAN" 1
  n "ok: clean ncu run of $1" $C "ncu/$1 exit 0 after [0-9]+ s; $2 rows, timed: $4; probes ok: $5; $CLEAN" 1; k "ok: ncu report $1" $O/ncu/$1/$1.ncu-repz "MOCK ncu report"; k "ok: nsys report $1" $O/nsys/$1/$1.nsys-rep "MOCK nsys report"; }
x e16-attention e16_attention.csv "152 152" "8 0" 0
x e16-cudnn e16_cudnn.csv "120 120" "6 0" 0
x e16-cutlass e16_cutlass.csv "60 60" "3 0" 0
x e16-fp8 e16_fp8.csv "61 60" "4 0" 0
x e16-fp8-cutlass e16_fp8_cutlass.csv "21 20" "2 0" 0
x e16-fp8-baselines e16_fp8_baselines.csv "87 84" "7 0" 0
x e16-baselines e16_baselines.csv "59 59" "3 0" 1
x e16-flashinfer e16_flashinfer.csv "60 60" "3 0" 0
n "no address in any output" <(grep -r -l "192.0.2" $M/out/$R-*/console.txt $M/out/$R-*/window 2> /dev/null) "." 0
echo "# $(date -Iseconds) mock tests $R end: $ok passed, $bad failed" | tee -a $SUM
[ $bad = 0 ]
