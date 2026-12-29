#!/bin/bash
# mock_tests.sh <4090|5050> <new folder>: the GPU-time window script with stubs instead of the programs, no GPU. Every case checks the exit, the end line and the files. From the mock tests of the official windows
set -u
T=/home/oscar/tfkl-bench; K=$T/scratch/rep100-gpu/window; CARD=$1; S=$2; M=$S/mock; [ -e $S ] && { echo "$S exists"; exit 1; }
mkdir -p $S/build-att/bin $M/att/bin $M/fi $M/py; ln -s ${MOCK_MAIN:-$T/worktrees/fkl-benchmarks-b300-gpu-time} $S/main
cp $K/check_run.py $K/functions.sh $S/; cp $K/mockkit/* $M/; echo plan > $S/plan-choices-fp8.tsv; echo x > $S/inputs-sha256.txt; echo x > $S/inputs-fp8-sha256.txt
MAIN=1111111111111111111111111111111111111111; FKL=2222222222222222222222222222222222222222
stub() { printf '#!/bin/bash\nexec /usr/bin/python3 %s/stub.py %s "$@"\n' $M "$2" > $1; chmod +x $1; }
if [ $CARD = 4090 ]; then AT="e16_attention_cu e16_cudnn_cu e16_cutlass_cu e16_fp8_cu"; NRUN=6; HEAT=0; else AT="e16_fp8_cu e16_fp8_cutlass_cu"; NRUN=4; HEAT=1; fi
for b in $AT; do stub $S/build-att/bin/$b $b; cp $S/build-att/bin/$b $M/att/bin/; done; for p in py pyfi; do stub $M/py/$p python; done; echo lib > $S/build-att/bin/libe16_gpu_time.so; cp $S/build-att/bin/libe16_gpu_time.so $M/att/bin/
echo lib > $M/fi/a.so; ( cd $M/fi && sha256sum ./a.so ) > $M/modules.sha256; cp $M/modules.sha256 $S/flashinfer-modules.sha256
python3 $K/make_window.py $CARD $S $MAIN $FKL > $M/make.txt || { cat $M/make.txt; exit 1; }
cp $S/window.sh $M/w.sh; cp $S/window-files.sha256 $M/window-files.sha256; cp $S/window-files.sha256 $M/good.sha256
ok=0; bad=0
is() { if [ "$2" = "$3" ]; then ok=$(( ok + 1 )); echo "ok   $1: $2"; else bad=$(( bad + 1 )); echo "BAD  $1: $2, wanted $3"; fi; }
# t <name> <expected exit> <regex of the last output> <scenario lines> [extra definition lines] [a shell line before the run]
t() {
  local name=$1 want=$2 re=$3 r last; rm -f $M/flag-foreign $M/flag-rdp; cp $M/good.sha256 $M/window-files.sha256
  printf 'MAIN=%s\nFKL=%s\nCARD=%s\n%s\n' $MAIN $FKL $CARD "$4" > $M/scenario
  cat > $M/case.def <<D
A=$M/att/bin; LIB=$M/att/bin/libe16_gpu_time.so; PY=$M/py/py; PYFI=$M/py/pyfi; NVSMI=$M/nvidia-smi; SS=$M/ss; OUT=$M/out-$name; LOG=$M/log.txt; MANIFEST=$M/window-files.sha256
export FKLB_CUDA_HOME=$M/cuda; FIWORK=$M/fi; FIMODULES=$M/modules.sha256; IDLE_CORES=99; IDLE_SECONDS=0.05; IDLE_MAX=3
${5:-}
D
  eval "${6:-:}"
  MOCK=$M/case.def bash $M/w.sh > $M/console-$name.txt 2>&1; r=$?; sleep 0.2; last=$(tail -4 $M/console-$name.txt | tr '\n' ' ')
  if [ $r = $want ] && echo "$last" | grep -q -E -e "$re"; then ok=$(( ok + 1 )); echo "ok   $name (exit $r)"; else bad=$(( bad + 1 )); echo "BAD  $name: exit $r, wanted $want and '$re': $last" | cut -c1-500; fi
  [ -z "$(pgrep -f "$M/nvidia-smi")" ] || { echo "BAD  $name: a helper still runs"; bad=$(( bad + 1 )); }
}
F1=e16_fp8_cu
t all 0 'ended \(GPU steps\)' ''
is "run folders" "$(find $M/out-all/timed -mindepth 2 -maxdepth 2 -name 'run[1-5]' | wc -l)" $(( NRUN * 5 ))
is "complete lines" "$(grep -c ' complete: ' $M/out-all/window-console.txt)" $(( NRUN * 5 + HEAT ))
is "heat-up runs" "$(ls -d $M/out-all/heat-up/*/ 2> /dev/null | wc -l)" $HEAT
is "files of whole calls" "$(find $M/out-all -name '*_repetitions.csv' ! -name '*_gpu_repetitions.csv' | wc -l)" 0
# the commands and their order against the official window, which had other programs between them on the RTX 4090
O=$T/scratch/rep100/run$CARD-c1c90b9e/window/window-console.txt; norm() { grep -E '^# \S+ (timed|heat-up)/e16-\S+ /' $1 | sed -E 's/^# \S+ //; s/ \(idle after.*//; s#[^ ]*/py/pyfi |[^ ]*/venv-flashinfer/bin/python #PYFI #; s#[^ ]*/py/py |[^ ]*/venv-bw/bin/python #PY #; s#/home/oscar\S*/(pytorch-attention/|bin/)##g; s#[^ ]*plan-choices-fp8.tsv#PLANS#'; }
norm $O > $M/commands-official.txt; norm $M/out-all/window-console.txt > $M/commands-mock.txt; is "commands of the official window in the same order, $(wc -l < $M/commands-official.txt) lines, that differ" "$(diff $M/commands-official.txt $M/commands-mock.txt | grep -c '^[<>]')" 0
t failstart3 1 'STOPPED after timed/e16-fp8/run3 \(exit 1' "fail=$F1:run3"
if [ $HEAT = 1 ]; then t heat-fails 1 'STOPPED after heat-up/e16-flashinfer-prims \(exit 1' 'fail=e16_flashinfer_prims:e16-flashinfer-prims'; is "folder of the starts after a failed heat-up" "$(ls -d $M/out-heat-fails/timed 2> /dev/null | wc -l)" 0; fi
t again 0 'ended \(GPU steps\)' "again=$F1:run2"; is "rows measured again in the console" "$(grep -c 'rows measured again 1,' $M/out-again/window-console.txt)" 1
t no-gpu-time 1 'rows without a GPU time' "none=$F1"
t whole-call-files 1 'this was not a start for the GPU time' "whole=$F1"
t serial 1 'does not say GPU TIME .CUPTI 130401, concurrent.' "serial=1"
t fail 1 'STOPPED after timed/e16-[a-z0-9-]+/run1 \(exit 1' "fail=$F1"
t short 1 'NOT COMPLETE: e16_fp8: the repetitions' "short=$F1"
t incomplete 1 'is not complete' "incomplete=$F1"
t nan 1 'NOT COMPLETE' "nan=$F1"
t dirty 1 '-dirty' "dirty=$F1"
t foreign-during 1 'another job appeared during it' "foreign=$F1"
t rdp-during 1 'another job appeared during it' "rdp=$F1"
t sampler-dies 1 'the sampler or the logger died' "killsampler=$F1"
t foreign-before 1 'a program uses a GPU' '' '' "touch $M/flag-foreign"
t rdp-before 1 'remote-desktop connection is open' '' '' "touch $M/flag-rdp"
t out-exists 1 'exists \(nothing is overwritten\)' '' '' "mkdir $M/out-out-exists"
t not-idle 1 'not idle' '' 'IDLE_CORES=-1'
t manifest 1 'not the prepared one' '' '' "echo x >> $M/window-files.sha256"
t file-changed 1 'a file differs from the manifest' '' '' "cp $S/check_run.py $S/keep.py; echo '#' >> $S/check_run.py"; cp $S/keep.py $S/check_run.py
t fi-modules 1 "FlashInfer's modules" '' '' "echo y >> $M/fi/a.so"; echo lib > $M/fi/a.so
t real-path 1 'is not under' '' 'NVSMI=/usr/bin/nvidia-smi'
echo "# $(date -Iseconds) mock tests $CARD: $ok passed, $bad failed"; [ $bad = 0 ]
