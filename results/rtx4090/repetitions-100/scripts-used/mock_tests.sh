#!/bin/bash
# mock_tests.sh <4090|5050> <official|rehearsal> <new folder>: the window script of the template with stubs instead of the programs, no GPU. Every case checks the exit, the end line and the files.
set -u
T=/home/oscar/tfkl-bench; K=$T/scratch/rep100/window; CARD=$1; KIND=$2; S=$3; M=$S/mock; [ -e $S ] && { echo "$S exists"; exit 1; }
mkdir -p $S/build-att/bin $S/build-cv/bin $S/frame $M/att/bin $M/cv/bin $M/fi $M/py; ln -s $T/worktrees/fkl-benchmarks-rep100 $S/main
cp $K/check_run.py $K/functions.sh $K/e19_sweep.sh $S/; cp $K/mockkit/* $M/; echo mockframe > $S/frame/frame.bin; echo mockframe > $M/frame.bin; echo plan > $S/plan-choices-fp8.tsv; echo x > $S/inputs-sha256.txt; echo x > $S/inputs-fp8-sha256.txt
MAIN=1111111111111111111111111111111111111111; FKL=2222222222222222222222222222222222222222
stub() { printf '#!/bin/bash\nexec /usr/bin/python3 %s/stub.py %s "$@"\n' $M "$2" > $1; chmod +x $1; }
if [ $CARD = 4090 ]; then AT="e16_attention_cu e16_cudnn_cu e16_cutlass_cu e16_fp8_cu"; CV="e4_preprocessing_cu benchmark_npp_batchresize_x_split3D_cu e19_crop_sweep_cu e20_reductions_cu e9_cross_library_cu e21_cross_library_cu e21_halide_cpp"; else AT="e16_fp8_cu e16_fp8_cutlass_cu"; CV=""; fi
for b in $AT; do stub $S/build-att/bin/$b $b; cp $S/build-att/bin/$b $M/att/bin/; done; for b in $CV; do stub $S/build-cv/bin/$b $b; cp $S/build-cv/bin/$b $M/cv/bin/; done; for p in py pyfi vt vj vv vh; do stub $M/py/$p python; done
echo lib > $M/fi/a.so; ( cd $M/fi && sha256sum ./a.so ) > $M/modules.sha256; cp $M/modules.sha256 $S/flashinfer-modules.sha256
python3 $K/make_window.py $CARD $KIND $S $MAIN $FKL > $M/make.txt || { cat $M/make.txt; exit 1; }
[ $KIND = official ] && SELF=window.sh || SELF=window-rehearsal.sh; cp $S/$SELF $M/w.sh; cp $S/window-files.sha256 $M/window-files.sha256; cp $S/window-files.sha256 $M/good.sha256
ok=0; bad=0; N=0
# t <name> <expected exit> <regex of the last output> <scenario lines> [extra definition lines] [a shell line before the run]
t() {
  local name=$1 want=$2 re=$3 r last; N=$(( N + 1 )); rm -f $M/flag-foreign $M/flag-rdp; cp $M/good.sha256 $M/window-files.sha256
  printf 'MAIN=%s\nFKL=%s\nCARD=%s\n%s\n' $MAIN $FKL $CARD "$4" > $M/scenario
  cat > $M/case.def <<D
A=$M/att/bin; C=$M/cv/bin; PY=$M/py/py; PYFI=$M/py/pyfi; VT=$M/py/vt; VJ=$M/py/vj; VV=$M/py/vv; VH=$M/py/vh; NVSMI=$M/nvidia-smi; SS=$M/ss; OUT=$M/out-$name; LOG=$M/log.txt; MANIFEST=$M/window-files.sha256
export FKLB_CUDA_HOME=$M/cuda; FRAME=$M/frame.bin; FIWORK=$M/fi; FIMODULES=$M/modules.sha256; IDLE_CORES=99; IDLE_SECONDS=0.05; IDLE_MAX=3
${5:-}
D
  eval "${6:-:}"
  MOCK=$M/case.def bash $M/w.sh > $M/console-$name.txt 2>&1; r=$?; sleep 0.2; last=$(tail -4 $M/console-$name.txt | tr '\n' ' ')
  if [ $r = $want ] && echo "$last" | grep -q -E -e "$re"; then ok=$(( ok + 1 )); echo "ok   $name (exit $r)"; else bad=$(( bad + 1 )); echo "BAD  $name: exit $r, wanted $want and '$re': $last" | cut -c1-400; fi
  [ -z "$(pgrep -f "$M/nvidia-smi")" ] || { echo "BAD  $name: a helper still runs"; bad=$(( bad + 1 )); }
}
NRUN=$(( $CARD == 4090 ? 17 : 4 )); F1=e16_fp8_cu; HEAT=0; [ $CARD-$KIND = 5050-official ] && HEAT=1   # the heat-up run
if [ $KIND = official ]; then
  t all 0 'ended \(GPU steps\)' ''; n=$(find $M/out-all/timed -mindepth 2 -maxdepth 2 -name 'run[1-5]' | wc -l); [ $n = $(( NRUN * 5 )) ] && ok=$(( ok + 1 )) && echo "ok   $n run folders" || { bad=$(( bad + 1 )); echo "BAD  $n run folders"; }
  [ "$(grep -c ' complete: ' $M/out-all/window-console.txt)" = $(( NRUN * 5 + HEAT )) ] && ok=$(( ok + 1 )) || { bad=$(( bad + 1 )); echo "BAD  complete lines $(grep -c ' complete: ' $M/out-all/window-console.txt)"; }
  t failstart3 1 'STOPPED after timed/e16-fp8/run3 \(exit 1' "fail=$F1:run3"
  h=$(ls -d $M/out-all/heat-up/*/ 2>/dev/null | wc -l); o=$(grep -n -E '^# \S+ (heat-up/\S+ exit 0 .*complete: |start 1:)' $M/out-all/window-console.txt | cut -d' ' -f3 | cut -d/ -f1 | tr '\n' ' ')
  [ $h = $HEAT ] && [ "$o" = "$([ $HEAT = 1 ] && echo 'heat-up ')start " ] && ok=$(( ok + 1 )) && echo "ok   $h heat-up runs, order: $o" || { bad=$(( bad + 1 )); echo "BAD  $h heat-up runs, order: $o"; }
  if [ $HEAT = 1 ]; then
    t heat-fails 1 'STOPPED after heat-up/e16-flashinfer-prims \(exit 1' 'fail=e16_flashinfer_prims:e16-flashinfer-prims'; [ ! -e $M/out-heat-fails/timed ] && ok=$(( ok + 1 )) && echo "ok   no start after a failed heat-up" || { bad=$(( bad + 1 )); echo "BAD  a start after a failed heat-up"; }
    t heat-foreign 1 'STOPPED after heat-up/e16-flashinfer-prims \(another job' 'foreign=e16_flashinfer_prims:e16-flashinfer-prims'
  fi
else
  t all 0 'ended \(GPU steps\)' ''; n=$(find $M/out-all/timed -mindepth 2 -maxdepth 2 -name run1 | wc -l); b=$(ls -d $M/out-all/both/*/both 2>/dev/null | wc -l); [ $n = $NRUN ] && [ $b = $(( $CARD == 4090 ? 3 : 0 )) ] && ok=$(( ok + 1 )) && echo "ok   $n and $b folders" || { bad=$(( bad + 1 )); echo "BAD  $n and $b folders"; }
  [ -z "$(find $M/out-all/both -name 'run[0-9]*' 2>/dev/null)" ] && ok=$(( ok + 1 )) || { bad=$(( bad + 1 )); echo "BAD  run folder in both"; }
fi
t fail 1 'STOPPED after timed/e16-fp8/run1 \(exit 1' "fail=$F1"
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
if [ $CARD = 4090 ]; then
  t e19-fails 1 'STOPPED after timed/e19-crop-sweep/run1 \(exit 1' 'fail=e19_crop_sweep_cu'
  t e4-check 1 'ok_own = 1 in 210' 'notok=e4_preprocessing_cu'
  t e9-check 1 'M1 and R1 are not identical' 'notok=e9_cross_library_cu'
  t not-in-turn 1 'not in turn' 'order=e20_reductions_cu'
  t torch-fails 1 'STOPPED after timed/e21-torch/run1' 'fail=e21_torch'
fi
echo "# $(date -Iseconds) mock tests $CARD $KIND: $ok passed, $bad failed"; [ $bad = 0 ]
