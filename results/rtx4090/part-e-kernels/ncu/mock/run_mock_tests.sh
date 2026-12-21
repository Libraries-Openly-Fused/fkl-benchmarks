#!/bin/bash
# The mock tests of the Part E ncu slot (no GPU; stubs; build cores). Each test: a fresh mock copy (make_mock.sh), then the expectation.
#   M1 GUARD_ONLY passes;  M2 the full 13 runs pass;  M3-M7 a failure injected at one run stops the slot there, later runs never start;
#   M8 the lock held by another process: refused;  M9 a busy process (a script named nvcc): refused;  M10 the real run_all.sh refuses MOCK.
set -u
T=/home/oscar/tfkl-bench; S=$T/scratch/part-e/ncu; M=$S/mock
export TMPDIR=$M/tmp; mkdir -p $TMPDIR
res=(); pass=0; total=0
LIST=$(sed -n 's/^LIST="\(.*\)"$/\1/p' $S/run_all.sh); [ $(echo $LIST | wc -w) = 13 ] || { echo "LIST not read"; exit 1; }
check() {  # check <name> <condition result 0/1> <detail>
  total=$((total+1)); if [ "$2" = 0 ]; then pass=$((pass+1)); res+=("PASS $1: $3"); else res+=("FAIL $1: $3"); fi
}
mk() { : > $M/fail.txt; bash $M/make_mock.sh $1 > /dev/null || { echo "make_mock $1 failed"; exit 1; }; }
mk M1; out=$(MOCK=1 GUARD_ONLY=1 bash $M/out/M1/run_all.sh 2>&1); echo "$out" > $M/out/M1/out.txt
echo "$out" | grep -q "^guard ok" && [ ! -e $M/out/M1/profiles ]; check M1 $? "$(echo "$out" | tail -1 | cut -c1-120)"
mk M2; MOCK=1 bash $M/out/M2/run_all.sh > $M/out/M2/out.txt 2>&1; rc=$?
okn=$(grep -c -E '^# [^ ]+ [a-z0-9_]+ ok$' $M/out/M2/out.txt); dirs=$(find $M/out/M2/profiles -mindepth 1 -maxdepth 1 -type d | wc -l)
[ $rc = 0 ] && grep -q "ncu slot ends: 13/13 runs ok" $M/out/M2/out.txt && [ $dirs = 13 ] && [ $okn = 13 ]
check M2 $? "exit $rc; $okn runs ok, $dirs run folders; $(tail -1 $M/out/M2/out.txt | cut -c1-100)"
i=3
for inj in "e19_fkl_batch_150 extra" "cudnn_epilogue noreport" "e16_mma_raw nan" "e20_fkl_10 nvtxmissing" "cutlass_fmha badname"; do
  t=M$i; mk $t; echo "$inj" > $M/fail.txt; r=${inj% *}
  MOCK=1 bash $M/out/$t/run_all.sh > $M/out/$t/out.txt 2>&1; rc=$?
  pos=$(echo $LIST | tr ' ' '\n' | grep -n -x $r | cut -d: -f1); dirs=$(find $M/out/$t/profiles -mindepth 1 -maxdepth 1 -type d | wc -l)
  [ $rc = 1 ] && grep -q "STOPPED at $r " $M/out/$t/out.txt && ! grep -q "ncu slot ends" $M/out/$t/out.txt && [ $dirs = $pos ]
  check $t $? "inject '$inj': exit $rc; $(grep -h 'STOP' $M/out/$t/out.txt | head -2 | tr '\n' ' ' | cut -c1-140); run folders $dirs (= position $pos of $r)"
  i=$((i+1))
done
: > $M/fail.txt
mk M8; python3 -I -c 'import fcntl, sys, time; f = open(sys.argv[1], "w"); fcntl.flock(f, fcntl.LOCK_EX); time.sleep(20)' $T/scratch/gpu-window.lock & H=$!
sleep 1; out=$(MOCK=1 bash $M/out/M8/run_all.sh 2>&1); kill $H; wait $H 2>/dev/null
echo "$out" | grep -q "holds $T/scratch/gpu-window.lock: not starting" && [ ! -e $M/out/M8/profiles ]; check M8 $? "$(echo "$out" | tail -1 | cut -c1-120)"
mk M9; mkdir -p $M/fakebin; printf '#!/bin/bash\nsleep 20\n' > $M/fakebin/nvcc; chmod +x $M/fakebin/nvcc; $M/fakebin/nvcc & F=$!
sleep 1; out=$(MOCK=1 bash $M/out/M9/run_all.sh 2>&1); kill $F; wait $F 2>/dev/null
echo "$out" | grep -q "something else runs" && [ ! -e $M/out/M9/profiles ]; check M9 $? "$(echo "$out" | tail -1 | cut -c1-140)"
out=$(MOCK=1 GUARD_ONLY=1 bash $S/run_all.sh 2>&1)
echo "$out" | grep -q "MOCK is set, but this is not a mock copy\|this is the slot's own script"; check M10 $? "$(echo "$out" | tail -1 | cut -c1-120)"
printf '%s\n' "${res[@]}"; echo "MOCK TESTS: $pass/$total passed"
[ $pass = $total ]
