#!/bin/bash
# The mock suite of window.sh (CPU only, nice 19, no GPU program; each test in its own folder under mock/; PE_* variables point the window at them).
#   M1 guards refuse: (a) the GPU-window lock is held; (b) a foreign compile job (a copy of sleep named nvcc) is running; (c) the output folder exists;
#      (d) TMPDIR is not empty. Each must exit 1 with its message, and write nothing.
#   M2 a full run: 2 rounds (round 2 reversed) of the 10 units + the 3 warm-up compiles, real compiles (NICE 19); then check_timed.sh on its objects:
#      all 23 must be identical to the programs' kernels.
#   M3 the watcher: a foreign "nvcc" starts during the warm-up; the window must stop (DISTURBED, watcher.log, STOPPED, exit 1).
#   M4 a compile that is not ok (PE_TIMEOUT=1: the first compile times out): the window must stop (STOPPED, exit 1).
set -u
T=/home/oscar/tfkl-bench; C=$T/scratch/part-e/compile2; MK=$C/${MOCKDIR:-mock}
[ -e $MK ] && { echo "$MK exists"; exit 1; }
# the fake compile job: a bash script named nvcc (its process name is nvcc), alive for $1 seconds
mkdir -p $MK/fake && printf '#!/bin/bash\nfor i in $(seq 1 $1); do sleep 1; done\n' > $MK/fake/nvcc && chmod +x $MK/fake/nvcc && cp $MK/fake/nvcc $MK/fake/pdflatex && cp $MK/fake/nvcc $MK/fake/cc1plus
# the lock holder: one python process (killing it frees the lock; flock's child would keep it)
hold_lock() { python3 -I -c "import fcntl, time; f = open('$T/scratch/gpu-window.lock', 'w'); fcntl.flock(f, fcntl.LOCK_EX); time.sleep(60)" & LP=$!; }
exec > >(tee -a $MK/mock-console.txt) 2>&1
say() { echo "# $(date -Iseconds) $*"; }
R=0
pass() { say "PASS $*"; }
nopass() { say "FAIL $*"; R=1; }
env_for() { mkdir -p $MK/$1/tmp; echo "PE_OUT=$MK/$1/window PE_WORK=$MK/$1/work PE_TMP=$MK/$1/tmp PE_LOG=$MK/$1/e0-run.log NICE=19"; }
say "mock suite start; window.sh sha256 $(sha256sum < $C/window.sh | cut -c1-64)"
# M1a lock held
hold_lock; sleep 1
out=$(env $(env_for m1a) bash $C/window.sh 2>&1); rc=$?; kill $LP; wait $LP 2>/dev/null
[ $rc = 1 ] && echo "$out" | grep -q "holds .*gpu-window.lock" && [ ! -e $MK/m1a/window ] && pass "M1a lock held: $out" || nopass "M1a (rc $rc): $out"
# M1b foreign nvcc
$MK/fake/nvcc 60 & FP=$!; sleep 1
out=$(env $(env_for m1b) bash $C/window.sh 2>&1); rc=$?; kill $FP; wait $FP 2>/dev/null
[ $rc = 1 ] && echo "$out" | grep -q "a build or a compile job is running" && [ ! -e $MK/m1b/window ] && pass "M1b foreign nvcc: $(echo $out | cut -c1-200)" || nopass "M1b (rc $rc): $out"
# M1e, M1f foreign pdflatex, foreign cc1plus
for fk in pdflatex cc1plus; do
  $MK/fake/$fk 60 & FP=$!; sleep 1
  out=$(env $(env_for m1$fk) bash $C/window.sh 2>&1); rc=$?; kill $FP; wait $FP 2>/dev/null
  [ $rc = 1 ] && echo "$out" | grep -q "a build or a compile job is running" && echo "$out" | grep -q "fake/$fk" && [ ! -e $MK/m1$fk/window ] && pass "M1 foreign $fk: $(echo $out | cut -c1-200)" || nopass "M1 $fk (rc $rc): $out"
done
# M1c output folder exists
mkdir -p $MK/m1c/window; out=$(env $(env_for m1c) bash $C/window.sh 2>&1); rc=$?
[ $rc = 1 ] && echo "$out" | grep -q "exists (nothing is overwritten)" && [ -z "$(ls -A $MK/m1c/window)" ] && pass "M1c output exists: $out" || nopass "M1c (rc $rc): $out"
# M1d TMPDIR not empty
mkdir -p $MK/m1d/tmp && touch $MK/m1d/tmp/x; out=$(env $(env_for m1d) bash $C/window.sh 2>&1); rc=$?
[ $rc = 1 ] && echo "$out" | grep -q "is not an empty directory" && [ ! -e $MK/m1d/window ] && pass "M1d TMPDIR not empty: $out" || nopass "M1d (rc $rc): $out"
# M2 full run, 2 rounds
say "M2 start (2 rounds, real compiles at nice 19)"
env $(env_for m2) PE_ROUNDS=2 bash $C/window.sh > /dev/null 2>&1; rc=$?
rows=$(grep -v '^#' $MK/m2/window/part_e_compile.csv 2>/dev/null | awk -F, 'NR > 1 && $5 == "ok"' | wc -l)
warm=$(grep -v '^#' $MK/m2/window/part_e_compile_warmup.csv 2>/dev/null | awk -F, 'NR > 1 && $5 == "ok"' | wc -l)
r2=$(grep -v '^#' $MK/m2/window/part_e_compile.csv | awk -F, 'NR > 1 && $2 == 2 && $3 == 1 {print $4}')
[ $rc = 0 ] && [ $rows = 20 ] && [ $warm = 3 ] && [ "$r2" = e16_mma_fp8kv_fused_d128 ] && grep -q "window part-e-compile-[0-9a-f]* ended" $MK/m2/e0-run.log \
  && pass "M2 full run: exit 0, 20 + 3 rows ok, round 2 starts with $r2 (reversed), e0-run.log lines written" || nopass "M2 (rc $rc, rows $rows, warm $warm, r2 '$r2')"
bash $C/check_timed.sh $MK/m2/work $MK/m2/timed-check > /dev/null 2>&1; rc=$?
[ $rc = 0 ] && pass "M2 SASS check: $(tail -1 $MK/m2/timed-check/console.txt)" || nopass "M2 SASS check (rc $rc): $(tail -1 $MK/m2/timed-check/console.txt)"
# M3 the watcher
say "M3 start (the watcher)"
env $(env_for m3) PE_ROUNDS=1 bash $C/window.sh > /dev/null 2>&1 & WP=$!
for i in $(seq 1 120); do grep -q "start warm-up" $MK/m3/window/window-console.txt 2>/dev/null && break; sleep 0.5; done
sleep 2; $MK/fake/nvcc 60 & FP=$!
wait $WP; rc=$?; kill $FP; wait $FP 2>/dev/null
[ $rc = 1 ] && [ -e $MK/m3/window/DISTURBED ] && grep -q WATCHER $MK/m3/window/watcher.log && grep -q "STOPPED during warm-up" $MK/m3/e0-run.log \
  && ! pgrep -f "$MK/m3/work" > /dev/null && pass "M3 watcher: $(head -1 $MK/m3/window/watcher.log | cut -c1-200); $(sed -n 2p $MK/m3/window/watcher.log)" || nopass "M3 (rc $rc)"
# M3b the watcher on a TeX program
env $(env_for m3b) PE_ROUNDS=1 bash $C/window.sh > /dev/null 2>&1 & WP=$!
for i in $(seq 1 120); do grep -q "start warm-up" $MK/m3b/window/window-console.txt 2>/dev/null && break; sleep 0.5; done
sleep 2; $MK/fake/pdflatex 60 & FP=$!
wait $WP; rc=$?; kill $FP; wait $FP 2>/dev/null
[ $rc = 1 ] && [ -e $MK/m3b/window/DISTURBED ] && grep -q "WATCHER.*fake/pdflatex" $MK/m3b/window/watcher.log && grep -q "STOPPED during warm-up" $MK/m3b/e0-run.log \
  && pass "M3b watcher, pdflatex: $(head -1 $MK/m3b/window/watcher.log | cut -c1-200)" || nopass "M3b (rc $rc)"
# M4 a compile that is not ok
env $(env_for m4) PE_TIMEOUT=1 bash $C/window.sh > /dev/null 2>&1; rc=$?
[ $rc = 1 ] && grep -q "STOPPED after warm-up (exit 1)" $MK/m4/e0-run.log && grep -q "timeout (1 s)" $MK/m4/window/part_e_compile_warmup.csv \
  && [ ! -e $MK/m4/window/part_e_compile.csv ] && pass "M4 not ok: $(grep 'STOPPED' $MK/m4/e0-run.log | cut -c1-150)" || nopass "M4 (rc $rc)"
pgrep -f "$MK/fake/" > /dev/null && nopass "a fake nvcc is still running"
[ $R = 0 ] && say "mock suite: all PASS" || say "mock suite: FAILURES"
exit $R
