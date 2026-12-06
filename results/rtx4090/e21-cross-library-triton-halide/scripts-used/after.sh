#!/bin/bash
# E21-TRITON-HALIDE: the analysis of the window e21-cross-library-triton-halide, CPU only (nice 19, cores 8-15,24-31; nothing runs on the
# GPU, CUDA_VISIBLE_DEVICES is empty). E21's after.sh (results/rtx4090/e21-cross-library/scripts-used/after.sh) for the processes cpp (the
# control rows fkl and fkl_half_pixel), triton and halide.
#   after.sh <record folder> [<scratch folder>]
# The record folder is results/rtx4090/e21-cross-library-triton-halide (its window/ is the window's output); the scratch folder is the
# window's (scratch/e21th/window: the check pass's outputs and the nsys exports; for a development run, scratch/e21th/dev-<name>, whose
# window/ is then used in place of the record's). It analyses nothing unless the window ended cleanly ("ended (GPU steps)", no "STOPPED",
# every process exit 0, every export done). Then, into <record folder>/analysis/:
#   0. provenance.txt: the "# repo:" lines of every CSV of the window (one commit, no -dirty), the "# fkl:" lines of the C++ and Halide CSVs,
#      the frame's sha256 in every CSV's notes;
#   1. pairs.csv, pairs.txt: cross-library/e21_compare_outputs.py on the check pass's dump CSVs, --expect triton,halide (both with fkl);
#   2. nsys/<run>-<program>-{calls,rows}.csv and .txt: cross-library/e21_nsys_calls.py on every nsys run's SQLite export, with the run's
#      timing CSV as --expect (every row and N must have its 100 calls); the module loads per timed call included;
#   3. summary.csv, summary.md, summary.txt: scripts-used/e21th_summary.py (whole_call over the quiet runs, kernel_only, span and the counts
#      over the nsys runs, the pairs, the compile counters, the clock), with old = the E21 record's analysis/summary.csv (#94) for fkl and
#      fkl_half_pixel;
#   4. halide-cuda.stmt, halide-cuda-ptx.txt: the Halide row's CUDA pipeline lowered by the window's binary (E21_HALIDE_STMT, CPU only): its
#      statement (kernels, allocations) and the PTX kernel entries and the counts of its division and fma instructions.
# The scripts are the record's checkout's (cross-library/ and this folder). numpy comes from venv-plot (only e21_compare_outputs.py needs it).
set -u
REC=$(readlink -f ${1:?usage: after.sh <record folder> [<scratch folder>]}); S=${2:-/home/oscar/tfkl-bench/scratch/e21th/window}
HERE=$(dirname $(readlink -f $0)); ROOT=$(readlink -f $HERE/../../../..); X=$ROOT/cross-library; PY=/home/oscar/tfkl-bench/venv-plot/bin/python
WIN=$REC/window; [ -d $S/window ] && [ ! -d $WIN ] && WIN=$S/window
A=$REC/analysis; OLD=$ROOT/results/rtx4090/e21-cross-library/analysis/summary.csv
export CUDA_VISIBLE_DEVICES= TMPDIR=/home/oscar/tfkl-bench/scratch/e21th/tmp
say() { echo "# $(date -Iseconds) $*"; }
run() { taskset -c 8-15,24-31 nice -n 19 "$@"; }
[ -d $WIN ] || { echo "no window folder $WIN"; exit 1; }
[ -e $A ] && { echo "$A exists: nothing is overwritten"; exit 1; }
[ -f $OLD ] || { echo "no $OLD (the E21 record's summary)"; exit 1; }
grep -q "ended (GPU steps)" $WIN/window-console.txt && ! grep -q "STOPPED" $WIN/window-console.txt || { echo "the window did not end cleanly: nothing analysed"; exit 1; }
bad=$(for f in $WIN/*/*/exit_code.txt; do [ "$(cat $f)" = 0 ] || echo $f; done)
[ -z "$bad" ] || { echo "a process did not exit 0: $bad"; exit 1; }
grep -q "window and exports end" $WIN/window-console.txt || { echo "the nsys exports did not all end: nothing analysed"; exit 1; }
mkdir -p $A/nsys
exec > >(tee -a $A/after-console.txt) 2>&1
say "after.sh starts: window $WIN, scratch $S; scripts $X, $HERE; old $OLD"
# 0. provenance
{ echo "the '# repo:' lines of every CSV of the window:"; grep -h '^# repo:' $WIN/*/*/e21_*.csv | sort | uniq -c
  echo "the '# fkl:' lines of the C++ and Halide CSVs:"; grep -h '^# fkl:' $WIN/*/cpp/e21_*.csv $WIN/*/halide/e21_*.csv | sort | uniq -c
  echo "CSV files whose notes do not name the frame's sha256 ccfcf631...: $(grep -L 'ccfcf63168c0ed8df0776f9004d7851e315dc7bcf70422cd0c948f8318a6ad82' $WIN/*/*/e21_*.csv | wc -l)"
  echo "CSV files with '# INCOMPLETE': $(grep -l '^# INCOMPLETE' $WIN/*/*/e21_*.csv | wc -l)"; } > $A/provenance.txt
cat $A/provenance.txt
[ "$(grep -h '^# repo:' $WIN/*/*/e21_*.csv | sort -u | wc -l)" = 1 ] || say "PROVENANCE: more than one repository commit (provenance.txt)"
grep -h '^# repo:' $WIN/*/*/e21_*.csv | grep -q -- '-dirty' && say "PROVENANCE: a -dirty commit (provenance.txt)"
# 1. the pairs
run $PY -I -B $X/e21_compare_outputs.py $WIN/check-pass/cpp/e21_cpp_dump.csv $WIN/check-pass/triton/e21_triton_dump.csv \
  $WIN/check-pass/halide/e21_halide_dump.csv --expect triton,halide --csv $A/pairs.csv --out $A/pairs.txt > /dev/null 2>&1
say "pairs: exit $? ($(tail -1 $A/pairs.txt | cut -c1-150))"
# 2. nsys per call
for d in $S/nsys-export/*/; do
  r=$(basename $d)
  for p in cpp triton halide; do
    run python3 -I -B $X/e21_nsys_calls.py $d/$p.sqlite --program $p --calls-csv $A/nsys/$r-$p-calls.csv --rows-csv $A/nsys/$r-$p-rows.csv \
      --expect $WIN/$r/$p/e21_${p}_timing.csv > $A/nsys/$r-$p.txt 2>&1
    say "nsys $r/$p: exit $? ($(tail -1 $A/nsys/$r-$p.txt | cut -c1-120))"
  done
done
# 3. the summary
quiet=quiet-run; [ -d $WIN/quiet-run1 ] || quiet=run   # a development run has run1, not quiet-run1
run python3 -I -B $HERE/e21th_summary.py $WIN $A --quiet $quiet --nsys nsys-run --old $OLD --csv $A/summary.csv --md $A/summary.md --out $A/summary.txt > /dev/null 2>&1
say "summary: exit $? ($(tail -1 $A/summary.txt))"
# 4. the Halide row's CUDA lowering, by the window's binary (CPU only; nothing runs on a GPU)
HBIN=$(grep -o -E '/[^ ]*/e21_halide_cpp sha256 [0-9a-f]{64}' $WIN/window-console.txt | head -1)
HB=${HBIN%% sha256 *}; HSHA=${HBIN##* }
if [ -x "$HB" ] && [ "$(sha256sum < $HB | cut -c1-64)" = "$HSHA" ]; then
  L=$TMPDIR/halide-lowering-$$; mkdir -p $L
  run env -i HOME=$HOME PATH=/usr/bin:/bin CUDA_VISIBLE_DEVICES= E21_HALIDE_STMT=$L/halide-cuda $HB > $L/stmt-console.txt 2>&1
  cp $L/halide-cuda.stmt $A/halide-cuda.stmt
  { echo "the Halide row's CUDA pipeline, lowered by $HB (sha256 $HSHA, the window's binary), E21_HALIDE_STMT (CPU only)"
    echo "kernel entries in the PTX: $(grep -o -E '\.entry [A-Za-z0-9_]+' $L/halide-cuda.s | sort -u | tr '\n' ' ')"
    echo "launch bounds: $(grep -o -E '\.maxntid [0-9]+, [0-9]+, [0-9]+' $L/halide-cuda.s | sort -u | tr '\n' ' ')"
    echo "allocations in the lowered statement (lines with 'allocate'): $(grep -c -i 'allocate' $L/halide-cuda.stmt)"
    echo "PTX instructions: $(grep -o -E '(div\.[a-z0-9.]+|fma\.rn\.f32|mul\.f32|mul\.rn\.f32|add\.f32|sub\.f32|cvt\.rmi[a-z0-9.]*)' $L/halide-cuda.s | sort | uniq -c | tr -s ' ' | tr '\n' ';')"; } > $A/halide-cuda-ptx.txt
  cat $A/halide-cuda-ptx.txt
else
  say "the Halide binary named in the console ($HB) is missing or its sha256 differs: no lowering written"
fi
say "after.sh: done"
