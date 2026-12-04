#!/bin/bash
# E21-XLIB: the analysis of the E21 window, CPU only (nice 19, cores 8-15,24-31; nothing runs on the GPU, CUDA_VISIBLE_DEVICES is empty).
#   after.sh <record folder> [<scratch folder>]
# The record folder is results/rtx4090/e21-cross-library (its window/ is the window's output); the scratch folder is the window's
# (scratch/e21/window: the check pass's outputs and the nsys exports; for a development run, scratch/e21/dev-<name>, whose window/ is then
# used in place of the record's). It analyses nothing unless the window ended cleanly ("ended (GPU steps)", no "STOPPED", every process
# exit 0, every export done). Then, into <record folder>/analysis/:
#   0. provenance.txt: the "# repo:" lines of every CSV of the window (one commit, no -dirty), the "# fkl:" lines of the C++ CSVs (aa5a538),
#      the frame's sha256 in every CSV's notes;
#   1. pairs.csv, pairs.txt: cross-library/e21_compare_outputs.py on the check pass's dump CSVs (every row against its pair);
#   2. nsys/<run>-<program>-{calls,rows}.csv and .txt: cross-library/e21_nsys_calls.py on every nsys run's SQLite export, with the run's
#      timing CSV as --expect (every row and N must have its 100 calls);
#   3. summary.csv, summary.md, summary.txt: scripts-used/e21_summary.py (whole_call over the quiet runs, kernel_only, span and the counts
#      over the nsys runs, the pairs, the compile counters, the clock).
# The scripts are the record's checkout's (cross-library/ and this folder). numpy comes from venv-plot (only e21_compare_outputs.py needs it).
set -u
REC=$(readlink -f ${1:?usage: after.sh <record folder> [<scratch folder>]}); S=${2:-/home/oscar/tfkl-bench/scratch/e21/window}
HERE=$(dirname $(readlink -f $0)); X=$(readlink -f $HERE/../../../../cross-library); PY=/home/oscar/tfkl-bench/venv-plot/bin/python
WIN=$REC/window; [ -d $S/window ] && [ ! -d $WIN ] && WIN=$S/window
A=$REC/analysis
export CUDA_VISIBLE_DEVICES= TMPDIR=/home/oscar/tfkl-bench/scratch/e21/tmp
say() { echo "# $(date -Iseconds) $*"; }
run() { taskset -c 8-15,24-31 nice -n 19 "$@"; }
[ -d $WIN ] || { echo "no window folder $WIN"; exit 1; }
[ -e $A ] && { echo "$A exists: nothing is overwritten"; exit 1; }
grep -q "ended (GPU steps)" $WIN/window-console.txt && ! grep -q "STOPPED" $WIN/window-console.txt || { echo "the window did not end cleanly: nothing analysed"; exit 1; }
bad=$(for f in $WIN/*/*/exit_code.txt; do [ "$(cat $f)" = 0 ] || echo $f; done)
[ -z "$bad" ] || { echo "a process did not exit 0: $bad"; exit 1; }
grep -q "window and exports end" $WIN/window-console.txt || { echo "the nsys exports did not all end: nothing analysed"; exit 1; }
mkdir -p $A/nsys
exec > >(tee -a $A/after-console.txt) 2>&1
say "after.sh starts: window $WIN, scratch $S; scripts $X, $HERE"
# 0. provenance
{ echo "the '# repo:' lines of every CSV of the window:"; grep -h '^# repo:' $WIN/*/*/e21_*.csv | sort | uniq -c
  echo "the '# fkl:' lines of the C++ CSVs:"; grep -h '^# fkl:' $WIN/*/cpp/e21_*.csv | sort | uniq -c
  echo "CSV files whose notes do not name the frame's sha256 ccfcf631...: $(grep -L 'ccfcf63168c0ed8df0776f9004d7851e315dc7bcf70422cd0c948f8318a6ad82' $WIN/*/*/e21_*.csv | wc -l)"
  echo "CSV files with '# INCOMPLETE': $(grep -l '^# INCOMPLETE' $WIN/*/*/e21_*.csv | wc -l)"; } > $A/provenance.txt
cat $A/provenance.txt
[ "$(grep -h '^# repo:' $WIN/*/*/e21_*.csv | sort -u | wc -l)" = 1 ] || say "PROVENANCE: more than one repository commit (provenance.txt)"
grep -h '^# repo:' $WIN/*/*/e21_*.csv | grep -q -- '-dirty' && say "PROVENANCE: a -dirty commit (provenance.txt)"
# 1. the pairs
run $PY -I -B $X/e21_compare_outputs.py $WIN/check-pass/cpp/e21_cpp_dump.csv $WIN/check-pass/torch/e21_torch_dump.csv \
  $WIN/check-pass/jax/e21_jax_dump.csv $WIN/check-pass/tvm/e21_tvm_dump.csv --csv $A/pairs.csv --out $A/pairs.txt > /dev/null 2>&1
say "pairs: exit $? ($(tail -1 $A/pairs.txt | cut -c1-150))"
# 2. nsys per call
for d in $S/nsys-export/*/; do
  r=$(basename $d)
  for p in cpp torch jax tvm; do
    run python3 -I -B $X/e21_nsys_calls.py $d/$p.sqlite --program $p --calls-csv $A/nsys/$r-$p-calls.csv --rows-csv $A/nsys/$r-$p-rows.csv \
      --expect $WIN/$r/$p/e21_${p}_timing.csv > $A/nsys/$r-$p.txt 2>&1
    say "nsys $r/$p: exit $? ($(tail -1 $A/nsys/$r-$p.txt | cut -c1-120))"
  done
done
# 3. the summary
quiet=quiet-run; [ -d $WIN/quiet-run1 ] || quiet=run   # a development run has run1, not quiet-run1
run python3 -I -B $HERE/e21_summary.py $WIN $A --quiet $quiet --nsys nsys-run --csv $A/summary.csv --md $A/summary.md --out $A/summary.txt > /dev/null 2>&1
say "summary: exit $? ($(tail -1 $A/summary.txt))"
say "after.sh: done"
