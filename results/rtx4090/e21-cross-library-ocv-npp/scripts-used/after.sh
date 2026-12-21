#!/bin/bash
# E21-OCV-NPP: the analysis of the window e21-cross-library-ocv-npp, CPU only (nice 19, cores 8-15,24-31; nothing runs on the GPU,
# CUDA_VISIBLE_DEVICES is empty). E21's after.sh (results/rtx4090/e21-cross-library/scripts-used/after.sh) for the C++ program alone, plus
# step 4 (this window against E21's). numpy (e21_compare_outputs.py only) comes from venv-plot, as in E21's after.sh.
#   after.sh <record folder> [<scratch folder>]
# The record folder is results/rtx4090/e21-cross-library-ocv-npp (its window/ is the window's output); the scratch folder is the window's
# (scratch/e21ocv/window: the check pass's outputs and the nsys exports; for a development run, scratch/e21ocv/dev-<name>, whose window/ is
# then used in place of the record's). It analyses nothing unless the window ended cleanly ("ended (GPU steps)", no "STOPPED", every process
# exit 0, every export done). Then, into <record folder>/analysis/:
#   0. provenance.txt: the "# repo:" lines of every CSV of the window (one commit, no -dirty), the "# fkl:" lines of the C++ CSVs (ad1dbbb),
#      the frame's sha256 in every CSV's notes;
#   1. pairs.csv, pairs.txt: cross-library/e21_compare_outputs.py on the check pass's dump CSV (every C++ row against its pair; --expect: the
#      six C++ rows that have a pair);
#   2. nsys/<run>-<program>-{calls,rows}.csv and .txt: cross-library/e21_nsys_calls.py on every nsys run's SQLite export, with the run's
#      timing CSV as --expect (every row and N must have its 100 calls);
#   3. summary.csv, summary.md, summary.txt: scripts-used/e21_summary.py (whole_call over the quiet runs, kernel_only, span and the counts
#      over the nsys runs, the pairs, the clock);
#   4. vs-e21-window.csv, vs-e21-window.txt: scripts-used/e21_vs_e21_window.py, every C++ row against the E21 window of 2026-12-04
#      (results/rtx4090/e21-cross-library/analysis/summary.csv of the checkout): old, new, change, both spreads, GPU- or host-bound, exceeds.
# The scripts are the record's checkout's (cross-library/ and this folder). numpy comes from venv-plot (only e21_compare_outputs.py needs it).
set -u
REC=$(readlink -f ${1:?usage: after.sh <record folder> [<scratch folder>]}); S=${2:-/home/oscar/tfkl-bench/scratch/e21ocv/window}
HERE=$(dirname $(readlink -f $0)); X=$(readlink -f $HERE/../../../../cross-library); PY=/home/oscar/tfkl-bench/venv-plot/bin/python
WIN=$REC/window; [ -d $S/window ] && [ ! -d $WIN ] && WIN=$S/window
A=$REC/analysis
export CUDA_VISIBLE_DEVICES= TMPDIR=/home/oscar/tfkl-bench/scratch/e21ocv/tmp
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
  echo "the OpenCV and NPP versions in the C++ CSVs' notes:"; grep -h -o 'OpenCV [^;]*; NPP [^;]*' $WIN/*/cpp/e21_*.csv | sort | uniq -c
  echo "CSV files whose notes do not name the frame's sha256 ccfcf631...: $(grep -L 'ccfcf63168c0ed8df0776f9004d7851e315dc7bcf70422cd0c948f8318a6ad82' $WIN/*/*/e21_*.csv | wc -l)"
  echo "CSV files with '# INCOMPLETE': $(grep -l '^# INCOMPLETE' $WIN/*/*/e21_*.csv | wc -l)"; } > $A/provenance.txt
cat $A/provenance.txt
[ "$(grep -h '^# repo:' $WIN/*/*/e21_*.csv | sort -u | wc -l)" = 1 ] || say "PROVENANCE: more than one repository commit (provenance.txt)"
grep -h '^# repo:' $WIN/*/*/e21_*.csv | grep -q -- '-dirty' && say "PROVENANCE: a -dirty commit (provenance.txt)"
# 1. the pairs
run $PY -I -B $X/e21_compare_outputs.py $WIN/check-pass/cpp/e21_cpp_dump.csv --csv $A/pairs.csv --out $A/pairs.txt \
  --expect hand_cuda,thrust_per_crop,thrust_batch,thrust_batch_table,opencv_percrop,npp > /dev/null 2>&1
say "pairs: exit $? ($(tail -1 $A/pairs.txt | cut -c1-150))"
# e21_compare_outputs.py takes the N values from the dump itself: the count of comparisons must be 6 rows x 2 N x 2 P
np=$(grep -v '^#' $A/pairs.csv 2> /dev/null | tail -n +2 | grep -c .)
[ "$np" = 24 ] && say "pairs: 24 comparisons (6 rows x N 10, 150 x P0, P1)" || say "PAIRS: $np comparisons, not 24"
# 2. nsys per call
for d in $S/nsys-export/*/; do
  r=$(basename $d)
  for p in cpp; do
    run python3 -I -B $X/e21_nsys_calls.py $d/$p.sqlite --program $p --calls-csv $A/nsys/$r-$p-calls.csv --rows-csv $A/nsys/$r-$p-rows.csv \
      --expect $WIN/$r/$p/e21_${p}_timing.csv > $A/nsys/$r-$p.txt 2>&1
    say "nsys $r/$p: exit $? ($(tail -1 $A/nsys/$r-$p.txt | cut -c1-120))"
  done
done
# 3. the summary
quiet=quiet-run; [ -d $WIN/quiet-run1 ] || quiet=run   # a development run has run1, not quiet-run1
run python3 -I -B $HERE/e21_summary.py $WIN $A --quiet $quiet --nsys nsys-run --csv $A/summary.csv --md $A/summary.md --out $A/summary.txt > /dev/null 2>&1
say "summary: exit $? ($(tail -1 $A/summary.txt))"
# 4. this window against E21's (2026-12-04)
OLD=$(readlink -f $HERE/../../e21-cross-library/analysis/summary.csv)
run python3 -I -B $HERE/e21_vs_e21_window.py $OLD $A/summary.csv --csv $A/vs-e21-window.csv --out $A/vs-e21-window.txt > /dev/null 2>&1
say "vs E21 window: exit $? ($(tail -1 $A/vs-e21-window.txt))"
say "after.sh: done"
