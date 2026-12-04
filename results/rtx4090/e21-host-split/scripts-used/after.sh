#!/bin/bash
# E21-DIAG: the analysis of the e21-host-split window, CPU only (nice 19, cores 8-15,24-31; nothing runs on the GPU, CUDA_VISIBLE_DEVICES empty).
#   after.sh <record folder> [<scratch folder>]
# The record folder is results/rtx4090/e21-host-split (its window/ is the window's output); the scratch folder is the window's
# (scratch/e21diag/window: the nsys exports; for a development run scratch/e21diag/dev-<name>, whose window/ is then used). It analyses
# nothing unless the window ended cleanly ("ended (GPU steps)", no "STOPPED", every process exit 0, every export done). Then, into
# <record folder>/analysis/:
#   0. provenance.txt: the "# repo:" and "# fkl:" lines of every CSV of the window (one commit, no -dirty; FKL aa5a538), the frame's sha256 in
#      every CSV's notes;
#   1. nsys/<run>-split-{calls,rows}.csv and .txt: cross-library/e21_nsys_calls.py on every nsys run's SQLite export, with the run's
#      e21_split_timing.csv as --expect (C's rows fkl, hand_cuda and hand_padded, 100 calls each per N);
#   2. summary.csv, summary.md: scripts-used/host_split_summary.py.
set -u
REC=$(readlink -f ${1:?usage: after.sh <record folder> [<scratch folder>]}); S=${2:-/home/oscar/tfkl-bench/scratch/e21diag/window}
HERE=$(dirname $(readlink -f $0)); X=$(readlink -f $HERE/../../../../cross-library)
WIN=$REC/window; [ -d $S/window ] && [ ! -d $WIN ] && WIN=$S/window
A=$REC/analysis
export CUDA_VISIBLE_DEVICES= TMPDIR=/home/oscar/tfkl-bench/scratch/e21diag/tmp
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
{ echo "the '# repo:' lines of every CSV of the window:"; grep -h '^# repo:' $WIN/*/*/e21_split_*.csv | sort | uniq -c
  echo "the '# fkl:' lines:"; grep -h '^# fkl:' $WIN/*/*/e21_split_*.csv | sort | uniq -c
  echo "CSV files whose notes do not name the frame's sha256 ccfcf631...: $(grep -L 'ccfcf63168c0ed8df0776f9004d7851e315dc7bcf70422cd0c948f8318a6ad82' $WIN/*/*/e21_split_*.csv | wc -l)"
  echo "CSV files with '# INCOMPLETE': $(grep -l '^# INCOMPLETE' $WIN/*/*/e21_split_*.csv | wc -l)"; } > $A/provenance.txt
cat $A/provenance.txt
[ "$(grep -h '^# repo:' $WIN/*/*/e21_split_*.csv | sort -u | wc -l)" = 1 ] || say "PROVENANCE: more than one repository commit (provenance.txt)"
grep -h '^# repo:' $WIN/*/*/e21_split_*.csv | grep -q -- '-dirty' && say "PROVENANCE: a -dirty commit (provenance.txt)"
# 1. nsys per call
for d in $S/nsys-export/*/; do
  r=$(basename $d)
  run python3 -I -B $X/e21_nsys_calls.py $d/split.sqlite --program split --calls-csv $A/nsys/$r-split-calls.csv --rows-csv $A/nsys/$r-split-rows.csv \
    --expect $WIN/$r/split/e21_split_timing.csv > $A/nsys/$r-split.txt 2>&1
  say "nsys $r: exit $? ($(tail -1 $A/nsys/$r-split.txt | cut -c1-120))"
done
# 2. the summary
run python3 -I -B $HERE/host_split_summary.py $WIN $A --csv $A/summary.csv --md $A/summary.md > /dev/null 2>&1
say "summary: exit $? ($(tail -1 $A/summary.md))"
say "after.sh: done"
