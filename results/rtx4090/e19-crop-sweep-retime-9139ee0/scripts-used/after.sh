#!/bin/bash
# WIN-4090, after the E19 re-time window (CPU only, nice 19: reads the CSVs of the window and of the two records it is compared with).
#   after.sh <record folder (results/rtx4090/e19-crop-sweep-retime-9139ee0 of the checkout)>
# The records it compares with are those of the same checkout: results/rtx4090/e19-crop-sweep (old) and
# results/rtx4090/e19-crop-sweep-retime-304492a/window (side B, FKL 304492a).
# 0. the window must have ended cleanly: its console has "ended (GPU steps)" and no "STOPPED", and every one of the 64 run folders has
#    exit_code 0; otherwise nothing is analysed (an affected run is redone, not used);
# 1. the provenance of every run's two CSVs (the lines "# repo:" and "# fkl:"): one repository commit for all 64 runs, and FKL 9139ee0;
# 2. e19_retime_report.py: old / B / new -> <record>/analysis/retime-report.txt, retime-summary.csv, retime-table.md;
# 3. rt1_differences.py on the new window's sweeps (warmup and quiet-run1..3): the largest difference of fkl_batch's tensor from each baseline
#    per N, and that these are the same in every sweep -> <record>/differences/e19_crop_sweep_differences.csv and consistency.txt; then the
#    file against side B's (../e19-crop-sweep-retime-304492a/differences-B/): identical, or the rows that differ -> differences/vs-304492a-B.txt.
# Stops at the first failure.
set -u
REC=$(readlink -f ${1:?usage: after.sh <record folder>}); HERE=$(dirname $(readlink -f $0)); R=$(dirname $REC)
OLD=$R/e19-crop-sweep; B=$R/e19-crop-sweep-retime-304492a/window; BDIFF=$R/e19-crop-sweep-retime-304492a/differences-B/e19_crop_sweep_differences.csv
WIN=$REC/window
FKL=9139ee0cab55e67fd80c8eff8f50507f1fd5a0a3
for d in $REC/analysis $REC/differences; do [ -e $d ] && { echo "$d exists: not starting"; exit 1; }; done
[ -d $OLD/quiet-run1 ] && [ -d $B/quiet-run1-B ] && [ -d $WIN/quiet-run1 ] && [ -f $BDIFF ] || { echo "a record folder is missing: not starting"; exit 1; }
grep -q "ended (GPU steps)" $WIN/window-console.txt 2> /dev/null && ! grep -q "STOPPED" $WIN/window-console.txt \
  || { echo "the window did not end cleanly ($WIN/window-console.txt): nothing is analysed"; exit 1; }
n=0
for d in $WIN/warmup/N* $WIN/quiet-run[123]/N*; do
  [ "$(cat $d/exit_code.txt 2> /dev/null)" = 0 ] || { echo "$d did not exit 0: nothing is analysed"; exit 1; }
  n=$((n + 1))
done
[ $n = 64 ] || { echo "$n run folders, not 64: nothing is analysed"; exit 1; }
mkdir -p $REC/analysis $REC/differences
# 1. provenance
repo=$(cat $WIN/*/N*/e19_batched_box*.csv | grep '^# repo:' | sort -u); fkl=$(cat $WIN/*/N*/e19_batched_box*.csv | grep '^# fkl:' | sort -u)
{ echo "the '# repo:' lines of the 128 CSVs: $(echo "$repo" | grep -c .) distinct: $repo"; echo "the '# fkl:' lines: $(echo "$fkl" | grep -c .) distinct: $fkl"; } \
  > $REC/analysis/provenance.txt
[ "$(echo "$repo" | grep -c .)" = 1 ] && [ "$fkl" = "# fkl: $FKL" ] || { cat $REC/analysis/provenance.txt; echo "the provenance of the runs is not one commit and FKL $FKL"; exit 1; }
# 2. the report
nice -n 19 python3 -I -B $HERE/e19_retime_report.py $OLD $B $WIN --out $REC/analysis/retime-report.txt --csv $REC/analysis/retime-summary.csv \
  --md $REC/analysis/retime-table.md > /dev/null || { echo "e19_retime_report.py failed"; exit 1; }
# 3. the differences, and against side B's
nice -n 19 python3 -I -B $HERE/rt1_differences.py $WIN warmup quiet-run1 quiet-run2 quiet-run3 --out $REC/differences/e19_crop_sweep_differences.csv \
  --report $REC/differences/consistency.txt > /dev/null || { echo "rt1_differences.py failed"; exit 1; }
if cmp -s $REC/differences/e19_crop_sweep_differences.csv $BDIFF; then
  echo "e19_crop_sweep_differences.csv: identical to side B's at FKL 304492a ($BDIFF)" > $REC/differences/vs-304492a-B.txt
else
  { echo "e19_crop_sweep_differences.csv differs from side B's at FKL 304492a ($BDIFF): the rows that differ (< side B, > this window):"
    diff $BDIFF $REC/differences/e19_crop_sweep_differences.csv; } > $REC/differences/vs-304492a-B.txt
fi
cat $REC/analysis/provenance.txt; head -30 $REC/analysis/retime-report.txt; head -20 $REC/differences/consistency.txt; head -20 $REC/differences/vs-304492a-B.txt
echo "after.sh: done"
