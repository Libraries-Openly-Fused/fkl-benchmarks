#!/bin/bash
# E19-RETIME-94FD215, after the E19 re-time window at FKL 94fd215 (CPU only, nice 19: reads the CSVs of the window and of the records it is
# compared with). The aa5a538 re-time's after.sh (../e19-crop-sweep-retime-aa5a538/scripts-used/), with the aa5a538 re-time as the third side
# in place of the 9139ee0 re-time.
#   after.sh <record folder (results/rtx4090/e19-crop-sweep-retime-94fd215 of the checkout)> [<E19-ROUNDCAST part 3's window folder>]
# The records it compares with are those of the same checkout: results/rtx4090/e19-crop-sweep (old), results/rtx4090/e19-crop-sweep-retime-304492a/window
# (side B, FKL 304492a) and results/rtx4090/e19-crop-sweep-retime-aa5a538/window (FKL aa5a538).
# 0. the window must have ended cleanly: its console has "ended (GPU steps)" and no "STOPPED", and every one of the 64 run folders has
#    exit_code 0; otherwise nothing is analysed (an affected run is redone, not used);
# 1. the provenance of every run's two CSVs (the lines "# repo:" and "# fkl:"): one repository commit for all 64 runs, and FKL 94fd215;
# 2. e19_retime_report.py: old / 304492a / aa5a538 / new -> <record>/analysis/retime-report.txt, retime-summary.csv, retime-table.md;
# 3. rt1_differences.py on the new window's sweeps (warmup and quiet-run1..3): the largest difference of fkl_batch's tensor from each baseline
#    per N, and that these are the same in every sweep -> <record>/differences/e19_crop_sweep_differences.csv and consistency.txt; then the
#    file against the aa5a538 re-time's (../e19-crop-sweep-retime-aa5a538/differences/) and side B's (../e19-crop-sweep-retime-304492a/differences-B/):
#    identical, or the rows that differ -> differences/vs-aa5a538.txt and differences/vs-304492a-B.txt;
# 4. e19_checks_compare.py: the checks CSVs of the 64 runs, line by line without the "#" lines, against the aa5a538 window's runs of the same N
#    (analysis/checks-vs-aa5a538.txt); with the second argument, also against the build R of E19-ROUNDCAST part 3 (its window's
#    timing/<round>/N<NNN>-R runs, N = 10, 50 and 150; analysis/checks-vs-part3-R.txt);
# 5. e19_clock.py: the SM clock inside the runs, per sweep (analysis/clock-by-sweep.txt).
# Stops at the first failure.
set -u
REC=$(readlink -f ${1:?usage: after.sh <record folder> [<part 3 window folder>]}); P3=${2:-}; HERE=$(dirname $(readlink -f $0)); R=$(dirname $REC)
OLD=$R/e19-crop-sweep; B=$R/e19-crop-sweep-retime-304492a/window; BDIFF=$R/e19-crop-sweep-retime-304492a/differences-B/e19_crop_sweep_differences.csv
P=$R/e19-crop-sweep-retime-aa5a538/window; PDIFF=$R/e19-crop-sweep-retime-aa5a538/differences/e19_crop_sweep_differences.csv
WIN=$REC/window
FKL=94fd215ea83d1c598b0b0a05d1c68db3f27aa55a
for d in $REC/analysis $REC/differences; do [ -e $d ] && { echo "$d exists: not starting"; exit 1; }; done
[ -d $OLD/quiet-run1 ] && [ -d $B/quiet-run1-B ] && [ -d $P/quiet-run1 ] && [ -d $WIN/quiet-run1 ] && [ -f $BDIFF ] && [ -f $PDIFF ] \
  || { echo "a record folder is missing: not starting"; exit 1; }
[ -z "$P3" ] || [ -d $P3/timing ] || { echo "$P3 has no timing/ folder (part 3's window): not starting"; exit 1; }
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
nice -n 19 python3 -I -B $HERE/e19_retime_report.py $OLD $B $P $WIN --out $REC/analysis/retime-report.txt --csv $REC/analysis/retime-summary.csv \
  --md $REC/analysis/retime-table.md > /dev/null || { echo "e19_retime_report.py failed"; exit 1; }
# 3. the differences, and against the aa5a538 re-time's and side B's
nice -n 19 python3 -I -B $HERE/rt1_differences.py $WIN warmup quiet-run1 quiet-run2 quiet-run3 --out $REC/differences/e19_crop_sweep_differences.csv \
  --report $REC/differences/consistency.txt > /dev/null || { echo "rt1_differences.py failed"; exit 1; }
for x in "aa5a538 $PDIFF vs-aa5a538.txt the aa5a538 re-time's" "304492a-B $BDIFF vs-304492a-B.txt side B's at FKL 304492a"; do
  set -- $x; lbl=$1; ref=$2; f=$3; shift 3; who="$*"
  if cmp -s $REC/differences/e19_crop_sweep_differences.csv $ref; then
    echo "e19_crop_sweep_differences.csv: identical to $who ($ref)" > $REC/differences/$f
  else
    { echo "e19_crop_sweep_differences.csv differs from $who ($ref): the rows that differ (< $lbl, > this window):"
      diff $ref $REC/differences/e19_crop_sweep_differences.csv; } > $REC/differences/$f
  fi
done
# 4. the checks CSVs
nice -n 19 python3 -I -B $HERE/e19_checks_compare.py $WIN warmup quiet-run1 quiet-run2 quiet-run3 --ref "aa5a538=$P/*/N{n:03d}" \
  --out $REC/analysis/checks-vs-aa5a538.txt > /dev/null || { echo "e19_checks_compare.py (aa5a538) failed"; exit 1; }
if [ -n "$P3" ]; then
  nice -n 19 python3 -I -B $HERE/e19_checks_compare.py $WIN warmup quiet-run1 quiet-run2 quiet-run3 --ref "part3-R=$(readlink -f $P3)/timing/*/N{n:03d}-R" \
    --out $REC/analysis/checks-vs-part3-R.txt > /dev/null || { echo "e19_checks_compare.py (part 3) failed"; exit 1; }
fi
# 5. the clock
nice -n 19 python3 -I -B $HERE/e19_clock.py $WIN warmup quiet-run1 quiet-run2 quiet-run3 > $REC/analysis/clock-by-sweep.txt || { echo "e19_clock.py failed"; exit 1; }
cat $REC/analysis/provenance.txt; head -40 $REC/analysis/retime-report.txt; head -20 $REC/differences/consistency.txt; head -5 $REC/differences/vs-*.txt
tail -2 $REC/analysis/checks-vs-*.txt; tail -1 $REC/analysis/clock-by-sweep.txt
echo "after.sh: done"
