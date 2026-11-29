#!/bin/bash
# WIN-4090, after the E20 window (CPU only, nice 19: reads the window's files and the SQLite export of its nsys report; nothing runs on the GPU).
#   after.sh <record folder (results/rtx4090/e20-reductions of the checkout)> <SQLite export> <nsys report (archive/e20-reductions-window-nsys/)>
# 0. the window must have ended cleanly: its console has "ended (GPU steps)" and no "STOPPED", and every run folder (unused, quiet-run1..3,
#    nsys) has exit_code 0; otherwise nothing is analysed (an affected run is redone, not used);
# 1. e20_trace.py on the export, with the nsys run's timing CSV -> <record>/analysis/e20-trace.csv and e20-trace.txt;
# 2. e20_summary.py on <record>/window, with the trace (for the bound) -> <record>/analysis/ (e20-summary.csv, e20-ratios.csv, e20-report.txt,
#    e20-tables.md);
# 3. e20_clock.py: the SM clock during every run -> <record>/analysis/clock-by-run.txt and .csv;
# 4. the nsys report's size and sha256 -> <record>/analysis/nsys-report.txt (the report stays in the archive folder, out of the record: files
#    over 1 MiB are left out of a record).
# Stops at the first failure.
set -u
usage="usage: after.sh <record folder> <sqlite> <nsys report>"
REC=$(readlink -f ${1:?$usage}); DB=$(readlink -f ${2:?$usage}); REP=$(readlink -f ${3:?$usage}); HERE=$(dirname $(readlink -f $0))
A=$REC/analysis; WIN=$REC/window
[ -e $A ] && { echo "$A exists: not starting"; exit 1; }
grep -q "ended (GPU steps)" $WIN/window-console.txt 2> /dev/null && ! grep -q "STOPPED" $WIN/window-console.txt \
  || { echo "the window did not end cleanly ($WIN/window-console.txt): nothing is analysed"; exit 1; }
for r in unused quiet-run1 quiet-run2 quiet-run3 nsys; do
  [ "$(cat $WIN/$r/exit_code.txt 2> /dev/null)" = 0 ] || { echo "$WIN/$r did not exit 0: nothing is analysed"; exit 1; }
done
[ -f $DB ] && [ -f $REP ] || { echo "no $DB or $REP: not starting"; exit 1; }
case $REP in $REC/*) echo "the nsys report $REP is inside the record: it must stay out of it"; exit 1;; esac
mkdir -p $A
nice -n 19 python3 -I -B $HERE/e20_trace.py $DB --timing $WIN/nsys/e20_reductions.csv --csv $A/e20-trace.csv --out $A/e20-trace.txt > $A/e20-trace-console.txt 2>&1 \
  || { echo "e20_trace.py failed: $A/e20-trace-console.txt"; cat $A/e20-trace-console.txt; exit 1; }
nice -n 19 python3 -I -B $HERE/e20_summary.py $WIN --trace $A/e20-trace.csv --out-dir $A > $A/e20-summary-console.txt 2>&1 \
  || { echo "e20_summary.py failed: $A/e20-summary-console.txt"; cat $A/e20-summary-console.txt; exit 1; }
nice -n 19 python3 -I -B $HERE/e20_clock.py $WIN --out $A/clock-by-run.txt --csv $A/clock-by-run.csv > /dev/null 2>&1 || { echo "e20_clock.py failed"; exit 1; }
{ ls -l $REP | awk '{printf "%s bytes (%.1f MiB)  %s\n", $5, $5 / 1048576, $9}' && sha256sum $REP; } > $A/nsys-report.txt || { echo "the nsys report's size or sha256 failed"; exit 1; }
cat $A/e20-trace-console.txt $A/e20-summary-console.txt $A/clock-by-run.txt $A/nsys-report.txt
echo "after.sh: done"
