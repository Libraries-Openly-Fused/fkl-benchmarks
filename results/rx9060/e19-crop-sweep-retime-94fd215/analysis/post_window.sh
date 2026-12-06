#!/usr/bin/env bash
# post_window.sh <package folder> <fkl-benchmarks checkout of the window's main commit>: the analysis of the E19 crop sweep re-time after the
# pin move to FKL 94fd215 (e19/window-run and e19/dump-check-run of the package), without the GPU, with the record's own scripts. It is
# ../../e19-crop-sweep-retime-aa5a538/analysis/post_window.sh with the aa5a538 re-time in place of the 9139ee0 re-time (steps 3 and 4: the
# dumps and the differences file compared with the aa5a538 and 304492a re-times'). It writes into <package>/e19/analysis/:
#   1. every rocprofv3/nNNN: rocprof_calls.py --spin (e18-box-phase1/rocprofv3/) -> calls.txt, calls.tsv, calls.err; rpp_spin_with_copies.py
#      (e19-batched-box/analysis/) -> rpp-spin-with-copies.txt; the sha256 of the kernel and HIP API trace CSVs, then those CSVs gzipped;
#   2. the record's e19_crop_sweep_report.py on the window (its folder names are the record's) -> summary/;
#      the record's kernels_and_spin.py -> kernels-and-spin.tsv;
#   3. retime_vs_records.py: new against the aa5a538 re-time (e19-crop-sweep-retime-aa5a538), the 304492a re-time
#      (e19-crop-sweep-retime-304492a, its B) and the record (e19-crop-sweep)
#      -> retime.csv, ratios-retime.csv, checks-identity.txt, kernels-retime.txt, retime-report.md, paper-data/;
#   4. the dump check: the sha256 of every dump file against the record's (e19-crop-sweep-phase1/analysis/dump-sha256.txt, the dumps of the
#      record's binary, tmp/e19sweep/dumps), against the aa5a538 re-time's (its dump-check/dump-sha256.txt) and against the 304492a re-time's B
#      (its dump-check/dump-sha256-B.txt); phase 1's dump_prefix.sh and between.py; paper-data/e19_crop_sweep_differences.csv, then that file
#      against the aa5a538 re-time's and the 304492a re-time's B (paper-data/B/).
set -u
P=$(cd "${1:?usage: post_window.sh <package> <checkout>}" && pwd); R=$(cd "${2:?usage: post_window.sh <package> <checkout>}/results/rx9060" && pwd)
HERE=$(cd "$(dirname "$0")" && pwd); W=$P/e19/window-run; D=$P/e19/dump-check-run; DUMPS=$P/e19/dumps; A=$P/e19/analysis
P1=$R/e19-crop-sweep-phase1; PAA5=$R/e19-crop-sweep-retime-aa5a538; P304=$R/e19-crop-sweep-retime-304492a
export TMPDIR=/home/cudeiro/rocm-fkl-benchmarks/tmp/sys
PY="python3 -I"; ulimit -v 8000000
mkdir -p $A/summary $A/paper-data
# 1
for d in $W/rocprofv3/n*; do
  ( cd $d && [ -e trace-csv-sha256.txt ] || {
      $PY $R/e18-box-phase1/rocprofv3/rocprof_calls.py trace e19 --spin --out calls.txt --tsv calls.tsv 2> calls.err
      $PY $R/e19-batched-box/analysis/rpp_spin_with_copies.py trace e19 > rpp-spin-with-copies.txt
      (cd trace && sha256sum e19_kernel_trace.csv e19_hip_api_trace.csv) > trace-csv-sha256.txt
      gzip -9 -n trace/e19_kernel_trace.csv trace/e19_hip_api_trace.csv; } )
done
# 2
$PY $R/e19-crop-sweep/analysis/e19_crop_sweep_report.py $W $R/e19-batched-box $A/summary > /dev/null; echo "e19_crop_sweep_report.py exit $?"
$PY $R/e19-crop-sweep/analysis/kernels_and_spin.py $W/rocprofv3 > $A/kernels-and-spin.tsv; echo "kernels_and_spin.py exit $?"
# 3
$PY $HERE/retime_vs_records.py $A $R $W > /dev/null; echo "retime_vs_records.py exit $?"
# 4
( cd $DUMPS && for f in $(find . -type f | sed 's|^\./||' | sort); do echo "$(sha256sum $f | cut -c1-64)  $(stat -c %s $f)  $f"; done ) > $A/dump-sha256.txt
echo "dumps: $(wc -l < $A/dump-sha256.txt) files; equal to the record's (phase 1) line for line: $(grep -c -x -F -f $P1/analysis/dump-sha256.txt $A/dump-sha256.txt) of $(wc -l < $P1/analysis/dump-sha256.txt)" | tee $A/dump-identity.txt
echo "dumps equal to the aa5a538 re-time's line for line: $(grep -c -x -F -f $PAA5/dump-check/dump-sha256.txt $A/dump-sha256.txt) of $(wc -l < $PAA5/dump-check/dump-sha256.txt)" | tee -a $A/dump-identity.txt
echo "dumps equal to the 304492a re-time's B line for line: $(grep -c -x -F -f $P304/dump-check/dump-sha256-B.txt $A/dump-sha256.txt) of $(wc -l < $P304/dump-check/dump-sha256-B.txt)" | tee -a $A/dump-identity.txt
bash $P1/analysis/dump_prefix.sh $DUMPS > $A/dump-prefix.txt
echo "N whose five files are all the first N planes of N = 150's: $(grep -c -v DIFFERENT $A/dump-prefix.txt) of 16" | tee -a $A/dump-identity.txt
( ulimit -v 4000000; $PY $P1/analysis/between.py $DUMPS > $A/between.csv )
echo "between.csv equal to phase 1's: $(cmp -s $A/between.csv $P1/analysis/between.csv && echo yes || echo NO)" | tee -a $A/dump-identity.txt
$PY - $A/between.csv $A/paper-data/e19_crop_sweep_differences.csv <<'PY'
import csv, sys
rows = [r for r in csv.DictReader(open(sys.argv[1])) if r["row"] == "fkl_batch" and r["against"] == "rpp"]
assert len(rows) == 16 and all(r["non_finite"] == "0" for r in rows), rows
with open(sys.argv[2], "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["gpu", "crops", "baseline", "values", "values_not_equal", "max_abs_diff_output_units", "max_abs_diff_grey_levels"])
    for r in sorted(rows, key=lambda r: int(r["crops"])):
        w.writerow(["rx9060", r["crops"], "rpp", r["values"], r["values_differing"], r["max_abs_diff"], r["max_abs_diff_grey_levels"]])
PY
for x in "aa5a538 $PAA5/paper-data" "304492a-B $P304/paper-data/B"; do set -- $x
  echo "paper-data/e19_crop_sweep_differences.csv equal to the $1 re-time's: $(cmp -s $A/paper-data/e19_crop_sweep_differences.csv $2/e19_crop_sweep_differences.csv && echo yes || echo NO)" | tee -a $A/dump-identity.txt
done
# the dump check's checks against the record's quiet-run1 checks at the same N
{ n_same=0; for c in $D/check/n*; do n=$(basename $c)
    if diff -q <(grep -v '^#' $c/e19_batched_box_checks_GPU_AMD.csv) <(grep -v '^#' $R/e19-crop-sweep/quiet-run1/$n/e19_batched_box_checks_GPU_AMD.csv) > /dev/null; then
      n_same=$((n_same + 1)); else echo "$n: the checks differ from the record's"; fi; done
  echo "dump-check runs whose checks CSV equals the record's quiet-run1 at the same N: $n_same of 16"; } | tee -a $A/dump-identity.txt
echo "post-window analysis done: $A"
