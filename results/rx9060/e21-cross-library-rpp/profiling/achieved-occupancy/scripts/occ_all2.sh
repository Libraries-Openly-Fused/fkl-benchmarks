#!/usr/bin/env bash
# Quiet probe (up to 5 tries), second calibration, and only if accepted 3 program processes. Reads the level, never sets it.
set -u
O=/home/cudeiro/rocm-fkl-benchmarks/tmp/e21occ; R=$O/runs2; [ -e $R ] && { echo "$R exists"; exit 2; }; mkdir $R; sleep 90
for t in 1 2 3 4 5; do bash $O/occ_run2.sh $R/probe$t profile_standard probe || { echo "PROBE RUN FAILED"; exit 4; }
  python3 -I $O/calib2_analyse.py $R/probe$t probe $R/probe$t.csv && break; [ $t = 5 ] && { echo "NOT QUIET: stopped"; exit 5; }; sleep 30; done
sleep 3; bash $O/occ_run2.sh $R/calib profile_standard full || { echo "CALIBRATION RUN FAILED"; exit 4; }
python3 -I $O/calib2_analyse.py $R/calib full $R/calibration.csv || { echo "CALIBRATION NOT ACCEPTED: program not run"; exit 5; }
for k in 1 2 3; do sleep 3; bash $O/occ_run2.sh $R/program$k profile_standard program || { echo "PROGRAM RUN $k FAILED"; exit 6; }; done
echo "ALL RUNS DONE"
