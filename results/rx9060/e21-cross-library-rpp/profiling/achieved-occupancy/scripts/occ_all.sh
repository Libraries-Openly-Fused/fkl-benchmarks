#!/usr/bin/env bash
# Waits until Oscar has set STABLE_STD (profile_standard), then: calibration, its acceptance test, and only if accepted 3 program processes.
# Reads the level, never sets it.
set -u
O=/home/cudeiro/rocm-fkl-benchmarks/tmp/e21occ; LV=/sys/class/drm/card1/device/power_dpm_force_performance_level; R=$O/runs
[ -e $R ] && { echo "$R exists"; exit 2; }
for i in $(seq 1 2160); do [ "$(cat $LV)" = profile_standard ] && break; sleep 5; done
[ "$(cat $LV)" = profile_standard ] || { echo "3 h passed and the level is still $(cat $LV): nothing was run"; exit 3; }
mkdir $R; echo "level profile_standard seen $(date +%FT%T%:z)"
bash $O/occ_run.sh $R/calib profile_standard calib || { echo "CALIBRATION RUN FAILED; restore AUTO"; exit 4; }
python3 -I $O/calib_analyse.py $R/calib/trace $R/calibration.csv || { echo "CALIBRATION NOT ACCEPTED: the program was not run; restore AUTO"; exit 5; }
for k in 1 2 3; do sleep 3; bash $O/occ_run.sh $R/program$k profile_standard program || { echo "PROGRAM RUN $k FAILED; restore AUTO"; exit 6; }; done
echo "ALL RUNS DONE; restore AUTO"
