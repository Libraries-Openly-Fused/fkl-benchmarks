#!/bin/bash
# E16-COMPOSE record: the analysis after the two windows (CPU only: reads the windows' files and the old record; nothing runs on the GPU).
#   after.sh <out folder, new>
# Run from scratch/e16-compose/official (the paths below are relative to it, as in the files the scripts write). Inputs:
#   window/   the 15 timed runs of 2026-12-21 (window.sh): whole-call times, old/new, the clock of every timed row
#   window2/  the 5 nsys runs and the ncu run (window2.sh): kernel-only times, kernels per call, table 2, the ncu table, the clock of every nsys row
#   old       results/rtx4090/e16-retime-ad1dbbb side B (main c255433, FKL ad1dbbb), read from the worktree of main d4e5f624
# Steps:
#   1. the SQLite exports of window2's nsys reports (nsys export --type sqlite), only where missing (they were made once, 2026-12-21)
#   2. tables 1 and 2 (e16_compose_tables.py): --timed = window/'s 15 CSVs, --nsys = window2's 5 CSV + SQLite pairs
#   3. the e16-summary of window/'s FKL and existing Python runs by the repository's scripts/e16_join_clock.py and scripts/e16_summary.py
#      (unchanged; ATTN-OFFICIAL's layout: copies of the run CSVs, a link to the window's gpu_clocks.csv)
#   4. old/new of the FKL rows and the existing Python rows (e16_compose_oldnew.py)
#   5. the SM clock of every timed row and the flag rule, per window (e16_compose_clock.py): window/, window2/, and the old record's window
#   6. the ncu table (ncu -i --page raw --csv --print-units base, then e16_compose_ncu.py)
#   7. the extracts of the two NVRTC-shim logs of the probe (probe_shim_extract.py)
set -eu
T=/home/oscar/tfkl-bench; E=$T/scratch/e16-compose; S=$E/official; A=$E/analysis; W=$E/main-d4e5f62
OLD=$W/results/rtx4090/e16-retime-ad1dbbb; J=$W/scripts/e16_join_clock.py
NSYS=$T/toolchains/cuda-13.4.3/bin/nsys; NCU=$T/toolchains/cuda-13.4.3/bin/ncu
OUT=$1
[ "$(pwd)" = "$S" ] || { echo "run from $S"; exit 1; }
[ -e "$OUT" ] && { echo "$OUT exists"; exit 1; }
for f in e16_join_clock.py e16_summary.py; do git -C $W diff --quiet f27c6051c6d2a94e9f7f6e32307abcc1b3c43ec1 HEAD -- scripts/$f && [ -z "$(git -C $W status --porcelain -- scripts/$f)" ] || { echo "scripts/$f changed"; exit 1; }; done
export TMPDIR=$S/export-tmp
mkdir -p $OUT
RUNS="e16-attention:e16_attention e16-cudnn:e16_cudnn e16-cutlass:e16_cutlass e16-baselines:e16_baselines e16-baselines-compose:e16_baselines_compose"
# 1.
for r in $RUNS; do d=${r%%:*}; [ -e window2/nsys/$d/$d.sqlite ] || $NSYS export --type sqlite --output window2/nsys/$d/$d.sqlite window2/nsys/$d/$d.nsys-rep > window2/nsys/$d/export.log 2>&1; done
# 2.
TIMED=(); NS=()
for r in $RUNS; do d=${r%%:*}; c=${r##*:}; TIMED+=(window/timed/$d/run1/$c.csv window/timed/$d/run2/$c.csv window/timed/$d/run3/$c.csv); NS+=(--nsys window2/nsys/$d/$c.csv window2/nsys/$d/$d.sqlite); done
python3 -I -B $A/e16_compose_tables.py --timed "${TIMED[@]}" "${NS[@]}" --out $OUT/tables > $OUT/tables-run.log 2>&1
# 3.
SW=$OUT/e16-summary; mkdir -p $SW; ln -s $S/window/gpu_clocks.csv $SW/gpu_clocks.csv
for k in 1 2 3; do
  mkdir -p $SW/run$k
  cp -p window/timed/e16-attention/run$k/e16_attention.csv window/timed/e16-baselines/run$k/e16_baselines.csv $SW/run$k/
  cmp -s window/timed/e16-attention/run$k/e16_attention.csv $SW/run$k/e16_attention.csv && cmp -s window/timed/e16-baselines/run$k/e16_baselines.csv $SW/run$k/e16_baselines.csv || { echo "copy differs"; exit 1; }
done
python3 -I $J $SW > $SW/join.log 2>&1
python3 -I $W/scripts/e16_summary.py $SW > $SW/summary.log 2>&1
rm $SW/gpu_clocks.csv   # the link only
# 4.
python3 -I $A/e16_compose_oldnew.py $OLD/B/e16-summary $SW --out $OUT/oldnew-report.md --csv $OUT/oldnew-numbers.csv > $OUT/oldnew-run.log 2>&1
# 5.
R1=(); R2=(); R0=()
for r in $RUNS; do d=${r%%:*}; c=${r##*:}; for k in 1 2 3; do R1+=(--run timed/$d/run$k window/timed/$d/run$k/$c.csv); done; R2+=(--run nsys/$d window2/nsys/$d/$c.csv); done
for s in A B; do for k in 1 2 3; do R0+=(--run $s/run$k/e16_attention $OLD/$s/e16-summary/run$k/e16_attention.csv --run $s/run$k/e16_baselines $OLD/$s/e16-summary/run$k/e16_baselines.csv); done; done
python3 -I $A/e16_compose_clock.py window window/gpu_clocks.csv $J "${R1[@]}" --csv $OUT/row-clock-window.csv --out $OUT/row-clock-window.txt > /dev/null
python3 -I $A/e16_compose_clock.py window2 window2/gpu_clocks.csv $J "${R2[@]}" --csv $OUT/row-clock-window2.csv --out $OUT/row-clock-window2.txt > /dev/null
python3 -I $A/e16_compose_clock.py e16-retime-ad1dbbb $OLD/window/gpu_clocks.csv $J "${R0[@]}" --csv $OUT/row-clock-e16-retime-ad1dbbb.csv --out $OUT/row-clock-e16-retime-ad1dbbb.txt > /dev/null
# 6.
$NCU -i window2/ncu/cudnn-tensorir/cudnn_tensorir.ncu-repz --page raw --csv --print-units base > $OUT/ncu-raw-base.csv
python3 -I $A/e16_compose_ncu.py $OUT/ncu-raw-base.csv window2/ncu/cudnn-tensorir/e16_cudnn.csv --csv $OUT/ncu-tensorir.csv --out $OUT/ncu-tensorir.txt > /dev/null
# 7.
mkdir -p $OUT/probe-shim
for s in S0-shim-builtin:351266 S2-shim-runtimelinking:351337; do n=${s%%:*}; p=${s##*:}
  python3 -I $A/probe_shim_extract.py $E/probe/run-shim/$n/shim/nvrtc-shim-$p.log --hashes $OUT/probe-shim/$n.shim-hashes.txt --errors $OUT/probe-shim/$n.shim-error-lines.txt >> $OUT/probe-shim/extract-run.log
done
echo "after: done"
