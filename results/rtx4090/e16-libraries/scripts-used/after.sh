#!/bin/bash
# The analysis of one window folder of the official attention runs (CPU only). after.sh <window folder> <gpu_clocks.csv> <new output folder> [programs] [--no-ncu]
set -eu
W=$1; CLK=$2; OUT=$3; P=${4:-e16-attention e16-cudnn e16-cutlass e16-fp8 e16-flashinfer e16-baselines}; NONCU=${5:-}; T=/home/oscar/tfkl-bench; N=$T/scratch/blackwell/official-4090; M=${MAINTREE:-$N/run-0a045c3d/main}; U=$M/results/rtx4090/e16-compose/scripts-used; J=$M/scripts/e16_join_clock.py
NS=$T/toolchains/cuda-13.4.3/bin/nsys; NC=$T/toolchains/cuda-13.4.3/bin/ncu; export TMPDIR=$T/scratch/blackwell/tmp
[ -e "$OUT" ] && { echo "$OUT exists"; exit 1; }; mkdir -p $OUT; R=()
for d in $P; do c=${d//-/_}.csv
  [ -e $W/nsys/$d/$d.sqlite ] || $NS export --type sqlite --output $W/nsys/$d/$d.sqlite $W/nsys/$d/$d.nsys-rep > $OUT/export-$d.log 2>&1
  case $d in *baselines*|e16-cudnn|e16-flashinfer*) X="--print-nvtx-rename kernel";; *) X="";; esac
  [ -n "$NONCU" ] || [ -e $W/ncu/$d/raw.csv ] || $NC --import $W/ncu/$d/$d.ncu-repz --csv --page raw --print-units base --print-metric-instances details $X > $W/ncu/$d/raw.csv 2> $OUT/import-$d.log
  for k in $W/timed/$d/run*; do R+=(--run $d/$(basename $k) $k/$c); done
done
python3 -I -B $U/e16_compose_clock.py window $CLK $J "${R[@]}" --csv $OUT/row-clock.csv --out $OUT/row-clock.txt > /dev/null
python3 -I -B $N/tables.py $W $U/e16_compose_tables.py $OUT/row-clock.csv --out $OUT/tables --programs "${P// /,}" $NONCU
