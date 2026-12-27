#!/bin/bash
# e19_sweep.sh <e19_crop_sweep_cu> <E19_PAIRS_ONLY 1|0> <up|down>: the 16 numbers of crops, one process each (the program takes N per process), every one in its own folder N<crops> of the current folder
set -u
N=(1 10 20 30 40 50 60 70 80 90 100 110 120 130 140 150); [ $3 = down ] && N=(150 140 130 120 110 100 90 80 70 60 50 40 30 20 10 1)
for n in "${N[@]}"; do
  d=$(printf 'N%03d' $n); mkdir $d || exit 1
  ( cd $d && exec env E19_CROPS=$n E19_PAIRS_ONLY=$2 $1 > stdout.txt 2> stderr.txt ); r=$?; echo "$(date -Iseconds) $d exit $r"; [ $r = 0 ] || exit $r
done
