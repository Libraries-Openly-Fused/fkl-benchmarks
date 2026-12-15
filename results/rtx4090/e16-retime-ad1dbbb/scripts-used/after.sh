#!/bin/bash
# ATTN-OFFICIAL (ATTN-PRETIME's after.sh with the folder, the worktree and the script names changed), after the window (CPU only: reads CSVs; nothing is run).
#   after.sh <window folder> <dest folder, new>
#   <dest>/{A,B}/e16-summary/ (RT-2's layout, the repository's unchanged e16_join_clock.py and e16_summary.py), <dest>/analysis/ (the report of every row,
#   the text-number diffs), <dest>/analysis/paper-numbers.md and its CSVs. old = RT-2's side B (the paper's E16 data), read from main 1eba1bd (side A's worktree).
set -eu
T=/home/oscar/tfkl-bench; S=$T/scratch/attn-official; W=$S/main-1eba1bd; OLD=$W/results/rtx4090/e16-retime-304492a/B/e16-summary
WIN=$(readlink -f $1); DEST=$2
[ -e $DEST ] && { echo "$DEST exists"; exit 1; }
mkdir -p $DEST
for f in e16_join_clock.py e16_summary.py; do git -C $W diff --quiet f27c6051c6d2a94e9f7f6e32307abcc1b3c43ec1 HEAD -- scripts/$f && [ -z "$(git -C $W status --porcelain -- scripts/$f)" ] || { echo "scripts/$f changed"; exit 1; }; done
sha256sum $S/after.sh $S/official_summaries.sh $S/official_report.py $S/official_numbers.py $W/scripts/e16_join_clock.py $W/scripts/e16_summary.py > $DEST/scripts-sha256.txt
nice -n 19 bash $S/official_summaries.sh $WIN $W/scripts $DEST/summary-work $DEST $OLD
nice -n 19 python3 -I $S/official_numbers.py $OLD $DEST/A/e16-summary $DEST/B/e16-summary $WIN --out $DEST/analysis/paper-numbers.md --csv-prefix $DEST/analysis/paper-numbers-
echo "after: done"
