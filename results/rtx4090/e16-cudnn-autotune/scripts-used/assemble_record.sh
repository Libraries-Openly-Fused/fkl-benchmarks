#!/bin/bash
# The record results/rtx4090/e16-cudnn-autotune: assemble_record.sh <fkl-benchmarks worktree>. Copies complete files only; what is not copied is listed in left-out.txt.
set -eu
T=/home/oscar/tfkl-bench; N=$T/scratch/blackwell/bw1a; S=$N/official-b358fa0; W=$S/window-4090; A=$N/w4090-analysis; R=$1/results/rtx4090/e16-cudnn-autotune; C=$1/results/rtx4090/e16-compose
[ -e "$R" ] && { echo "$R exists"; exit 1; }
mkdir -p $R/window $R/analysis $R/scripts-used $R/mock
(cd $W && find . -type f ! -path './caches/*' ! -name '*.nsys-rep' ! -name '*.sqlite' | sort | cpio -pdm --quiet $R/window)
cp $S/guard-4090-grant.txt $R/guard-only.txt; cp $S/window-files-4090.sha256 $R/manifest.sha256; cp $1/results/rtx4090/cleanup-window-d/inputs-sha256.txt $R/inputs-262144-sha256.txt
cp $S/device-code.txt $R/device-code.txt
cp $A/tables/rows.csv $A/tables/notes.txt $A/row-clock.csv $A/row-clock.txt $N/rec4090/old-new.csv $R/analysis/; cp $A/tables/plans.csv $R/plans-kept.csv
cp $N/after2.sh $N/bw1a_tables2.py $N/rec4090/make_tables.py $N/rec4090/assemble_record.sh $N/sass_same.py $R/scripts-used/
cp $S/mock/run_mock_tests_4090.sh $S/mock/verify_order_4090.py $S/mock/official-4090.def $S/mock/stub_common.py $S/mock/make_stubs.sh $S/mock/out/p1-summary.txt $R/mock/
{ echo "# files of the window that are not in this record: sha256, path (relative to scratch/blackwell/bw1a/official-b358fa0/window-4090), bytes, why"
  (cd $W && find . -type f \( -path './caches/*' -o -name '*.nsys-rep' -o -name '*.sqlite' \) | sort | while read -r f; do
    case $f in *.nsys-rep) y="the nsys report (too large); kept in scratch";; *.sqlite) y="its export, made after the window by after2.sh; kept in scratch";; *) y="a CUDA or cuDNN cache of an env -i run";; esac
    echo "$(sha256sum < "$f" | cut -c1-64)  ${f#./}  $(stat -c %s "$f") B  ($y)"; done); } > $R/left-out.txt
du -sh $R; find $R -type f | wc -l
