#!/bin/bash
# assemble_record.sh <4090 | 5050 | 5050fp8> <run folder> <new record folder>: copies complete files only; what is not copied is listed in left-out.txt with size and SHA-256
set -eu
K=$1; S=$2; R=$3; O=/home/oscar/tfkl-bench/scratch/blackwell/official-4090; W=$S/window; A=$S/analysis; h() { sha256sum < "$1" | cut -c1-64; }
[ -e "$R" ] && { echo "$R exists"; exit 1; }; mkdir -p $R/window $R/analysis $R/scripts-used $R/mock
SKIP=( -path './caches/*' -o -name '*.nsys-rep' -o -name '*.sqlite' -o -name '*.ncu-rep' -o -name '*.ncu-repz' -o -name 'raw.csv' )
(cd $W && find . -type f ! \( "${SKIP[@]}" \) | sort | cpio -pdm --quiet $R/window)
cp $S/guard-only.txt $R/; cp $S/window-files.sha256 $R/manifest.sha256; [ -e $S/flashinfer-modules.sha256 ] && cp $S/flashinfer-modules.sha256 $R/; cp $O/fi/installed.txt $R/flashinfer-packages.txt
cp $A/tables/rows.csv $A/tables/notes.txt $A/tables/plans.csv $A/row-clock.csv $A/row-clock.txt $R/analysis/; python3 -I $O/record/make_tables.py $K $W $A $R/analysis > /dev/null
cp $O/after.sh $O/tables.py $O/record/make_tables.py $O/record/make_readme.py $O/record/assemble_record.sh $O/make_window$([ $K = 4090 ] || echo _5050).py $R/scripts-used/
M=$([ $K = 4090 ] && echo $O/test-gen5/mock || echo $S/mock); cp $M/run_mock_tests.sh $M/verify_order.py $M/official.def $M/stub_common.py $M/make_stubs.sh $R/mock/; cp $M/out/r1-summary.txt $R/mock/summary.txt
if [ $K = 4090 ]; then cp $S/inputs-fp8-262144-sha256.txt $R/; cp $S/main/results/rtx4090/cleanup-window-d/inputs-sha256.txt $R/inputs-262144-sha256.txt; mkdir $R/probe-fp8 $R/code-counts; cp $S/probe-fp8/e16_flashinfer.csv $R/probe-fp8/e16_flashinfer_fp8_probe.csv; cp $S/probe-fp8/stdout.txt $R/probe-fp8/; cp $O/record/code-counts/* $R/code-counts/
  cp $O/kv-bytes-262144.csv $R/analysis/; cp $O/kv_bytes.py $O/oldnew.py $R/scripts-used/; else cp $S/inputs-sha256.txt $R/inputs-65536-sha256.txt; cp $S/inputs-fp8-sha256.txt $R/inputs-fp8-65536-sha256.txt; cp $O/oldnew_5050.py $R/scripts-used/; fi
{ echo "# files of the window that are not in this record: sha256, path (relative to $W), bytes, why"
  (cd $W && find . -type f \( "${SKIP[@]}" \) | sort | while read -r f; do
    case $f in *.nsys-rep) y="the Nsight Systems report (too large)";; *.sqlite) y="its export, made after the window by after.sh";; *.ncu-rep*) y="the Nsight Compute report (it holds the name of the machine); its numbers are in analysis/kernels.csv";; */raw.csv) y="the export of the Nsight Compute report, with a column that names the machine; without it in analysis/kernels.csv";; *) y="a cache of a run with an environment of its own";; esac
    echo "$(h "$f")  ${f#./}  $(stat -c %s "$f") B  ($y; kept in scratch)"; done); } > $R/left-out.txt
python3 -I $O/record/make_readme.py $K $S $R; n=$(hostname); grep -rl -F -- "$n" $R | head -3 | sed 's/^/names the machine: /' || true; du -sh $R; find $R -type f | wc -l; find $R -type f -size +1M -printf '%s %P\n'
