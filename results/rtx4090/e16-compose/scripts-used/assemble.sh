#!/bin/bash
# E16-COMPOSE record: assembles results/rtx4090/e16-compose/ from the scratch files (CPU only: copies and checks; nothing is run).
#   assemble.sh <record folder, new> <archive folder, new>
# Every copy is checked with cmp. Every file that is not copied into the record is listed in <record>/left-out.txt with its SHA-256, size and place:
#   archive  copied to the archive folder (local, outside the repository): the nsys and ncu reports, and files over 5 MiB
#   scratch  left in scratch/e16-compose only (local): the CUDA/cuDNN caches of the runs, the SQLite exports (derived from the nsys reports), the SASS
#            dumps of the build check (derived from the binaries), the probe binaries, the NVRTC-shim logs and the sources the shim saved (the record
#            rules: the options, the NVRTC logs and cuDNN's generated sources are not published; the record holds their lengths, SHA-256 and error lines)
set -eu
T=/home/oscar/tfkl-bench; E=$T/scratch/e16-compose; S=$E/official; P=$E/probe; A=$E/analysis
DEST=$1; ARCH=$2
for d in "$DEST" "$ARCH"; do [ -e "$d" ] && { echo "$d exists"; exit 1; }; done
mkdir -p $DEST $ARCH
LO=$DEST/left-out.txt
echo "# files of scratch/e16-compose that are not in this record: sha256, path (relative to scratch/e16-compose), bytes, where it is, why" > $LO
copy() { mkdir -p "$(dirname "$2")"; cp -p "$1" "$2"; cmp -s "$1" "$2" || { echo "copy differs: $1"; exit 1; }; }
leave() { # <file> <archive|scratch> <why>
  local rel=${1#$E/}
  if [ "$2" = archive ]; then copy "$1" "$ARCH/$rel"; printf '%s  %s  %s B  archive: %s  (%s)\n' "$(sha256sum < "$1" | cut -c1-64)" "$rel" "$(stat -c %s "$1")" "$ARCH/$rel" "$3" >> $LO
  else printf '%s  %s  %s B  scratch only  (%s)\n' "$(sha256sum < "$1" | cut -c1-64)" "$rel" "$(stat -c %s "$1")" "$3" >> $LO; fi
}
# 1. the two windows
for w in window window2; do
  (cd $S/$w && find . -type f | sort) | while read f; do
    f=${f#./}
    case "$f" in
      caches/*) leave $S/$w/$f scratch "a CUDA or cuDNN cache of an env -i run" ;;
      *.nsys-rep|*.ncu-repz) leave $S/$w/$f archive "a report" ;;
      *.sqlite) leave $S/$w/$f scratch "the SQLite export of the nsys report (nsys export --type sqlite)" ;;
      *) [ $(stat -c %s $S/$w/$f) -gt 5242880 ] && { echo "$w/$f is over 5 MiB"; exit 1; }; copy $S/$w/$f $DEST/$w/$f ;;
    esac
  done
done
copy $S/window-files.sha256 $DEST/manifest.sha256
copy $S/binaries.sha256 $DEST/binaries.sha256
# 2. the analysis (after.sh's output folder)
R=$S/analysis-rerun
(cd $R && find . -type f -not -path "./probe-shim/*" | sort) | while read f; do copy $R/${f#./} $DEST/analysis/${f#./}; done
# 3. the build of the window's binaries (in official-build/: the repository's .gitignore ignores every folder named build*)
for f in build_official.sh configure-args.attempt1.txt configure-args.attempt2.txt configure-args.txt configure.attempt1.log configure.attempt2.log configure.log \
         cache-diff.attempt1.txt cache-diff.attempt2.txt cache-diff.txt build.attempt2.log build.log build-time.attempt2.txt build-time.txt build-console.txt \
         binaries.attempt2.sha256 binaries.sha256; do copy $S/$f $DEST/official-build/$f; done
for f in res-usage-new.txt res-usage-printed.txt sass-printed-vs-new.csv sass-printed-vs-new.txt e16_cudnn_cu.official.sass e16_cutlass_cu.official.sass; do copy $S/check/$f $DEST/official-build/check/$f; done
(cd $S/check && find new printed -type f | sort) | while read f; do leave $S/check/$f scratch "a SASS dump of the build check (cuobjdump of the binary; derived)"; done
# 4. the mock tests of the two window scripts
M=$S/mock
for f in official.def official.r1.def stub_common.py stub_common.r1.py make_stubs.sh run_mock_tests.sh run_mock_tests2.sh verify_order.py triton_env.sh \
         bin/nsys bin/nsys.r1 bin/ncu bin/nvidia-smi bin/ptxas out/r1-summary.txt out/w2r1-summary.txt; do copy $M/$f $DEST/mock/$f; done
# 5. the probe (the record rules: no option bytes, no NVRTC log but its error lines, no generated source; logs only when they hold no source text)
D=$DEST/probe
for f in probe_common.h probe_cudnn.run1.cu probe_cudnn.run2-3.cu probe_cudnn.cu probe_cutlass.cu summarize_fused.py build.run1.sh build.sh \
         run_probe.sh run_probe2.sh run_probe3.sh run_probe4.sh run_probe_diag.sh run_probe_shim.sh res-cutlass-build.txt res-cutlass-build2.txt; do copy $P/$f $D/$f; done
for f in sass-cutlass-build.txt sass-cutlass-build2.txt; do leave $P/$f scratch "the SASS of the CUTLASS probe build (cuobjdump; derived; its res-usage file is in the record)"; done
for b in build-attempt1 build build2 build3 build4; do   # probe/<b>/ -> out-<b>/ in the record (.gitignore: build*)
  (cd $P/$b && find . -maxdepth 1 -type f | sort) | while read f; do f=${f#./}
    case "$f" in probe_cudnn924|probe_cudnn929|probe_cutlass) leave $P/$b/$f scratch "a probe binary (its SHA-256 is in binaries.sha256)" ;; *) copy $P/$b/$f $D/out-$b/$f ;; esac
  done
done
for f in gen.py shim.c; do copy $P/nvrtc-shim/$f $D/nvrtc-shim/$f; done
for f in command.txt console.txt libnvrtc.so.13.sha256 exports.diff; do copy $P/nvrtc-shim/build/$f $D/nvrtc-shim/out-build/$f; done
for r in run:run1 run2:run2 run3:run3 run4:run4 run-diag:diag run-shim:shim-run; do s=${r%%:*}; t=${r##*:}
  (cd $P/$s && find . -type f | sort) | while read f; do f=${f#./}
    case "$f" in
      caches/*) leave $P/$s/$f scratch "a CUDA or cuDNN cache of a probe run" ;;
      */shim/sources/*) leave $P/$s/$f scratch "a source or header that cuDNN passed to NVRTC, saved by the shim (not published: record rule)" ;;
      */shim/nvrtc-shim-*.log) leave $P/$s/$f scratch "the NVRTC-shim log: it holds the option strings and the NVRTC program logs (not published: record rules; its extract is in the record)" ;;
      *) if [ $(stat -c %s $P/$s/$f) -gt 5242880 ]; then leave $P/$s/$f archive "over 5 MiB"; else copy $P/$s/$f $D/$t/$f; fi ;;
    esac
  done
done
for s in S0-shim-builtin S2-shim-runtimelinking; do for k in shim-hashes shim-error-lines; do copy $R/probe-shim/$s.$k.txt $D/shim-run/$s/$s.$k.txt; done; done
copy $R/probe-shim/extract-run.log $D/shim-run/shim-extract-run.log
(cd $P/nvrtc130 && for l in *; do echo "$l -> $(readlink $l)"; done) > $D/diag/nvrtc130-links.txt
# 6. the scripts of this record
for f in after.sh assemble.sh e16_compose_tables.py e16_compose_oldnew.py e16_compose_clock.py e16_compose_ncu.py probe_shim_extract.py e16_compose_readme_numbers.py; do copy $A/$f $DEST/scripts-used/$f; done
# the check: no file of the probe runs holds a caret line (an NVRTC log quotes the source line above it) or a shim option line. The build folders are
# not checked this way: their compile logs are nvcc's own warnings on the probe's source and cudnn-frontend's public headers, with nvcc's caret lines.
if grep -rlE '^\s*\^\s*$|^  \[[0-9]+\] ' $D/run1 $D/run2 $D/run3 $D/run4 $D/diag $D/shim-run; then echo "a probe run file holds a caret line or a shim option line"; exit 1; fi
if find $DEST -type f | (cd $DEST/../../.. && git check-ignore --stdin) | grep -q .; then echo "a record file is ignored by git"; exit 1; fi
echo "assemble: done; $(find $DEST -type f | wc -l) files, $(du -sb $DEST | cut -f1) bytes in the record; $(grep -vc '^#' $LO) files left out"
