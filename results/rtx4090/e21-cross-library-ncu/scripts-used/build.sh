#!/bin/bash
# E21-NCU (2026-12-21): a copy of E21-TRITON-HALIDE's build.sh (results/rtx4090/e21-cross-library-triton-halide/scripts-used/build.sh at
# 721c9c9), changed only in its paths: the checkout worktrees/fkl-benchmarks-e21ncu, the record scratch/e21ncu/compile, the manifest
# scratch/e21ncu/compile/binaries.sha256. The binaries are profiled by ncu (E21-NCU, profiling only). The original header follows.
# E21-TRITON-HALIDE: the build of the two binaries of the RTX 4090 window e21-cross-library-triton-halide from ONE clean checkout of
# fkl-benchmarks main: e21_cross_library_cu (the control rows fkl and fkl_half_pixel) and e21_halide_cpp (the Halide row; Halide 22.1.0, the
# halide wheel of venv-xlib-halide, FKLB_HALIDE_DIR). COMPILE ONLY: nothing runs, no GPU is visible (CUDA_VISIBLE_DEVICES is empty). E21's
# build.sh (results/rtx4090/e21-cross-library/scripts-used/build.sh) for these two targets and this folder:
#   build.sh <main commit, 40 hex>    the record in results/rtx4090/e21-cross-library-triton-halide/compile/ and that folder's manifest
# The checkout is worktrees/fkl-benchmarks-e21th-main, detached at that commit, with external/fkl (and its thread-pool), external/cvGPUSpeedup
# and external/FastNPP checked out at their gitlinks. Checks before anything is built: HEAD is the commit given, it is a commit of origin/main,
# every submodule is at its gitlink and clean (FKL's pin is the gitlink of external/fkl), and nothing tracked has changed.
# The build: build/local-rtx4090 of the checkout, configured with the FKLB_* options, OPENCV_DIR and nvcc of the reference build
# fkl-benchmarks/build/local-rtx4090 (only read), as the E19, E20 and E21 records, plus FKLB_HALIDE_DIR. Its build information is the
# checkout's, so both binaries carry the main commit and FKL's pin. Only the two targets, nice 19, 8 jobs, cores 8-15,24-31.
# Then: the commits each binary carries (the main commit and FKL's pin, no -dirty, no "unknown"); e21_halide_cpp loads libHalide.so from the
# wheel; the FKLB_* options (every option of the reference build must be in this build with the same value; an option that only this tree
# has keeps its default, except FKLB_HALIDE_DIR, which is given, and is listed); the check that FKLB_HALIDE_DIR changes no other target (a
# second configure without it in scratch/e21th/cfg-nohalide-<main>, not in the record: every other target's flags.make and link.txt equal); the build's record in compile/
# (configure and build logs, the options, the time, the sha256, and the registers and stack of every CUDA kernel); last, the manifest
# binaries.sha256 of the record (both binaries; committed with the window's results).
set -u
MAIN=${1:?usage: build.sh <main commit, 40 hex>}
T=/home/oscar/tfkl-bench; W=$T/worktrees/fkl-benchmarks-e21ncu; REF=$T/fkl-benchmarks/build/local-rtx4090
HALIDE=$T/venv-xlib-halide/lib/python3.12/site-packages/halide; TP=27e733f50f7f40f171fd84655e05d5acf1fdfbee
B=$W/build/local-rtx4090; R=$T/scratch/e21ncu/compile
C=$R; TARGETS="e21_cross_library_cu e21_halide_cpp"; B0=$T/scratch/e21ncu/cfg-nohalide-${MAIN:0:7}
say() { echo "# $(date -Iseconds) $*"; }
fail() { say "STOP: $*"; exit 1; }
[[ $MAIN =~ ^[0-9a-f]{40}$ ]] || { echo "$MAIN is not a 40-hex commit"; exit 1; }
for d in $B $B0 $C; do [ -e $d ] && { echo "$d exists: not starting"; exit 1; }; done
mkdir -p $C
exec > >(tee -a $C/console.txt) 2>&1
source $T/toolchains/env-cuda13.4.sh || { echo "env-cuda13.4.sh does not load"; exit 1; }
export CUDA_VISIBLE_DEVICES=
export TMPDIR=$T/scratch/e21ncu/tmp; mkdir -p $TMPDIR
FKL=$(git -C $W ls-tree HEAD external/fkl | awk '{print $3}')   # FKL's pin: the gitlink
say "build start ($TARGETS; compile only, nice $(nice), CUDA_VISIBLE_DEVICES='$CUDA_VISIBLE_DEVICES'); script sha256 $(sha256sum "$0" | cut -d' ' -f1); load $(cut -d' ' -f1-3 /proc/loadavg)"
# the checkout
[ "$(git -C $W rev-parse HEAD)" = $MAIN ] || fail "the checkout is not at $MAIN"
git -C $W fetch -q origin main || fail "git fetch origin main"
git -C $W rev-list --first-parent origin/main | grep -q -x $MAIN || fail "$MAIN is not a commit of main's first-parent history"
[[ $FKL =~ ^[0-9a-f]{40}$ ]] || fail "no gitlink external/fkl"
for s in external/fkl external/cvGPUSpeedup external/FastNPP; do
  [ "$(git -C $W/$s rev-parse HEAD)" = "$(git -C $W ls-tree HEAD $s | awk '{print $3}')" ] || fail "$s is not at its gitlink"
  [ -z "$(git -C $W/$s status --porcelain --untracked-files=no)" ] || fail "$s has tracked changes"
done
[ "$(git -C $W/external/fkl/thread-pool rev-parse HEAD)" = $TP ] || fail "thread-pool is not at $TP"
[ -z "$(git -C $W status --porcelain --untracked-files=no)" ] || fail "the checkout has tracked changes"
for f in e21_cross_library.cu e21_halide.cpp e21_triton.py; do [ -f $W/cross-library/$f ] || fail "cross-library/$f is missing at $MAIN"; done
[ "$(env -i $T/venv-xlib-halide/bin/python -I -B -c "import importlib.metadata as m; print(m.version('halide'))")" = 22.1.0 ] || fail "venv-xlib-halide does not hold halide 22.1.0"
say "checkout $W at $MAIN (origin/main $(git -C $W rev-parse --short origin/main)); FKL $(git -C $W/external/fkl rev-parse --short HEAD); $(nvcc --version | grep release | sed 's/^ *//')"
# the configure, as scripts/check_fkl_tree.sh does: the reference build's FKLB_* options, OPENCV_DIR and nvcc
cache() { grep -E "^$1:" "$REF/CMakeCache.txt" | head -1 | sed -E 's/^[^=]*=//'; }
FKLB_ARGS=()
while IFS= read -r l; do n=${l%%:*}; v=${l#*=}; FKLB_ARGS+=("-D$n=$v"); done < <(grep -E '^FKLB_[A-Z0-9_]+:(BOOL|STRING)=' "$REF/CMakeCache.txt")
printf '%s\n' "${FKLB_ARGS[@]}" "-DOPENCV_DIR=$(cache OPENCV_DIR)" "-DFKLB_HALIDE_DIR=$HALIDE" > $C/options.txt
cfg() { taskset -c 8-15,24-31 nice -n 19 cmake -S $W -B $1 -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER=$FKLB_CUDA_HOME/bin/nvcc \
          "${FKLB_ARGS[@]}" "-DOPENCV_DIR=$(cache OPENCV_DIR)" "${@:2}"; }
cfg $B -DFKLB_HALIDE_DIR=$HALIDE > $C/configure.log 2>&1 || fail "configure (configure.log)"
cfg $B0 > $C/configure-nohalide.log 2>&1 || fail "configure without FKLB_HALIDE_DIR (configure-nohalide.log)"
python3 -I - $B $B0 > $C/flags-compare.txt <<'PY' || { cat $C/flags-compare.txt; fail "FKLB_HALIDE_DIR changes another target's flags.make or link.txt"; }
import glob, os, sys
b, b0 = sys.argv[1], sys.argv[2]
def files(root):
    out = {}
    for p in glob.glob(os.path.join(root, "**", "CMakeFiles", "*.dir", "*"), recursive=True):
        if os.path.basename(p) in ("flags.make", "link.txt"):
            out[os.path.relpath(p, root)] = open(p).read().replace(root, "<BUILD>")
    return out
x, y = files(b), files(b0)
only_x, only_y = sorted(set(x) - set(y)), sorted(set(y) - set(x))
diff = sorted(k for k in set(x) & set(y) if x[k] != y[k])
print(f"targets' flags.make + link.txt: with FKLB_HALIDE_DIR {len(x)}, without {len(y)}; in both {len(set(x) & set(y))}, different {len(diff)}")
print("only with FKLB_HALIDE_DIR:", only_x); print("only without:", only_y); print("different:", diff)
sys.exit(0 if not diff and not only_y and all("e21_halide_cpp.dir" in k for k in only_x) else 1)
PY
head -1 $C/flags-compare.txt
nice -n 19 make -C $B help > $C/make-targets.txt 2>&1 || fail "make help"
for t in $TARGETS; do grep -q -x "\.\.\. $t" $C/make-targets.txt || fail "no target $t"; done
say "build of $TARGETS"
/usr/bin/time -f "%e s wall, largest resident set of one process %M KiB" -o $C/build-time.txt \
  taskset -c 8-15,24-31 nice -n 19 make -C $B -j8 --output-sync=target $TARGETS > $C/build.log 2>&1 || fail "the build failed (build.log)"
say "the make step ended ($(tail -1 $C/build-time.txt))"
[ "$(git -C $W rev-parse HEAD)" = $MAIN ] && [ -z "$(git -C $W status --porcelain --untracked-files=no)" ] || fail "the checkout moved or changed during the build"
# the commits each binary carries
for TARGET in $TARGETS; do
  bin=$B/bin/$TARGET; [ -x $bin ] || fail "no $bin"
  echo "$TARGET: commits $(strings $bin | grep -E '^[0-9a-f]{40}(-dirty)?$|^unknown$' | sort -u | tr '\n' ' ')"
  strings $bin | grep -q -x $MAIN || fail "$TARGET does not carry $MAIN"
  strings $bin | grep -q -x $FKL || fail "$TARGET does not carry FKL $FKL"
  strings $bin | grep -q -E '^[0-9a-f]{40}-dirty$|^unknown$' && fail "$TARGET carries a -dirty or unknown commit"
done
bin=$B/bin/e21_cross_library_cu
ldd $bin | grep -q "libcudart.so.* => $FKLB_CUDA_HOME/lib64/" || ldd $bin | grep -q "libcudart.so.* => $FKLB_CUDA_HOME/targets/" || fail "e21_cross_library_cu does not load libcudart from the toolkit"
ldd $B/bin/e21_halide_cpp | grep -q "libHalide.so => $HALIDE/lib64/libHalide.so" || fail "e21_halide_cpp does not load libHalide.so from $HALIDE/lib64"
# the build record: the options against the reference build's (every option of the reference, with its value)
cp $B/CMakeCache.txt $C/CMakeCache.txt
grep -h -E '^FKLB_[A-Z0-9_]+:' $B/CMakeCache.txt | LC_ALL=C sort > $C/fklb-options-build.txt
grep -h -E '^FKLB_[A-Z0-9_]+:' $REF/CMakeCache.txt | LC_ALL=C sort > $C/fklb-options-reference.txt
diff $C/fklb-options-reference.txt $C/fklb-options-build.txt > $C/fklb-options-diff.txt
LC_ALL=C comm -23 $C/fklb-options-reference.txt $C/fklb-options-build.txt > $C/fklb-options-reference-not-in-build.txt
[ -s $C/fklb-options-reference-not-in-build.txt ] && { cat $C/fklb-options-diff.txt; fail "an FKLB_* option of the reference build is missing or differs in this build"; }
LC_ALL=C comm -13 $C/fklb-options-reference.txt $C/fklb-options-build.txt > $C/fklb-options-only-in-build.txt
echo "FKLB_* options: every option of the reference build, with its value; only in this build (defaults of this tree's CMake files, and FKLB_HALIDE_DIR, given): "\
"$(sed 's/:.*//' $C/fklb-options-only-in-build.txt | tr '\n' ' ')"
# the registers and stack of every kernel (data: the thrust_batch kernel's stack frame is in the README)
cuobjdump --dump-resource-usage $bin > $C/resource-usage.txt 2>&1 || fail "cuobjdump --dump-resource-usage"
# the manifest, last: only a build that passed every step above has it
sha256sum $B/bin/e21_cross_library_cu $B/bin/e21_halide_cpp > $C/binaries.sha256
cat $C/binaries.sha256
say "build ended; load $(cut -d' ' -f1-3 /proc/loadavg)"
