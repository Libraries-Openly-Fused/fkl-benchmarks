#!/bin/bash
# ATTN-OFFICIAL (coordinator, 2026-12-14): the two fresh builds of e16_attention_cu for the official E16 window, from main, and their code
# checks. CPU ONLY: CUDA_VISIBLE_DEVICES is empty, the binaries are built and only read (strings, cuobjdump, objdump); NOTHING RUNS.
#   A = fkl-benchmarks main 1eba1bd (FKL 94fd215), worktree scratch/attn-official/main-1eba1bd -> build-A/bin/e16_attention_cu
#   B = fkl-benchmarks main c2554338 (#107's merge; FKL ad1dbbb = #448's merge), worktree scratch/attn-official/main-c255433 -> build-B/bin/
# Configured as scratch/attn-code/ab/build_ab.sh built ATTN-PRETIME's A and B (and scratch/attn-pin/build_check.sh): the FKLB_* BOOL/STRING
# options and OPENCV_DIR of those builds' CMakeCache.txt, nvcc of CUDA 13.4, Release, Unix Makefiles; the resulting options are checked equal.
# nice 19, 8 jobs, cores 8-15,24-31. Stops at the first failure. The worktree paths have the lengths of ATTN-PRETIME's (34 characters after
# /home/oscar/tfkl-bench/), so the host code is compared with them with no path rule.
# Code checks (the tools of scratch/attn-pretime/control_code_check.sh: sass_identity_norename.py through pr435_sass_identity.py; host_compare435.py
# --no-rename --intervals), into check/:
#   1. pretime-A vs A: ATTN-PRETIME's A (attn-code/ab/build-A, afe635b + 94fd215, 2efafb4f) against the new A;
#   2. pretime-B vs B: ATTN-PRETIME's B (attn-code/ab/build-B, 146bdf9 + f4c91be, 09357f90) against the new B;
#   3. old vs A: the printed record's binary (RT-2's B, scratch/pin-435/main-304492a, 531fa7ce) against the new A, --path-delta -4 as in
#      ATTN-PRETIME's control (the model of the record's code-check/);
#   4. A vs B: SASS of the 43 kernels, cuobjdump -res-usage of both (the model of the record's resources/).
set -u
T=/home/oscar/tfkl-bench; S=$T/scratch/attn-official; O=$S/check; P=e16_attention_cu
SU=$T/scratch/e19-diag/scripts-used; TOOLS=$T/worktrees/fkl-benchmarks-attn-base/scripts; CORES=8-15,24-31
AB=$T/scratch/attn-code/ab; REC=$T/scratch/pin-435/main-304492a/bench-build/bin/$P
[ -e $O ] && { echo "$O exists: not starting"; exit 1; }
for d in build-A build-B; do [ -e $S/$d ] && { echo "$S/$d exists: not starting"; exit 1; }; done
mkdir -p $O $S/tmp
exec > >(tee -a $S/console.txt) 2>&1
say() { echo "# $(date -Iseconds) $*"; }
fail() { say "STOP: $*"; exit 1; }
source $T/toolchains/env-cuda13.4.sh || fail "env"
export CUDA_VISIBLE_DEVICES= TMPDIR=$S/tmp
say "ATTN-OFFICIAL builds and code checks start (CPU only); script sha256 $(sha256sum < "$0" | cut -c1-64)"
echo "2efafb4f6b84e2be4fd52948d7327f138fdef527290cf79cf694c52676963369  $AB/build-A/bin/$P" | sha256sum -c --quiet || fail "ATTN-PRETIME's A is not 2efafb4f"
echo "09357f90e21d9cee492a0688ec4225ecccd8c9f875d35548eaceabc8168f2c7c  $AB/build-B/bin/$P" | sha256sum -c --quiet || fail "ATTN-PRETIME's B is not 09357f90"
echo "531fa7ce6571f8b7633aba5016a5f950cd5c8cf77c79f5294f1c31f840d9d888  $REC" | sha256sum -c --quiet || fail "the printed record's binary is not 531fa7ce"
for side in A B; do
  case $side in A) W=$S/main-1eba1bd; MAIN=1eba1bde82bd09669b758a7c6105b98951231c79; FKL=94fd215ea83d1c598b0b0a05d1c68db3f27aa55a;;
                B) W=$S/main-c255433; MAIN=c2554338d52d702ac9f3dbf63e377d0d024e8cfd; FKL=ad1dbbb481e5964d91ae60105d815eaeec0a3db3;; esac
  BLD=$S/build-$side; REFC=$AB/build-$side/CMakeCache.txt
  [ "$(git -C $W rev-parse HEAD)" = $MAIN ] || fail "$side: $W is not at $MAIN"
  [ "$(git -C $W ls-tree HEAD external/fkl | awk '{print $3}')" = $FKL ] && [ "$(git -C $W/external/fkl rev-parse HEAD)" = $FKL ] || fail "$side: FKL is not $FKL"
  [ -z "$(git -C $W status --porcelain)" ] || fail "$side: $W is not clean"
  for m in external/fkl external/FastNPP external/cvGPUSpeedup; do
    [ "$(git -C $W ls-tree HEAD $m | awk '{print $3}')" = "$(git -C $W/$m rev-parse HEAD)" ] && [ -z "$(git -C $W/$m status --porcelain)" ] || fail "$side: $m is not clean at the tree's commit"
  done
  say "$side: worktree $W at $MAIN, FKL $FKL, clean"
  FKLB_ARGS=(); while IFS= read -r l; do n=${l%%:*}; v=${l#*=}; FKLB_ARGS+=("-D$n=$v"); done < <(grep -E '^FKLB_[A-Z0-9_]+:(BOOL|STRING)=' "$REFC")
  OPENCV=$(grep -E '^OPENCV_DIR:' $REFC | sed -E 's/^[^=]*=//')
  taskset -c $CORES nice -n 19 cmake -S $W -B $BLD -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER=$FKLB_CUDA_HOME/bin/nvcc \
    "${FKLB_ARGS[@]}" "-DOPENCV_DIR=$OPENCV" > $S/$side-configure.log 2>&1 || fail "$side configure ($S/$side-configure.log)"
  diff <(grep -E '^FKLB_[A-Z0-9_]+:(BOOL|STRING|PATH)=|^OPENCV_DIR:|^CMAKE_CUDA_COMPILER:|^CMAKE_BUILD_TYPE:' $REFC) \
       <(grep -E '^FKLB_[A-Z0-9_]+:(BOOL|STRING|PATH)=|^OPENCV_DIR:|^CMAKE_CUDA_COMPILER:|^CMAKE_BUILD_TYPE:' $BLD/CMakeCache.txt) > $S/$side-cache-diff.txt \
    || fail "$side: the configuration differs from ATTN-PRETIME's $side ($S/$side-cache-diff.txt)"
  say "$side: configuration options equal to ATTN-PRETIME's $side; build of $P"
  /usr/bin/time -f "%e s wall, largest resident set %M KiB" -o $S/$side-build-time.txt \
    taskset -c $CORES nice -n 19 make -C $BLD -j8 --output-sync=target $P > $S/$side-build.log 2>&1 || fail "$side build ($S/$side-build.log)"
  say "$side: built ($(tail -1 $S/$side-build-time.txt))"
  [ -z "$(git -C $W status --porcelain)" ] || fail "$side: $W changed during the build"
  B=$BLD/bin/$P
  echo "$side commits $(strings $B | grep -E '^[0-9a-f]{40}(-dirty)?$|^unknown$' | sort -u | tr '\n' ' ')"
  strings $B | grep -q -x $MAIN && strings $B | grep -q -x $FKL || fail "$side does not carry $MAIN and FKL $FKL"
  strings $B | grep -q -E '^[0-9a-f]{40}-dirty$|^unknown$' && fail "$side carries a -dirty or unknown commit"
  ldd $B | grep -q "libcudart.so.* => $T/toolchains/cuda-13.4.3/lib64/" || fail "$side does not load libcudart of cuda-13.4.3"
  say "$side carries $MAIN and FKL $FKL, no -dirty or unknown; libcudart of cuda-13.4.3"
done
sha256sum $S/build-A/bin/$P $S/build-B/bin/$P | tee $S/binaries.sha256
for f in $SU/sass_identity_norename.py $SU/pr435_sass_identity.py $T/scratch/pin-435/host_compare435.py $T/scratch/pr435/analysis/pr435_sass_identity.py $TOOLS/sass_tools.py; do echo "tool sha256 $(sha256sum $f)"; done
# copies of the five binaries (the tools compare folders)
mkdir -p $O/pretimeA $O/pretimeB $O/old $O/A $O/B
cp -p $AB/build-A/bin/$P $O/pretimeA/ && cp -p $AB/build-B/bin/$P $O/pretimeB/ && cp -p $REC $O/old/ && cp -p $S/build-A/bin/$P $O/A/ && cp -p $S/build-B/bin/$P $O/B/ || fail "copy"
# cmp_pair <label> <a folder> <b folder> [host_compare435.py options]: SASS of every kernel, host functions and timed intervals
cmp_pair() {
  local l=$1 a=$2 b=$3; shift 3
  taskset -c $CORES nice -n 19 python3 -I -B $SU/sass_identity_norename.py $SU/pr435_sass_identity.py --tools $TOOLS --a $a=$O/$a --b $b=$O/$b \
    --out $O/sass-$l.txt --csv $O/sass-$l.csv > /dev/null
  say "SASS $l: exit $? | $(sed -n 6p $O/sass-$l.txt)"
  taskset -c $CORES nice -n 19 python3 -I -B $T/scratch/pin-435/host_compare435.py --tools $T/scratch/pr435/analysis --sass-tools $TOOLS --no-rename --intervals "$@" \
    $O/$a/$P $O/$b/$P --intervals-csv $O/host-$l-intervals.csv --out $O/host-$l.txt --csv $O/host-$l.csv --diffs $O/host-$l-diffs.txt > /dev/null
  say "host $l: exit $? | $(sed -n 5p $O/host-$l.txt) | $(grep '^  TOTAL' $O/host-$l.txt)"
}
cmp_pair pretimeA-vs-A pretimeA A
cmp_pair pretimeB-vs-B pretimeB B
cmp_pair old-vs-A old A --path-delta -4
taskset -c $CORES nice -n 19 python3 -I -B $SU/sass_identity_norename.py $SU/pr435_sass_identity.py --tools $TOOLS --a A=$O/A --b B=$O/B --out $O/sass-A-vs-B.txt --csv $O/sass-A-vs-B.csv > /dev/null
say "SASS A-vs-B: exit $? | $(sed -n 6p $O/sass-A-vs-B.txt)"
for d in pretimeA pretimeB old A B; do cuobjdump -arch sm_89 -res-usage $O/$d/$P > $O/res-usage-$d.txt 2>&1 || fail "res-usage $d"; done
for x in "pretimeA A" "pretimeB B"; do set -- $x
  cmp -s $O/res-usage-$1.txt $O/res-usage-$2.txt && say "res-usage $1 vs $2: identical" \
    || say "res-usage $1 vs $2: $(diff $O/res-usage-$1.txt $O/res-usage-$2.txt | grep -c '^<') lines differ; after masking the identifier and the module id: $(diff <(sed -E 's/_GLOBAL__N__[0-9a-f]{8}_/_GLOBAL__N__X_/g; s/_INTERNAL_[0-9a-f]{8}_/_INTERNAL_X_/g; s#^identifier = .*#identifier = X#' $O/res-usage-$1.txt) <(sed -E 's/_GLOBAL__N__[0-9a-f]{8}_/_GLOBAL__N__X_/g; s/_INTERNAL_[0-9a-f]{8}_/_INTERNAL_X_/g; s#^identifier = .*#identifier = X#' $O/res-usage-$2.txt) | grep -c '^<') lines"
done
say "ATTN-OFFICIAL builds and code checks end"
