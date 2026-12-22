#!/bin/bash
# The ONE fkl-benchmarks pin move after Oscar's merge of FKL #449 (IsNonZero, Square and the short FlashAttentionMmaDPP type), and the identity check of
# every printed CUDA FKL kernel at the new pin. CPU only; NOTHING IS PUSHED: the push and the PR follow by hand once every comparison is as expected.
#   FKLMERGE=<full SHA of #449's merge commit, from GitHub> MAIN=<full SHA of fkl-benchmarks origin/main> ./pin_move.sh
#   REHEARSAL=1 FKLMERGE=<a commit of the local FKL repository> MAIN=... ./pin_move.sh   (before the merge: detached worktree, no branch, own folders)
# 1. worktree at $MAIN, new branch pin-fkl-449; external/fkl at $FKLMERGE, whose tree must equal b44dc8a's (#449's head); commit 1 = the gitlink.
# 2. commit 2 = patch_e20.py + patch_e20_comments.py (E20 on the library's operations). rpp/e20_reductions.h is AMD's: untouched.
# 3. commit 3 = patch_e16_short.py + patch_units.py (E16's 7 tensor-core variants and 6 attention units on the short call; 10 units in all).
# 4. build of the committed head: the four programs and kernel_tus, the SASS gate's configure arguments, nice 19, 8 jobs, cores 8-15,24-31.
# 5. SASS kernel by kernel, and the resources of every pair:
#      e16 vs printed 089338f3 and vs #121's 5ef8a962: identical, only split-KV and combine kernels missing (e16_kernels.py); e19 vs printed 0eb99858;
#      e20 vs printed 3c5e0878 (the 2 renames); e21 vs printed 6d3172ac; the E19 and E20 units vs #123's objects;
#      the 6 attention units: their 3 / 2 / 1 kernels vs printed 089338f3, and the kernel of each of #123's 8 units vs them.
# Stops at the first failure (exit 1); exit 2 = a comparison is not as expected. If a printed E16 kernel differs: STOP, tell the coordinator (E16 is not
# re-timed only because they are identical: Oscar, 2026-12-22).
set -u
T=/home/oscar/tfkl-bench; S=$T/scratch/part-e/pin449; CORES=8-15,24-31; REHEARSAL=${REHEARSAL:-0}
FKLMERGE=${FKLMERGE:?the full SHA of the merge commit of FKL 449}; MAIN=${MAIN:?the full SHA of fkl-benchmarks origin/main}
R=$T/fkl-benchmarks; BR=pin-fkl-449
if [ $REHEARSAL = 1 ]; then O=$S/rehearsal; BLD=$S/build-rehearsal; W=$T/worktrees/fkl-bench-pin-rehearsal
else O=$S/run2; BLD=$S/build2; W=$T/worktrees/fkl-benchmarks-pin-449b; fi   # run/, build/, branch pin-fkl-449-first: the first attempt (stale E20 comments)
FKLPR=b44dc8a626ee52962a70f3881891215030f6e421; FKLOLD=ad1dbbb481e5964d91ae60105d815eaeec0a3db3; FKLREPO=$T/FusedKernelLibrary
TP=27e733f50f7f40f171fd84655e05d5acf1fdfbee
OPS=$T/scratch/part-e/ops/e20; SH=$T/scratch/part-e/ops/short/sass; SU=$T/scratch/e19-diag/scripts-used; TOOLS=$W/scripts
GATE=$T/scratch/part-e/gate; OLDTU=$T/scratch/part-e/tus/dev2/build-L/fkl-self/kernel-tus/CMakeFiles
W4090=$T/worktrees/fkl-benchmarks-win4090/build
declare -A PBIN=( [e16a]=$T/scratch/attn-official/build-B/bin/e16_attention_cu [e16b]=$T/scratch/e16-compose/official/build/bin/e16_attention_cu
                  [e19]=$W4090/local-rtx4090/bin/e19_crop_sweep_cu [e20]=$W4090/local-rtx4090-61f8978/bin/e20_reductions_cu
                  [e21]=$T/worktrees/fkl-benchmarks-e21-main/build/local-rtx4090/bin/e21_cross_library_cu )
declare -A PSHA=( [e16a]=089338f3c6b7728a [e16b]=5ef8a9629d140238 [e19]=0eb99858cafb401e [e20]=3c5e08782f2d01d7 [e21]=6d3172ac2ac692d4 )
[ "$(readlink -f "$0")" = "$S/pin_move.sh" ] || { echo "this script is not $S/pin_move.sh"; exit 1; }
for x in $O $BLD $W; do [ -e $x ] && { echo "$x exists: not overwriting"; exit 1; }; done
[ $REHEARSAL = 1 ] || ! git -C $R rev-parse --verify -q refs/heads/$BR > /dev/null || { echo "branch $BR exists"; exit 1; }
mkdir -p $O $S/tmp
exec > >(tee -a $O/console.txt) 2>&1
say() { echo "# $(date -Iseconds) $*"; }
fail() { say "STOP: $*"; exit 1; }
source $T/toolchains/env-cuda13.4.sh > /dev/null || fail "env-cuda13.4.sh"
export CUDA_VISIBLE_DEVICES= TMPDIR=$S/tmp
say "pin move starts (rehearsal $REHEARSAL; CPU only, nothing pushed); script sha256 $(sha256sum < "$0" | cut -c1-64); FKLMERGE $FKLMERGE; MAIN $MAIN; load $(cut -d' ' -f1-3 /proc/loadavg)"
for f in $OPS/patch_e20.py $S/patch_e20_comments.py $SH/patch_e16_short.py $S/patch_units.py $SH/e16_kernels.py $OPS/sass_identity_opmove.py $SU/sass_identity_norename.py $SU/pr435_sass_identity.py; do
  [ -f $f ] || fail "no $f"; echo "tool sha256 $(sha256sum $f)"
done
for p in "${!PBIN[@]}"; do [ "$(sha256sum < ${PBIN[$p]} | cut -c1-16)" = ${PSHA[$p]} ] || fail "the printed $p is not ${PSHA[$p]}"; done
[ "$(ls $OLDTU/*/*.cu.o | wc -l)" = 12 ] || fail "#123's 12 objects are not in $OLDTU"

# 1. the worktree and the pin
nice -n 19 git -C $R fetch -q origin || fail "fetch fkl-benchmarks"
[ "$(git -C $R rev-parse origin/main)" = $MAIN ] || fail "origin/main is not $MAIN"
if [ $REHEARSAL = 1 ]; then git -C $R worktree add --detach $W $MAIN > /dev/null 2>&1 || fail "worktree add"
else git -C $R worktree add -b $BR $W $MAIN > /dev/null 2>&1 || fail "worktree add"; fi
nice -n 19 git -C $W submodule update --init external/fkl external/FastNPP external/cvGPUSpeedup > $O/submodules.log 2>&1 || fail "submodules"
nice -n 19 git -C $W/external/fkl submodule update --init --recursive >> $O/submodules.log 2>&1 || fail "fkl submodules"
[ -z "$(git -C $W status --porcelain)" ] && [ "$(git -C $W/external/fkl rev-parse HEAD)" = $FKLOLD ] || fail "$W is not clean at $MAIN with FKL $FKLOLD"
if [ $REHEARSAL = 1 ]; then
  nice -n 19 git -C $W/external/fkl fetch -q $FKLREPO $FKLMERGE >> $O/submodules.log 2>&1 || fail "fetch $FKLMERGE from the local FKL repository"
else
  nice -n 19 git -C $W/external/fkl fetch -q origin >> $O/submodules.log 2>&1 || fail "fetch FKL"
  git -C $W/external/fkl merge-base --is-ancestor $FKLMERGE origin/LTS-C++17 || fail "$FKLMERGE is not on origin/LTS-C++17"
fi
git -C $W/external/fkl diff --quiet $FKLPR $FKLMERGE || fail "the tree of $FKLMERGE is not that of #449's head $FKLPR: $(git -C $W/external/fkl diff --name-only $FKLPR $FKLMERGE | tr '\n' ' ')"
git -C $W/external/fkl checkout -q --detach $FKLMERGE || fail "checkout $FKLMERGE"
nice -n 19 git -C $W/external/fkl submodule update --init --recursive >> $O/submodules.log 2>&1 || fail "fkl submodules at $FKLMERGE"
[ "$(git -C $W/external/fkl/thread-pool rev-parse HEAD)" = $TP ] && [ -z "$(git -C $W/external/fkl status --porcelain)" ] || fail "FKL not clean at $FKLMERGE, or thread-pool not $TP"
say "FKL $FKLMERGE: its tree equals #449's head $FKLPR"
TRAILER="Co-Authored-By: Claude Code <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_019iTqfQ7nDqNgdTj8QQgtdL"
changed() { git -C $W status --porcelain --untracked-files=all | awk '{print $NF}' | LC_ALL=C sort | tr '\n' ' '; }
[ "$(changed)" = "external/fkl " ] || fail "unexpected changes before commit 1: $(changed)"
git -C $W add external/fkl
git -C $W commit -q -m "external/fkl: pin the merge of FusedKernelLibrary #449 on LTS-C++17 ($FKLMERGE)

FKL #449 adds fk::IsNonZero and fk::Square, E20's operations, and a short
FlashAttentionMmaDPP type that chooses its tiles at run time.

$TRAILER" || fail "commit 1"
# 2. E20
python3 -I -B $OPS/patch_e20.py $W || fail "patch_e20.py"
python3 -I -B $S/patch_e20_comments.py $W || fail "patch_e20_comments.py"
[ "$(changed)" = "fkl-self/kernel-tus/e20_fkl_n10.cu fkl-self/kernel-tus/e20_fkl_n150.cu opencv-cuda/reductions/e20_reductions.cu " ] || fail "unexpected changes before commit 2: $(changed)"
git -C $W add fkl-self/kernel-tus/e20_fkl_n10.cu fkl-self/kernel-tus/e20_fkl_n150.cu opencv-cuda/reductions/e20_reductions.cu
git -C $W commit -q -m "E20: IsNonZero and Square from FKL (#449); the local operations removed

opencv-cuda/reductions/e20_reductions.cu and the two E20 compile units use
fk::IsNonZero<float3, uint3> and fk::Square<float3, double3>; namespace e20 is
removed. Oscar's order (2026-12-21): an operation written for an experiment
goes into FKL. rpp/e20_reductions.h (HIP) is AMD's and follows separately.

$TRAILER" || fail "commit 2"
# 3. E16 and the attention units
python3 -I -B $SH/patch_e16_short.py $W || fail "patch_e16_short.py"
python3 -I -B $S/patch_units.py $W || fail "patch_units.py"
K=fkl-self/kernel-tus
WANT=$(printf '%s\n' fkl-self/CMakeLists.txt fkl-self/attention/e16_attention.cu $K/CMakeLists.txt \
  $K/e16_mma_{raw,epilogue_fused,fp8kv_fused}_d{64,128}.cu $K/e16_mma_{raw,epilogue_fused}_{d64_q128,d64_q64,d128_q64}_kv64_w4.cu \
  $K/e16_mma_fp8kv_fused_{d64_q128,d128_q64}_kv32_w4.cu | LC_ALL=C sort | tr '\n' ' ')
[ "$(changed)" = "$WANT" ] || fail "unexpected changes before commit 3: $(changed)"
git -C $W add -A fkl-self/CMakeLists.txt fkl-self/attention/e16_attention.cu $K
git -C $W commit -q -m "E16 and its compile units: the short FlashAttentionMmaDPP call (FKL #449)

The seven tensor-core variants of e16_attention.cu make one call; the executor
chooses the tiles that the program chose before. The split of the KV range,
which no recorded row used, goes with the tile switch.

Six attention units with that call replace #123's eight with explicit tiles
(ten units in all). A unit compiles the kernels of all the tiles of its head
size: mma_raw and mma_epilogue_fused 3 at D = 64 and 2 at D = 128,
mma_fp8kv_fused 1. Oscar's orders of 2026-12-22.

$TRAILER" || fail "commit 3"
HEAD=$(git -C $W rev-parse HEAD)
[ -z "$(changed)" ] || fail "$W not clean after the commits"
git -C $W diff $MAIN HEAD > $O/pin-move.diff
say "head $HEAD (not pushed): $(git -C $W log --reverse --format='%h %s' $MAIN..HEAD | cut -c1-70 | tr '\n' ';')$(git -C $W diff --shortstat $MAIN HEAD)"

# 4. the build
ARGS=(); while IFS= read -r l; do ARGS+=("$l"); done < $GATE/configure-args.txt
taskset -c $CORES nice -n 19 cmake -S $W -B $BLD -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER=$FKLB_CUDA_HOME/bin/nvcc \
  "${ARGS[@]}" > $O/configure.log 2>&1 || fail "configure"
/usr/bin/time -f "%e s wall, largest resident set %M KiB" -o $O/build-time.txt taskset -c $CORES nice -n 19 make -C $BLD -j8 --output-sync=target \
  e16_attention_cu e19_crop_sweep_cu e20_reductions_cu e21_cross_library_cu kernel_tus > $O/build.log 2>&1 || fail "build ($O/build.log)"
say "built ($(tail -1 $O/build-time.txt)); nvcc 'warning #' lines: $(grep -c 'warning #' $O/build.log); g++ ': warning: ' lines: $(grep -c ': warning: ' $O/build.log)"
for p in e16_attention_cu e19_crop_sweep_cu e20_reductions_cu e21_cross_library_cu; do
  s=$(strings $BLD/bin/$p | grep -E '^[0-9a-f]{40}(-dirty)?$|^unknown$' | sort -u)
  echo "$s" | grep -q -x $HEAD && echo "$s" | grep -q -x $FKLMERGE && ! echo "$s" | grep -q -E 'dirty|unknown' || fail "$p does not carry $HEAD and FKL $FKLMERGE cleanly: $(echo $s)"
done
(cd $BLD/bin && sha256sum e16_attention_cu e19_crop_sweep_cu e20_reductions_cu e21_cross_library_cu) > $O/binaries.sha256 || fail "binaries.sha256"
N=$(find $BLD/fkl-self/kernel-tus/CMakeFiles -name '*.cu.o' | wc -l); [ $N = 10 ] || fail "$N unit objects, not 10"
say "the four programs carry $HEAD and FKL $FKLMERGE, no -dirty; 10 unit objects"

# 5. SASS and resources
E16CSV=$W/results/rtx4090/e16-retime-ad1dbbb/B/e16-summary
[ "$(ls $E16CSV/run*/e16_attention.csv | wc -l)" = 3 ] || fail "the printed E16 CSVs are not in $E16CSV"
RESULT=0
# compare <label> <plain | opmove> <A tag> <A file> <B tag> <B file> <file name both get> <all | e16 | N>
compare() {
  local label=$1 tool=$2 atag=$3 afile=$4 btag=$5 bfile=$6 name=$7 expect=$8 D=$O/sass-$1 wrap ok=0
  [ $tool = opmove ] && wrap=$OPS/sass_identity_opmove.py || wrap=$SU/sass_identity_norename.py
  mkdir -p $D/A $D/B && cp -p $afile $D/A/$name && cp -p $bfile $D/B/$name && chmod +x $D/A/$name $D/B/$name || fail "copy for $label"
  taskset -c $CORES nice -n 19 python3 -I -B $wrap $SU/pr435_sass_identity.py --tools $TOOLS --a $atag=$D/A --b $btag=$D/B \
    --out $D/sass.txt --csv $D/sass.csv > $D/tool.out 2>&1
  local v=$(sed -n 6p $D/sass.txt)
  if [ $expect = all ]; then
    echo "$v" | grep -q -E "kernels: A ([0-9]+), B \1; pairs \1 .*identical \1, different 0, only in A 0, only in B 0" && ok=1
  elif [ $expect = e16 ]; then  # every kernel of B has an identical one in A; what is missing in B is checked by e16_kernels.py
    echo "$v" | grep -q -E "kernels: A [0-9]+, B ([0-9]+); pairs \1 .*identical \1, different 0, only in A [0-9]+, only in B 0" && ok=1
    python3 -I -B $SH/e16_kernels.py $D/sass.csv $E16CSV/run1/e16_attention.csv $E16CSV/run2/e16_attention.csv $E16CSV/run3/e16_attention.csv > $D/e16-kernels.txt 2>&1 || ok=0
  else  # N: B has N kernels, each with an identical one in A
    echo "$v" | grep -q -E "kernels: A [0-9]+, B $expect; pairs $expect .*identical $expect, different 0, only in A [0-9]+, only in B 0" && ok=1
  fi
  local res=$(python3 -I -B -c '
import csv, sys
rows = [r for r in csv.DictReader(open(sys.argv[1])) if r["status"] in ("identical", "different")]
cols = ["instructions", "registers", "stack", "shared", "local", "cbank0", "LDL", "STL", "sass_sha256_16"]
good = sum(all(r["A_" + c] == r["B_" + c] for c in cols) for r in rows)
print(f"resources equal in {good}/{len(rows)} pairs")' $D/sass.csv)
  echo "$res" | grep -q -E "equal in ([0-9]+)/\1 pairs" || ok=0
  say "SASS $label ($atag vs $btag): $v; $res: $([ $ok = 1 ] && echo AS EXPECTED || echo NOT AS EXPECTED)"
  [ $ok = 1 ] || RESULT=2
}
B=$BLD/bin; U=$BLD/fkl-self/kernel-tus/CMakeFiles
compare e16-printed-vs-pin plain printed-089338f3 ${PBIN[e16a]} pin $B/e16_attention_cu e16_attention_cu e16
sed 's/^/    /' $O/sass-e16-printed-vs-pin/e16-kernels.txt
compare e16-compose-vs-pin plain compose-5ef8a962 ${PBIN[e16b]} pin $B/e16_attention_cu e16_attention_cu e16
tail -1 $O/sass-e16-compose-vs-pin/e16-kernels.txt | sed 's/^/    /'
[ $RESULT = 0 ] || fail "a printed E16 kernel is not as expected: tell the coordinator before anything else"
compare e19-printed-vs-pin plain printed-0eb99858 ${PBIN[e19]} pin $B/e19_crop_sweep_cu e19_crop_sweep_cu all
compare e20-printed-vs-pin opmove printed-3c5e0878 ${PBIN[e20]} pin $B/e20_reductions_cu e20_reductions_cu all
compare e21-printed-vs-pin plain printed-6d3172ac ${PBIN[e21]} pin $B/e21_cross_library_cu e21_cross_library_cu all
for tu in e19_fkl_batch_n10 e19_fkl_batch_n150 e20_fkl_n10 e20_fkl_n150; do
  case $tu in e20_*) t=opmove;; *) t=plain;; esac
  compare unit-$tu $t unit123 $OLDTU/kernel_tu_$tu.dir/$tu.cu.o pin $U/kernel_tu_$tu.dir/$tu.cu.o ${tu}_cu all
done
OLDSEEN=0
for un in e16_mma_raw_d64:3 e16_mma_raw_d128:2 e16_mma_epilogue_fused_d64:3 e16_mma_epilogue_fused_d128:2 e16_mma_fp8kv_fused_d64:1 e16_mma_fp8kv_fused_d128:1; do
  u=${un%:*}; n=${un#*:}; NEW=$U/kernel_tu_$u.dir/$u.cu.o
  compare unit-$u-vs-e16 plain printed-089338f3 ${PBIN[e16a]} pin $NEW ${u}_cu $n
  for o in $OLDTU/kernel_tu_${u}_q*.dir; do   # #123's units of the same variant and head size: their one kernel is in the new unit
    old=$(basename $o .dir); old=${old#kernel_tu_}
    compare unit123-$old-in-new plain pin $NEW unit123 $o/$old.cu.o ${u}_cu 1
    OLDSEEN=$((OLDSEEN + 1))
  done
done
[ $OLDSEEN = 8 ] || { say "only $OLDSEEN of #123's 8 attention units compared: NOT AS EXPECTED"; RESULT=2; }
[ $RESULT = 0 ] && say "PIN MOVE CHECK: every comparison as expected (head $HEAD, not pushed)" || say "PIN MOVE CHECK: a comparison is NOT as expected (see above); nothing pushed"
exit $RESULT
