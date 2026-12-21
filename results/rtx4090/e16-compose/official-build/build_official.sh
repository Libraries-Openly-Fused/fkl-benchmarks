#!/bin/bash
# E16-COMPOSE official build (coordinator 2026-12-21, after PR #119 merged as d4e5f624): all binaries of the official window from ONE fresh configure of
# fkl-benchmarks main d4e5f624 (FKL ad1dbbb), and their code checks. CPU ONLY: CUDA_VISIBLE_DEVICES is empty; the binaries are built and only read
# (strings, ldd, cuobjdump); NOTHING RUNS.
#   worktree scratch/e16-compose/main-d4e5f62 (clean, detached at d4e5f624; submodules fkl, FastNPP, cvGPUSpeedup at the tree's commits)
#   build    scratch/e16-compose/official/build: e16_attention_cu, e16_cudnn_cu, e16_cutlass_cu
# Configuration: the FKLB_* BOOL/STRING options and OPENCV_DIR of attn-official's build-B (the build of the printed E16 binary 089338f3), plus
# FKLB_BUILD_ATTENTION_LIBRARIES=ON and the four attention-libraries paths of the E16-COMPOSE dev build (cuDNN 9.29.0 of venv-xlib-jax, its NVRTC,
# cudnn-frontend v1.35.1, CUTLASS v4.9.0); nvcc of CUDA 13.4, Release, Unix Makefiles. The configured cache must differ from build-B's ONLY by those five
# lines, and FKLB_VFMAX_POINTS at its default (an option of fkl-self/vfmax, VF-MAX #111, merged after build-B's commit).
# nice 19, 8 jobs, cores 8-15,24-31. Stops at the first failure.
# Checks (into official/check/):
#   1. every binary carries d4e5f624 (e16_attention_cu also FKL ad1dbbb) and no -dirty or unknown commit;
#   2. libraries as each binary runs in the window: e16_attention_cu with env-cuda13.4.sh (libcudart of cuda-13.4.3), e16_cudnn_cu and e16_cutlass_cu under
#      env -i (cuDNN and NVRTC of venv-xlib-jax, static cudart; libcudart of cuda-13.4.3);
#   3. e16_attention_cu: SASS of every kernel identical to the printed binary 089338f3 (attn-official/build-B; the tools of attn-official's
#      build_check.sh: sass_identity_norename.py through pr435_sass_identity.py), and cuobjdump -res-usage equal after masking the anonymous-namespace ids;
#   4. e16_cudnn_cu and e16_cutlass_cu: SASS (cuobjdump -sass, addresses stripped) identical to the dev-slot-2 binaries (dev/sass-head/*.dev2.sass),
#      after masking the source path (identifier =) and the anonymous-namespace id: the worktree path differs from the dev build's.
set -u
T=/home/oscar/tfkl-bench; E=$T/scratch/e16-compose; W=$E/main-d4e5f62; O=$E/official; BLD=$O/build; C=$O/check
MAIN=d4e5f624edbf3a1caa9ffd3a59002dbe54d67e16; FKL=ad1dbbb481e5964d91ae60105d815eaeec0a3db3
REFB=$T/scratch/attn-official/build-B; PRINTED=$REFB/bin/e16_attention_cu; PRINTED_SHA=089338f3c6b7728a6936cfa3851f9fd25d659c6671b3582b2f5f921bc222b372
DEVC=$E/build-dev/CMakeCache.txt
SU=$T/scratch/e19-diag/scripts-used; TOOLS=$T/worktrees/fkl-benchmarks-attn-base/scripts; CORES=8-15,24-31
CUDNN_ROOT=$T/venv-xlib-jax/lib/python3.12/site-packages/nvidia/cudnn; NVRTC=$T/venv-xlib-jax/lib/python3.12/site-packages/nvidia/cu13/lib/libnvrtc.so.13
TARGETS="e16_attention_cu e16_cudnn_cu e16_cutlass_cu"
[ -e $BLD ] && { echo "$BLD exists: not starting"; exit 1; }
[ -e $C ] && { echo "$C exists: not starting"; exit 1; }
mkdir -p $C $O/tmp
exec > >(tee -a $O/build-console.txt) 2>&1
say() { echo "# $(date -Iseconds) $*"; }
fail() { say "STOP: $*"; exit 1; }
source $T/toolchains/env-cuda13.4.sh > /dev/null || fail "env-cuda13.4.sh"
export CUDA_VISIBLE_DEVICES= TMPDIR=$O/tmp
say "E16-COMPOSE official build and code checks start (CPU only); script sha256 $(sha256sum < "$0" | cut -c1-64)"
echo "$PRINTED_SHA  $PRINTED" | sha256sum -c --quiet || fail "the printed binary is not $PRINTED_SHA"
[ "$(git -C $W rev-parse HEAD)" = $MAIN ] || fail "$W is not at $MAIN"
[ -z "$(git -C $W status --porcelain)" ] || fail "$W is not clean"
[ "$(git -C $W ls-tree HEAD external/fkl | awk '{print $3}')" = $FKL ] && [ "$(git -C $W/external/fkl rev-parse HEAD)" = $FKL ] || fail "FKL is not $FKL"
for m in external/fkl external/FastNPP external/cvGPUSpeedup; do
  [ "$(git -C $W ls-tree HEAD $m | awk '{print $3}')" = "$(git -C $W/$m rev-parse HEAD)" ] && [ -z "$(git -C $W/$m status --porcelain)" ] || fail "$m is not clean at the tree's commit"
done
say "worktree $W at $MAIN, FKL $FKL, clean"
ARGS=(); while IFS= read -r l; do n=${l%%:*}; v=${l#*=}; ARGS+=("-D$n=$v"); done < <(grep -E '^FKLB_[A-Z0-9_]+:(BOOL|STRING)=' $REFB/CMakeCache.txt)
OPENCV=$(grep -E '^OPENCV_DIR:' $REFB/CMakeCache.txt | sed -E 's/^[^=]*=//')
for n in FKLB_CUDNN_ROOT FKLB_CUDNN_FRONTEND_DIR FKLB_NVRTC_LIB FKLB_CUTLASS_DIR; do
  v=$(grep -E "^$n:(PATH|FILEPATH)=" $DEVC | sed -E 's/^[^=]*=//'); [ -n "$v" ] || fail "no $n in $DEVC"; ARGS+=("-D$n=$v")
done
[ "$(grep -E '^FKLB_CUDNN_ROOT:' $DEVC | sed -E 's/^[^=]*=//')" = $CUDNN_ROOT ] && [ "$(grep -E '^FKLB_NVRTC_LIB:' $DEVC | sed -E 's/^[^=]*=//')" = $NVRTC ] \
  || fail "the dev build's cuDNN or NVRTC is not cuDNN 9.29.0 of venv-xlib-jax"
printf '%s\n' "${ARGS[@]}" "-DOPENCV_DIR=$OPENCV" "-DFKLB_BUILD_ATTENTION_LIBRARIES=ON" > $O/configure-args.txt
taskset -c $CORES nice -n 19 cmake -S $W -B $BLD -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER=$FKLB_CUDA_HOME/bin/nvcc \
  "${ARGS[@]}" "-DOPENCV_DIR=$OPENCV" -DFKLB_BUILD_ATTENTION_LIBRARIES=ON > $O/configure.log 2>&1 || fail "configure ($O/configure.log)"
KEYS='^FKLB_[A-Z0-9_]+:(BOOL|STRING|PATH|FILEPATH)=|^OPENCV_DIR:|^CMAKE_CUDA_COMPILER:|^CMAKE_BUILD_TYPE:'
diff <(grep -E "$KEYS" $REFB/CMakeCache.txt) <(grep -E "$KEYS" $BLD/CMakeCache.txt) > $O/cache-diff.txt
# allowed besides the five: FKLB_VFMAX_POINTS (fkl-self/vfmax, VF-MAX #111, merged after build-B's c2554338) at its default, nothing else
VFMAX_DEFAULT="2;102;502;1002;2002;3002;5002;7002;9002;12002;15002"
grep -q "^set(FKLB_VFMAX_POINTS \"$VFMAX_DEFAULT\" CACHE STRING" $W/fkl-self/vfmax/CMakeLists.txt || fail "FKLB_VFMAX_POINTS's default is not $VFMAX_DEFAULT"
[ "$(grep -c '^<' $O/cache-diff.txt)" = 0 ] && [ "$(grep '^>' $O/cache-diff.txt | sed -E 's/^> ([A-Z0-9_]+):.*/\1/' | sort | tr '\n' ' ')" = "FKLB_BUILD_ATTENTION_LIBRARIES FKLB_CUDNN_FRONTEND_DIR FKLB_CUDNN_ROOT FKLB_CUTLASS_DIR FKLB_NVRTC_LIB FKLB_VFMAX_POINTS " ] \
  && grep -q -x "> FKLB_VFMAX_POINTS:STRING=$VFMAX_DEFAULT" $O/cache-diff.txt \
  || fail "the configuration differs from build-B's by more than the five attention-libraries lines and FKLB_VFMAX_POINTS at its default ($O/cache-diff.txt)"
say "configuration = build-B's + the five attention-libraries lines + FKLB_VFMAX_POINTS at its default (VF-MAX, after build-B); build of $TARGETS"
/usr/bin/time -f "%e s wall, largest resident set %M KiB" -o $O/build-time.txt \
  taskset -c $CORES nice -n 19 make -C $BLD -j8 --output-sync=target $TARGETS > $O/build.log 2>&1 || fail "build ($O/build.log)"
say "built ($(tail -1 $O/build-time.txt)); warnings: $(grep -c 'warning #' $O/build.log)"
[ -z "$(git -C $W status --porcelain)" ] || fail "$W changed during the build"
for p in $TARGETS; do
  b=$BLD/bin/$p; [ -x $b ] || fail "no $b"
  echo "$p commits $(strings $b | grep -E '^[0-9a-f]{40}(-dirty)?$|^unknown$' | sort -u | tr '\n' ' ')"
  strings $b | grep -q -x $MAIN || fail "$p does not carry $MAIN"
  strings $b | grep -q -E '^[0-9a-f]{40}-dirty$|^unknown$' && fail "$p carries a -dirty or unknown commit"
done
strings $BLD/bin/e16_attention_cu | grep -q -x $FKL || fail "e16_attention_cu does not carry FKL $FKL"
say "all three carry $MAIN (e16_attention_cu also FKL $FKL); no -dirty or unknown"
ldd $BLD/bin/e16_attention_cu | grep -q "libcudart.so.13 => $T/toolchains/cuda-13.4.3/lib64/" || fail "e16_attention_cu does not load libcudart of cuda-13.4.3 (env-cuda13.4.sh)"
L=$(env -i PATH=/usr/bin:/bin ldd $BLD/bin/e16_cudnn_cu)
echo "$L" | grep -q "libcudnn.so.9 => $CUDNN_ROOT/lib/libcudnn.so.9" && echo "$L" | grep -q "libnvrtc.so.13 => $NVRTC" && ! echo "$L" | grep -q libcudart \
  || fail "e16_cudnn_cu under env -i does not load cuDNN and NVRTC of venv-xlib-jax with the static cudart"
env -i PATH=/usr/bin:/bin ldd $BLD/bin/e16_cutlass_cu | grep -q "libcudart.so.13 => $T/toolchains/cuda-13.4.3/" || fail "e16_cutlass_cu under env -i does not load libcudart of cuda-13.4.3"
say "libraries: e16_attention_cu libcudart of cuda-13.4.3; e16_cudnn_cu (env -i) cuDNN + NVRTC of venv-xlib-jax, static cudart; e16_cutlass_cu (env -i) libcudart of cuda-13.4.3"
( cd $BLD/bin && sha256sum $TARGETS ) | sed "s#  #  $BLD/bin/#" | tee $O/binaries.sha256
# 3. e16_attention_cu against the printed binary
mkdir -p $C/printed $C/new && cp -p $PRINTED $C/printed/ && cp -p $BLD/bin/e16_attention_cu $C/new/ || fail "copy"
for f in $SU/sass_identity_norename.py $SU/pr435_sass_identity.py $TOOLS/sass_tools.py; do echo "tool sha256 $(sha256sum $f)"; done
taskset -c $CORES nice -n 19 python3 -I -B $SU/sass_identity_norename.py $SU/pr435_sass_identity.py --tools $TOOLS --a printed=$C/printed --b new=$C/new \
  --out $C/sass-printed-vs-new.txt --csv $C/sass-printed-vs-new.csv > /dev/null || fail "SASS tool"
v=$(sed -n 6p $C/sass-printed-vs-new.txt); say "SASS e16_attention_cu, printed 089338f3 vs new: $v"
echo "$v" | grep -q -E "kernels: A ([0-9]+), B \1; pairs \1 .*identical \1, different 0, only in A 0, only in B 0" || fail "e16_attention_cu is not SASS-identical to 089338f3"
for d in printed new; do cuobjdump -arch sm_89 -res-usage $C/$d/e16_attention_cu > $C/res-usage-$d.txt 2>&1 || fail "res-usage $d"; done
mask() { sed -E 's/_GLOBAL__N__[0-9a-f]{8}_/_GLOBAL__N__X_/g; s/_INTERNAL_[0-9a-f]{8}_/_INTERNAL_X_/g; s#^identifier = .*#identifier = X#' $1; }
n=$(diff <(mask $C/res-usage-printed.txt) <(mask $C/res-usage-new.txt) | grep -c '^<'); say "res-usage e16_attention_cu printed vs new, masked: $n lines differ"
[ "$n" = 0 ] || fail "res-usage differs"
# 4. e16_cudnn_cu and e16_cutlass_cu against the dev-slot-2 binaries
for p in e16_cudnn_cu e16_cutlass_cu; do
  cuobjdump -sass $BLD/bin/$p | grep -v "^\s*$" | sed -E 's@/\*[0-9a-f]{4,}\*/@@g' > $C/$p.official.sass
  r=$(diff $E/dev/sass-head/$p.dev2.sass $C/$p.official.sass | grep -c '^<')
  n=$(diff <(mask $E/dev/sass-head/$p.dev2.sass) <(mask $C/$p.official.sass) | wc -l)
  say "SASS $p vs dev2: $(grep -c 'Function :' $C/$p.official.sass) functions; $r lines differ raw (source path and the anonymous-namespace id it gives), $n after masking both"
  [ "$n" = 0 ] || fail "$p differs from dev2"
done
say "E16-COMPOSE official build and code checks end: all passed"
