#!/usr/bin/env bash
# prepare-vfmax.sh <fkl-benchmarks MAIN commit> <expected FKL commit>: the package of the official RX 9060 VF-MAX window (vf_max_speedup_hip,
# two runs), from ONE clean checkout of fkl-benchmarks main after #111 merged. Compile only: nothing here opens the GPU (GUARD_ONLY lists
# /sys/class/kfd/kfd/proc and runs pgrep, nothing else). Steps (as tmp/windows/prepare-e19-94fd215.sh):
#   1. the commit must be on origin/main; a detached worktree tmp/wt-windows-<sha7> with external/fkl at its gitlink (the expected FKL);
#      nothing modified or untracked;
#   2. the build of vf_max_speedup_hip only (Release, amdclang++ of ROCm 10.1, gfx1200, CUDA, OpenCV-CUDA, NPP, OpenCV-CPU, handwritten and
#      RPP off, the default FKLB_VFMAX_POINTS), ninja -j2 under ulimit -v; build-options.txt;
#   3. the binary must carry the commit and the FKL commit as whole lines, and no "-dirty";
#   4. tmp/windows/<sha7>/: bins/vf_max_speedup_hip, vfmax/window.sh (a copy of tmp/vfmax/window/window.sh), manifest.sha256 (both),
#      launch.sh, package.txt;
#   5. GUARD_ONLY=1 through launch.sh: the guards must pass.
set -u
SHA=${1:?usage: prepare-vfmax.sh <main commit> <FKL commit>}; EXPECT_FKL=${2:?usage: prepare-vfmax.sh <main commit> <FKL commit>}
NS=/home/cudeiro/rocm-fkl-benchmarks/tmp; REPO_DIR=/home/cudeiro/rocm-fkl-benchmarks/fkl-benchmarks
export TMPDIR=$NS/sys ROCM_PATH=/opt/rocm/core-10.1 HIP_PATH=/opt/rocm/core-10.1
(cd $REPO_DIR && git fetch -q origin main) || { echo "fetch failed"; exit 1; }
SHA=$(cd $REPO_DIR && git rev-parse --verify "$SHA^{commit}") || { echo "no such commit"; exit 1; }
(cd $REPO_DIR && git merge-base --is-ancestor $SHA origin/main) || { echo "$SHA is not on origin/main: the windows build from main only"; exit 1; }
S=${SHA:0:7}; WT=$NS/wt-windows-$S; H=$NS/windows/$S; B=$H/build
[ -e $H ] && { echo "$H exists: not overwriting"; exit 1; }
mkdir -p $H/bins $H/vfmax
# 1. the clean checkout
[ -e $WT ] && { echo "$WT exists: stopping"; exit 1; }
(cd $REPO_DIR && git worktree add --detach $WT $SHA > /dev/null 2>&1) || { echo "worktree failed"; exit 1; }
(cd $WT && git submodule update --init external/fkl > $H/submodules.log 2>&1) || { echo "submodule init failed"; exit 1; }
FKL=$(cd $WT && git ls-tree HEAD external/fkl | awk '{print $3}')
[ "$FKL" = "$EXPECT_FKL" ] || { echo "external/fkl is $FKL, not $EXPECT_FKL: stopping"; exit 1; }
[ "$(cd $WT/external/fkl && git rev-parse HEAD)" = "$FKL" ] || { echo "external/fkl is not checked out at its gitlink"; exit 1; }
[ "$(cd $WT && git rev-parse HEAD)" = "$SHA" ] || { echo "the worktree is not at $SHA"; exit 1; }
(cd $WT && git cat-file -e HEAD:fkl-self/vfmax/vf_max_speedup.h 2> /dev/null) || { echo "the commit has no fkl-self/vfmax/vf_max_speedup.h"; exit 1; }
DIRTY=$( (cd $WT && git status --porcelain --ignore-submodules=none; cd external/fkl && git status --porcelain) | wc -l)
[ "$DIRTY" = 0 ] || { echo "the checkout is not clean ($DIRTY entries): stopping"; (cd $WT && git status --short | head); exit 1; }
{ echo "fkl-benchmarks $(cd $WT && git rev-parse HEAD); git status --porcelain: $(cd $WT && git status --porcelain | wc -l) lines"
  echo "external/fkl $(cd $WT/external/fkl && git rev-parse HEAD) dirty=$(cd $WT/external/fkl && git status --porcelain | wc -l)"; } > $H/source-state.txt
# 2. the build
OPTS=(-G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=$ROCM_PATH/bin/amdclang++ -DCMAKE_HIP_COMPILER=$ROCM_PATH/bin/amdclang++
      -DCMAKE_HIP_ARCHITECTURES=gfx1200 -DFKLB_ENABLE_CUDA=OFF -DFKLB_BUILD_OPENCV_CUDA=OFF -DFKLB_BUILD_NPP=OFF -DFKLB_BUILD_OPENCV_CPU=OFF
      -DFKLB_BUILD_HANDWRITTEN=OFF -DFKLB_BUILD_RPP=OFF)
cmake -S $WT -B $B "${OPTS[@]}" > $H/configure.log 2>&1 || { echo "configure failed (see $H/configure.log)"; exit 1; }
( ulimit -v 30000000; nice -n 10 ninja -C $B -j2 vf_max_speedup_hip > $H/build.log 2>&1 ) || { echo "build failed (see $H/build.log)"; exit 1; }
echo "build: $(grep -c 'warning:' $H/build.log) warnings"
KEYS="^(CMAKE_BUILD_TYPE|CMAKE_CXX_COMPILER|CMAKE_HIP_COMPILER|CMAKE_HIP_ARCHITECTURES|CMAKE_CXX_FLAGS|CMAKE_HIP_FLAGS|FKLB_[A-Z_]+)[:=]"
{ echo "fkl-benchmarks $SHA, external/fkl $FKL; cmake ${OPTS[*]}"
  echo "compiler: $($ROCM_PATH/bin/amdclang++ --version | head -1)"
  grep -E "$KEYS" $B/CMakeCache.txt
  echo "--- the compile and link commands (launcher and one point):"
  ninja -C $B -t commands bin/vf_max_speedup_hip | grep -E "launcher.hip|vfmax_point_15002|-o bin/vf_max_speedup_hip" | head -3; } > $H/build-options.txt 2>&1
# 3. the build info in the binary
t=vf_max_speedup_hip
strings $B/bin/$t | grep -q -x "$SHA" || { echo "$t does not carry $SHA"; exit 1; }
strings $B/bin/$t | grep -q -x "$FKL" || { echo "$t does not carry FKL $FKL"; exit 1; }
strings $B/bin/$t | grep -q -E '^[0-9a-f]{40}-dirty$' && { echo "$t carries a -dirty commit"; exit 1; }
cp $B/bin/$t $H/bins/$t
# 4. the package
cp $NS/vfmax/window/window.sh $H/vfmax/window.sh
SB=$(sha256sum $H/bins/$t | cut -d' ' -f1)
(cd $H && sha256sum bins/$t vfmax/window.sh > manifest.sha256)
cat > $H/launch.sh <<EOF
#!/usr/bin/env bash
# launch.sh [GUARD_ONLY=1]: the official RX 9060 VF-MAX window, fkl-benchmarks main $SHA with FKL $FKL, as ONE call, only on Oscar's
# order through the coordinator and with no Runner.Worker running: vfmax/window.sh -> vfmax/window-run, run1 (fused first) and run2
# (VFMAX_UNFUSED_FIRST=1), VFMAX_TIME=1, all 11 points, about 26 min.
# GUARD_ONLY=1 runs the guards only: nothing is created and nothing runs on the GPU.
set -u
H=$H
unset ROCMINFO
env MANIFEST=\$H/manifest.sha256 BIN=\$H/bins/$t SHA=$SB FKL=$FKL REPO=$SHA IDLE_MAX=600 bash \$H/vfmax/window.sh \$H/vfmax/window-run; e=\$?
echo "# the VF-MAX window (vfmax/window.sh) exit \$e"; exit \$e
EOF
chmod +x $H/launch.sh
# 5. the guards
env GUARD_ONLY=1 bash $H/launch.sh > $H/guard-only.txt 2>&1; G=$?
{ echo "fkl-benchmarks $SHA (on origin/main), FKL $FKL"
  (cd $H && sha256sum launch.sh manifest.sha256 bins/$t vfmax/window.sh build-options.txt); } > $H/package.txt
echo "package $H: guards exit $G"; cat $H/guard-only.txt; cat $H/package.txt
