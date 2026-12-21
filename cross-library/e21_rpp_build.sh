#!/usr/bin/env bash
# Copyright 2026 Oscar Amoros Huguet
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# e21_rpp_build.sh <commit> <checkout> <build dir>: the build of E21's AMD program (rpp/e21_rpp.h, target e21_rpp_hip) for its window
# (cross-library/e21_rpp_window.sh). Compile only, no GPU.
#   <checkout>   a new detached worktree of this repository at <commit> (made here; it must not exist), with external/fkl checked out
#   <build dir>  new; gets the build, and in <build dir>/record: the options, the configure and build logs, the compile and link commands,
#                the code object's kernel resource usage (registers, LDS, scratch: the AMDGPU metadata of the gfx1200 code object, unbundled from
#                the binary's .hip_fatbin section), the commits of the source and binaries.sha256 (the manifest the window checks)
# The options are those of the RX 9060 records of E19 and E20 (results/rx9060/e20-reductions/compile/build-options.txt) with FKLB_BUILD_RPP=ON.
set -euo pipefail
COMMIT=${1:?usage: e21_rpp_build.sh <commit> <checkout> <build dir>}
CHECKOUT=${2:?}; BUILD=${3:?}
ROCM=/opt/rocm/core-10.1
[ -e "$CHECKOUT" ] && { echo "$CHECKOUT exists: not building"; exit 1; }
[ -e "$BUILD" ] && { echo "$BUILD exists: not building"; exit 1; }
REPO=$(git rev-parse --show-toplevel)
cd "$REPO" && git worktree add --detach "$CHECKOUT" "$COMMIT"
cd "$CHECKOUT" && git submodule update --init external/fkl > /dev/null
mkdir -p "$BUILD/record"
R="$BUILD/record"
{
  echo "fkl-benchmarks $(git rev-parse HEAD), external/fkl $(cd external/fkl && git rev-parse HEAD)"
  echo "status (must be empty): $(git status --porcelain | tr '\n' ' ')"
  $ROCM/bin/amdclang++ --version | head -1
} > "$R/source-state.txt"
OPTIONS=(-G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=$ROCM/bin/amdclang++ -DCMAKE_HIP_COMPILER=$ROCM/bin/amdclang++
         -DCMAKE_HIP_ARCHITECTURES=gfx1200 -DFKLB_ENABLE_CUDA=OFF -DFKLB_BUILD_OPENCV_CUDA=OFF -DFKLB_BUILD_NPP=OFF -DFKLB_BUILD_OPENCV_CPU=OFF
         -DFKLB_BUILD_HANDWRITTEN=OFF -DFKLB_BUILD_RPP=ON -DCMAKE_EXPORT_COMPILE_COMMANDS=ON)
echo "cmake ${OPTIONS[*]}" > "$R/options.txt"
ulimit -v 24000000
cmake -S "$CHECKOUT" -B "$BUILD" "${OPTIONS[@]}" > "$R/configure.log" 2>&1
( time nice cmake --build "$BUILD" --target e21_rpp_hip -j 2 ) > "$R/build.log" 2>&1
grep -E '^(CMAKE_BUILD_TYPE|CMAKE_.*COMPILER|CMAKE_HIP_ARCHITECTURES|CMAKE_.*FLAGS|FKLB_[A-Z_]+|rpp_DIR)[:=]' "$BUILD/CMakeCache.txt" > "$R/cmake-cache-options.txt"
python3 -I -c "import json, sys; [print(e['command']) for e in json.load(open(sys.argv[1])) if 'e21_rpp' in e['file'] or 'e21_rpp_hip' in e.get('output', '')]" \
    "$BUILD/compile_commands.json" > "$R/compile-commands.txt"
grep -h 'e21_rpp_hip' "$BUILD/build.ninja" | grep -E '^build bin/e21_rpp_hip' > "$R/link-rule.txt" || true
BIN="$BUILD/bin/e21_rpp_hip"
# the code object of gfx1200 and its kernels' resource usage (AMDGPU metadata: .vgpr_count, .sgpr_count, .group_segment_fixed_size = LDS,
# .private_segment_fixed_size = scratch per work-item, .max_flat_workgroup_size)
mkdir -p "$R/code-object"
$ROCM/llvm/bin/llvm-objcopy --dump-section .hip_fatbin="$R/code-object/fatbin.bin" "$BIN" /dev/null
$ROCM/llvm/bin/clang-offload-bundler --list --type=o --input="$R/code-object/fatbin.bin" > "$R/code-object/bundles.txt"
$ROCM/llvm/bin/clang-offload-bundler --unbundle --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx1200 --input="$R/code-object/fatbin.bin" \
    --output="$R/code-object/e21_rpp_hip-gfx1200.co"
rm "$R/code-object/fatbin.bin"
$ROCM/llvm/bin/llvm-readelf --notes "$R/code-object/e21_rpp_hip-gfx1200.co" > "$R/code-object/e21_rpp_hip-gfx1200.notes.txt"
( cd "$BUILD/bin" && sha256sum e21_rpp_hip ) > "$R/binaries.sha256"
cat "$R/source-state.txt" "$R/binaries.sha256"
