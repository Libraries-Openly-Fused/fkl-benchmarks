#!/bin/bash
# Copyright 2026 Oscar Amoros Huguet
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# The library with CK's forward flash attention kernels for gfx1200 and its dispatch function fmha_fwd: CK's own generator writes a source file per kernel (example/ck_tile/01_fmha/generate.py; here the ones
# for batch mode, head dimensions 64 and 128, without bias, dropout and logits cap), and every file is compiled with CK's own options (ck_options.txt: those of its CMakeLists.txt for this target).
#   build_ck.sh <CK's source tree> <output folder> [jobs, default 6: about 1 GB of memory for each]
#   git clone https://github.com/ROCm/composable_kernel.git && cd composable_kernel && git checkout f8d3f0da
set -euo pipefail
CK=$(realpath "$1"); mkdir -p "$2/src" "$2/obj"; OUT=$(realpath "$2"); HERE=$(dirname "$(realpath "$0")")
export CK OUT OPTIONS="-x hip --offload-arch=gfx1200 -O3 -DNDEBUG -std=c++20 -fPIC -w $(tr '\n' ' ' < "$HERE/ck_options.txt")" CXX=${CXX:-/opt/rocm/bin/amdclang++}
python3 "$CK/example/ck_tile/01_fmha/generate.py" --targets gfx1200 -d fwd -r 0 --optdim 64,128 -f 'fmha_fwd_d*_batch_*_qr*_nlogits_nbias_*mask_*lse_ndropout_nskip_*nsink*' -o "$OUT/src"
compile() { local o="$OUT/obj/$(basename "$1" .cpp).o"; [ "$o" -nt "$1" ] || { nice "$CXX" $OPTIONS -I"$CK/include" -I"$CK/example/ck_tile/01_fmha" -I"$OUT/src" -c "$1" -o "$o.part" && mv "$o.part" "$o"; }; }
export -f compile
find "$OUT/src" -name '*.cpp' -print0 | xargs -0 -P "${3:-6}" -n 1 bash -c 'compile "$1"' _
rm -f "$OUT/libck_fmha.a"; ar rcs "$OUT/libck_fmha.a" "$OUT"/obj/*.o
echo "$(ls "$OUT"/obj/*.o | wc -l) files in $OUT/libck_fmha.a"
