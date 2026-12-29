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

# The ten timed starts of e16_attention_rocm_hip, one after the other: for each E16_ROTATE of 0 to 4 one for the whole call and one for the GPU time, each in a folder of its own (<output>/call_0, <output>/gpu_0, ...).
# 5 starts x 20 blocks = the 100 repetitions of a result. Nothing else may use the GPU, and nothing heavy the CPU.
#   E16_INPUT_DIR=... E16_FP8_INPUT_DIR=... E16_KERNEL_DIR=... E16_PLAN_CHOICES=... LD_LIBRARY_PATH=... run_starts.sh <build folder> <output folder, new>
# It stops at the first start that fails. The other variables of the program (E16_DIMS, E16_SEQS, E16_VARIANTS, ...) go through, for a rehearsal.
set -euo pipefail
: "${E16_INPUT_DIR:?}" "${E16_FP8_INPUT_DIR:?}" "${E16_KERNEL_DIR:?}" "${E16_PLAN_CHOICES:?}"
E16_INPUT_DIR=$(realpath "$E16_INPUT_DIR") E16_FP8_INPUT_DIR=$(realpath "$E16_FP8_INPUT_DIR") E16_KERNEL_DIR=$(realpath "$E16_KERNEL_DIR") E16_PLAN_CHOICES=$(realpath "$E16_PLAN_CHOICES")
export E16_INPUT_DIR E16_FP8_INPUT_DIR E16_KERNEL_DIR E16_PLAN_CHOICES
BIN=$(realpath "$1")/bin; mkdir "$2"; OUT=$(realpath "$2")
for rotate in 0 1 2 3 4; do
    for kind in call gpu; do
        mkdir "$OUT/${kind}_$rotate"; cd "$OUT/${kind}_$rotate"
        library=; [ "$kind" = call ] || library=$BIN/libe16_gpu_time_rocm.so
        echo "$(date -u +%FT%TZ) ${kind}_$rotate"
        E16_ROTATE=$rotate E16_GPU_TIME=$library "$BIN/e16_attention_rocm_hip" > out.txt 2> err.txt || { echo "${kind}_$rotate failed:"; tail -n 5 err.txt; exit 1; }
    done
done
echo "$(date -u +%FT%TZ) finished"
