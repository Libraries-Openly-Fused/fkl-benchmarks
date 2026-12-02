#!/usr/bin/env bash
# launch.sh [GUARD_ONLY=1]: the RX 9060 E19 crop sweep re-time window, fkl-benchmarks main 481a13356fbabd9d721af4899793168637fab60e with FKL aa5a5384d86e78512ebfedec9a2e02ed0517cc68, as ONE detached call, only
# after the coordinator's GRANTED and with no Runner.Worker running. The order; the second step runs only if the first ended with exit 0:
#   1. the E19 crop sweep re-time (e19/window.sh -> e19/window-run): warmup, 3 quiet sweeps, 1 rocprofv3 sweep, 80 runs (about 20 min);
#   2. the E19 dump check (e19/window-dumps.sh -> e19/dump-check-run, dumps in e19/dumps): 16 check runs (about 1 min).
# GUARD_ONLY=1 runs the guards of the two steps only: nothing is created and nothing runs on the GPU.
set -u
H=/home/cudeiro/rocm-fkl-benchmarks/tmp/windows/481a133
unset ROCMINFO ROCPROF
C=(MANIFEST=$H/manifest.sha256 FKL=aa5a5384d86e78512ebfedec9a2e02ed0517cc68 REPO=481a13356fbabd9d721af4899793168637fab60e IDLE_MAX=600)
env "${C[@]}" BIN=$H/bins/e19_crop_sweep_hip SHA=5a3be9ca58c4cbdfb414b4f4d7e65bd9f7fce06009a898fc9aba7877f06e4dc4 bash $H/e19/window.sh $H/e19/window-run; e=$?
echo "# step 1, the E19 re-time (e19/window.sh) exit $e"; [ $e = 0 ] || { echo "# step 2 does not run"; exit $e; }
env "${C[@]}" BIN=$H/bins/e19_crop_sweep_hip SHA=5a3be9ca58c4cbdfb414b4f4d7e65bd9f7fce06009a898fc9aba7877f06e4dc4 bash $H/e19/window-dumps.sh $H/e19/dump-check-run $H/e19/dumps; e=$?
echo "# step 2, the E19 dump check (e19/window-dumps.sh) exit $e"; exit $e
