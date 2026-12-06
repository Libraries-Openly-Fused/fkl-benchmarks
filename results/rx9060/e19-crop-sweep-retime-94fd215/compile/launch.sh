#!/usr/bin/env bash
# launch.sh [GUARD_ONLY=1]: the RX 9060 E19 crop sweep re-time window, fkl-benchmarks main 8baf54a0434a46b19ac2b07c87a68d57153348ec with FKL 94fd215ea83d1c598b0b0a05d1c68db3f27aa55a, as ONE detached call, only
# after the coordinator's GRANTED and with no Runner.Worker running. The order; the second step runs only if the first ended with exit 0:
#   1. the E19 crop sweep re-time (e19/window.sh -> e19/window-run): warmup, 3 quiet sweeps, 1 rocprofv3 sweep, 80 runs (about 20 min);
#   2. the E19 dump check (e19/window-dumps.sh -> e19/dump-check-run, dumps in e19/dumps): 16 check runs (about 1 min).
# GUARD_ONLY=1 runs the guards of the two steps only: nothing is created and nothing runs on the GPU.
set -u
H=/home/cudeiro/rocm-fkl-benchmarks/tmp/windows/8baf54a
unset ROCMINFO ROCPROF
C=(MANIFEST=$H/manifest.sha256 FKL=94fd215ea83d1c598b0b0a05d1c68db3f27aa55a REPO=8baf54a0434a46b19ac2b07c87a68d57153348ec IDLE_MAX=600)
env "${C[@]}" BIN=$H/bins/e19_crop_sweep_hip SHA=3d88bd2e0ad2fa8dbb6fbbacde0db8eada04854e6a536014dc03bb360cb2496f bash $H/e19/window.sh $H/e19/window-run; e=$?
echo "# step 1, the E19 re-time (e19/window.sh) exit $e"; [ $e = 0 ] || { echo "# step 2 does not run"; exit $e; }
env "${C[@]}" BIN=$H/bins/e19_crop_sweep_hip SHA=3d88bd2e0ad2fa8dbb6fbbacde0db8eada04854e6a536014dc03bb360cb2496f bash $H/e19/window-dumps.sh $H/e19/dump-check-run $H/e19/dumps; e=$?
echo "# step 2, the E19 dump check (e19/window-dumps.sh) exit $e"; exit $e
