#!/usr/bin/env bash
# launch.sh [GUARD_ONLY=1]: the RX 9060 GPU windows after the pin move, fkl-benchmarks main 61f89782034fb7ebaca5ebca5dbdd8d19ad76b70 with FKL 9139ee0cab55e67fd80c8eff8f50507f1fd5a0a3, back to back, as ONE
# detached call, only after the coordinator's GRANTED and with no Runner.Worker running. The order; a step runs only if the one before it
# ended with exit 0:
#   1. E20 (e20/window.sh -> e20/window-run): unused, 3 quiet runs, 1 rocprofv3 run (about 5-6 min: a run is about 41 s with the 500 ms warm-up at every N, 69bbdc8);
#   2. the E19 crop sweep re-time (e19/window.sh -> e19/window-run): warmup, 3 quiet sweeps, 1 rocprofv3 sweep, 80 runs (about 20 min);
#   3. the E19 dump check (e19/window-dumps.sh -> e19/dump-check-run, dumps in e19/dumps): 16 check runs (about 1 min).
# GUARD_ONLY=1 runs the guards of the three steps only: nothing is created and nothing runs on the GPU.
set -u
H=/home/cudeiro/rocm-fkl-benchmarks/tmp/windows/61f8978
unset ROCMINFO ROCPROF
C=(MANIFEST=$H/manifest.sha256 FKL=9139ee0cab55e67fd80c8eff8f50507f1fd5a0a3 REPO=61f89782034fb7ebaca5ebca5dbdd8d19ad76b70 IDLE_MAX=600)
env "${C[@]}" BIN=$H/bins/e20_reductions_hip SHA=6e7e9c9ebc389d238f6a8e53b05249cc9d71068b848f63c2168fd135d9ab6583 bash $H/e20/window.sh $H/e20/window-run; e=$?
echo "# step 1, E20 (e20/window.sh) exit $e"; [ $e = 0 ] || { echo "# steps 2 and 3 do not run"; exit $e; }
env "${C[@]}" BIN=$H/bins/e19_crop_sweep_hip SHA=2605c833f803b3a70acf2ef642cceb2d58c26f106f5bde40635c7318ca43480b bash $H/e19/window.sh $H/e19/window-run; e=$?
echo "# step 2, the E19 re-time (e19/window.sh) exit $e"; [ $e = 0 ] || { echo "# step 3 does not run"; exit $e; }
env "${C[@]}" BIN=$H/bins/e19_crop_sweep_hip SHA=2605c833f803b3a70acf2ef642cceb2d58c26f106f5bde40635c7318ca43480b bash $H/e19/window-dumps.sh $H/e19/dump-check-run $H/e19/dumps; e=$?
echo "# step 3, the E19 dump check (e19/window-dumps.sh) exit $e"; exit $e
