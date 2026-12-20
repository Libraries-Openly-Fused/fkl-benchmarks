#!/usr/bin/env bash
# launch.sh [GUARD_ONLY=1]: the official RX 9060 VF-MAX window, fkl-benchmarks main fac18b4a7932ad17dc713f4f6b3de1de3069a0de with FKL ad1dbbb481e5964d91ae60105d815eaeec0a3db3, as ONE call, only on Oscar's
# order through the coordinator and with no Runner.Worker running: vfmax/window.sh -> vfmax/window-run, run1 (fused first) and run2
# (VFMAX_UNFUSED_FIRST=1), VFMAX_TIME=1, all 11 points, about 26 min.
# GUARD_ONLY=1 runs the guards only: nothing is created and nothing runs on the GPU.
set -u
H=/home/cudeiro/rocm-fkl-benchmarks/tmp/windows/fac18b4
unset ROCMINFO
env MANIFEST=$H/manifest.sha256 BIN=$H/bins/vf_max_speedup_hip SHA=26c864957c864b37f040a5bc4e44d9fceb3ba5c178dafc622e4fbbc2fbc21425 FKL=ad1dbbb481e5964d91ae60105d815eaeec0a3db3 REPO=fac18b4a7932ad17dc713f4f6b3de1de3069a0de IDLE_MAX=600 bash $H/vfmax/window.sh $H/vfmax/window-run; e=$?
echo "# the VF-MAX window (vfmax/window.sh) exit $e"; exit $e
