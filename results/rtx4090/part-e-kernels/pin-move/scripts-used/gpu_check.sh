#!/bin/bash
# #125 (head 4968617e), the GPU TEST slot of the coordinator's GO (2026-12-22): do the ported programs launch the right kernels? NOTHING IS TIMED.
# The committed-head binaries of pin449/build2 (sha256 in run2/binaries.sha256), on the RTX 4090 (nvidia-smi index 1), cores 0-3,16-19:
#   1. e16_attention_cu, all 152 rows of the record (7 tensor-core variants at the 20 configurations, simt_raw at 12), E16_ROTATE=0 as the record's run1.
#      The profile mode (one call) records no kernel facts, so this is the normal mode with the smallest timing part: E16_ITERS=1, E16_BLOCK_MS=0,
#      E16_WARMUP=0, E16_WARMUP_MS=0. Per row: one call for the errors, one call captured into a graph (its kernels are read, it does not run), and 3
#      more calls (simt_raw 7). The times in the CSV mean nothing and are not used.
#   2. e20_reductions_cu, E20_ONLY=fkl E20_CROPS=10,150 E20_NO_TIMING=1: the program's checks only (one call per N on each of its two frames).
# Then gpu_check_compare.py against the records e16-retime-ad1dbbb and e20-reductions. Guards: the lock; the binaries' sha256; no E16_/E20_ variable;
# the 10 input files' sha256 before and after; quiet machine; no other program on the RTX 4090; a new output folder. Stops at the first failure.
set -u
T=/home/oscar/tfkl-bench; S=$T/scratch/part-e/pin449; B=$S/build2/bin; OUT=$S/gpu-check; W=$T/worktrees/fkl-benchmarks-pin-449b
INPUTS=$T/e16-work/inputs; NVSMI=/usr/bin/nvidia-smi; CORES=0-3,16-19
stop() { echo "$*: not starting"; exit 1; }
[ "$(readlink -f "$0")" = "$S/gpu_check.sh" ] || stop "this script is not $S/gpu_check.sh"
source $T/toolchains/env-cuda13.4.sh > /dev/null || stop "env-cuda13.4.sh"
exec 9> $T/scratch/gpu-window.lock
flock -n 9 || stop "another GPU window or mock test holds the lock"
[ -e $OUT ] && stop "$OUT exists (nothing is overwritten)"
( cd $B && sha256sum -c --quiet $S/run2/binaries.sha256 ) || stop "a binary is not the checked one"
[ -z "$(compgen -e | grep -E '^(E16_|E20_)')" ] || stop "an E16_ or E20_ variable is set"
SHAF=$(find $W/results/rtx4090/cleanup-window-d -name inputs-sha256.txt | head -1); [ -f "$SHAF" ] || stop "no inputs-sha256.txt"
inputs() { ( cd $INPUTS && for f in e16_input_*.bin; do sha256sum $f; done ) | awk '{print $1, $2}'; }
want() { sed 's#/.*/##' $SHAF | awk '{gsub(".*/", "", $2); print $1, $2}' | LC_ALL=C sort -k2; }
[ "$(inputs | LC_ALL=C sort -k2)" = "$(want)" ] && [ "$(want | wc -l)" = 10 ] || stop "the 10 input files are not window D's"
source $W/scripts/quiet_check.sh || stop "quiet_check.sh"
busy=$(busy_processes); [ -z "$busy" ] || { echo "$busy" | cut -c1-200; stop "a build, a measurement or a compile job is running"; }
gpu=$($NVSMI -i 1 --query-compute-apps=pid,process_name --format=csv,noheader | grep -v -E ', /usr/'); [ -z "$gpu" ] || { echo "$gpu"; stop "a program uses the RTX 4090"; }
[ -n "${GUARD_ONLY:-}" ] && { echo "guard ok at $(date +%H:%M:%S)"; exit 0; }
mkdir -p $OUT/e16 $OUT/e20
exec > >(tee -a $OUT/console.txt 9>&-) 2>&1
cp "$0" $S/gpu_check_compare.py $OUT/
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 TMPDIR=$S/tmp
echo "# $(date -Iseconds) #125 GPU check starts (nothing timed); script sha256 $(sha256sum < "$0" | cut -c1-64); load $(cut -d' ' -f1-3 /proc/loadavg)"
step() {
  local dir=$1; shift; local t0=$(date +%s)
  ( cd $OUT/$dir && printf '%s\n' "$*" > command.txt && taskset -c $CORES "$@" ) > $OUT/$dir/stdout.txt 2>&1 9>&-; local rc=$?
  echo "# $(date -Iseconds) $dir: exit $rc after $(( $(date +%s) - t0 )) s"
  [ $rc = 0 ] || { tail -5 $OUT/$dir/stdout.txt; echo "# STOPPED at $dir"; exit 1; }
}
step e16 env E16_ROTATE=0 E16_INPUT_DIR=$INPUTS E16_ITERS=1 E16_BLOCK_MS=0 E16_WARMUP=0 E16_WARMUP_MS=0 $B/e16_attention_cu
step e20 env E20_ONLY=fkl E20_CROPS=10,150 E20_NO_TIMING=1 $B/e20_reductions_cu
[ "$(inputs | LC_ALL=C sort -k2)" = "$(want)" ] || { echo "# STOPPED: an input file changed"; exit 1; }
$NVSMI -i 1 --query-gpu=name,driver_version,pstate,memory.used --format=csv | tail -1
echo "# $(date -Iseconds) #125 GPU check: the runs end"
exec 9>&-
python3 -I -B $S/gpu_check_compare.py $W/results/rtx4090 $OUT; rc=$?
echo "# $(date -Iseconds) comparison exit $rc"
exit $rc
