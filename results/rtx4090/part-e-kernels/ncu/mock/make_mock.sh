#!/bin/bash
# make_mock.sh <test name>: a mock copy of run_all.sh and ncu_one.sh in mock/out/<test>/ with the stubs' paths (every replacement checked),
# stub binaries carrying the real commit strings, mock inputs, and a manifest whose sha256 the copy of run_all.sh holds.
set -eu
T=/home/oscar/tfkl-bench; S=$T/scratch/part-e/ncu; M=$S/mock; D=$M/out/$1
[ -e $D ] && { echo "$D exists"; exit 1; }
mkdir -p $D/bin $D/inputs
MAIN=803d42ccef70d081dbe82ec5eec9cafc97ffc5f1; FKL=ad1dbbb481e5964d91ae60105d815eaeec0a3db3; LMAIN=d4e5f624edbf3a1caa9ffd3a59002dbe54d67e16
for b in e16_attention_cu e19_crop_sweep_cu e20_reductions_cu; do printf '#!/bin/bash\nexit 99\n: <<X\n%s\n%s\nX\n' $MAIN $FKL > $D/bin/$b; done
for b in e16_cudnn_cu e16_cutlass_cu; do printf '#!/bin/bash\nexit 99\n: <<X\n%s\n%s\nX\n' $LMAIN $FKL > $D/bin/$b; done
chmod +x $D/bin/*
echo a > $D/inputs/e16_input_a.bin; echo b > $D/inputs/e16_input_b.bin
( cd $D/inputs && sha256sum e16_input_a.bin e16_input_b.bin ) > $D/inputs-sha256.txt
sub() {  # sub <file> <old> <new>: replaces the one occurrence of <old>
  python3 -I -c 'import sys; p, a, b = sys.argv[1:]; s = open(p).read(); assert s.count(a) == 1, (p, a); open(p, "w").write(s.replace(a, b))' "$@"
}
cp $S/ncu_one.sh $D/ncu_one.sh; cp $S/run_all.sh $D/run_all.sh
sub $D/ncu_one.sh 'NCU=$TK/bin/ncu; NVSMI=/usr/bin/nvidia-smi; GPU=1' "NCU=$M/bin/ncu; NVSMI=$M/bin/nvidia-smi; GPU="
sub $D/ncu_one.sh 'PB=$T/scratch/part-e/compile/progs-build/bin; LB=$T/scratch/e16-compose/official/build/bin' "PB=$D/bin; LB=$D/bin"
sub $D/ncu_one.sh 'INPUTS=$T/e16-work/inputs' "INPUTS=$D/inputs"
sub $D/ncu_one.sh 'timeout 900 taskset -c 0-3,16-19 "${NCU_CMD[@]}" $BIN > $O/command.txt' 'timeout 900 taskset -c 8-15,24-31 "${NCU_CMD[@]}" $BIN > $O/command.txt'
sub $D/ncu_one.sh 'exec env -i "${envs[@]}" timeout 900 taskset -c 0-3,16-19' 'exec env -i "${envs[@]}" timeout 900 taskset -c 8-15,24-31'
sub $D/run_all.sh 'S=$T/scratch/part-e/ncu; O=$S/profiles' "MOCK_COPY=1; S=$D; O=\$S/profiles"
sub $D/run_all.sh 'PB=$T/scratch/part-e/compile/progs-build/bin; LB=$T/scratch/e16-compose/official/build/bin' "PB=$D/bin; LB=$D/bin"
sub $D/run_all.sh 'INPUTS=$T/e16-work/inputs; INPUTS_SHA=$W/results/rtx4090/cleanup-window-d/inputs-sha256.txt' "INPUTS=$D/inputs; INPUTS_SHA=$D/inputs-sha256.txt"
sub $D/run_all.sh 'INPUTS_SHA_SHA256=5158c8f812d79eaeb2110832e0d3698a9181b2e1641cf55caee4fae0d012d8de' "INPUTS_SHA_SHA256=$(sha256sum $D/inputs-sha256.txt | cut -c1-64)"
sub $D/run_all.sh 'NVSMI=/usr/bin/nvidia-smi' "NVSMI=$M/bin/nvidia-smi"
( cd / && sha256sum $D/bin/e16_attention_cu $D/bin/e19_crop_sweep_cu $D/bin/e20_reductions_cu $D/bin/e16_cudnn_cu $D/bin/e16_cutlass_cu $D/ncu_one.sh ) > $D/window-files.sha256
sub $D/run_all.sh "MANIFEST_SHA256=$(sed -n 's/^MANIFEST=.*; MANIFEST_SHA256=\([0-9a-f]\{64\}\)$/\1/p' $S/run_all.sh)" "MANIFEST_SHA256=$(sha256sum $D/window-files.sha256 | cut -c1-64)"
chmod +x $D/run_all.sh $D/ncu_one.sh
echo "$D ready"
