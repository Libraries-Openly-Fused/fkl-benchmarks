#!/usr/bin/env bash
# fma_table.sh DC_DIR: the v_fma/v_fmac count and the registers of each fused kernel of the package binary, from the per-bundle
# disassembly dN.s and the metadata rN.txt (llvm-objdump --disassemble and the .amdhsa.kernels note of each code object, bundle N
# of the binary's offload bundles; bundle 0 holds the unfused kernels). Writes the CSV to stdout.
D=$1
echo "bundle,num_ops,v_fma_f32_count,expected_num_ops_over_2,sgpr_count,vgpr_count,kernel"
pts=(2 102 502 1002 2002 3002 5002 7002 9002 12002 15002)
for i in $(seq 1 11); do
  n=${pts[$((i-1))]}
  c=$(grep -c -E "^\s*v_fma(c)?_f32" $D/d$i.s)
  s=$(grep -o 'sgpr_count: [0-9]*' $D/r$i.txt | head -1 | cut -d' ' -f2)
  v=$(grep -o 'vgpr_count: [0-9]*' $D/r$i.txt | head -1 | cut -d' ' -f2)
  k=$(grep -o '\.name: [^ ]*' $D/r$i.txt | head -1 | cut -d' ' -f2)
  echo "$i,$n,$c,$((n/2)),$s,$v,$k"
done
