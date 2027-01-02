cd /home/cudeiro/rocm-fkl-benchmarks/tmp/attn-rx9060/ckpipe; ulimit -v 20000000
base=$(ls ../build/attention-rocm/ck_tiles/bf16_d64_c0_m128_n64_k16_*.hip | command head -n 1)
for p in qr:BlockFmhaPipelineQRKSVS:false:true async:BlockFmhaPipelineQRKSVSAsync:false:true trload:BlockFmhaPipelineQRKSVSAsyncTrload:true:false whole:BlockFmhaPipelineQRKSVSWholeKPrefetch:false:true; do
  IFS=: read n P TR PAD <<< "$p"
  sed -e "s/sequence<128, 64, 16, 64, [0-9]*, 64>/sequence<128, 64, 32, 64, 32, 64>/" -e "s/BlockFmhaPipelineQRKSVS<Problem>/$P<Problem>/" -e "s/SimplifiedGenericAttentionMask<false>, false, Traits/SimplifiedGenericAttentionMask<false>, $TR, Traits/" -e "s/TileFmhaTraits<[a-z]*, [a-z]*,/TileFmhaTraits<$PAD, $PAD,/" $base > $n.hip
  c=$(sed -e "s#-c [^ ]*\.hip#-c $PWD/$n.hip#" -e "s# -o [^ ]*# -o $PWD/$n.o#" -e "s# -MD##; s# -MT [^ ]*##; s# -MF [^ ]*##" cmd.txt)
  (cd ../build && nice bash -c "$c") > $n.log 2>&1; echo "$n exit $?"; command grep -m 5 "error" $n.log | sed 's#/home[^ ]*/ck22/##' | cut -c1-330
done
