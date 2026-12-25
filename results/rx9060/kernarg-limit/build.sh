#!/usr/bin/env bash
# build.sh <bytes>...: compile src/kernarg.hip once per size (strict C++17, gfx1200), log the compiler output, and read the kernarg size of the
# kernel from the code object embedded in the executable. Nothing is run here.
set -u
K=/home/cudeiro/rocm-fkl-benchmarks/tmp/kernarg-limit; R=/opt/rocm/core-10.1; L=$R/lib/llvm/bin
export TMPDIR=/home/cudeiro/rocm-fkl-benchmarks/tmp/sys
mkdir -p $K/bin $K/co $K/log
for n in "$@"; do
  exe=$K/bin/kernarg_$n; log=$K/log/compile_$n.txt
  ( ulimit -v 16000000; /usr/bin/time -f '%e s, max RSS %M KB' $R/bin/amdclang++ -x hip --offload-arch=gfx1200 -O3 -std=c++17 \
      -Werror=c++20-extensions -pedantic-errors -DN_BYTES=$n $K/src/kernarg.hip -o $exe -L$R/lib -lamdhip64 -Wl,-rpath,$R/lib ) > $log 2>&1
  rc=$?
  echo "N_BYTES=$n compile exit $rc ($(tail -n 1 $log))"
  if [ $rc -ne 0 ]; then grep -E 'error|fatal' $log | head -n 5 | sed 's/^/    /'; continue; fi
  rm -f $K/co/fb_$n.bin $K/co/co_$n.o
  $L/llvm-objcopy --dump-section .hip_fatbin=$K/co/fb_$n.bin $exe /dev/null
  $L/clang-offload-bundler --unbundle --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx1200 --input=$K/co/fb_$n.bin --output=$K/co/co_$n.o 2>&1 | head -n 3
  $L/llvm-readelf --notes $K/co/co_$n.o > $K/co/notes_$n.txt 2>&1
  echo "    code object: $(grep -E '\.kernarg_segment_size|\.kernarg_segment_align' $K/co/notes_$n.txt | tr -s ' ' | tr '\n' ' ')"
  echo "    args: $(grep -E '\.size:|\.offset:' $K/co/notes_$n.txt | tr -s ' ' | tr '\n' ' ' | cut -c1-200)"
done
