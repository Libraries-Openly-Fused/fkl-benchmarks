# Thread block clusters: the step clusters of run.sh, which reads this file. It needs no other step of run.sh.
# Two questions. The first: do clusters make FKL's attention with K and V stored in FP8 faster on this GPU? Two blocks of a cluster can share the conversion of K and V, and a data-center GPU can load
# a tile once for all blocks of a cluster (multicast), which no attention kernel here does yet. The second: do they make ReduceDPP faster, in the reduction of the paper (E20)? There a block of a cluster can
# read the result of another one from its shared memory, without device memory. This part is independent of the first one.
#   build     the kernels, made from the library at the commit of clusters-library.env, and four programs, always new, in the record folder: under a minute. For sm_90 (the attention) and
#             sm_90a (the probes), without code for any other GPU. Every program is kept with its machine code and its compiler (code-*)
#   probes    clusters_multicast.cu: one load of a K and a V tile for 2, 4 and 8 blocks, against the same load by every block alone; every byte is compared before any time
#             clusters_probe.cu: which clusters form, how many blocks work at a time, what a cluster barrier costs, how fast data go from block to block
#   compare   clusters_compare.cu: the library, the version before it, seven cluster kernels, five limits with wrong output on purpose, and K and V in bf16. D 64 and 128, dense and causal,
#             S 512 to 8192. Every time is the mean of 100 repetitions: five starts for the whole call (compare/whole1 to whole5) and five for the GPU time (compare/gpu1 to gpu5), with 20 repetitions each.
#             The bits of every real row are compared with the library's before it is timed, and once more after its GPU time
#   reduce    clusters_reduce.cu: E20's fkl row (N = 1 to 150 crops) with clusters of 2, 4 and 8, with one cluster per crop, and with the same blocks without clusters. Every row is timed in turn with the plain
#             one: five starts with the whole call and five with the GPU time, 20 repetitions each. All rows are checked for all N before any time. The first start (reduce/check) times nothing: there
#             clusters_launches.cpp writes what the driver launched. This part takes the headers of E20 from the folder of the item rows of fetch.sh. The library with the GPU time, for compare and reduce, comes from there too
# At the end clusters_table.py writes clusters.csv, clusters_reduce.csv and clusters.md, and says whether the record is complete.
# Environment:
#   CLUSTERS="probes"   only these parts (default: probes compare reduce; "build" alone runs no program on the GPU)
#   PROBE_LIMIT=120, COMPARE_LIMIT=600, REDUCE_LIMIT=240   seconds after which one run of a probe, of a compare program or of clusters_reduce is stopped: more for a machine with a slow disk or CPU
#   HOSTCXX, GPU, TOKENS, ARCH, ROUNDS   as for the other steps. The inputs are the files of the step inputs: if they are not there, this step writes them
. $HERE/clusters-library.env
CLUSTERS=${CLUSTERS:-probes compare reduce}; CSRC=$W/fkl-clusters
for p in $CLUSTERS; do [[ " build probes compare reduce " == *" $p "* ]] || { echo "CLUSTERS: unknown part $p (build probes compare reduce)"; exit 1; }; done

cluster_program() {   # cluster_program <name> <architecture> <source> <definitions ...>
  local n=$1 a=$2 s=$3; shift 3
  env -i HOME=$HOME TMPDIR=$W/tmp LANG=C.UTF-8 PATH=$CUDA/bin:$(dirname $CXXP):/usr/bin:/bin nvcc -ccbin $CXXP -O3 -DNDEBUG -std=c++17 -gencode arch=compute_$a,code=sm_$a \
    --threads 0 -rdc=false -split-compile=0 -ftemplate-depth=1000 -lineinfo -I$PBLD/src -I$PBLD/info -I$SRC -I$CSRC/include "$@" $PBLD/src/$s -ldl -o $PBLD/bin/$n > $OUT/build-$n.log 2>&1
}
gpu_time_build() {   # for compare and reduce: the library with the GPU time, and what the headers of fkl-benchmarks want to know for the first lines of the CSV files
  local l=$PBLD/lib/libe16_gpu_time.so C=$(ls $CUDA/lib64/libcupti.so.13 $CUDA/extras/CUPTI/lib64/libcupti.so.13 2> /dev/null | head -1)
  [ -e $SRC/common/gpu_time.cpp ] || { say "  ${SRC##*/} is not there. The parts compare and reduce need the item rows: ONLY=rows bash $HERE/fetch.sh $W"; return 1; }
  mkdir -p $PBLD/info $PBLD/lib && cp $SRC/common/gpu_time.cpp $PBLD/info/ || return 1
  { echo "// written by clusters.sh for the headers of fkl-benchmarks"
    printf '#define FKLB_%s "%s"\n' COMMIT_REPO $(git -C $SRC rev-parse HEAD) COMMIT_FKL $CLUSTERS_FKL COMMIT_CVGS "not used" COMMIT_FASTNPP "not used" NVCC_VERSION "$($CUDA/bin/nvcc --version | grep -oE 'V[0-9.]+')" NVCC_PATH $CUDA/bin/nvcc \
      CUDA_ARCH $PLAIN HIP_VERSION "not used" HIP_PATH "not used" HIP_ARCH "not used" CXX_COMPILER "$CXXID" BUILD_TYPE Release CPU_ARCH "the compiler's default" FMAD "the compiler's default" LINEINFO ON TEMPLATE_DEPTH 1000 OPENCV_VERSION "not used"
  } > $PBLD/info/fklb_build_info.h
  $CXXP -O2 -std=c++17 -shared -fPIC -I$CUDA/include -I$CUDA/extras/CUPTI/include $PBLD/info/gpu_time.cpp -o $l $C -Wl,-rpath,$(dirname "$C") > $OUT/build-libe16_gpu_time.log 2>&1
  if [ -e $l ]; then say "  built ${l##*/}, sha256 $(sha256sum < $l | cut -c1-16)"; else say "  NOT BUILT: ${l##*/}, so there are no GPU times: $(grep -m1 -E 'error|Error' $OUT/build-libe16_gpu_time.log | cut -c1-200)"; return 1; fi
}
cluster_build() {
  local t=$(date +%s) p k=() n bad=0
  mkdir -p $PBLD/bin $PBLD/src && cp $HERE/clusters* $PBLD/src/ || return 1
  $PY -I -B $HERE/clusters_bodies.py $CSRC $CLUSTERS_BEFORE $PBLD/src > $OUT/bodies.log 2>&1 || { say "  the kernels could not be made: $(tail -1 $OUT/bodies.log | cut -c1-200)"; return 1; }
  cluster_program clusters_probe $ARCH clusters_probe.cu & k+=($!)
  cluster_program clusters_multicast $ARCH clusters_multicast.cu & k+=($!)
  for n in 64 128; do cluster_program clusters_compare_d$n $PLAIN clusters_compare.cu -DCLUSTERS_D=$n "-DLIBRARY_COMMIT=\"$CLUSTERS_FKL\"" & k+=($!); done
  for p in "${k[@]}"; do wait $p; done
  for p in clusters_probe clusters_multicast clusters_compare_d64 clusters_compare_d128; do
    if [ -x $PBLD/bin/$p ]; then say "  built $p, sha256 $(sha256sum < $PBLD/bin/$p | cut -c1-16)"; else say "  NOT BUILT: $p: $(grep -m1 -E 'error|Error' $OUT/build-$p.log | cut -c1-200)"; fi
  done
  say "  FKL $(git -C $CSRC rev-parse HEAD), with $CXXID, in $(( $(date +%s) - t )) s"
  [ -x $PBLD/bin/clusters_multicast ] && { n=$($CUDA/bin/cuobjdump -sass $PBLD/bin/clusters_multicast | grep -c 'UBLKCP.*MULTICAST')
    [ $n -gt 0 ] && say "  the machine code has $n multicast instructions" || say "  THE MACHINE CODE FOR sm_$ARCH HAS NO MULTICAST INSTRUCTION: the times of the multicast are not those of a data-center GPU"; }
  for n in 64 128; do [ ! -x $PBLD/bin/clusters_compare_d$n ] || precision $PBLD/bin/clusters_compare_d$n dequantised=HMMA.16816.F32.BF16 bf16=HMMA.16816.F32.BF16; done
  for p in clusters_probe clusters_multicast clusters_compare_d64 clusters_compare_d128; do cluster_code $p build-$p.log || bad=1; [ -x $PBLD/bin/$p ] || bad=1; done; return $bad
}
cluster_code() {   # cluster_code <program> <its build log>: the program with its machine code, as for the programs of the step build. Without a venv: its script needs no package
  [ ! -x $PBLD/bin/$1 ] || code_record $PBLD/bin/$1 $OUT/$2
}
reduce_build() {   # the part reduce: the program in five files side by side (112 kernels), and the library with the record of the launches, which only one of its starts loads
  local t=$(date +%s) o=$PBLD/reduce l=$PBLD/lib g p k=() C nv=(env -i HOME=$HOME TMPDIR=$W/tmp LANG=C.UTF-8 PATH=$CUDA/bin:$(dirname $CXXP):/usr/bin:/bin nvcc -ccbin $CXXP)
  [ -e $SRC/common/gpu_time.cpp ] || { say "  NOT BUILT: clusters_reduce: ${SRC##*/} is not there"; return 1; }
  mkdir -p $PBLD/bin $o $l && cp $HERE/clusters_reduce.cu $HERE/clusters_launches.cpp $o/ || return 1
  for g in 0 1 2 3 4; do
    "${nv[@]}" -c -O3 -DNDEBUG -std=c++17 -gencode arch=compute_$PLAIN,code=sm_$PLAIN --threads 0 -rdc=false -split-compile=0 -ftemplate-depth=1000 -lineinfo -DCLUSTERS_GROUP=$g -I$PBLD/info -I$SRC -I$CSRC/include \
      $o/clusters_reduce.cu -o $o/$g.o > $OUT/build-clusters_reduce-$g.log 2>&1 & k+=($!)
  done
  C=$(ls $CUDA/lib64/libcupti.so.13 $CUDA/extras/CUPTI/lib64/libcupti.so.13 2> /dev/null | head -1)
  $CXXP -O2 -std=c++17 -shared -fPIC -I$CUDA/include -I$CUDA/extras/CUPTI/include $o/clusters_launches.cpp -o $l/libclusters_launches.so $C -Wl,-rpath,$(dirname "$C") > $OUT/build-libclusters_launches.log 2>&1 & k+=($!)
  for p in "${k[@]}"; do wait $p; done
  "${nv[@]}" $o/[0-4].o -ldl -o $PBLD/bin/clusters_reduce > $OUT/build-clusters_reduce.log 2>&1
  for p in bin/clusters_reduce lib/libclusters_launches.so; do
    if [ -x $PBLD/$p ]; then say "  built ${p#*/}, sha256 $(sha256sum < $PBLD/$p | cut -c1-16)"; else g=${p#*/}; say "  NOT BUILT: $g: $(cat $OUT/build-${g%.so}*.log | grep -m1 -E 'error|Error' | cut -c1-200)"; fi
  done
  say "  the part reduce was built in $(( $(date +%s) - t )) s"; cluster_code clusters_reduce build-clusters_reduce-0.log && [ -x $PBLD/bin/clusters_reduce ] && [ -e $l/libclusters_launches.so ]
}
# A kernel that waits for an exchange that never comes does not end by itself (the cluster kernels wait without a count). So the runs have short limits, and a run that was stopped is the last one of its
# program: in the worst case the step loses two probe limits, one compare limit and one of clusters_reduce. A complete run needs about a quarter of its limit (RTX 5050 with 65536 tokens: 26 s for the longest probe, 101 s for a compare run; with 262144 tokens about 150 s, calculated)
PROBE_LIMIT=${PROBE_LIMIT:-120}; COMPARE_LIMIT=${COMPARE_LIMIT:-600}; REDUCE_LIMIT=${REDUCE_LIMIT:-240}
for p in "$PROBE_LIMIT" "$COMPARE_LIMIT" "$REDUCE_LIMIT"; do [[ $p =~ ^[1-9][0-9]*$ ]] || { echo "PROBE_LIMIT, COMPARE_LIMIT and REDUCE_LIMIT are whole seconds, not '$p'"; exit 1; }; done   # timeout takes 0 as no limit
cluster_stop() { STOPPED="$STOPPED $1"; REASON=$2; REASONS="$REASONS; $2"; }   # cluster_stop <programs that do not start again> <the reason, for the log and the last line of the step>
WITH=""   # a library that a program loads: env <variable>=<path>
cluster_run() {   # cluster_run <folder> <time limit in s> <last line of its output> <command ...>: a quiet machine before it, nothing else beside it (pipelines.sh), its own checks passed
  local d=$1 t=$2 last=$3 k rc p s; shift 3; p=${1##*/}; p=${p%_d[0-9]*}; [ -x $1 ] || { say "  ${d#$OUT/}: NOT RUN: ${1##*/} was not built"; return 1; }
  [[ " $STOPPED " != *" $p "* ]] || { say "  ${d#$OUT/}: NOT RUN: $REASON"; return 1; }
  idle $d || { cluster_stop "clusters_multicast clusters_probe clusters_compare clusters_reduce" "another program did not leave the GPU before ${d#$OUT/}"; return 1; }; s=$SECONDS; mkdir -p $d; echo "before $(cat /proc/loadavg)" > $d/load.txt; : > $d/monitor.txt
  watch $d 7>&- 8>&- 9>&- & k=$!; go $d $t $WITH "$@"; rc=$?; kill $k; wait $k 2> /dev/null; echo "after $(cat /proc/loadavg)" >> $d/load.txt
  if [ $rc = 124 ] || [ $rc = 137 ]; then   # by timeout, or killed
    echo "was stopped after $(( SECONDS - s )) s (exit $rc, time limit $t s)" > $d/stopped.txt; cluster_stop $p "${d#$OUT/} $(cat $d/stopped.txt)"
    say "  $REASON: perhaps a wait that never ends. No further run of $p"; return 1
  fi
  [ $rc = 0 ] && [ "$(tail -1 $d/stdout.txt)" = "$last" ] || { say "  ${d#$OUT/}: NOT RIGHT: $(grep -m1 -E 'WRONG|FAILED|\.(cu|h):[0-9]+ ' $d/stdout.txt | cut -c1-200)"; return 1; }
  for k in 1 2 3 4 5; do [ $(others) = 0 ] && break; sleep 1; done
  [ $(others) = 0 ] && [ ! -s $d/monitor.txt ] || { [ $d != $OUT/reduce/check ] || { say "  reduce/check: another program ran beside it. That does no harm, this start times nothing"; return 0; }
    say "  ${d#$OUT/}: another program ran beside it, so this run does not count: $(head -1 $d/monitor.txt | cut -c1-150)"; : > $d/does-not-count; return 1; }
}
cluster_inputs() {   # cluster_inputs <D>: the input files of this D, written if they are not there, and their checksums
  local d=$1; [ -x $PBLD/bin/clusters_compare_d$d ] || { say "  D $d: NOT RUN: clusters_compare_d$d was not built"; return 1; }
  go $OUT/inputs-d$d 1200 $PBLD/bin/clusters_compare_d$d inputs || { say "  $(tail -1 $OUT/inputs-d$d/stdout.txt)"; return 1; }
  [ $TOKENS = 262144 ] || { say "  D $d: the input files for $TOKENS tokens have no known checksums"; return 0; }
  ( cd $I16 && grep "_d${d}_" $HERE/inputs-bf16-262144.sha256 | sha256sum -c --quiet ) > $OUT/inputs-d$d/diff.txt 2>&1 && say "  D $d: the input files are the ones of the RTX 4090 record" \
    || { say "  D $d: NOT RUN: the input files differ from the RTX 4090 record (inputs-d$d/diff.txt)"; return 1; }
}
do_reduce() {   # the part reduce, after its build
  local b=$PBLD/bin/clusters_reduce l=$PBLD/lib bad=0 r m WITH=""; m=""; [ -e $SRC/common/gpu_time.cpp ] || m=": the item rows of fetch.sh is missing"
  [ -x $b ] || { cluster_stop clusters_reduce "the part reduce was not built$m"; say "  reduce: NOT RUN: clusters_reduce was not built$m"; return 1; }
  if [ -e $l/libclusters_launches.so ]; then WITH="env CUDA_INJECTION64_PATH=$l/libclusters_launches.so"; fi   # without it the table says that the proof is missing
  cluster_run $OUT/reduce/check $REDUCE_LIMIT "outputs right" $b check || bad=1
  for r in $(seq 0 $(( ROUNDS - 1 ))); do for m in $([ $(( r % 2 )) = 0 ] && echo whole gpu || echo gpu whole); do
    WITH=""; [ $m = whole ] || { [ -e $l/libe16_gpu_time.so ] || { bad=1; continue; }; WITH="env E16_GPU_TIME=$l/libe16_gpu_time.so"; }
    cluster_run $OUT/reduce/$m$(( r + 1 )) $REDUCE_LIMIT "outputs right" $b run $r || bad=1
  done; done; return $bad
}
do_clusters() {
  local PBLD=$OUT/build bad=0 dims="" STOPPED="" REASON="" REASONS="" m r n k=""   # PBLD: watch() of pipelines.sh knows our programs by it
  [ -x $PY ] || local PY=$(ls -d $W/python/cpython-3.12*/bin/python3.12 2> /dev/null | head -1)   # uv's Python is enough: this step needs no package
  [ -n "$PY" ] || { say "  no Python: fetch the item uv first"; return 1; }
  need $CSRC/include/fused_kernel && compiler_ok || return 1
  [ "$(git -C $CSRC rev-parse HEAD)" = $CLUSTERS_FKL ] && [ -z "$(git -C $CSRC status --porcelain)" ] && git -C $CSRC cat-file -e $CLUSTERS_BEFORE^{commit} 2> /dev/null \
    || { say "  ${CSRC##*/} is not the library of clusters-library.env, or has changed files: fetch the item clusters again"; return 1; }
  cp $W/versions.txt $OUT/ 2> /dev/null
  gpu_time_build || bad=1
  if [[ " $CLUSTERS " == *" reduce "* || " $CLUSTERS " == *" build "* ]]; then reduce_build & k=$!; fi   # beside the other build
  [ "$CLUSTERS" = reduce ] || cluster_build || bad=1; [ -z "$k" ] || wait $k || bad=1
  [ "$CLUSTERS" = build ] && { say "  clusters: only built, $([ $bad = 0 ] && echo complete || echo NOT COMPLETE)"; return $bad; }
  exec 8>> $W/state/fetch.lock; flock -n 8 || { say "  fetch.sh still runs: nothing is timed beside downloads"; return 1; }
  sampler
  if [[ " $CLUSTERS " == *" probes "* ]]; then
    # the multicast first: the RTX 5050 could test its logic, but not the instruction of a data-center GPU, so a fault shows in the first minute
    cluster_run $OUT/probes/multicast $PROBE_LIMIT "multicast: complete" $PBLD/bin/clusters_multicast 8 64 || bad=1   # MiB: in the L2 cache, and as many as K and V in FP8 with D 128 and 262,144 tokens
    for m in ask look barrier pass rate; do cluster_run $OUT/probes/$m $PROBE_LIMIT "$m: complete" $PBLD/bin/clusters_probe $m || bad=1; done
  fi
  if [[ " $CLUSTERS " == *" compare "* ]]; then
    for n in 64 128; do cluster_inputs $n && dims="$dims $n" || bad=1; done
    for r in $(seq 0 $(( ROUNDS - 1 ))); do for m in $([ $(( r % 2 )) = 0 ] && echo whole gpu || echo gpu whole); do for n in $([ $(( r % 2 )) = 0 ] && echo $dims || echo $dims | awk '{ print $2, $1 }'); do
      WITH=""; [ $m = whole ] || { [ -e $PBLD/lib/libe16_gpu_time.so ] || { bad=1; continue; }; WITH="env E16_GPU_TIME=$PBLD/lib/libe16_gpu_time.so"; }
      cluster_run $OUT/compare/$m$(( r + 1 ))/d$n $COMPARE_LIMIT "outputs right" $PBLD/bin/clusters_compare_d$n run $(( r * 6 )) || bad=1
    done; done; done; WITH=""
  fi
  [[ " $CLUSTERS " != *" reduce "* ]] || do_reduce || bad=1
  kill $SAMPLER; flock -u 8
  $PY -I -B $HERE/clusters_table.py $OUT $ROUNDS $CLUSTERS || bad=1
  say "  clusters ($CLUSTERS): $([ $bad = 0 ] && echo COMPLETE || echo "NOT COMPLETE${REASONS:+: ${REASONS#; }}")"; return $bad
}
